"""Path confinement, text sanitisation, and small validation helpers.

Everything the model can reach goes through :class:`PathPolicy`.  The policy
confines reads and writes to a workspace root (plus explicit read-only extras),
resolves symlinks, rejects special files, and denies common credential files
unless the user explicitly opts in.
"""

from __future__ import annotations

import re
from pathlib import Path

MAX_PATH_CHARS = 4096

# Directories that hold credentials or repository internals.  ``.git`` is
# blocked because hooks/config can execute code; ``.ssh``/``.aws``/... because
# they are secrets.
SENSITIVE_DIRS = {
    ".git", ".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure",
    ".config/gcloud", ".password-store",
}
SENSITIVE_NAMES = {
    ".env", ".netrc", ".npmrc", ".pypirc", ".git-credentials",
    "credentials", "credentials.json", "secrets.json", "secrets.yaml",
    "secrets.yml", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    "authorized_keys", "known_hosts", "master.key",
}
SENSITIVE_SUFFIXES = {
    ".pem", ".key", ".p12", ".pfx", ".keystore", ".jks", ".kdbx",
}

_ANSI_RE = re.compile(
    r"""
      \x1b\[[0-?]*[ -/]*[@-~]              # CSI ... final byte
    | \x1b\][^\x07\x1b]*(?:\x07|\x1b\\)    # OSC ... BEL / ST
    | \x1b[PX^_].*?\x1b\\                  # DCS / SOS / PM / APC
    | \x1b[@-Z\\-_]                        # two-character escapes
    """,
    re.VERBOSE | re.DOTALL,
)
_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]"
)


class AccessDenied(ValueError):
    """Raised when a requested path is outside the permitted roots."""


def sanitize_text(value: object, max_chars: int | None = None) -> str:
    """Strip terminal escape sequences and control characters from text.

    This is display-only: it must be applied to every piece of untrusted text
    (model output, file contents, shell output, search hits) before it reaches
    the terminal.  Rich markup is *not* escaped here; callers should print the
    result through a ``rich.text.Text`` object or ``rich.markup.escape``.
    """
    text = "" if value is None else str(value)
    text = _ANSI_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars] + f"\n... (truncated, {len(text) - max_chars} chars omitted)"
    return text


def is_sensitive_path(path: Path, root: Path | None = None) -> bool:
    """Return True when *path* looks like a credential or repository internal."""
    try:
        rel = path
        if root is not None:
            try:
                rel = path.relative_to(root)
            except ValueError:
                rel = path
        parts = [p.lower() for p in rel.parts]
    except (OSError, ValueError):
        return True
    if not parts:
        return False
    # Join trailing pairs so ".config/gcloud" matches.
    joined = "/".join(parts)
    for marker in SENSITIVE_DIRS:
        if marker in parts or joined.endswith(marker) or f"/{marker}/" in f"/{joined}/":
            return True
    name = parts[-1]
    if name in SENSITIVE_NAMES or name.startswith(".env"):
        return True
    if any(name.endswith(suffix) for suffix in SENSITIVE_SUFFIXES):
        return True
    # Private key files such as "server-prod.key".
    if re.match(r"^.*\.(pem|key|p12|pfx)$", name):
        return True
    return False


def validate_int(value: object, name: str, minimum: int, maximum: int) -> int:
    """Parse an integer from model/CLI input with explicit bounds."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not a boolean.")
    if isinstance(value, int):
        number = value
    else:
        text = str(value).strip()
        if not re.fullmatch(r"[+-]?\d+", text):
            raise ValueError(f"{name} must be an integer, got {text!r}.")
        number = int(text)
    if number < minimum or number > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {number}.")
    return number


class PathPolicy:
    """Resolve tool paths against a workspace root and optional read roots."""

    def __init__(
        self,
        root: Path | str,
        extra_reads: list[Path | str] | None = None,
        allow_sensitive: bool = False,
    ) -> None:
        raw_root = Path(root).expanduser()
        try:
            self.root = raw_root.resolve(strict=True)
        except (OSError, ValueError) as exc:
            raise AccessDenied(f"Workspace is not accessible: {raw_root}") from exc
        if not self.root.is_dir():
            raise AccessDenied(f"Workspace is not a directory: {self.root}")

        self.extra_reads: list[Path] = []
        for extra in extra_reads or []:
            candidate = Path(extra).expanduser()
            try:
                resolved = candidate.resolve(strict=True)
            except (OSError, ValueError):
                raise AccessDenied(f"Read root does not exist: {candidate}") from None
            if not resolved.is_dir():
                raise AccessDenied(f"Read root is not a directory: {resolved}")
            self.extra_reads.append(resolved)
        self.allow_sensitive = allow_sensitive

    @property
    def read_roots(self) -> list[Path]:
        return [self.root, *self.extra_reads]

    def display(self, path: Path) -> str:
        for root in self.read_roots:
            try:
                return str(path.relative_to(root)).replace("\\", "/")
            except ValueError:
                continue
        return str(path)

    def _resolve(self, raw: object, *, for_write: bool) -> Path:
        text = str(raw or "").strip()
        if not text:
            raise AccessDenied("No path was provided.")
        if "\x00" in text or len(text) > MAX_PATH_CHARS:
            raise AccessDenied("Path is invalid or too long.")
        candidate = Path(text).expanduser()
        try:
            target = candidate if candidate.is_absolute() else self.root / candidate
            resolved = target.resolve(strict=False)
        except (OSError, ValueError) as exc:
            raise AccessDenied(f"Cannot resolve path {text!r}: {exc}") from exc

        roots = [self.root] if for_write else self.read_roots
        if not any(resolved == r or resolved.is_relative_to(r) for r in roots):
            raise AccessDenied(
                f"Access denied - {text!r} is outside the workspace. "
                "Use --allow-read to grant read access to another directory."
            )
        if is_sensitive_path(resolved, self.root) and not self.allow_sensitive:
            raise AccessDenied(
                f"Access denied - {text!r} looks like a sensitive file. "
                "Pass --allow-sensitive if you really need it."
            )
        return resolved

    def resolve_read_file(self, raw: object) -> Path:
        path = self._resolve(raw, for_write=False)
        try:
            if not path.exists():
                raise AccessDenied(f"File not found: {raw}")
            if not path.is_file():
                raise AccessDenied(f"Not a regular file: {raw}")
        except OSError as exc:
            raise AccessDenied(f"Cannot access {raw}: {exc}") from exc
        return path

    def resolve_dir(self, raw: object) -> Path:
        path = self._resolve(raw, for_write=False)
        try:
            if not path.is_dir():
                raise AccessDenied(f"Directory not found: {raw}")
        except OSError as exc:
            raise AccessDenied(f"Cannot access {raw}: {exc}") from exc
        return path

    def resolve_write_file(self, raw: object) -> Path:
        path = self._resolve(raw, for_write=True)
        if path.exists() and not path.is_file():
            raise AccessDenied(f"Target is not a regular file: {raw}")
        return path

    def is_readable(self, path: Path) -> bool:
        """Cheap check used while walking trees; never raises."""
        try:
            resolved = path.resolve(strict=False)
            if not any(resolved == r or resolved.is_relative_to(r) for r in self.read_roots):
                return False
            return not (is_sensitive_path(resolved, self.root) and not self.allow_sensitive)
        except (OSError, ValueError):
            return False


def safe_exception_message(exc: BaseException, limit: int = 300) -> str:
    """A short, sanitised exception string suitable for the terminal/model."""
    message = sanitize_text(f"{type(exc).__name__}: {exc}", max_chars=limit)
    return message.strip() or type(exc).__name__
