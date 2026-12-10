"""Shared filesystem and index constants."""

from __future__ import annotations

IGNORE_DIRS = {
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__",
    "dist", "build", ".next", ".nuxt", ".bitrag", ".idea", ".vscode",
    "target", "out", "coverage", "vendor", "logs", "tmp", "temp", "cache",
}
IGNORE_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "Cargo.lock", "poetry.lock",
}

INDEX_FILES = ("thresholds.npy", "bitrag.index", "bitrag_docs.db")
INDEX_INT8_FILE = "bitrag.index.int8.npy"
