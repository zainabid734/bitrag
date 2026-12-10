"""Minimal GGUF header reader.

Only the metadata needed for model compatibility is read: the training context
length and whether a chat template is embedded.  Tensor data is never touched.
"""

from __future__ import annotations

import struct
from pathlib import Path

_MAX_KEY = 4096
_MAX_STRING = 16 * 1024 * 1024
_MAX_ARRAY_COUNT = 10_000_000
_MAX_DEPTH = 8
_INT_TYPES = {0, 1, 2, 3, 4, 5, 10, 11}
_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class _Reader:
    def __init__(self, handle) -> None:
        self.handle = handle

    def u32(self) -> int:
        return struct.unpack("<I", self._read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self._read(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self._read(8))[0]

    def _read(self, count: int) -> bytes:
        data = self.handle.read(count)
        if len(data) != count:
            raise EOFError("Unexpected end of GGUF metadata.")
        return data

    def string(self, limit: int = _MAX_STRING) -> str:
        size = self.u64()
        if size > limit:
            raise ValueError("GGUF string is too large to inspect.")
        return self._read(size).decode("utf-8", errors="replace")

    def skip(self, value_type: int, depth: int = 0) -> None:
        if depth > _MAX_DEPTH:
            raise ValueError("GGUF metadata is nested too deeply.")
        if value_type in _SCALAR_SIZE:
            self.handle.seek(_SCALAR_SIZE[value_type], 1)
        elif value_type == 8:
            size = self.u64()
            if size > _MAX_STRING:
                raise ValueError("GGUF string is too large to skip.")
            self.handle.seek(size, 1)
        elif value_type == 9:
            item_type = self.u32()
            count = self.u64()
            self.skip_array_body(item_type, count, depth)
        else:
            raise ValueError(f"Unsupported GGUF value type: {value_type}")

    def skip_array_body(self, item_type: int, count: int, depth: int = 0) -> None:
        if depth > _MAX_DEPTH:
            raise ValueError("GGUF metadata is nested too deeply.")
        if count > _MAX_ARRAY_COUNT:
            raise ValueError("GGUF array is too large to inspect.")
        if item_type in _SCALAR_SIZE:
            self.handle.seek(_SCALAR_SIZE[item_type] * count, 1)
        elif item_type == 8:
            for _ in range(count):
                size = self.u64()
                if size > _MAX_STRING:
                    raise ValueError("GGUF string is too large to skip.")
                self.handle.seek(size, 1)
        elif item_type == 9:
            for _ in range(count):
                self.skip(9, depth + 1)
        else:
            raise ValueError("Unsupported GGUF array element type.")

    def integer(self, value_type: int) -> int:
        if value_type in (0, 1):
            return int.from_bytes(self._read(1), "little", signed=value_type == 1)
        if value_type in (2, 3):
            return int.from_bytes(self._read(2), "little", signed=value_type == 3)
        if value_type in (4, 5):
            return int.from_bytes(self._read(4), "little", signed=value_type == 5)
        if value_type in (10, 11):
            return int.from_bytes(self._read(8), "little", signed=value_type == 11)
        raise ValueError("Not an integer GGUF value.")


def read_gguf_info(path: str | Path) -> dict:
    """Return ``{"context_length": int|None, "chat_template": str|None, ...}``.

    Never raises: an unreadable or unusual file simply yields empty metadata.
    """
    info = {
        "context_length": None,
        "chat_template": None,
        "architecture": None,
        "vocab_size": None,
    }
    try:
        with open(path, "rb") as handle:
            reader = _Reader(handle)
            if handle.read(4) != b"GGUF":
                return info
            version = reader.u32()
            if version < 2 or version > 3:
                return info
            reader.u64()  # tensor count
            kv_count = reader.u64()
            if kv_count > 1_000_000:
                return info

            contexts: dict[str, int] = {}
            for _ in range(kv_count):
                key = reader.string(limit=_MAX_KEY)
                value_type = reader.u32()
                if key == "general.architecture" and value_type == 8:
                    info["architecture"] = reader.string(limit=_MAX_KEY)
                elif key.endswith(".context_length") and value_type in _INT_TYPES:
                    value = reader.integer(value_type)
                    if 0 < value <= 10_000_000:
                        contexts[key.rsplit(".", 1)[0]] = value
                elif key == "tokenizer.ggml.tokens" and value_type == 9:
                    item_type = reader.u32()
                    count = reader.u64()
                    if item_type == 8 and 0 < count <= _MAX_ARRAY_COUNT:
                        info["vocab_size"] = count
                    reader.skip_array_body(item_type, count)
                elif key.endswith(".vocab_size") and value_type in _INT_TYPES:
                    value = reader.integer(value_type)
                    if 0 < value <= _MAX_ARRAY_COUNT:
                        info["vocab_size"] = value
                elif key == "tokenizer.chat_template" and value_type == 8:
                    info["chat_template"] = reader.string()
                else:
                    reader.skip(value_type)

            arch = info["architecture"]
            if arch and arch in contexts:
                info["context_length"] = contexts[arch]
            elif contexts:
                info["context_length"] = next(iter(contexts.values()))
    except (OSError, ValueError, EOFError, struct.error):
        return info
    return info
