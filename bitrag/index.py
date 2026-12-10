"""SQLite text store plus a FAISS binary index with validated sidecars."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import faiss
import numpy as np


class BinaryVectorStore:
    def __init__(self, dim: int = 384, db_path: str = "bitrag_docs.db"):
        if dim < 8 or dim % 8 != 0:
            raise ValueError("dim must be a positive multiple of 8.")
        self.dim = int(dim)
        self.index = faiss.IndexBinaryFlat(self.dim)
        self.int8_vecs: np.ndarray | None = None
        path = Path(db_path)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self._init_db()

    def _init_db(self) -> None:
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA mmap_size=67108864;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                text TEXT NOT NULL,
                source TEXT
            )
            """
        )
        self.conn.commit()

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def add(
        self,
        binary_vectors: np.ndarray,
        texts: list[str],
        sources: list[str],
        fp32_vectors: np.ndarray | None = None,
    ) -> None:
        vectors = np.asarray(binary_vectors)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim // 8:
            raise ValueError(f"binary_vectors must have shape (N, {self.dim // 8}).")
        if vectors.dtype != np.uint8:
            raise ValueError("binary_vectors must be uint8.")
        if len(texts) != len(sources) or len(texts) != vectors.shape[0]:
            raise ValueError("texts, sources, and vectors must have the same length.")
        if fp32_vectors is not None:
            fp32 = np.asarray(fp32_vectors, dtype=np.float32)
            if fp32.shape != (vectors.shape[0], self.dim):
                raise ValueError(f"fp32_vectors must have shape (N, {self.dim}).")

        start_id = self.ntotal
        self.index.add(np.ascontiguousarray(vectors))
        if fp32_vectors is not None:
            quantized = np.clip(fp32 * 127.0, -127, 127).astype(np.int8)
            self.int8_vecs = (
                quantized if self.int8_vecs is None else np.vstack([self.int8_vecs, quantized])
            )
        rows = [
            (start_id + offset, text, source)
            for offset, (text, source) in enumerate(zip(texts, sources, strict=True))
        ]
        self.conn.executemany("INSERT INTO chunks (id, text, source) VALUES (?, ?, ?)", rows)
        self.conn.commit()

    def search(
        self,
        query_binary: np.ndarray,
        top_k: int = 5,
        query_fp32: np.ndarray | None = None,
    ) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        query = np.asarray(query_binary)
        if query.ndim != 2 or query.shape[1] != self.dim // 8:
            raise ValueError(f"query_binary must have shape (1, {self.dim // 8}).")
        if self.ntotal == 0:
            return []
        if query_fp32 is not None:
            fp32 = np.asarray(query_fp32, dtype=np.float32)
            if fp32.shape != (1, self.dim):
                raise ValueError(f"query_fp32 must have shape (1, {self.dim}).")

        oversample = min(max(top_k * 5, 20), self.ntotal)
        distances, indices = self.index.search(np.ascontiguousarray(query), oversample)
        valid = [
            (int(idx), int(dist))
            for dist, idx in zip(distances[0], indices[0], strict=True)
            if idx != -1
        ]
        if not valid:
            return []

        if self.int8_vecs is not None and query_fp32 is not None:
            candidate_ids = np.array([idx for idx, _ in valid], dtype=np.int64)
            query_int8 = np.clip(query_fp32[0] * 127.0, -127, 127).astype(np.int32)
            candidate_vectors = self.int8_vecs[candidate_ids].astype(np.int32)
            dots = candidate_vectors @ query_int8
            norms = (
                np.linalg.norm(candidate_vectors, axis=1) * np.linalg.norm(query_int8) + 1e-8
            )
            similarities = dots / norms
            order = np.argsort(-similarities)[:top_k]
            ranked = [(int(candidate_ids[i]), float(similarities[i])) for i in order]
        else:
            ranked = [(idx, 1.0 - (dist / self.dim)) for idx, dist in valid[:top_k]]

        placeholders = ",".join("?" for _ in ranked)
        rows = self.conn.execute(
            f"SELECT id, text, source FROM chunks WHERE id IN ({placeholders})",
            [idx for idx, _ in ranked],
        ).fetchall()
        row_map = {row[0]: (row[1], row[2]) for row in rows}
        results = []
        for idx, similarity in ranked:
            if idx in row_map:
                text, source = row_map[idx]
                results.append(
                    {"id": idx, "similarity": similarity, "text": text, "source": source}
                )
        return results

    def save(self, index_path: str) -> None:
        target = Path(index_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_index = str(target) + ".tmp"
        faiss.write_index_binary(self.index, temp_index)
        os.replace(temp_index, target)

        int8_path = Path(str(target) + ".int8.npy")
        if self.int8_vecs is not None:
            temp_int8 = str(int8_path) + ".tmp.npy"
            np.save(temp_int8, np.asarray(self.int8_vecs, dtype=np.int8), allow_pickle=False)
            os.replace(temp_int8, int8_path)
        elif int8_path.exists():
            int8_path.unlink(missing_ok=True)

    def load(self, index_path: str) -> None:
        self.index = faiss.read_index_binary(index_path)
        if getattr(self.index, "d", self.dim) != self.dim:
            raise ValueError(
                f"Index dimension {getattr(self.index, 'd', '?')} does not match {self.dim}."
            )
        rows = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        stored_rows = int(rows[0]) if rows else 0
        if stored_rows != self.ntotal:
            raise ValueError(
                f"Text store has {stored_rows} rows but the index has {self.ntotal} vectors."
            )
        int8_path = Path(str(index_path) + ".int8.npy")
        self.int8_vecs = None
        if int8_path.is_file():
            try:
                vectors = np.load(int8_path, mmap_mode="r", allow_pickle=False)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Cannot read int8 sidecar {int8_path.name}: {exc}") from exc
            if vectors.ndim != 2 or vectors.shape != (self.index.ntotal, self.dim):
                raise ValueError(
                    f"int8 sidecar shape {vectors.shape} does not match "
                    f"({self.index.ntotal}, {self.dim})."
                )
            if not np.issubdtype(vectors.dtype, np.integer):
                raise ValueError("int8 sidecar must contain integer vectors.")
            self.int8_vecs = vectors

    def close(self) -> None:
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except Exception:
            pass
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
