"""Lazy fastembed wrapper so chat mode works without the RAG extras installed."""

from __future__ import annotations

import numpy as np


class EdgeEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", threads: int = 2):
        if not model_name or not str(model_name).strip():
            raise ValueError("model_name must not be empty.")
        if threads < 1:
            raise ValueError("threads must be at least 1.")
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                f"fastembed is not installed ({exc}). Run: pip install \"bitrag[rag]\""
            ) from exc
        try:
            self.model = TextEmbedding(model_name=model_name, threads=int(threads))
        except Exception as exc:
            raise RuntimeError(f"Could not load embedding model {model_name!r}: {exc}") from exc

    def embed(self, texts: list[str]) -> np.ndarray:
        if not isinstance(texts, list) or not texts:
            raise ValueError("texts must be a non-empty list.")
        cleaned = [str(text) for text in texts]
        if any(not text.strip() for text in cleaned):
            raise ValueError("texts must not contain empty strings.")
        try:
            vectors = list(self.model.embed(cleaned))
        except Exception as exc:
            raise RuntimeError(f"Embedding failed: {exc}") from exc
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(cleaned):
            raise RuntimeError("Embedding model returned an unexpected shape.")
        return array
