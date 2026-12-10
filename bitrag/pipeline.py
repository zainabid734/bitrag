"""Optional 1-bit retrieval/answer pipeline."""

from __future__ import annotations

import time
from pathlib import Path

from bitrag.constants import INDEX_FILES
from bitrag.embedder import EdgeEmbedder
from bitrag.generator import EdgeGenerator
from bitrag.quantizer import CalibratedBinaryQuantizer, infer_dim


class BitRAGPipeline:
    def __init__(
        self,
        index_dir: str = ".bitrag/index",
        model_path: str | None = None,
        dim: int | None = None,
        threads: int = 2,
    ):
        self.index_dir = Path(index_dir).expanduser()
        self.store = None
        self.generator: EdgeGenerator | None = None
        missing = [name for name in INDEX_FILES if not (self.index_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Index files missing in '{self.index_dir}': {', '.join(missing)}. "
                "Run `bitrag ingest` first."
            )

        inferred = infer_dim(self.index_dir / "thresholds.npy")
        if dim is not None and int(dim) != inferred:
            raise ValueError(f"Requested dim {dim} does not match index dim {inferred}.")
        self.dim = inferred

        try:
            from bitrag.index import BinaryVectorStore

            self.embedder = EdgeEmbedder(threads=max(1, threads))
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                f"Retrieval needs optional packages. Run: pip install \"bitrag[rag]\" ({exc})"
            ) from exc

        self.quantizer = CalibratedBinaryQuantizer(dim=self.dim)
        self.quantizer.load(str(self.index_dir / "thresholds.npy"))
        self.store = BinaryVectorStore(
            dim=self.dim, db_path=str(self.index_dir / "bitrag_docs.db")
        )
        try:
            self.store.load(str(self.index_dir / "bitrag.index"))
            self.generator = (
                EdgeGenerator(model_path=model_path, n_threads=threads) if model_path else None
            )
        except Exception:
            self.close()
            raise

    def retrieve(self, query: str, top_k: int = 4) -> tuple[list[dict], dict]:
        if self.store is None:
            raise RuntimeError("Pipeline is closed.")
        if not query or not str(query).strip():
            raise ValueError("query must not be empty.")
        if not 1 <= int(top_k) <= 50:
            raise ValueError("top_k must be between 1 and 50.")

        started = time.perf_counter()
        query_vectors = self.embedder.embed([str(query)])
        if query_vectors.ndim != 2 or query_vectors.shape[1] != self.dim:
            raise ValueError(
                f"Embedding dimension {query_vectors.shape[1]} does not match index dim {self.dim}."
            )
        embed_ms = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        results = self.store.search(
            self.quantizer.quantize(query_vectors),
            top_k=int(top_k),
            query_fp32=query_vectors,
        )
        search_ms = (time.perf_counter() - started) * 1000
        return results, {"embed_ms": round(embed_ms, 2), "search_ms": round(search_ms, 3)}

    def ask(
        self,
        query: str,
        top_k: int = 3,
        max_tokens: int = 128,
        min_similarity: float = 0.58,
    ) -> dict:
        if not self.generator:
            raise RuntimeError("No GGUF model_path provided for generation.")
        if not 0.0 <= float(min_similarity) <= 1.0:
            raise ValueError("min_similarity must be between 0 and 1.")
        if int(max_tokens) < 1:
            raise ValueError("max_tokens must be positive.")

        hits, timings = self.retrieve(query, top_k=top_k)
        top_similarity = hits[0]["similarity"] if hits else 0.0
        if not hits or top_similarity < float(min_similarity):
            timings["generate_ms"] = 0.0
            return {
                "answer": f"Not found in documents (top similarity: {top_similarity:.2f}).",
                "sources": hits,
                "timings": timings,
            }

        started = time.perf_counter()
        answer = self.generator.generate(
            str(query), [hit["text"] for hit in hits], max_tokens=int(max_tokens)
        )
        timings["generate_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return {"answer": answer, "sources": hits, "timings": timings}

    def close(self) -> None:
        if self.store is not None:
            try:
                self.store.close()
            except Exception:
                pass
            self.store = None
        if self.generator is not None:
            try:
                self.generator.close()
            except Exception:
                pass
            self.generator = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
