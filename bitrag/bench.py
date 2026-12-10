"""Synthetic recall/latency benchmark for the binary index (optional)."""

from __future__ import annotations

import argparse
import time

import numpy as np

from bitrag.quantizer import CalibratedBinaryQuantizer


def run_benchmark(n_vectors: int = 100_000, dim: int = 384, n_queries: int = 500, k: int = 10) -> int:
    if n_vectors < 1 or n_queries < 1 or k < 1:
        raise ValueError("n_vectors, n_queries, and k must be positive.")
    if dim % 8 != 0 or dim < 8:
        raise ValueError("dim must be a multiple of 8.")
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError('bench requires faiss: pip install "bitrag[rag]"') from exc

    n_vectors = min(n_vectors, 1_000_000)
    n_queries = min(n_queries, n_vectors)
    k = min(k, n_vectors)
    try:
        import psutil

        available = int(psutil.virtual_memory().available)
    except Exception:
        available = 2 * 1024 ** 3
    estimated = n_vectors * dim * 4 * 4
    if estimated > max(512 * 1024 ** 2, int(available * 0.5)):
        raise ValueError(
            f"benchmark would need about {estimated / 1e9:.1f} GB; "
            "use fewer --vectors or a smaller --dim."
        )
    print(f"Generating {n_vectors:,} clustered embeddings ({dim}-dim)...")
    rng = np.random.default_rng(123)
    n_clusters = min(500, n_vectors)
    dim_bias = rng.normal(loc=0.25, scale=0.30, size=(1, dim)).astype(np.float32)
    centroids = rng.normal(0, 1.0, size=(n_clusters, dim)).astype(np.float32)
    cluster_ids = rng.integers(0, n_clusters, size=n_vectors)
    corpus = centroids[cluster_ids] + rng.normal(0, 0.35, size=(n_vectors, dim)).astype(np.float32) + dim_bias
    corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)

    q_idx = rng.choice(n_vectors, size=n_queries, replace=False)
    queries = corpus[q_idx] + rng.normal(0, 0.25, size=(n_queries, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    fp32_index = faiss.IndexFlatIP(dim)
    fp32_index.add(corpus)
    fp32_index.search(queries[:10], k)
    started = time.perf_counter()
    _, truth = fp32_index.search(queries, k)
    fp32_ms = ((time.perf_counter() - started) / n_queries) * 1000

    naive = CalibratedBinaryQuantizer(dim)
    naive.thresholds = np.zeros(dim, dtype=np.float32)
    naive_index = faiss.IndexBinaryFlat(dim)
    naive_index.add(naive.quantize(corpus))
    _, naive_ids = naive_index.search(naive.quantize(queries), k)

    calibrated = CalibratedBinaryQuantizer(dim)
    calibrated.fit(corpus[: min(5_000, n_vectors)])
    cal_corpus = calibrated.quantize(corpus)
    cal_queries = calibrated.quantize(queries)
    cal_index = faiss.IndexBinaryFlat(dim)
    cal_index.add(cal_corpus)
    cal_index.search(cal_queries[:10], k)
    started = time.perf_counter()
    _, cal_ids = cal_index.search(cal_queries, k)
    binary_ms = ((time.perf_counter() - started) / n_queries) * 1000

    corpus_int8 = np.clip(corpus * 127.0, -127, 127).astype(np.int8)
    queries_int8 = np.clip(queries * 127.0, -127, 127).astype(np.int8)
    started = time.perf_counter()
    candidate_count = min(max(50, k * 5), n_vectors)
    _, candidates = cal_index.search(cal_queries, candidate_count)
    hybrid = np.empty((n_queries, k), dtype=np.int64)
    for index in range(n_queries):
        ids = candidates[index]
        scores = corpus_int8[ids].astype(np.int32) @ queries_int8[index].astype(np.int32)
        top = np.argpartition(-scores, k - 1)[:k]
        hybrid[index] = ids[top[np.argsort(-scores[top])]]
    hybrid_ms = ((time.perf_counter() - started) / n_queries) * 1000

    def recall(predicted, expected) -> float:
        hits = sum(len(set(p) & set(t)) for p, t in zip(predicted, expected, strict=True))
        return (hits / (len(expected) * k)) * 100

    print("\n--- BITRAG SEMANTIC BENCHMARK ---")
    print(f"Memory footprint : FP32 {corpus.nbytes / 1e6:.2f} MB | Binary {cal_corpus.nbytes / 1e6:.2f} MB")
    print(f"Search latency   : FP32 {fp32_ms:.3f} ms | Binary {binary_ms:.3f} ms | Binary+Int8 {hybrid_ms:.3f} ms")
    print(f"Recall@{k} naive  : {recall(naive_ids, truth):.1f}%")
    print(f"Recall@{k} median : {recall(cal_ids, truth):.1f}%")
    print(f"Recall@{k} hybrid : {recall(hybrid, truth):.1f}%")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bitrag bench", description="Benchmark the binary index.")
    parser.add_argument("--vectors", type=int, default=100_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        return run_benchmark(args.vectors, args.dim, args.queries, args.k)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"[bench] {exc}") from None


if __name__ == "__main__":
    raise SystemExit(main())
