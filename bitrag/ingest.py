"""Build the optional 1-bit RAG index from local text files."""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np

from bitrag.constants import IGNORE_DIRS, INDEX_FILES, INDEX_INT8_FILE
from bitrag.quantizer import CalibratedBinaryQuantizer

MAX_SOURCE_BYTES = 5_000_000
MAX_CHUNKS = 200_000


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into overlapping word windows with validated parameters."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if overlap < 0:
        raise ValueError("overlap must not be negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk:
            chunks.append(chunk)
        if len(chunks) >= MAX_CHUNKS:
            break
    return chunks


def load_corpus(docs_dir: str | None, chunk_size: int = 400, overlap: int = 50,
                sample: bool = False) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    sources: list[str] = []
    root = Path(docs_dir).expanduser() if docs_dir else None

    if root is not None and not root.exists() and not sample:
        raise ValueError(f"Docs directory not found: {root}")

    if root is not None and root.exists():
        if not root.is_dir():
            raise ValueError(f"--docs is not a directory: {root}")
        for dirpath, dirs, filenames in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS and not d.startswith("."))
            for name in sorted(filenames):
                if len(texts) >= MAX_CHUNKS:
                    break
                path = Path(dirpath) / name
                if path.suffix.lower() not in {".txt", ".md"}:
                    continue
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    if path.stat().st_size > MAX_SOURCE_BYTES:
                        print(f"  skip (too large): {path}")
                        continue
                    content = path.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    print(f"  skip ({exc}): {path}")
                    continue
                try:
                    source = str(path.relative_to(root)).replace("\\", "/")
                except ValueError:
                    source = path.name
                for chunk in chunk_text(content, chunk_size, overlap):
                    if len(texts) >= MAX_CHUNKS:
                        break
                    texts.append(chunk)
                    sources.append(source)

    if not texts and sample:
        print("No documents found; generating sample knowledge chunks.")
        topics = [
            "Intel HD Graphics 620 shares system DDR4 memory and supports OpenCL 2.0.",
            "Binary quantization converts 32-bit floats into 1-bit signs, saving 32x memory.",
            "Hamming distance counts differing bits between binary vectors using POPCNT.",
            "Per-dimension median calibration centers bit distributions near 50 percent.",
            "llama.cpp runs Q4_K_M quantized models efficiently on AVX2 CPUs without VRAM.",
            "SQLite stores text chunks while RAM holds the compact binary vectors.",
        ]
        rng = np.random.default_rng(42)
        for index in range(2_000):
            base = topics[index % len(topics)]
            texts.append(f"[Doc #{index}] {base} Verification code: {rng.integers(10000, 99999)}.")
            sources.append(f"synthetic_{index // 100}.txt")

    if not texts:
        raise ValueError(
            f"No .txt/.md files found under '{root}'. "
            "Pass --docs <dir> or --sample to create a demo index."
        )
    return texts, sources


def build_index(texts: list[str], sources: list[str], out_dir: Path, threads: int = 2) -> dict:
    """Embed and write a new index atomically, leaving any old index intact on failure."""
    if not texts or len(texts) != len(sources):
        raise ValueError("texts and sources must be non-empty and the same length.")
    try:
        from bitrag.embedder import EdgeEmbedder
        from bitrag.index import BinaryVectorStore
    except ImportError as exc:
        raise RuntimeError('Tensor RAG requires extra packages: pip install "bitrag[rag]"') from exc

    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = out_dir / f".build-{os.getpid()}-{int(time.time())}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    store = None
    try:
        print(f"Embedding {len(texts)} chunks on CPU...")
        embeddings = EdgeEmbedder(threads=max(1, threads)).embed(texts)
        if embeddings.ndim != 2 or embeddings.shape[1] % 8 != 0:
            raise ValueError("Embedding dimension must be a multiple of 8.")
        if embeddings.shape[0] != len(texts):
            raise ValueError("Embedding count does not match chunk count.")

        print("Calibrating per-dimension median thresholds...")
        quantizer = CalibratedBinaryQuantizer(dim=embeddings.shape[1])
        quantizer.fit(embeddings[: min(5_000, len(embeddings))])
        quantizer.save(str(temp_dir / "thresholds.npy"))
        binary = quantizer.quantize(embeddings)

        store = BinaryVectorStore(
            dim=embeddings.shape[1], db_path=str(temp_dir / "bitrag_docs.db")
        )
        store.add(binary, texts, sources, fp32_vectors=embeddings)
        store.save(str(temp_dir / "bitrag.index"))
        store.close()
        store = None

        produced: set[str] = set()
        for name in (*INDEX_FILES, INDEX_INT8_FILE):
            source = temp_dir / name
            if not source.is_file():
                continue
            produced.add(name)
            destination = out_dir / name
            for suffix in ("-wal", "-shm"):
                sidecar = Path(str(destination) + suffix)
                if sidecar.exists():
                    sidecar.unlink(missing_ok=True)
            os.replace(source, destination)

        # Remove a stale sidecar from an older index that did not produce one.
        for name in (*INDEX_FILES, INDEX_INT8_FILE):
            if name not in produced:
                (out_dir / name).unlink(missing_ok=True)

        return {
            "chunks": len(texts),
            "dim": int(embeddings.shape[1]),
            "fp32_kb": embeddings.nbytes / 1024,
            "binary_kb": binary.nbytes / 1024,
            "out_dir": str(out_dir),
        }
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        shutil.rmtree(temp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bitrag ingest", description="Build the bitrag RAG index.")
    parser.add_argument("--docs", default="docs", help="Folder containing .txt/.md files")
    parser.add_argument("--out", default=None, help="Output index directory (default .bitrag/index)")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--sample", action="store_true", help="Generate a demo corpus when empty")
    args = parser.parse_args(argv)

    out_dir = Path(args.out).expanduser() if args.out else Path.cwd() / ".bitrag" / "index"
    try:
        texts, sources = load_corpus(
            args.docs, chunk_size=args.chunk_size, overlap=args.overlap, sample=args.sample
        )
        stats = build_index(texts, sources, out_dir, threads=max(1, args.threads))
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"[ingest] {exc}") from None
    print(
        f"Done: {stats['chunks']} chunks, dim {stats['dim']}, "
        f"FP32 {stats['fp32_kb']:.1f} KB -> binary {stats['binary_kb']:.1f} KB "
        f"({stats['fp32_kb'] / max(stats['binary_kb'], 1e-9):.0f}x smaller)"
    )
    print(f"Index written to {stats['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
