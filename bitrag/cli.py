"""Top-level command dispatcher for the ``bitrag`` executable."""

from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path

from bitrag import __version__
from bitrag.constants import INDEX_FILES, INDEX_INT8_FILE


def _doctor() -> int:
    print(f"bitrag doctor ({__version__})")
    print(f"python      : {sys.version.split()[0]}")
    print(f"platform    : {platform.system()} {platform.release()} ({platform.machine()})")

    try:
        import llama_cpp

        version = getattr(llama_cpp, "__version__", "unknown")
        print(f"llama-cpp   : {version}")
        try:
            gpu = bool(llama_cpp.llama_supports_gpu_offload())
        except Exception:
            gpu = False
        print(f"gpu offload : {'yes' if gpu else 'no'}")
    except Exception as exc:
        print(f"llama-cpp   : NOT AVAILABLE ({exc})")

    for name in ("faiss", "fastembed", "numpy", "rich", "psutil"):
        found = importlib.util.find_spec(name) is not None
        print(f"{name:<12}: {'installed' if found else 'missing'}")

    try:
        from bitrag.autotune import detect_hardware

        hw = detect_hardware()
        print(f"hardware    : {hw.get('tier')}")
        print(f"threads     : {hw.get('n_threads')}")
        print(f"context     : {hw.get('n_ctx')}")

        index = Path.cwd() / ".bitrag" / "index"
        if all((index / name).is_file() for name in INDEX_FILES):
            try:
                from bitrag.quantizer import infer_dim

                dim = infer_dim(index / "thresholds.npy")
                detail = f"dim {dim}"
                try:
                    import faiss
                    import numpy as np

                    stored = faiss.read_index_binary(str(index / "bitrag.index"))
                    if getattr(stored, "d", dim) != dim:
                        raise ValueError(
                            f"index dim {getattr(stored, 'd', '?')} != thresholds dim {dim}"
                        )
                    sidecar = index / INDEX_INT8_FILE
                    if sidecar.is_file():
                        vectors = np.load(sidecar, mmap_mode="r", allow_pickle=False)
                        if vectors.shape != (stored.ntotal, dim):
                            raise ValueError(
                                f"int8 sidecar shape {vectors.shape} != "
                                f"({stored.ntotal}, {dim})"
                            )
                        detail += f", int8 {vectors.shape[0]}"
                except ImportError:
                    pass
                print(f"index       : {index} (ready, {detail})")
            except Exception as exc:
                print(f"index       : {index} (invalid: {exc})")
        else:
            print(f"index       : {index} (missing; run: bitrag ingest)")
    except Exception as exc:
        print(f"hardware    : detection failed ({exc})")

    print("\nTensor RAG is optional: pip install \"bitrag[rag]\"")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "ingest":
        from bitrag.ingest import main as ingest_main

        return ingest_main(argv[1:])
    if argv and argv[0] == "bench":
        from bitrag.bench import main as bench_main

        return bench_main(argv[1:])
    if argv and argv[0] == "doctor":
        return _doctor()
    if argv and argv[0] in {"-V", "--version"}:
        print(f"bitrag {__version__}")
        return 0

    from bitrag.chat import main as chat_main

    return chat_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
