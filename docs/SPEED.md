# Maximum speed

This page explains where generation time actually goes and what you can change.
It is written from measurements on a 2-core/4-thread laptop CPU, but the reasoning
holds for any CPU-only setup.

## Where the time goes

Token decode on CPU is **memory-bandwidth bound**: every generated token streams the
entire weight set through RAM once. The practical ceiling is therefore

```
tok/s ≈ usable_memory_bandwidth / model_size_in_bytes
```

Measured ceilings on an i5-7300U (dual-channel DDR4):

| Model | Size | `llama-cli` | Implied bandwidth |
| --- | --- | --- | --- |
| Qwen2.5-Coder-1.5B Q6_K | 1.36 GB | 11.6 tok/s | 15.8 GB/s |
| Phi-3.1-mini-128k Q5_K_L | 2.68 GB | 5.9 tok/s | 15.8 GB/s |

Both models hit the same 15.8 GB/s. That is the hardware wall, not a software one.
The Python layer around the engine costs about **0.016 ms per token (0.008%)**, so
rewriting bitrag in C, Rust or Zig would not move these numbers.

## The four levers that do work

### 1. Load fewer bytes: pick a smaller or lower-bit model

This is by far the biggest lever, because `tok/s` is inversely proportional to size.

| Model | Size | Expected tok/s at 15.8 GB/s |
| --- | --- | --- |
| Qwen2.5-Coder-1.5B Q6_K | 1.36 GB | ~11.6 |
| Qwen2.5-Coder-1.5B Q4_K_M | 1.0 GB | ~15 |
| Qwen2.5-Coder-0.5B Q4_K_M | 0.4 GB | ~35 |
| Phi-3.1-mini Q4_K_M | 1.9 GB | ~8 |

Rule of thumb: divide 16 by the model size in GB. Anything above roughly **2 GB**
will feel slow on a dual-core laptop.

### 2. Rebuild `llama-cpp-python` with clang

The PyPI wheels are compiled with MSVC. A clang build of the same llama.cpp gains
roughly 10–25% on these CPUs. See the recipe below.

### 3. Use `--raw`

`--raw` sends **only your text** to the model: no system prompt, no identity, no
workspace rules, no tool protocol, no file tree, no reasoning hint. Nothing is added
to your message and nothing is stripped from the reply. First-token latency drops to
the model's own prompt-eval time, and this is the closest bitrag gets to `llama-cli`.

```bash
bitrag model.gguf --raw
```

Trade-off: no tools and no model-identity behavior, because those require a prompt.

### 4. Free RAM

Decode reads the whole model on every token. If the model does not fit in free RAM,
the OS evicts pages and re-reads them from disk mid-generation, which can halve the
speed. Check with Task Manager before a long session; on a 16 GB machine, a 2.7 GB
model plus a large KV cache needs headroom.

## Rebuilding `llama-cpp-python` with clang (Windows)

You need LLVM/clang, CMake, and a C++ build environment. This takes a while on a
2-core machine (30–60 minutes) and does not touch bitrag itself.

```powershell
winget install LLVM.LLVM
winget install Kitware.CMake
winget install Ninja-build.Ninja

# New terminal so PATH picks up clang/cmake.
$env:CMAKE_GENERATOR = "Ninja"
$env:CC  = "clang-cl"
$env:CXX = "clang-cl"
$env:CMAKE_ARGS = "-DGGML_NATIVE=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"

# Rebuild from source with the current llama.cpp submodule.
pip install --no-cache-dir --force-reinstall --no-binary :all: `
  "llama-cpp-python @ git+https://github.com/abetlen/llama-cpp-python"
```

Verify:

```powershell
python -c "import llama_cpp; print(llama_cpp.__version__)"
bitrag model.gguf --raw
```

If the build fails, the previously installed wheel is unaffected until you reinstall
it. A Linux/macOS source build works the same way with `CC=clang CXX=clang++` and
`CMAKE_ARGS="-DGGML_NATIVE=ON"`.

## Startup time

Python import time is about 1.5–2 s on this class of machine, out of a ~3 s cold
launch. If that matters more than decode speed, compile bitrag to a native binary
with [Nuitka](https://nuitka.net):

```powershell
pip install nuitka
python -m nuitka --standalone --onefile --output-dir=dist bitrag/cli.py
```

This does not change per-token speed; it only removes interpreter and import cost.

## What not to bother with

- **Rewriting bitrag in C.** The engine is already C++ SIMD code; the wrapper is
  0.008% of a token.
- **Offloading to a small integrated GPU.** Intel HD-class iGPUs share system RAM,
  so they usually decode slower than the CPU.
- **`--speculative` for chat.** Prompt-lookup decoding only helps when the output
  copies from the prompt (editing, refactoring). It adds nothing for free-form text.
