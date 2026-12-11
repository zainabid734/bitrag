# bitrag

[![PyPI](https://img.shields.io/pypi/v/bitrag.svg)](https://pypi.org/project/bitrag/)
[![Python](https://img.shields.io/pypi/pyversions/bitrag.svg)](https://pypi.org/project/bitrag/)
[![Downloads](https://img.shields.io/pypi/dm/bitrag.svg)](https://pypi.org/project/bitrag/)
[![CI](https://github.com/zainabid734/bitrag/actions/workflows/ci.yml/badge.svg)](https://github.com/zainabid734/bitrag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A safety-first local coding agent for any GGUF model, with optional 1-bit binary RAG.**

`bitrag` profiles your hardware once, loads a `.gguf` model with sensible fallbacks,
and gives you a small terminal agent that can search, read, edit, and run commands —
always with explicit approval and strict workspace confinement.

> **Runs entirely on your machine.** No API keys, no telemetry, no code leaves the box.

---

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Example session](#example-session)
- [At a glance](#at-a-glance)
- [Performance](#performance)
- [Safety model](#safety-model)
- [Commands](#commands)
- [Flags](#flags)
- [Model compatibility](#model-compatibility)
- [Optional RAG](#optional-rag)
- [FAQ](#faq)
- [Disclaimer](#disclaimer)
- [Development](#development)

---

## Install

```bash
pip install bitrag
pip install "bitrag[rag]"   # optional: document indexing and semantic search
```

Requires **Python 3.10+** and a working `llama-cpp-python` build for your platform.

<details>
<summary><strong>Windows: prebuilt llama-cpp-python wheel (recommended)</strong></summary>

Compiling `llama-cpp-python` from source needs a C++ toolchain. Skip that by installing
a wheel first, then bitrag:

```powershell
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
pip install bitrag
```

For NVIDIA, swap `cpu` for the CUDA wheel index that matches your CUDA version.
</details>

<details>
<summary><strong>Verify the install</strong></summary>

```bash
bitrag --version
bitrag doctor
```

`doctor` reports Python, platform, llama-cpp availability, GPU offload, optional RAG
packages, detected hardware, and whether a local index is valid.
</details>

---

## Quick start

```bash
# Chat / agent in the current project
bitrag path/to/model.gguf --workspace .

# Point the model at another project and allow an extra read-only folder
bitrag model.gguf -w D:\Projects\my-app --allow-read D:\shared-docs

# Build an optional RAG index from local docs
bitrag ingest --docs docs --out .bitrag/index

# Check your installation
bitrag doctor

# Run the synthetic index benchmark (needs the rag extra)
bitrag bench
```

---

## Example session

```text
$ bitrag qwen2.5-coder-1.5b-instruct-q6_k.gguf -w D:\Projects\my-app
bitrag 0.4.3
Model          : qwen2.5-coder-1.5b-instruct-q6_k.gguf
...

my-app (Build) > who are you?
I am Qwen2.5-Coder-1.5B-Instruct running inside the bitrag CLI.
Build | qwen2.5-coder-1.5b-instruct-q6_k | TTFT 3.6 s | Decode 10.6 tok/s

my-app (Build) > add a timeout to fetch_config and run the tests
[PROPOSED EDIT] ...
Apply this edit? y
[SHELL COMMAND] python -m pytest -q
Run this command? y
```

The status line always names the model that answered. The tool preamble runs inside
your workspace and every edit or command waits for a `y`.

---

## At a glance

| | |
| --- | --- |
| **100% local** | GGUF models run in-process through `llama-cpp-python`; no network calls. |
| **Approval-gated** | Every edit and command is shown and needs explicit confirmation. |
| **Confined** | File tools cannot escape the workspace or approved read-only roots. |
| **Model-agnostic** | Works with any GGUF; reads context length and chat templates from the file. |
| **Plan / Build** | Read-only planning mode and a read/write build mode, one keystroke apart. |
| **Optional RAG** | 1-bit binary vectors, SQLite text store, FAISS search, int8 rerank. |

---

## Performance

bitrag runs the same llama.cpp kernels as `llama-cli`, so token decode stays close to
the CLI. Everything bitrag adds around generation is kept off the hot path:

- Markdown is parsed once per answer. While tokens stream, the view is plain text
  refreshed at 10 Hz, and it is skipped entirely when output is piped.
- On CPU, flash attention + Q8 KV cache are tried first (the fastest configuration on
  current llama.cpp), with flash-only and plain fallbacks if the build rejects them.
- Prompt ingestion uses `n_batch=2048` and all logical cores. Decode uses physical
  cores for smaller models and logical cores for GGUFs of 2 GB or more.
- The workspace file tree is no longer injected by default (`--tree` adds it), which
  cuts first-token latency. `--minimal` gives the smallest possible chat prompt,
  `--raw` sends only your text with no prompt at all, and `--warmup` evaluates the
  system prompt at startup so the first reply starts sooner.
- Reasoning is suppressed by default (`--think` opts back in), so thinking models
  answer without spending hundreds of tokens first.
- `--speculative` is available for edit-heavy work where prompt lookup pays off.

Measured on a 2-core/4-thread CPU, ctx 4096, temperature 0, 64 tokens:

| Model | bitrag | `llama-cli` |
| --- | --- | --- |
| Qwen2.5-Coder-1.5B Q6_K | 10.6 tok/s | 11.6 tok/s |
| Phi-3.1-mini-128k Q5_K_L | 4.5 tok/s | 5.9 tok/s |

With `--no-tools`, first-token latency on Phi fell from about 25 s to 10–14 s. With
`--raw` there is no prompt to evaluate at all: measured TTFT was 3.2–3.8 s on Phi and
2.1–4.8 s on Qwen, versus 13.8 s and 5.6–5.7 s with the lean prompt. Tool-enabled
sessions still pay for the tool protocol, so use `--minimal` or `--raw` for chat.

bitrag now matches a direct `llama-cpp-python` call with the same settings. The
remaining ~10–20% is the older, MSVC-built llama.cpp bundled in the Python wheel;
a fresh `llama-cli` is clang-built. Rebuilding `llama-cpp-python` against current
llama.cpp closes that final gap.

### Raw mode

`--raw` removes the prompt entirely. Your text goes to the model through its own GGUF
chat template, and the reply streams out unmodified: no system message, no identity,
no workspace rules, no tool protocol, no file tree, no reasoning hint, and no output
filtering. Use it when you want the model's own behavior at the lowest possible
latency, or when you want to measure bitrag against `llama-cli` on equal terms.

```bash
bitrag model.gguf --raw
```

Because there is no prompt, there are also no tools and no model-identity behavior.
That is the trade-off, not a bug.

### Why a C rewrite would not help

Decode on CPU is memory-bandwidth bound: each token streams the whole model through
RAM. On a dual-core laptop that is about 15.8 GB/s, so `tok/s ≈ 15.8 / model_size_GB`.
bitrag's Python layer costs roughly 0.016 ms per token (0.008%), while llama.cpp's
C++ SIMD kernels do the other 99.99%. Rewriting the wrapper in C would not change the
kernels, the compiler that built them, or the memory bus. See
[`docs/SPEED.md`](https://github.com/zainabid734/bitrag/blob/main/docs/SPEED.md) for
the measurements, the levers that *do* raise tok/s, and a clang rebuild recipe.

---

## Safety model

- **No auto-approval.** Every file edit and shell command is shown and requires `y`.
- **Workspace confinement.** Tool paths are resolved (including symlinks) and must stay
  inside the workspace or an explicit `--allow-read` directory.
- **Sensitive-file denylist.** `.env`, `.ssh`, `.git`, private keys, and credential
  stores are blocked unless `--allow-sensitive` is set.
- **No shell.** Commands are split into an argument vector and executed without
  `shell=True`; pipes, redirection, globs, substitutions, and shell wrappers such as
  `cmd`, PowerShell, and `sh` are rejected. The process tree is killed on timeout and
  output is capped in chunks.
- **Sanitised output.** ANSI escapes and control characters from files, shell output,
  and model text are stripped before display.
- **Untrusted tool results.** Tool output is defused and wrapped so file contents cannot
  forge `<tool_call>` frames or act as instructions.

Read [`SECURITY.md`](SECURITY.md) for the full policy.

---

## Commands

| Command | Purpose |
| --- | --- |
| `/mode` | Toggle Plan (read-only) and Build (read/write) |
| `/workspace <dir>` | Switch the active project |
| `/index` | Rescan and print the workspace tree |
| `/history` | Show the current conversation |
| `/clear` | Reset conversation memory and the KV cache |
| `/help` | Show all commands |
| `exit` / `quit` | Leave bitrag |

---

## Flags

| Flag | Meaning |
| --- | --- |
| `-w, --workspace <dir>` | Project root (defaults to the current directory) |
| `--threads N` | CPU threads |
| `--ctx N` | Context window; clamped to the model's training context |
| `--max-tokens N` | Maximum tokens per reply |
| `--gpu-layers N` | Layers to offload (`-1` for all) |
| `--chat-format NAME` | Override the GGUF chat template |
| `--think` | Let the model reason (default: reasoning suppressed for speed) |
| `--show-think` | Show `<think>` / `<reasoning>` blocks |
| `--allow-read DIR` | Extra read-only directory (repeatable) |
| `--allow-sensitive` | Allow reading `.env`, keys, and similar files |
| `--no-tools` | Disable all tools |
| `--raw` | Send only your text: no system prompt, no instructions, no tools (fastest) |
| `--tree` | Include a short workspace file tree in the prompt (off by default) |
| `--minimal` | Smallest chat prompt; implies `--no-tools` |
| `--warmup` | Evaluate the system prompt at startup to cut first-token latency |
| `--no-flash-attn`, `--no-kv-quant` | Disable optional CPU/GPU optimisations |
| `--speculative` | Enable prompt-lookup decoding (off by default; uses extra RAM) |
| `--recalibrate` | Re-detect and cache hardware settings |

---

## Model compatibility

- Context size is read from the GGUF header and clamped to the model's training limit.
- Prompts are budgeted with the model's own tokenizer, not character counts.
- If a GGUF has no chat template, bitrag selects a fallback (ChatML, Llama-3,
  Mistral, Gemma, Llama-2) which can be overridden with `--chat-format`.
- Reasoning tags (`<think>`, `<thinking>`, `<reasoning>`) are filtered in streaming.
- The loader retries with fewer GPU layers, without flash attention, and without KV
  quantization before failing, and prints an actionable error.
- Speculative prompt-lookup decoding is opt-in and disabled automatically when its
  draft logits buffer would not fit safely in RAM.
- The model keeps its own identity: the system prompt names the loaded model, and the
  per-turn status line shows which model is answering.

---

## Optional RAG

`bitrag[rag]` installs `fastembed` and `faiss-cpu`. The index stores text in SQLite and
1-bit binary vectors in FAISS; an int8 sidecar provides a second-stage rerank. Retrieval
falls back to lexical search when the extras are missing, so chat mode always works.
Run `bitrag ingest --sample` to create a demo index without any documents.

<details>
<summary><strong>How the index is built</strong></summary>

1. Documents are split into overlapping word windows.
2. A local embedding model (`fastembed`) turns each chunk into a float vector.
3. Per-dimension medians become thresholds; each dimension is reduced to one bit.
4. Bits are packed into byte vectors and stored in a FAISS `IndexBinaryFlat`.
5. Text and source paths go into SQLite; an int8 copy is kept for reranking.
6. Rebuilding writes to a temp directory and swaps in atomically, so a failed build
   never destroys a working index.
</details>

---

## FAQ

<details>
<summary><strong>Do I need a GPU?</strong></summary>

No. bitrag runs on CPU. `--gpu-layers -1` offloads everything when a compatible
`llama-cpp-python` build and GPU are present; the loader falls back automatically.
</details>

<details>
<summary><strong>Does it send my code anywhere?</strong></summary>

No. The model runs in-process and bitrag makes no network requests. The only optional
download is the embedding model when you use the RAG extra.
</details>

<details>
<summary><strong>Can I use a model without a chat template?</strong></summary>

Yes. bitrag picks a sensible fallback from the model name and metadata, and you can
force one with `--chat-format`.
</details>

<details>
<summary><strong>Why is speculative decoding off by default?</strong></summary>

Prompt-lookup decoding in `llama-cpp-python` needs `n_batch == n_ctx` and a large
logits buffer. bitrag estimates the RAM cost and keeps it off unless you opt in and
the buffer fits safely.
</details>

<details>
<summary><strong>Can it edit files without asking?</strong></summary>

No. Every write and command waits for confirmation. Use Plan mode (`/mode`) for a
strictly read-only session.
</details>

---

## Disclaimer

bitrag is an independent project by [zainabid734](https://github.com/zainabid734).
It is not affiliated with, endorsed by, or connected to any other project,
company, or product using the "BITRAG" name.

---

## Development

```bash
pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m compileall bitrag tests
ruff check bitrag tests
python -m build
python -m twine check dist/*
```

The test suite covers path confinement, sensitive-file blocking, edit semantics,
newline/BOM preservation, token budgets, model identity, the tool-call parser, stream
filters, command parsing, CLI dispatch, and GGUF metadata reading.

<details>
<summary><strong>Releasing</strong></summary>

Publishing uses PyPI trusted publishing, so no API token is stored.

1. Bump `__version__` in `bitrag/__init__.py` and update `CHANGELOG.md`.
2. Commit, tag, and push: `git tag vX.Y.Z && git push origin main --tags`.
3. Create a GitHub Release from the tag; the `Publish` workflow builds the wheel and
   sdist, runs `twine check`, and uploads to PyPI.
4. For a dry run, run the `Publish` workflow manually with target `testpypi`.
</details>

---

<p align="center">
  <sub>Built for local models, boring on purpose.</sub>
</p>
