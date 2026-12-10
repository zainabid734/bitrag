# bitrag

[![PyPI](https://img.shields.io/pypi/v/bitrag.svg)](https://pypi.org/project/bitrag/)
[![Python](https://img.shields.io/pypi/pyversions/bitrag.svg)](https://pypi.org/project/bitrag/)
[![CI](https://github.com/zainabid734/bitrag/actions/workflows/ci.yml/badge.svg)](https://github.com/zainabid734/bitrag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A safety-first local coding agent for any GGUF model, with optional 1-bit binary RAG.**

`bitrag` profiles your hardware once, loads a `.gguf` model with sensible fallbacks,
and gives you a small terminal agent that can search, read, edit, and run commands —
always with explicit approval and strict workspace confinement.

## Install

```bash
pip install bitrag
pip install "bitrag[rag]"   # optional: document indexing and semantic search
```

Requires Python 3.10+ and a working `llama-cpp-python` build for your platform.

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

## Example session

```text
$ bitrag qwen2.5-coder-1.5b-instruct-q6_k.gguf -w D:\Projects\my-app
bitrag 0.4.0
Model          : qwen2.5-coder-1.5b-instruct-q6_k.gguf
...

my-app (Build) > who are you?
I am Qwen2.5-Coder-1.5B-Instruct running inside the bitrag CLI.
Build | qwen2.5-coder-1.5b-instruct-q6_k | TTFT 812 ms | Decode 18.4 tok/s

my-app (Build) > add a timeout to fetch_config and run the tests
[PROPOSED EDIT] ...
Apply this edit? y
[SHELL COMMAND] python -m pytest -q
Run this command? y
```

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

## Flags

| Flag | Meaning |
| --- | --- |
| `-w, --workspace <dir>` | Project root (defaults to the current directory) |
| `--threads N` | CPU threads |
| `--ctx N` | Context window; clamped to the model's training context |
| `--max-tokens N` | Maximum tokens per reply |
| `--gpu-layers N` | Layers to offload (`-1` for all) |
| `--chat-format NAME` | Override the GGUF chat template |
| `--show-think` | Show `<think>` / `<reasoning>` blocks |
| `--allow-read DIR` | Extra read-only directory (repeatable) |
| `--allow-sensitive` | Allow reading `.env`, keys, and similar files |
| `--no-tools` | Disable all tools |
| `--no-flash-attn`, `--no-kv-quant` | Disable optional optimisations |
| `--speculative` | Enable prompt-lookup decoding (off by default; uses extra RAM) |
| `--recalibrate` | Re-detect and cache hardware settings |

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

## Optional RAG

`bitrag[rag]` installs `fastembed` and `faiss-cpu`. The index stores text in SQLite and
1-bit binary vectors in FAISS; an int8 sidecar provides a second-stage rerank. Retrieval
falls back to lexical search when the extras are missing, so chat mode always works.
Run `bitrag ingest --sample` to create a demo index without any documents.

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

### Releasing

Publishing uses PyPI trusted publishing, so no API token is stored.

1. Bump `__version__` in `bitrag/__init__.py` and update `CHANGELOG.md`.
2. Commit, tag, and push: `git tag vX.Y.Z && git push origin main --tags`.
3. Create a GitHub Release from the tag; the `Publish` workflow builds the wheel and
   sdist, runs `twine check`, and uploads to PyPI.
4. For a dry run, run the `Publish` workflow manually with target `testpypi`.
