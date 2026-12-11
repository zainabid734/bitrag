# Changelog

## 0.4.3

- Added `--raw`: a pure pass-through mode that sends **only your text** to the model.
  No system prompt, no identity, no workspace rules, no tool protocol, no file tree
  and no reasoning hint, and model output is streamed unmodified. This is the fastest
  path and the closest bitrag gets to `llama-cli`.
- `--raw` implies `--no-tools` and a single turn; `/mode` reports that it has no
  effect while raw mode is active.
- Added `docs/SPEED.md`: where generation time actually goes (memory bandwidth), which
  levers raise tok/s, and a clang rebuild recipe for `llama-cpp-python`.

## 0.4.2

- CPU loading now prefers flash attention + Q8 KV cache, falling back to flash-only
  and then plain when the build rejects them. This recovers most of the decode gap
  against `llama-cli` on CPU (Phi-3.1-mini: 3.9 → 4.5 tok/s).
- Decode threads are size-aware: physical cores for small GGUFs, logical cores for
  models of 2 GB or more.
- The workspace file tree is no longer injected by default. `--tree` restores it,
  and `--minimal` gives the smallest possible chat prompt.
- Added `--warmup` to evaluate the system prompt at startup and cut first-token
  latency. With the lean prompt, Phi TTFT dropped from about 25 s to 10–14 s.
- Compressed the tool protocol and identity preamble without dropping safety rules.

## 0.4.1

- Streaming renders plain text at 10 Hz and parses Markdown once per answer; the
  live view is skipped entirely when output is piped.
- CPU loads no longer force Q8 KV cache or flash attention; prompt ingestion uses
  `n_batch=2048` and logical-core batch threads while decode stays on physical cores.
- Reasoning is suppressed by default across models: a generic direct-answer rule,
  `<think>` / `reasoning_content` filtering, and `/no_think` injection when the GGUF
  template supports it. `--think` opts back in.
- Trimmed the system prompt file tree and tool preamble to cut first-token latency.
- Decode now matches `llama-cli` within noise on the same GGUF and hardware.

## 0.4.0

- Reworked the package around a single line-mode CLI: `ingest`, `bench`, `doctor`, and chat.
- Added Plan/Build modes, workspace confinement, sensitive-file blocking, and explicit edit/command approval.
- Added GGUF metadata inspection, token-aware prompt budgeting, and bounded tool output.
- Made prompt-lookup speculative decoding opt-in and RAM-aware.
- Preserved model identity: the system prompt names the loaded model instead of
  claiming the assistant is bitrag, and the status line shows the active model.
- Added optional 1-bit binary RAG (`bitrag[rag]`) with a SQLite text store and FAISS index.
- Removed the TUI, duplicate entry points, and stale generated files.
