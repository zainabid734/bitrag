# Changelog

## 0.4.0

- Reworked the package around a single line-mode CLI: `ingest`, `bench`, `doctor`, and chat.
- Added Plan/Build modes, workspace confinement, sensitive-file blocking, and explicit edit/command approval.
- Added GGUF metadata inspection, token-aware prompt budgeting, and bounded tool output.
- Made prompt-lookup speculative decoding opt-in and RAM-aware.
- Preserved model identity: the system prompt names the loaded model instead of
  claiming the assistant is bitrag, and the status line shows the active model.
- Added optional 1-bit binary RAG (`bitrag[rag]`) with a SQLite text store and FAISS index.
- Removed the TUI, duplicate entry points, and stale generated files.
