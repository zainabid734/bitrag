"""Standalone GGUF generator used by the optional RAG pipeline."""

from __future__ import annotations

import os
import re

from bitrag.protocol import neutralize_control_tokens, strip_tool_calls
from bitrag.safety import sanitize_text

_THINK_RE = re.compile(r"<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>",
                       re.IGNORECASE | re.DOTALL)


def _token_count(llm, text: str) -> int:
    try:
        return len(llm.tokenize(text.encode("utf-8"), add_bos=False))
    except Exception:
        return max(1, len(text) // 4)


def _truncate_tokens(llm, text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if _token_count(llm, text) <= limit:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if _token_count(llm, text[:middle]) <= limit:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip()


class EdgeGenerator:
    def __init__(self, model_path: str, n_ctx: int = 2048, n_threads: int | None = None):
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if n_ctx < 256:
            raise ValueError("n_ctx must be at least 256.")
        self.n_ctx = int(n_ctx)
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                f"llama-cpp-python is required for generation ({exc})."
            ) from exc

        physical_cores = max(2, (os.cpu_count() or 4) // 2)
        threads = max(1, int(n_threads or physical_cores))
        kwargs = dict(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=min(256, n_ctx),
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=0,
            use_mmap=True,
            verbose=False,
        )
        try:
            self.llm = Llama(**kwargs, flash_attn=True)
        except Exception:
            self.llm = Llama(**kwargs)

    def generate(self, query: str, contexts: list[str], max_tokens: int = 128) -> str:
        if not query or not str(query).strip():
            raise ValueError("query must not be empty.")
        if not contexts:
            raise ValueError("contexts must not be empty.")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive.")

        max_tokens = max(1, min(int(max_tokens), max(1, self.n_ctx // 2)))
        query = sanitize_text(
            neutralize_control_tokens(str(query).strip()), max_chars=2_000
        )
        system_text = (
            "Answer strictly from the provided context in 1-2 short sentences. "
            "Do not output reasoning. If the answer is missing, reply exactly: "
            "Not found in documents."
        )
        budget = max(
            64,
            self.n_ctx - max_tokens - 64
            - _token_count(self.llm, system_text)
            - _token_count(self.llm, query),
        )
        blocks: list[str] = []
        used = 0
        for index, context in enumerate(contexts[:8]):
            safe = sanitize_text(
                neutralize_control_tokens(context), max_chars=4_000
            )
            block = f"[{index + 1}] {safe}"
            cost = _token_count(self.llm, block) + 4
            if blocks and used + cost > budget:
                break
            if not blocks and cost > budget:
                block = _truncate_tokens(self.llm, block, budget)
                cost = _token_count(self.llm, block) + 4
            blocks.append(block)
            used += cost
        context_block = "\n\n".join(blocks)
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {query}"},
        ]
        try:
            output = self.llm.create_chat_completion(
                messages=messages, max_tokens=int(max_tokens), temperature=0.0
            )
        except Exception as exc:
            raise RuntimeError(f"Generation failed: {exc}") from exc
        text = ((output.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return strip_tool_calls(_THINK_RE.sub("", text)).strip()

    def close(self) -> None:
        try:
            self.llm.close()
        except Exception:
            pass
