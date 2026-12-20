"""Local model via Ollama's /api/chat endpoint.

Privacy property: prompts, including any restricted chunks the caller is allowed to see,
never leave the machine running Ollama.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from app.llm.base import ChatMessage, LLMError, LLMResult


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 120.0,
        max_output_tokens: int = 800,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_output_tokens = max_output_tokens
        self._http = http_client or httpx.Client(timeout=timeout_s)

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def generate(self, messages: list[ChatMessage], json_schema: dict[str, Any]) -> LLMResult:
        body = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            # Ollama (>= 0.5) constrains decoding to this JSON schema.
            "format": json_schema,
            # temperature 0: as repeatable as the model allows, which the evaluation needs.
            "options": {"temperature": 0, "num_predict": self.max_output_tokens},
        }
        start = time.perf_counter()
        try:
            resp = self._http.post(f"{self.base_url}/api/chat", json=body)
            resp.raise_for_status()
            data = resp.json()
            text = data["message"]["content"]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise LLMError(f"Ollama request failed: {type(exc).__name__}") from exc
        return LLMResult(
            text=text,
            model=self.name,
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            latency_ms=int((time.perf_counter() - start) * 1000),
            stop_reason=data.get("done_reason"),  # "stop", or "length" when truncated
        )
