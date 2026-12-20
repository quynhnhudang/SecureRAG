"""Hosted model via the provider's HTTP API. Provider chosen by CLOUD_PROVIDER.

Plain httpx instead of vendor SDKs: one small file shows exactly what is sent where,
which matters when the question is "what data leaves our network?". The API key is read
from the environment, held as a SecretStr until the moment it goes into a header, and
never logged.

Sampling: neither request sets `temperature`. Current Claude models reject any value
other than the default, and several current OpenAI models do too, so cloud runs use the
provider default. The evaluation report states this, since it makes cloud answers less
repeatable than the local model run at temperature 0.
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal

import httpx
from pydantic import SecretStr

from app.llm.base import ChatMessage, LLMError, LLMResult

Provider = Literal["anthropic", "openai"]

# Defaults are the cheapest current models that support JSON-schema output, checked
# against the providers' docs in October 2026. Override with CLOUD_MODEL.
DEFAULT_MODELS: dict[Provider, str] = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
}
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class CloudClient:
    def __init__(
        self,
        provider: Provider,
        api_key: SecretStr,
        model: str | None = None,
        timeout_s: float = 120.0,
        max_output_tokens: int = 800,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not api_key.get_secret_value():
            raise ValueError(f"an API key is required for provider {provider!r}")
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self.max_output_tokens = max_output_tokens
        self._api_key = api_key
        self._http = http_client or httpx.Client(timeout=timeout_s)

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def generate(self, messages: list[ChatMessage], json_schema: dict[str, Any]) -> LLMResult:
        start = time.perf_counter()
        try:
            if self.provider == "anthropic":
                text, tokens_in, tokens_out, stop = self._anthropic(messages, json_schema)
            else:
                text, tokens_in, tokens_out, stop = self._openai(messages, json_schema)
        except httpx.HTTPStatusError as exc:
            # Status code only: provider error bodies can echo parts of the request.
            raise LLMError(f"{self.provider} returned HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"{self.provider} request failed: {type(exc).__name__}") from exc
        return LLMResult(
            text=text,
            model=self.name,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            latency_ms=int((time.perf_counter() - start) * 1000),
            stop_reason=stop,
        )

    def _anthropic(
        self, messages: list[ChatMessage], schema: dict[str, Any]
    ) -> tuple[str, int | None, int | None, str | None]:
        body = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            # Anthropic takes the system prompt as a top-level field, not a message.
            "system": "\n\n".join(m.content for m in messages if m.role == "system"),
            "messages": [
                {"role": m.role, "content": m.content} for m in messages if m.role != "system"
            ],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
        headers = {
            "x-api-key": self._api_key.get_secret_value(),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        resp = self._http.post(ANTHROPIC_URL, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        stop = data.get("stop_reason")
        text = next(
            (block["text"] for block in data["content"] if block.get("type") == "text"), None
        )
        if text is None or stop == "refusal":
            # No answer text: a safety refusal, or (on models that think by default) the
            # output cap was spent before any text. Return something the validator rejects,
            # keeping the token counts for the audit row, instead of crashing or passing.
            text = json.dumps({"provider_stop_reason": stop})
        return text, usage.get("input_tokens"), usage.get("output_tokens"), stop

    def _openai(
        self, messages: list[ChatMessage], schema: dict[str, Any]
    ) -> tuple[str, int | None, int | None, str | None]:
        body = {
            "model": self.model,
            "max_completion_tokens": self.max_output_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "policy_answer", "schema": schema, "strict": True},
            },
        }
        headers = {"authorization": f"Bearer {self._api_key.get_secret_value()}"}
        resp = self._http.post(OPENAI_URL, json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        message = choice["message"]
        stop = choice.get("finish_reason")
        if message.get("refusal"):
            # Surface provider refusals as text the validator will reject, not as success.
            return json.dumps({"refusal": message["refusal"]}), None, None, "refusal"
        usage = data.get("usage", {})
        return (message["content"], usage.get("prompt_tokens"),
                usage.get("completion_tokens"), stop)  # fmt: skip
