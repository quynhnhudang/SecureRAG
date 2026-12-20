"""The LLMClient interface every model backend implements.

Why an interface: the /ask pipeline, the security tests and the evaluation harness all
talk to "a model" without knowing which one. Swapping local Ollama for a cloud provider,
or for a deterministic mock in tests, is a configuration change, not a code change. It
also keeps comparisons fair: every backend gets the same prompt and the same validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMResult:
    text: str  # raw model output; validated by the caller, never trusted
    model: str  # e.g. "ollama:qwen2.5:7b-instruct", recorded in the audit log
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int
    # Why generation ended, as the provider reports it ("end_turn", "max_tokens", "stop",
    # "length", "refusal", ...). Kept for failure triage: a truncated reply is an
    # integration problem (output cap too low), not a model-quality problem.
    stop_reason: str | None = None


class LLMError(RuntimeError):
    """The model could not be reached or returned an unusable response.

    Messages are safe to log but are never sent to API clients (they may name hosts).
    """


class LLMClient(Protocol):
    @property
    def name(self) -> str:
        """Provider-qualified model name, used in logs, the audit table and eval results."""
        ...

    def generate(self, messages: list[ChatMessage], json_schema: dict[str, Any]) -> LLMResult:
        """Return the model's reply, asking the backend to conform to `json_schema`.

        Backends use their native structured-output feature where one exists, but callers
        must still validate the result: structured output constrains shape, not truth.
        """
        ...
