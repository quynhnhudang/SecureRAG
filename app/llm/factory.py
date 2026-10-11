"""Build the LLM client selected by LLM_PROVIDER. Fails at startup, not mid-request."""

from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMClient
from app.llm.cloud import CloudClient
from app.llm.mock import ExtractiveMockLLM
from app.llm.ollama import OllamaClient


def make_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "mock":
        return ExtractiveMockLLM()
    if settings.llm_provider == "ollama":
        return OllamaClient(
            settings.ollama_base_url,
            settings.ollama_model,
            settings.llm_timeout_s,
            settings.llm_max_output_tokens,
        )
    key = (
        settings.anthropic_api_key
        if settings.cloud_provider == "anthropic"
        else settings.openai_api_key
    )
    if key is None:
        env_name = f"{settings.cloud_provider.upper()}_API_KEY"
        raise RuntimeError(
            f"LLM_PROVIDER=cloud with CLOUD_PROVIDER={settings.cloud_provider} needs {env_name}"
        )
    return CloudClient(
        settings.cloud_provider,
        key,
        settings.cloud_model,
        settings.llm_timeout_s,
        settings.llm_max_output_tokens,
    )
