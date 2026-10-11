"""Application settings, loaded from environment variables (and an optional .env file).

Why pydantic-settings: every setting is typed and validated at startup, so a typo like
CHUNK_OVERLAP_WORDS=300 with CHUNK_SIZE_WORDS=180 fails immediately with a clear error
instead of producing strange chunks later. Secrets are only ever read from the environment;
nothing secret has a default value in code, and secrets are typed `SecretStr` so they print
as '**********' if a settings object is ever logged.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Field names map to UPPER_CASE environment variables."""

    # env_ignore_empty: a blank line like `CLOUD_MODEL=` in .env means "not set".
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    # --- Database: no default, the app must be told where (and with which password). ---
    database_url: str = Field(description="SQLAlchemy URL, e.g. postgresql+psycopg://...")

    # --- Authentication -----------------------------------------------------------------
    # Optional here so ingestion scripts run without it; the API refuses to start without
    # one (see app/main.py). Minimum length enforced below.
    jwt_secret: SecretStr | None = None
    jwt_ttl_minutes: int = Field(default=30, gt=0, le=24 * 60)
    jwt_issuer: str = "securerag"

    # --- Embeddings -----------------------------------------------------------------------
    embedding_provider: Literal["ollama", "hashing"] = "ollama"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = Field(default=768, gt=0)
    ollama_base_url: str = "http://localhost:11434"
    embedding_timeout_s: float = Field(default=60.0, gt=0)

    # --- Chunking and retrieval -------------------------------------------------------------
    chunk_size_words: int = Field(default=180, gt=10)
    chunk_overlap_words: int = Field(default=30, ge=0)
    retrieval_top_k: int = Field(default=5, gt=0, le=50)
    retrieval_min_similarity: float = Field(default=0.35, ge=-1.0, le=1.0)

    # --- Generation -----------------------------------------------------------------------
    # "mock" is a deterministic, model-free stand-in (see app/llm/mock.py) for demos/tests.
    llm_provider: Literal["ollama", "cloud", "mock"] = "ollama"
    ollama_model: str = "qwen2.5:7b-instruct"
    cloud_provider: Literal["anthropic", "openai"] = "anthropic"
    cloud_model: str | None = None  # defaults per provider in app/llm/cloud.py
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    llm_timeout_s: float = Field(default=120.0, gt=0)
    llm_max_output_tokens: int = Field(default=800, gt=0, le=8000)

    # --- Request limits and audit -------------------------------------------------------------
    max_question_chars: int = Field(default=1000, gt=0, le=10_000)
    audit_query_max_chars: int = Field(default=500, gt=0)

    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check(self) -> Settings:
        # Overlap >= size would make the chunker loop forever or emit duplicate chunks.
        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("CHUNK_OVERLAP_WORDS must be smaller than CHUNK_SIZE_WORDS")
        # A short HMAC key can be brute-forced offline from any token an attacker sees.
        if self.jwt_secret is not None:
            secret = self.jwt_secret.get_secret_value()
            if len(secret) < 32:
                raise ValueError("JWT_SECRET must be at least 32 characters")
            if secret.startswith("replace-with"):
                raise ValueError("JWT_SECRET is still the .env.example placeholder")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (cached so .env is parsed once)."""
    return Settings()  # values come from the environment / .env
