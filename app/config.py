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
    # Tuned for nomic-embed-text with scripts/tune_retrieval.py (docs/evaluation_report.md):
    # every needed section scored >= 0.624, so 0.55 loses none. Other embedders need
    # re-tuning; the lexical hashing embedder used in tests needs a far lower value.
    retrieval_min_similarity: float = Field(default=0.55, ge=-1.0, le=1.0)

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
    # Per-user sliding window shared by every endpoint that can call a model (/ask, /drafts).
    rate_limit_requests: int = Field(default=10, gt=0)
    rate_limit_window_s: float = Field(default=60.0, gt=0)
    # Per-username login attempts, checked before the (deliberately slow) password check.
    login_rate_limit_attempts: int = Field(default=5, gt=0)
    login_rate_limit_window_s: float = Field(default=60.0, gt=0)

    # --- Guardrails (Phase 3); every default is the safer choice -----------------------------
    # Keep chunks that matched a prompt-injection heuristic at ingestion out of retrieval.
    quarantine_flagged_chunks: bool = True
    # With LLM_PROVIDER=cloud, never retrieve registrar- or admin-level chunks, so they are
    # never sent to a third-party provider. Enforced in the SQL query, like role access.
    cloud_exclude_sensitive: bool = True

    # --- Phase 4 ------------------------------------------------------------------------------
    # Answer exact-lookup questions (calendar dates, fees, tuition rates) from table rows
    # without calling the model (app/router.py, docs/when_not_to_use_ai.md).
    exact_lookup_router: bool = True

    # --- Approval-gated tool ------------------------------------------------------------------
    # "Sending" an approved draft appends one JSON line here (simulated delivery).
    sent_email_log: str = "logs/sent_emails.log"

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
