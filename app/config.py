"""Application settings, loaded from environment variables (and an optional .env file).

Why pydantic-settings: every setting is typed and validated at startup, so a typo like
CHUNK_OVERLAP_WORDS=300 with CHUNK_SIZE_WORDS=180 fails immediately with a clear error
instead of producing strange chunks later. Secrets are only ever read from the environment;
nothing secret has a default value in code.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Field names map to UPPER_CASE environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # No default: the app must be told where the database is (and with which password).
    database_url: str = Field(description="SQLAlchemy URL, e.g. postgresql+psycopg://...")

    embedding_provider: Literal["ollama", "hashing"] = "ollama"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = Field(default=768, gt=0)
    ollama_base_url: str = "http://localhost:11434"
    embedding_timeout_s: float = Field(default=60.0, gt=0)

    chunk_size_words: int = Field(default=180, gt=10)
    chunk_overlap_words: int = Field(default=30, ge=0)

    retrieval_top_k: int = Field(default=5, gt=0, le=50)
    retrieval_min_similarity: float = Field(default=0.35, ge=-1.0, le=1.0)

    log_level: str = "INFO"

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Settings:
        # Overlap >= size would make the chunker loop forever or emit duplicate chunks.
        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("CHUNK_OVERLAP_WORDS must be smaller than CHUNK_SIZE_WORDS")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (cached so .env is parsed once)."""
    return Settings()  # values come from the environment / .env
