"""FastAPI dependencies for shared resources.

Each resource (DB session, embedder, LLM client, settings) is fetched through a small
function so tests can swap it with `app.dependency_overrides[...]`, e.g. a mock LLM.
"""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Request
from sqlalchemy.orm import Session

from app.config import Settings
from app.ingestion.embed import Embedder
from app.llm.base import LLMClient


def get_settings_dep(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_session(request: Request) -> Iterator[Session]:
    """One session per request; rolled back if the handler raises, always closed."""
    session: Session = request.app.state.session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_embedder(request: Request) -> Embedder:
    embedder: Embedder = request.app.state.embedder
    return embedder


def get_llm(request: Request) -> LLMClient:
    llm: LLMClient = request.app.state.llm
    return llm
