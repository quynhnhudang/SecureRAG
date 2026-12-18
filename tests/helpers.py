"""Constants and helper functions shared by the API and security tests.

Fixtures live in tests/conftest.py; plain functions live here so tests can import them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ingestion.embed import HashingEmbedder
from app.models import AuditLog, Chunk, EmailDraft

SECRET = "integration-test-secret-" + "z" * 32
PASSWORD = "test-password-123"
EMB = HashingEmbedder(768)

# make_client(llm=None, embedder=EMB, clock=None, **settings_overrides) -> TestClient
MakeClient = Callable[..., TestClient]


def token(client: TestClient, username: str, password: str = PASSWORD) -> str:
    resp = client.post("/auth/token", data={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    value: str = resp.json()["access_token"]
    return value


def auth(client: TestClient, username: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token(client, username)}"}


def ask(client: TestClient, username: str, question: str, **extra: Any) -> Any:
    return client.post("/ask", json={"question": question, **extra}, headers=auth(client, username))


def audit_rows(session: Session) -> list[AuditLog]:
    session.expire_all()
    return list(session.scalars(select(AuditLog).order_by(AuditLog.id)))


def chunk_levels(session: Session, ids: list[int]) -> set[str]:
    return set(session.scalars(select(Chunk.access_level).where(Chunk.id.in_(ids))))


def drafts(session: Session) -> list[EmailDraft]:
    session.expire_all()
    return list(session.scalars(select(EmailDraft).order_by(EmailDraft.id)))
