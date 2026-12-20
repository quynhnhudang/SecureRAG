"""SQLAlchemy ORM models.

The schema itself is owned by the SQL files in `migrations/`; these classes map onto it.
`tests/integration/test_models_match_schema.py` checks the two stay in sync.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBEDDING_DIM = 768  # must match `vector(768)` in migrations/001 and EMBEDDING_DIM


class AccessLevel(StrEnum):
    """Classification label attached to every document and chunk."""

    PUBLIC = "public"
    STAFF = "staff"
    REGISTRAR = "registrar"
    ADMIN = "admin"


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    document_id: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text)
    access_level: Mapped[str] = mapped_column(Text)
    content_sha256: Mapped[str] = mapped_column(Text)
    ingest_fingerprint: Mapped[str] = mapped_column(Text)
    chunk_count: Mapped[int] = mapped_column(Integer)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["document_id", "access_level"],
            ["documents.document_id", "documents.access_level"],
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(Text)
    chunk_index: Mapped[int] = mapped_column(Integer)
    section: Mapped[str] = mapped_column(Text)
    access_level: Mapped[str] = mapped_column(String)
    source: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    embedding_model: Mapped[str] = mapped_column(Text)
    # Injection heuristics this chunk matched at ingestion (empty = clean). See migrations/004.
    injection_flags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(Text, unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default="true")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuditLog(Base):
    """Append-only: the database rejects UPDATE/DELETE/TRUNCATE (migrations/003)."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    request_id: Mapped[uuid.UUID] = mapped_column(Uuid, unique=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    username: Mapped[str | None] = mapped_column(Text)
    role: Mapped[str | None] = mapped_column(Text)
    endpoint: Mapped[str] = mapped_column(Text)
    query_text: Mapped[str | None] = mapped_column(Text)
    retrieved_chunk_ids: Mapped[list[int]] = mapped_column(ARRAY(BigInteger), default=list)
    access_levels_touched: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    model: Mapped[str | None] = mapped_column(Text)
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int] = mapped_column(Integer)
    validation_outcome: Mapped[str] = mapped_column(Text)
    redaction_events: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    refusal_reason: Mapped[str | None] = mapped_column(Text)
    http_status: Mapped[int] = mapped_column(Integer)
    guardrail_flags: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    answer_route: Mapped[str] = mapped_column(Text, default="rag")  # migrations/005


class EmailDraft(Base):
    """A model-proposed email. Only pending_approval -> approved is allowed (migrations/004)."""

    __tablename__ = "email_drafts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    request_id: Mapped[uuid.UUID] = mapped_column(Uuid, unique=True)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    recipient_office: Mapped[str] = mapped_column(Text)
    subject: Mapped[str] = mapped_column(Text)
    body: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="pending_approval")
    approved_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    approval_request_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, unique=True)
