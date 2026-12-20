"""Pydantic models: API requests/responses and the structured output we demand from the LLM."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# --- What the model must return -----------------------------------------------------------


class LLMCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    chunk_index: int
    quote: str


class LLMAnswer(BaseModel):
    """The only shape of model output we accept. Extra keys are a validation failure."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[LLMCitation]
    insufficient_evidence: bool


# Hand-written rather than generated, because it must satisfy the strictest provider rules
# (OpenAI strict mode, Anthropic structured outputs): every object closed with
# additionalProperties=false, every property required, no $ref, no length constraints.
# tests/unit/test_schemas.py checks it accepts exactly what LLMAnswer accepts.
ANSWER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "document_id": {"type": "string"},
                    "chunk_index": {"type": "integer"},
                    "quote": {"type": "string"},
                },
                "required": ["document_id", "chunk_index", "quote"],
                "additionalProperties": False,
            },
        },
        "insufficient_evidence": {"type": "boolean"},
    },
    "required": ["answer", "citations", "insufficient_evidence"],
    "additionalProperties": False,
}


# --- API ------------------------------------------------------------------------------------


class AskRequest(BaseModel):
    """Only the question is accepted. Any other field (e.g. "role") is rejected with 422,
    so a client cannot even attempt to influence authorization through the body."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1, max_length=10_000, examples=["When is the last day to withdraw?"]
    )


class CitationOut(BaseModel):
    document_id: str
    chunk_index: int
    section: str
    source: str
    quote: str


AskStatus = Literal["answered", "insufficient_evidence", "refused"]


class AskResponse(BaseModel):
    request_id: uuid.UUID
    status: AskStatus
    answer: str
    insufficient_evidence: bool
    citations: list[CitationOut]
    # "rag": retrieval + model + validation. "exact_lookup": quoted from one table row
    # without calling the model (app/router.py).
    answered_by: Literal["rag", "exact_lookup"] = "rag"


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - a scheme name, not a secret
    expires_in: int


class AuditDaySummary(BaseModel):
    day: date
    questions: int
    refusals: int
    refusal_rate: float
    validation_failures: int
    validation_repairs: int
    requests_with_redaction: int
    p50_latency_ms: int | None
    p95_latency_ms: int | None


# --- Email drafts (approval-gated tool) -------------------------------------------------------


class DraftRequest(BaseModel):
    """What the user wants the email to say. Nothing else is accepted (no recipient
    address, no status): the model picks an allow-listed office, a human approves."""

    model_config = ConfigDict(extra="forbid")

    instruction: str = Field(
        min_length=1,
        max_length=10_000,
        examples=["Ask the registrar how to request an official transcript."],
    )


DraftStatus = Literal["pending_approval", "approved"]


class DraftOut(BaseModel):
    draft_id: int
    request_id: uuid.UUID
    status: DraftStatus
    recipient_office: str
    recipient_address: str
    subject: str
    body: str
    created_by: int
    approved_by: int | None = None
