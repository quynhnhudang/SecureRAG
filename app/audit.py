"""Write audit records for every request to /ask and /drafts, answered or not.

Fail closed: the record is written before the response is returned, in its own
transaction. If the write fails the request fails too, so the system never hands out an
answer that left no audit trail.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.db import session_scope
from app.guardrails.input_checks import detect_injection
from app.guardrails.redaction import redact
from app.models import AuditLog

logger = logging.getLogger(__name__)


@dataclass
class AuditDraft:
    """Filled in step by step as a request is processed, then persisted once."""

    request_id: uuid.UUID
    endpoint: str
    user_id: int | None = None
    username: str | None = None
    role: str | None = None
    query_text: str | None = None
    retrieved_chunk_ids: list[int] = field(default_factory=list)
    access_levels_touched: list[str] = field(default_factory=list)
    model: str | None = None
    llm_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int = 0
    validation_outcome: str = "not_run"
    redaction_events: list[dict[str, Any]] = field(default_factory=list)
    refusal_reason: str | None = None
    http_status: int = 200
    # What the guardrails noticed (injection heuristics, cloud policy). Never the raw text.
    guardrail_flags: list[dict[str, Any]] = field(default_factory=list)
    answer_route: str = "rag"  # or "exact_lookup" (app/router.py)

    def set_query(self, question: str, max_chars: int) -> None:
        """Store the question redacted first, then truncated (so a cut can't split a match)."""
        redacted, events = redact(question, where="query")
        self.redaction_events.extend(events)
        self.query_text = redacted[:max_chars]

    def add_tokens(self, tokens_in: int | None, tokens_out: int | None) -> None:
        if tokens_in is not None:
            self.input_tokens = (self.input_tokens or 0) + tokens_in
        if tokens_out is not None:
            self.output_tokens = (self.output_tokens or 0) + tokens_out


def flag_injection_heuristics(draft: AuditDraft, text: str, where: str) -> None:
    """Record (never block on) prompt-injection heuristics matched by user-supplied text."""
    rules = detect_injection(text)
    if rules:
        draft.guardrail_flags.append({"type": "prompt_injection_heuristic", "where": where,
                                      "rules": rules, "action": "flagged"})  # fmt: skip
        logger.warning(
            "user input matched prompt-injection heuristics",
            extra={"event": "input_injection_flagged", "request_id": str(draft.request_id),
                   "where": where, "rules": rules},
        )  # fmt: skip


def audit_row(draft: AuditDraft) -> AuditLog:
    """Build the ORM row. Separate from write_audit so a caller can add it to its own
    transaction (e.g. a new email draft and its audit record commit together or not at all)."""
    return AuditLog(
        request_id=draft.request_id,
        user_id=draft.user_id,
        username=draft.username,
        role=draft.role,
        endpoint=draft.endpoint,
        query_text=draft.query_text,
        retrieved_chunk_ids=draft.retrieved_chunk_ids,
        access_levels_touched=sorted(set(draft.access_levels_touched)),
        model=draft.model,
        llm_calls=draft.llm_calls,
        input_tokens=draft.input_tokens,
        output_tokens=draft.output_tokens,
        latency_ms=draft.latency_ms,
        validation_outcome=draft.validation_outcome,
        redaction_events=draft.redaction_events,
        refusal_reason=draft.refusal_reason,
        http_status=draft.http_status,
        guardrail_flags=draft.guardrail_flags,
        answer_route=draft.answer_route,
    )


def write_audit(factory: sessionmaker[Session], draft: AuditDraft) -> None:
    """Persist one audit record in its own transaction."""
    with session_scope(factory) as session:
        session.add(audit_row(draft))
