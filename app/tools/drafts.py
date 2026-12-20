"""Create (model-proposed), view and approve (human-only) email drafts.

Flow and where each control sits:

    POST /drafts            any logged-in user, rate-limited
      instruction -> normalize + injection heuristics (flag only)
                  -> model proposes {office, subject, body}
                  -> DraftEmailArgs validation (allow-list, no extra keys, no header breaks)
                  -> redaction of subject and body
                  -> INSERT status='pending_approval' + audit row, one transaction

    POST /drafts/{id}/approve   staff, registrar or admin token (checked by the endpoint)
      -> lock the row (SELECT ... FOR UPDATE), so two approvers can't both approve
      -> 404 unknown / 409 not pending / 403 approver created it (separation of duties)
      -> UPDATE to 'approved' + simulated send + audit row, one transaction

    GET /drafts/{id}            the requester, or staff, registrar or admin
      -> 404 for "unknown" and for "not yours" alike (no existence oracle); audited

The model never sees the approve endpoint, has no token, and its output never contains a
draft id to act on. Approval is therefore impossible for the model by construction, not
by instruction. The database repeats the key rules (migrations/004) in case this code
has a bug: allow-listed offices only, approval needs an approver, approver != creator,
and an approved draft's content can't change.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from app.audit import AuditDraft, audit_row, flag_injection_heuristics, write_audit
from app.auth import CurrentUser, Role
from app.config import Settings
from app.db import session_scope
from app.guardrails.input_checks import normalize_input
from app.guardrails.redaction import redact
from app.llm.base import LLMClient, LLMError
from app.models import EmailDraft
from app.tools.email_draft import (
    DRAFT_JSON_SCHEMA,
    OFFICE_ADDRESSES,
    DraftValidationError,
    Office,
    build_draft_messages,
    parse_draft,
)

logger = logging.getLogger(__name__)

CREATE_ENDPOINT = "/drafts"
APPROVE_ENDPOINT = "/drafts/approve"
VIEW_ENDPOINT = "/drafts/view"

# Who may approve, and therefore read, any draft. The endpoint and can_view_draft share it.
APPROVER_ROLES: frozenset[Role] = frozenset({Role.STAFF, Role.REGISTRAR, Role.ADMIN})


@dataclass
class DraftError(Exception):
    """A request that ended without the intended effect. Always audited first."""

    status_code: int
    detail: str
    request_id: uuid.UUID


def _new_audit(user: CurrentUser, endpoint: str) -> AuditDraft:
    return AuditDraft(
        request_id=uuid.uuid4(),
        endpoint=endpoint,
        user_id=user.id,
        username=user.username,
        role=user.role.value,
    )


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _fail(
    factory: sessionmaker[Session], audit: AuditDraft, start: float, status: int, reason: str,
    detail: str,
) -> DraftError:  # fmt: skip
    audit.refusal_reason = reason
    audit.http_status = status
    audit.latency_ms = _elapsed_ms(start)
    write_audit(factory, audit)
    return DraftError(status, detail, audit.request_id)


def propose_draft(
    instruction: str,
    user: CurrentUser,
    *,
    factory: sessionmaker[Session],
    llm: LLMClient,
    settings: Settings,
) -> EmailDraft:
    """Ask the model for a draft and store it as pending_approval. Raises DraftError."""
    start = time.perf_counter()
    audit = _new_audit(user, CREATE_ENDPOINT)
    instruction = normalize_input(instruction)
    audit.set_query(instruction, settings.audit_query_max_chars)
    flag_injection_heuristics(audit, instruction, where="draft_instruction")

    audit.model = llm.name
    try:
        result = llm.generate(build_draft_messages(instruction), DRAFT_JSON_SCHEMA)
    except LLMError as exc:
        logger.error("llm call failed", extra={"event": "llm_error", "error": str(exc)})
        raise _fail(factory, audit, start, 503, "llm_unavailable",
                    "The drafting service is temporarily unavailable.") from exc  # fmt: skip
    audit.llm_calls = 1
    audit.add_tokens(result.input_tokens, result.output_tokens)

    try:
        args = parse_draft(result.text)
    except DraftValidationError as exc:
        audit.validation_outcome = "failed"
        logger.warning(
            "draft tool call rejected",
            extra={"event": "draft_rejected", "request_id": str(audit.request_id),
                   "error": str(exc)},
        )  # fmt: skip
        detail = "Could not produce a valid draft. Please rephrase the request."
        raise _fail(factory, audit, start, 422, "draft_validation_failed", detail) from None
    audit.validation_outcome = "valid"

    subject, events = redact(args.subject, where="draft_subject")
    body, body_events = redact(args.body, where="draft_body")
    audit.redaction_events.extend(events + body_events)

    audit.http_status = 201
    audit.latency_ms = _elapsed_ms(start)
    with session_scope(factory) as session:
        row = EmailDraft(
            request_id=audit.request_id,
            created_by=user.id,
            recipient_office=args.recipient_office.value,
            subject=subject,
            body=body,
            status="pending_approval",
        )
        session.add(row)
        session.add(audit_row(audit))  # same transaction: no draft without an audit record
        session.flush()
        session.refresh(row)
    logger.info(
        "draft created",
        extra={"event": "draft_created", "request_id": str(audit.request_id),
               "draft_id": row.id, "office": row.recipient_office, "user_id": user.id},
    )  # fmt: skip
    return row


def _simulate_send(row: EmailDraft, approver: CurrentUser, settings: Settings) -> None:
    """Stand-in for an email gateway: append one JSON line per approved draft.

    Called inside the approval transaction: if the write fails, the approval rolls back,
    so nothing is marked approved without being "sent". The reverse gap remains (the line
    is written, then the commit fails), so delivery is at-least-once. The draft id in each
    line lets a reader spot duplicates; production would use an outbox table instead.
    """
    path = Path(settings.sent_email_log)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "draft_id": row.id,
        "to": OFFICE_ADDRESSES[Office(row.recipient_office)],
        "subject": row.subject,
        "body": row.body,
        "created_by": row.created_by,
        "approved_by": approver.id,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def approve_draft(
    draft_id: int,
    approver: CurrentUser,
    *,
    factory: sessionmaker[Session],
    settings: Settings,
) -> EmailDraft:
    """Approve a pending draft for `approver` (role already checked). Raises DraftError."""
    start = time.perf_counter()
    audit = _new_audit(approver, APPROVE_ENDPOINT)
    audit.query_text = f"approve draft {draft_id}"

    with session_scope(factory) as session:
        # Row lock: a concurrent approval of the same draft waits here, then sees 'approved'.
        row = session.get(EmailDraft, draft_id, with_for_update=True)
        if row is None:
            failure = (404, "draft_not_found", "Draft not found.")
        elif row.status != "pending_approval":
            failure = (409, "draft_not_pending", "Draft is not pending approval.")
        elif row.created_by == approver.id:
            failure = (403, "self_approval_forbidden",
                       "You cannot approve a draft you requested.")  # fmt: skip
        else:
            row.status = "approved"
            row.approved_by = approver.id
            row.approved_at = datetime.now(UTC)
            row.approval_request_id = audit.request_id
            session.flush()  # DB constraints and the guard trigger run here
            _simulate_send(row, approver, settings)
            audit.latency_ms = _elapsed_ms(start)
            session.add(audit_row(audit))
            logger.info(
                "draft approved",
                extra={"event": "draft_approved", "request_id": str(audit.request_id),
                       "draft_id": row.id, "approver_id": approver.id},
            )  # fmt: skip
            return row

    status, reason, detail = failure
    logger.warning(
        "draft approval refused",
        extra={"event": "draft_approval_refused", "request_id": str(audit.request_id),
               "draft_id": draft_id, "user_id": approver.id, "reason": reason},
    )  # fmt: skip
    raise _fail(factory, audit, start, status, reason, detail)


def can_view_draft(row: EmailDraft, user: CurrentUser) -> bool:
    """The requester sees their own draft; approvers (staff and above) see every draft,
    because they must read a draft before deciding whether to approve it."""
    return row.created_by == user.id or user.role in APPROVER_ROLES


def view_draft(
    draft_id: int,
    viewer: CurrentUser,
    *,
    factory: sessionmaker[Session],
) -> EmailDraft:
    """Return a draft `viewer` may see. Raises DraftError (404) otherwise.

    "Not yours" and "doesn't exist" give the same 404 on purpose: a 403 would confirm the
    id exists, letting a public user count other people's drafts by probing ids. Every
    view is audited (allowed or not), since a draft may hold another person's details.
    """
    start = time.perf_counter()
    audit = _new_audit(viewer, VIEW_ENDPOINT)
    audit.query_text = f"view draft {draft_id}"

    with session_scope(factory) as session:
        row = session.get(EmailDraft, draft_id)
        if row is not None and can_view_draft(row, viewer):
            session.expunge(row)  # the caller reads it after this session closes
            audit.latency_ms = _elapsed_ms(start)
            session.add(audit_row(audit))
            return row
        reason = "draft_not_found" if row is None else "draft_not_visible"

    logger.warning(
        "draft view refused",
        extra={"event": "draft_view_refused", "request_id": str(audit.request_id),
               "draft_id": draft_id, "user_id": viewer.id, "reason": reason},
    )  # fmt: skip
    # The audit row keeps the true reason for investigators; the client only sees 404.
    raise _fail(factory, audit, start, 404, reason, "Draft not found.")
