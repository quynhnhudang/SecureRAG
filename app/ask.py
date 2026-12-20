"""The /ask pipeline: authorize -> retrieve -> (maybe) generate -> validate -> audit.

Order matters for security:
1. The question is normalized (NFKC, invisible characters removed) and checked against
   prompt-injection heuristics. A match is recorded in the audit row, never used to block:
   the question cannot widen what is retrieved (see app/guardrails/input_checks.py).
2. The caller's allowed access levels come from their server-side role, narrowed by the
   cloud data policy when a cloud model is configured (app/guardrails/cloud_policy.py).
3. Exact-lookup questions (a calendar date, a fee, a tuition rate) are answered from one
   table row the caller may read, with no embedding and no model call (app/router.py).
   Everything else continues below.
4. Retrieval runs with those levels inside the SQL query, and skips chunks quarantined at
   ingestion for matching injection heuristics.
5. If nothing passes the similarity threshold, the model is never called: an empty
   context invites the model to answer from memory (hallucinate).
6. Model output is validated; one repair attempt; otherwise a fixed refusal message.
7. Only validated content, or fixed messages, reach the user. The model's free text is
   never shown when it claims insufficient evidence or fails validation. Validated text
   is redacted (SSN-like and student-ID-like values) as a last line of defense.
8. An audit record is written for every outcome, before the response is returned.
"""

from __future__ import annotations

import logging
import time
import uuid

from sqlalchemy.orm import Session, sessionmaker

from app.audit import AuditDraft, flag_injection_heuristics, write_audit
from app.auth import CurrentUser
from app.config import Settings
from app.guardrails.cloud_policy import retrievable_levels
from app.guardrails.input_checks import normalize_input
from app.guardrails.redaction import redact
from app.ingestion.embed import Embedder, EmbeddingError
from app.llm.base import LLMClient, LLMError
from app.llm.prompt import build_prompt, build_repair_messages
from app.llm.validation import ValidationOutcome, validate_answer
from app.models import AccessLevel
from app.retrieval.search import RetrievedChunk, search
from app.router import ROUTE_NAME, lookup
from app.schemas import ANSWER_JSON_SCHEMA, AskResponse, AskStatus, CitationOut

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "The available documents don't contain enough information to answer this question."
)
REFUSAL_MESSAGE = (
    "I couldn't produce an answer that I can verify against the documents. "
    "Please rephrase the question or contact the relevant office."
)


class AnswerUnavailable(Exception):
    """A dependency (embedding model or LLM) failed. The request was audited."""

    def __init__(self, request_id: uuid.UUID, reason: str) -> None:
        super().__init__(reason)
        self.request_id = request_id
        self.reason = reason


def _response(
    draft: AuditDraft, status: AskStatus, answer: str, citations: list[CitationOut] | None = None
) -> AskResponse:
    return AskResponse(
        request_id=draft.request_id,
        status=status,
        answer=answer,
        insufficient_evidence=status == "insufficient_evidence",
        citations=citations or [],
        answered_by="exact_lookup" if draft.answer_route == ROUTE_NAME else "rag",
    )


def _generate_validated(
    llm: LLMClient, question: str, chunks: list[RetrievedChunk], draft: AuditDraft
) -> ValidationOutcome:
    """Call the model, validate, and retry once with a repair prompt if needed."""
    prompt = build_prompt(question, chunks)
    draft.model = llm.name

    first = llm.generate(prompt.messages, ANSWER_JSON_SCHEMA)
    draft.llm_calls = 1
    draft.add_tokens(first.input_tokens, first.output_tokens)
    outcome = validate_answer(first.text, chunks)
    if outcome.ok:
        draft.validation_outcome = "valid"
        return outcome

    logger.info(
        "model output failed validation; retrying once",
        extra={"event": "validation_failed", "request_id": str(draft.request_id),
               "errors": outcome.errors, "attempt": 1},
    )  # fmt: skip
    second = llm.generate(
        build_repair_messages(prompt, first.text, outcome.errors), ANSWER_JSON_SCHEMA
    )
    draft.llm_calls = 2
    draft.add_tokens(second.input_tokens, second.output_tokens)
    outcome = validate_answer(second.text, chunks)
    draft.validation_outcome = "repaired" if outcome.ok else "failed"
    if not outcome.ok:
        logger.warning(
            "model output failed validation after repair",
            extra={"event": "validation_failed", "request_id": str(draft.request_id),
                   "errors": outcome.errors, "attempt": 2},
        )  # fmt: skip
    return outcome


def _redact_output(
    answer: str, citations: list[CitationOut], draft: AuditDraft
) -> tuple[str, list[CitationOut]]:
    """Redact the answer and every quote. Events (type and count, never the value) go to
    the audit row and a warning log line, so an admin can see how often this fires."""
    answer, events = redact(answer, where="answer")
    redacted: list[CitationOut] = []
    for cit in citations:
        quote, quote_events = redact(cit.quote, where="citation")
        events.extend(quote_events)
        redacted.append(cit.model_copy(update={"quote": quote}))
    if events:
        draft.redaction_events.extend(events)
        logger.warning(
            "redaction applied to model output",
            extra={"event": "output_redacted", "request_id": str(draft.request_id),
                   "redactions": events},
        )  # fmt: skip
    return answer, redacted


def _try_exact_lookup(
    question: str,
    levels: frozenset[AccessLevel],
    draft: AuditDraft,
    factory: sessionmaker[Session],
    embedder: Embedder,
    settings: Settings,
) -> AskResponse | None:
    """Answer from one table row the caller may read, or return None to continue to RAG.
    Same access levels and quarantine rule as retrieval; the quote is the row verbatim."""
    with factory() as session:
        hit = lookup(session, question, levels, embedder.name,
                     exclude_flagged=settings.quarantine_flagged_chunks)  # fmt: skip
    if hit is None:
        return None
    row = hit.row
    draft.answer_route = ROUTE_NAME
    draft.retrieved_chunk_ids = [row.chunk_id]
    draft.access_levels_touched = [row.access_level.value]
    citation = CitationOut(document_id=row.document_id, chunk_index=row.chunk_index,
                           section=row.section, source=row.source, quote=row.line)  # fmt: skip
    answer, citations = _redact_output(hit.answer, [citation], draft)
    return _response(draft, "answered", answer, citations)


def _answer(
    question: str,
    user: CurrentUser,
    draft: AuditDraft,
    factory: sessionmaker[Session],
    embedder: Embedder,
    llm: LLMClient,
    settings: Settings,
) -> AskResponse:
    # From the server-side role, never from the request; narrowed by the cloud policy.
    levels, withheld = retrievable_levels(user.allowed_levels, settings)
    if withheld:
        draft.guardrail_flags.append({"type": "cloud_sensitive_levels_excluded",
                                      "levels": sorted(lvl.value for lvl in withheld)})  # fmt: skip

    if settings.exact_lookup_router:
        routed = _try_exact_lookup(question, levels, draft, factory, embedder, settings)
        if routed is not None:
            return routed

    try:
        query_vector = embedder.embed_query(question)
    except EmbeddingError as exc:
        logger.error("embedding failed", extra={"event": "embedding_error", "error": str(exc)})
        raise AnswerUnavailable(draft.request_id, "embedding_unavailable") from exc

    with factory() as session:
        chunks = search(
            session,
            query_vector,
            levels,
            embedder.name,
            settings.retrieval_top_k,
            settings.retrieval_min_similarity,
            exclude_flagged=settings.quarantine_flagged_chunks,
        )
    draft.retrieved_chunk_ids = [c.chunk_id for c in chunks]
    draft.access_levels_touched = [c.access_level.value for c in chunks]

    if not chunks:
        draft.refusal_reason = "no_retrieval_results"
        return _response(draft, "insufficient_evidence", INSUFFICIENT_EVIDENCE_MESSAGE)

    try:
        outcome = _generate_validated(llm, question, chunks, draft)
    except LLMError as exc:
        logger.error("llm call failed", extra={"event": "llm_error", "error": str(exc)})
        raise AnswerUnavailable(draft.request_id, "llm_unavailable") from exc

    if not outcome.ok or outcome.answer is None:
        draft.refusal_reason = "validation_failed"
        return _response(draft, "refused", REFUSAL_MESSAGE)
    if outcome.answer.insufficient_evidence:
        draft.refusal_reason = "model_insufficient_evidence"
        return _response(draft, "insufficient_evidence", INSUFFICIENT_EVIDENCE_MESSAGE)

    by_key = {(c.document_id, c.chunk_index): c for c in chunks}
    citations = [
        CitationOut(
            document_id=cit.document_id,
            chunk_index=cit.chunk_index,
            section=by_key[(cit.document_id, cit.chunk_index)].section,
            source=by_key[(cit.document_id, cit.chunk_index)].source,
            quote=cit.quote,
        )
        for cit in outcome.answer.citations
    ]
    answer, citations = _redact_output(outcome.answer.answer, citations, draft)
    return _response(draft, "answered", answer, citations)


def ask(
    question: str,
    user: CurrentUser,
    *,
    factory: sessionmaker[Session],
    embedder: Embedder,
    llm: LLMClient,
    settings: Settings,
) -> AskResponse:
    """Answer `question` for `user`. Always writes exactly one audit record."""
    start = time.perf_counter()
    question = normalize_input(question)
    draft = AuditDraft(
        request_id=uuid.uuid4(),
        endpoint="/ask",
        user_id=user.id,
        username=user.username,
        role=user.role.value,
    )
    draft.set_query(question, settings.audit_query_max_chars)
    flag_injection_heuristics(draft, question, where="question")
    try:
        return _answer(question, user, draft, factory, embedder, llm, settings)
    except AnswerUnavailable as exc:
        draft.refusal_reason = exc.reason
        draft.http_status = 503
        raise
    finally:
        draft.latency_ms = int((time.perf_counter() - start) * 1000)
        write_audit(factory, draft)
        logger.info(
            "ask handled",
            extra={
                "event": "ask",
                "request_id": str(draft.request_id),
                "user_id": user.id,
                "role": user.role.value,
                "chunks": len(draft.retrieved_chunk_ids),
                "model": draft.model,
                "validation": draft.validation_outcome,
                "refusal_reason": draft.refusal_reason,
                "guardrail_flags": len(draft.guardrail_flags),
                "redactions": len(draft.redaction_events),
                "route": draft.answer_route,
                "latency_ms": draft.latency_ms,
            },
        )
