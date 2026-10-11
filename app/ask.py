"""The /ask pipeline: authorize -> retrieve -> (maybe) generate -> validate -> audit.

Order matters for security:
1. The caller's allowed access levels come from their server-side role.
2. Retrieval runs with those levels inside the SQL query.
3. If nothing passes the similarity threshold, the model is never called: an empty
   context invites the model to answer from memory (hallucinate).
4. Model output is validated; one repair attempt; otherwise a fixed refusal message.
5. Only validated content, or fixed messages, reach the user. The model's free text is
   never shown when it claims insufficient evidence or fails validation.
6. An audit record is written for every outcome, before the response is returned.
"""

from __future__ import annotations

import logging
import time
import uuid

from sqlalchemy.orm import Session, sessionmaker

from app.audit import AuditDraft, write_audit
from app.auth import CurrentUser
from app.config import Settings
from app.ingestion.embed import Embedder, EmbeddingError
from app.llm.base import LLMClient, LLMError
from app.llm.prompt import build_prompt, build_repair_messages
from app.llm.validation import ValidationOutcome, validate_answer
from app.retrieval.search import RetrievedChunk, search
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


def _answer(
    question: str,
    user: CurrentUser,
    draft: AuditDraft,
    factory: sessionmaker[Session],
    embedder: Embedder,
    llm: LLMClient,
    settings: Settings,
) -> AskResponse:
    try:
        query_vector = embedder.embed_query(question)
    except EmbeddingError as exc:
        logger.error("embedding failed", extra={"event": "embedding_error", "error": str(exc)})
        raise AnswerUnavailable(draft.request_id, "embedding_unavailable") from exc

    with factory() as session:
        chunks = search(
            session,
            query_vector,
            user.allowed_levels,  # from the server-side role, never from the request
            embedder.name,
            settings.retrieval_top_k,
            settings.retrieval_min_similarity,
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
    return _response(draft, "answered", outcome.answer.answer, citations)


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
    draft = AuditDraft(
        request_id=uuid.uuid4(),
        endpoint="/ask",
        user_id=user.id,
        username=user.username,
        role=user.role.value,
    )
    draft.set_query(question, settings.audit_query_max_chars)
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
                "latency_ms": draft.latency_ms,
            },
        )
