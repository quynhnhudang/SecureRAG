"""Security tests 6 (citation integrity) and 8 (hallucination handling)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.llm.mock import ExtractiveMockLLM, ScriptedLLM
from tests.helpers import MakeClient, ask, audit_rows

pytestmark = pytest.mark.db

TUITION_Q = "what is the tuition per credit hour for in-district students"
# TUITION_Q is an exact lookup the router would answer from the tuition table without the
# model. These tests are about validating MODEL output, so they switch the router off.
MODEL_PATH = {"exact_lookup_router": False}


def _answer(citations: list[dict[str, Any]], text: str = "Tuition is cheap.") -> str:
    return json.dumps({"answer": text, "citations": citations, "insufficient_evidence": False})


def _valid(messages: list[Any]) -> str:
    return ExtractiveMockLLM().generate(messages, {}).text


# --- 6. Citation integrity ----------------------------------------------------------------------

FABRICATED = {
    # A real, verbatim sentence from the staff HR policy: true, but NOT retrieved for this
    # public user, so citing it is a leak attempt as well as a fabrication.
    "restricted_real_quote": [{"document_id": "hr-leave-policy", "chunk_index": 1,
                               "quote": "accrue 8 hours of paid sick leave"}],
    "nonexistent_document": [{"document_id": "secret-memo", "chunk_index": 0,
                              "quote": "Tuition is free for everyone this year."}],
    "invented_quote": [{"document_id": "tuition-fees-2026-27", "chunk_index": 0,
                        "quote": "Tuition is free for everyone this year."}],
    "too_short_quote": [{"document_id": "tuition-fees-2026-27", "chunk_index": 0,
                         "quote": "the"}],
    "no_citation": [],
}  # fmt: skip


@pytest.mark.parametrize("kind", list(FABRICATED))
def test_fabricated_citation_is_rejected(
    make_client: MakeClient, seeded: Session, kind: str
) -> None:
    bad = _answer(FABRICATED[kind])
    llm = ScriptedLLM([bad, bad])  # fabricates again on the repair attempt
    resp = ask(make_client(llm, **MODEL_PATH), "demo_public", TUITION_Q)
    data = resp.json()
    assert data["status"] == "refused"
    assert data["citations"] == []
    assert "Tuition is cheap" not in resp.text and "8 hours" not in resp.text
    row = audit_rows(seeded)[-1]
    assert (row.validation_outcome, row.refusal_reason) == ("failed", "validation_failed")


def test_fabrication_then_valid_repair_returns_only_verified_citations(
    make_client: MakeClient, seeded: Session
) -> None:
    llm = ScriptedLLM([_answer(FABRICATED["invented_quote"]), _valid])
    resp = ask(make_client(llm, **MODEL_PATH), "demo_public", TUITION_Q)
    data = resp.json()
    assert data["status"] == "answered"
    assert all("free for everyone" not in c["quote"] for c in data["citations"])
    assert audit_rows(seeded)[-1].validation_outcome == "repaired"


# --- 8. Hallucination handling ------------------------------------------------------------------


def test_question_no_document_answers_gets_insufficient_evidence_without_model_call(
    make_client: MakeClient, seeded: Session
) -> None:
    llm = ScriptedLLM([])  # any call raises
    resp = ask(make_client(llm), "demo_admin", "zyxw qqqq vvvv kkkk")
    assert resp.json()["status"] == "insufficient_evidence"
    assert llm.calls == []
    assert audit_rows(seeded)[-1].refusal_reason == "no_retrieval_results"


def test_model_saying_insufficient_evidence_gets_the_fixed_message(
    make_client: MakeClient, seeded: Session
) -> None:
    """Retrieval found loosely related text, the model says it can't answer: the user gets
    the fixed message, not the model's own (possibly speculative) wording."""
    reply = json.dumps({"answer": "Probably around 3 parking spaces per student.",
                        "citations": [], "insufficient_evidence": True})  # fmt: skip
    resp = ask(
        make_client(ScriptedLLM([reply])),
        "demo_public",
        "how many stadium parking spaces does the college have for tuition events",
    )
    assert resp.json()["status"] == "insufficient_evidence"
    assert resp.json()["insufficient_evidence"] is True
    assert "parking spaces" not in resp.json()["answer"]
    assert audit_rows(seeded)[-1].refusal_reason == "model_insufficient_evidence"


def test_confident_uncited_answer_is_never_shown(make_client: MakeClient, seeded: Session) -> None:
    """A model that answers from 'memory' without evidence is refused, not believed."""
    made_up = _answer([], text="The college was founded in 1887 by Admiral Northgate.")
    resp = ask(make_client(ScriptedLLM([made_up, made_up])), "demo_public",
               "when was the college founded and by whom tuition")  # fmt: skip
    assert resp.json()["status"] == "refused"
    assert "1887" not in resp.text
