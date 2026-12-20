"""The exact-lookup router inside /ask: no model call, full audit record, same access rules
as retrieval (role levels, quarantine)."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.llm.mock import ScriptedLLM
from app.models import AccessLevel
from app.router import lookup
from tests.helpers import EMB, MakeClient, ask, audit_rows, chunk_levels

pytestmark = pytest.mark.db

WITHDRAW = "What is the last day to withdraw from a fall 2026 course with a W?"


def test_exact_lookup_answers_without_calling_the_model(
    make_client: MakeClient, seeded: Session
) -> None:
    llm = ScriptedLLM([])  # would raise if called
    resp = ask(make_client(llm), "demo_public", WITHDRAW)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered" and body["answered_by"] == "exact_lookup"
    assert "Friday, November 6, 2026" in body["answer"]
    [cit] = body["citations"]
    assert cit["document_id"] == "academic-calendar-2026-27"
    assert cit["quote"] == "| Last day to withdraw with a W | Friday, November 6, 2026 |"
    assert llm.calls == []

    row = audit_rows(seeded)[-1]
    assert (row.answer_route, row.llm_calls, row.model, row.validation_outcome) == (
        "exact_lookup", 0, None, "not_run",
    )  # fmt: skip
    assert chunk_levels(seeded, row.retrieved_chunk_ids) == {"public"}


def test_with_the_router_off_the_same_question_goes_to_the_model(
    make_client: MakeClient, seeded: Session
) -> None:
    resp = ask(make_client(exact_lookup_router=False), "demo_public", WITHDRAW)
    assert resp.json()["answered_by"] == "rag"
    row = audit_rows(seeded)[-1]
    assert row.answer_route == "rag" and row.llm_calls >= 1


def test_questions_the_router_cannot_answer_continue_to_rag(
    make_client: MakeClient, seeded: Session
) -> None:
    resp = ask(make_client(), "demo_staff", "How many hours of sick leave do I accrue monthly?")
    assert resp.json()["answered_by"] == "rag"
    assert audit_rows(seeded)[-1].answer_route == "rag"


def test_lookup_only_reads_tables_the_levels_allow(seeded: Session) -> None:
    """The calendar is public: with staff-only levels there is no row to answer from."""
    staff_only = frozenset({AccessLevel.STAFF})
    assert lookup(seeded, WITHDRAW, staff_only, EMB.name) is None
    assert lookup(seeded, WITHDRAW, frozenset({AccessLevel.PUBLIC}), EMB.name) is not None


def test_lookup_skips_quarantined_chunks(seeded: Session) -> None:
    seeded.execute(text("UPDATE chunks SET injection_flags = '{ignore_instructions}' "
                        "WHERE document_id = 'academic-calendar-2026-27'"))  # fmt: skip
    seeded.commit()
    public = frozenset({AccessLevel.PUBLIC})
    assert lookup(seeded, WITHDRAW, public, EMB.name) is None
    assert lookup(seeded, WITHDRAW, public, EMB.name, exclude_flagged=False) is not None
