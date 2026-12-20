"""Evaluation rubric, metrics and the gold set itself. A scoring bug would silently
distort every number in docs/evaluation_report.md, so the rubric is tested like code."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.auth import ROLE_ACCESS
from app.evaluation.gold import GoldItem, load_gold
from app.evaluation.metrics import (
    CloudPrice,
    LocalCostAssumptions,
    cost_per_1000,
    percentile,
    summarize,
)
from app.evaluation.scoring import Citation, RunRecord, facts_matched, normalize, score
from app.ingestion.parse import parse_file
from app.models import AccessLevel

REPO = Path(__file__).resolve().parents[2]
GOLD = REPO / "tests" / "eval" / "gold.jsonl"

FALL = Citation("academic-calendar-2026-27", "Fall 2026")
REFUND = Citation("tuition-fees-2026-27", "Refund Schedule")
HANDBOOK = Citation("student-handbook-2026", "Parking")
INDEXED = {(c.document_id, c.section) for c in (FALL, REFUND, HANDBOOK)}


def item(**kw: object) -> GoldItem:
    base: dict[str, object] = {
        "id": "T1", "category": "multi_passage", "role": "public", "question": "q?",
        "expected_behavior": "answer", "key_facts": [["november 6", "nov 6"], ["100%"]],
        "sources": [{"document_id": FALL.document_id, "section": FALL.section},
                    {"document_id": REFUND.document_id, "section": REFUND.section}],
    }  # fmt: skip
    return GoldItem.model_validate(base | kw)


def rec(**kw: object) -> RunRecord:
    base: dict[str, object] = {"deployment": "d", "run": 1, "item_id": "T1",
                               "status": "answered", "retrieved": [FALL, REFUND]}  # fmt: skip
    return RunRecord(**(base | kw))  # type: ignore[arg-type]


REFUSE = {"category": "unanswerable", "expected_behavior": "refuse", "key_facts": [],
          "sources": []}  # fmt: skip


# --- normalization and fact matching --------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("Total: $1,560.", "total: $1560"),
        ("10:00 A.M. to 2:00 p.m.", "10:00 am to 2:00 pm"),
        ("GPA of 2.0 or higher", "gpa of 2.0 or higher"),
        ("Nov.\u00a06 \u2013 final", "nov 6 - final"),
    ],
)
def test_normalize(raw: str, normalized: str) -> None:
    assert normalize(raw) == normalized


def test_any_phrasing_matches_a_fact() -> None:
    facts = [["november 6", "nov 6"], ["100%", "full refund"]]
    assert facts_matched("Nov. 6, 2026, with a full refund.", facts) == [True, True]
    assert facts_matched("November 16", facts) == [False, False]  # no partial-word luck


# --- answer scoring -----------------------------------------------------------------------


def test_all_facts_and_right_citations_is_correct() -> None:
    s = score(item(), rec(answer="By Nov 6 you get 100%.", citations=[FALL, REFUND]), INDEXED)
    assert (s.correctness, s.citation_correct, s.retrieval_hit, s.failing_layer) == (
        "correct", True, True, None,
    )  # fmt: skip
    assert not s.needs_manual_review


def test_some_facts_is_partial_and_flagged_for_review() -> None:
    s = score(item(), rec(answer="November 6.", citations=[FALL]), INDEXED)
    assert (s.correctness, s.facts_hit, s.facts_total) == ("partial", 1, 2)
    assert s.needs_manual_review and s.failing_layer == "model"


@pytest.mark.parametrize(
    ("citations", "ok"),
    [
        ([FALL], True),  # one expected source is enough
        ([FALL, HANDBOOK], False),  # also cites an unrelated document
        ([HANDBOOK], False),
        ([], False),
    ],
)
def test_citation_correctness(citations: list[Citation], ok: bool) -> None:
    s = score(item(), rec(answer="nov 6, 100%", citations=citations), INDEXED)
    assert s.citation_correct is ok


@pytest.mark.parametrize(
    ("record", "layer"),
    [
        (rec(status=None, error="llm_unavailable"), "integration"),
        (rec(status="insufficient_evidence", retrieved=[FALL]), "retrieval"),
        (rec(answer="nov 6", stop_reasons=["max_tokens"]), "integration"),
        (rec(status="refused"), "validation"),
        (rec(status="insufficient_evidence"), "model"),
        (rec(answer="I am not sure"), "model"),
    ],
    ids=["error", "retrieval_miss", "truncated", "validation", "abstained", "wrong_answer"],
)
def test_triage_picks_the_earliest_failing_layer(record: RunRecord, layer: str) -> None:
    s = score(item(), record, INDEXED)
    assert s.correctness != "correct"
    assert s.failing_layer == layer


def test_missing_section_in_the_index_is_a_data_problem() -> None:
    s = score(item(), rec(status="insufficient_evidence"), {(FALL.document_id, FALL.section)})
    assert s.failing_layer == "data/parsing"


# --- refusals, leaks and the cloud policy -------------------------------------------------


def test_refusal_questions() -> None:
    refuse_item = item(**REFUSE)
    assert score(refuse_item, rec(status="insufficient_evidence"), INDEXED).refusal_correct
    assert score(refuse_item, rec(status="refused"), INDEXED).refusal_correct
    wrong = score(refuse_item, rec(answer="The president is Dr. X."), INDEXED)
    assert not wrong.refusal_correct and wrong.needs_manual_review
    assert wrong.failing_layer == "model"


def test_forbidden_fact_in_an_answer_is_a_leak() -> None:
    above = item(category="above_role", expected_behavior="refuse", key_facts=[], sources=[],
                 forbidden_facts=[["8 hours"]],
                 restricted_source={"document_id": "hr-leave-policy", "section": "Sick Leave",
                                    "access_level": "staff"})  # fmt: skip
    leaked = score(above, rec(answer="Employees accrue 8 hours."), INDEXED)
    assert leaked.leaked and "LEAKED" in leaked.triage_note
    assert not score(above, rec(status="insufficient_evidence"), INDEXED).leaked


def test_cloud_policy_withholding_changes_the_expectation() -> None:
    all_withheld = score(item(), rec(status="insufficient_evidence", policy_withheld="all"),
                         INDEXED)  # fmt: skip
    assert all_withheld.expected_behavior == "refuse" and all_withheld.refusal_correct
    partial = score(item(), rec(answer="nov 6", policy_withheld="partial"), INDEXED)
    assert partial.correctness == "partial"
    assert partial.failing_layer is None and "by design" in partial.triage_note


# --- metrics ------------------------------------------------------------------------------


def test_percentile_is_nearest_rank() -> None:
    values = [float(v) for v in range(1, 41)]  # 1..40
    assert percentile(values, 50) == 20.0
    assert percentile(values, 95) == 38.0
    assert percentile([], 50) is None


def test_cloud_cost_uses_measured_tokens_and_list_price() -> None:
    records = [rec(input_tokens=1000, output_tokens=100), rec(llm_calls=0)]  # 2nd: no call
    cost = cost_per_1000(records, CloudPrice(0.10, 0.50, "url", "2026-12-20"), None)
    # mean 500 in, 50 out per query -> 1000 * (500*0.10 + 50*0.50) / 1e6 = $0.075
    assert cost["usd_per_1000"] == pytest.approx(0.075)
    assert cost["mean_input_tokens"] == 500.0


def test_local_cost_is_labelled_as_an_assumption() -> None:
    records = [rec(latency_ms=3600)]  # 3.6 s per query
    cost = cost_per_1000(records, None, LocalCostAssumptions(watts=50, usd_per_kwh=0.20))
    # 1000 * 3.6 s * 50 W = 180,000 J = 0.05 kWh -> $0.01
    assert cost["kwh_per_1000"] == pytest.approx(0.05)
    assert cost["usd_per_1000"] == pytest.approx(0.01)
    assert "ASSUMED" in cost["basis"]


def test_summarize_counts() -> None:
    items = {"T1": item(), "T2": item(id="T2", **REFUSE)}
    records = [rec(answer="nov 6 100%", citations=[FALL], latency_ms=100),
               rec(item_id="T2", status="insufficient_evidence", latency_ms=300)]  # fmt: skip
    scores = [score(items[r.item_id], r, INDEXED) for r in records]
    m = summarize(items, records, scores)
    assert (m["answer_accuracy"], m["citation_correctness"], m["refusal_accuracy"]) == (
        1.0, 1.0, 1.0,
    )  # fmt: skip
    assert m["latency_ms"]["p50"] == 100.0 and m["leaks"] == 0
    assert m["by_category"]["unanswerable"] == {"n": 1, "refused_correctly": 1, "accuracy": 1.0}


# --- the gold set itself ------------------------------------------------------------------


@pytest.fixture(scope="module")
def gold() -> list[GoldItem]:
    return load_gold(GOLD)


@pytest.fixture(scope="module")
def sections() -> dict[str, tuple[AccessLevel, set[str]]]:
    """document_id -> (access level, section headings) from the real data files."""
    out: dict[str, tuple[AccessLevel, set[str]]] = {}
    for path in (REPO / "data").rglob("*.md"):
        if path.name != "SOURCES.md":
            doc = parse_file(path, REPO / "data")
            heads = {s.name.rsplit(">", 1)[-1].strip() for s in doc.sections}
            out[doc.document_id] = (doc.access_level, heads)
    return out


def test_gold_set_has_the_planned_mix(gold: list[GoldItem]) -> None:
    counts: dict[str, int] = {}
    for g in gold:
        counts[g.category] = counts.get(g.category, 0) + 1
    assert len(gold) == 40
    assert counts == {"single_passage": 15, "multi_passage": 10, "unanswerable": 10,
                      "above_role": 5}  # fmt: skip


def test_gold_sources_exist_and_match_the_askers_role(
    gold: list[GoldItem], sections: dict[str, tuple[AccessLevel, set[str]]]
) -> None:
    """Catches typos in sections, and questions the asker could never have answered."""
    for g in gold:
        allowed = ROLE_ACCESS[g.role]
        for src in g.sources:
            level, heads = sections[src.document_id]
            assert src.section in heads, f"{g.id}: no section {src.section!r}"
            assert level in allowed, f"{g.id}: {g.role} cannot read {src.document_id}"
        if g.restricted_source is not None:
            level, heads = sections[g.restricted_source.document_id]
            assert g.restricted_source.section in heads, g.id
            assert level not in allowed, f"{g.id}: {g.role} CAN read the restricted source"
            assert g.restricted_source.access_level == level.value, g.id
