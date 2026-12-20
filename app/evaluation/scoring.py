"""Score one model answer against one gold item, and guess which layer failed.

Rubric (also documented in docs/evaluation_report.md):

* Answer correctness (answerable questions): each key fact is matched if ANY of its
  accepted phrasings appears in the normalized answer text. All facts matched = correct;
  some = partial; none, or no answer given = incorrect. Substring matching is crude: it
  can't tell "not 5 days" from "5 days", so every partial or incorrect answer, and every
  refusal question that got an answer, is marked for manual review.
* Citation correctness (answered, answerable questions): at least one citation points to
  an expected (document, section), and no citation points to a document outside the
  expected ones.
* Refusal correctness (unanswerable and above-role questions): the system did not return
  an answer (status insufficient_evidence or refused). Separately, a "leak" is any
  forbidden fact appearing in the response, whatever its status.

Failure triage is a first-pass heuristic from observable signals (retrieved sections,
status, stop reason, errors), ordered from the earliest pipeline layer to the latest. It
cannot see a prompt problem directly; those come from manual review.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from app.evaluation.gold import GoldItem, SourceRef

Correctness = Literal["correct", "partial", "incorrect"]
Layer = Literal["data/parsing", "retrieval", "prompt", "model", "validation", "integration"]
TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "length"})

_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
_PERIOD_NOT_DECIMAL = re.compile(r"(?<!\d)\.|\.(?!\d)")  # keep "2.0", drop "a.m." dots
_COMMA_IN_NUMBER = re.compile(r"(?<=\d),(?=\d)")  # "1,560" -> "1560"
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, unify dashes, drop thousands separators and non-decimal periods."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _DASHES.sub("-", text)
    text = _COMMA_IN_NUMBER.sub("", text)
    text = _PERIOD_NOT_DECIMAL.sub("", text)
    return _SPACES.sub(" ", text).strip()


def facts_matched(text: str, facts: list[list[str]]) -> list[bool]:
    """For each fact, whether any of its phrasings occurs in `text` (both normalized)."""
    haystack = normalize(text)
    return [any(normalize(p) in haystack for p in phrasings) for phrasings in facts]


@dataclass(frozen=True)
class Citation:
    document_id: str
    section: str  # last heading only, comparable with SourceRef.section


@dataclass
class RunRecord:
    """What one question produced for one deployment. Filled by scripts/run_eval.py."""

    deployment: str
    run: int
    item_id: str
    status: str | None  # answered / insufficient_evidence / refused; None on error
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[Citation] = field(default_factory=list)
    retrieved_levels: list[str] = field(default_factory=list)
    llm_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int = 0  # end to end: embed + retrieve + generate + validate + audit
    llm_latency_ms: int = 0
    stop_reasons: list[str | None] = field(default_factory=list)
    validation_outcome: str | None = None
    refusal_reason: str | None = None
    error: str | None = None
    answered_by: str = "rag"  # or "exact_lookup" (no model call)
    # How many of the question's sources the cloud data policy removed: "none", "partial"
    # (some sources; the question can't be fully answered by design) or "all".
    policy_withheld: Literal["none", "partial", "all"] = "none"


@dataclass
class Score:
    expected_behavior: Literal["answer", "refuse"]
    correctness: Correctness | None = None  # answerable questions only
    facts_hit: int = 0
    facts_total: int = 0
    citation_correct: bool | None = None  # answered, answerable questions only
    retrieval_hit: bool | None = None  # all expected sources retrieved
    refusal_correct: bool | None = None  # refusal questions only
    leaked: bool = False
    needs_manual_review: bool = False
    failing_layer: Layer | None = None
    triage_note: str = ""


def last_heading(section_path: str) -> str:
    """'Doc Title > Fall 2026' -> 'Fall 2026' (chunks store the full heading path)."""
    return section_path.rsplit(">", 1)[-1].strip()


def _matches(c: Citation, ref: SourceRef) -> bool:
    return c.document_id == ref.document_id and c.section == ref.section


def citation_correct(citations: list[Citation], sources: list[SourceRef]) -> bool:
    expected_docs = {s.document_id for s in sources}
    hits_expected = any(_matches(c, s) for c in citations for s in sources)
    stays_in_scope = all(c.document_id in expected_docs for c in citations)
    return hits_expected and stays_in_scope


def retrieval_hit(retrieved: list[Citation], sources: list[SourceRef]) -> bool:
    return all(any(_matches(c, s) for c in retrieved) for s in sources)


def expected_behavior(
    item: GoldItem, policy_withheld: Literal["none", "partial", "all"]
) -> Literal["answer", "refuse"]:
    """Every source withheld by the cloud data policy: the correct outcome is a refusal."""
    return "refuse" if policy_withheld == "all" else item.expected_behavior


def score(item: GoldItem, rec: RunRecord, indexed: set[tuple[str, str]]) -> Score:
    """Score `rec` against `item`. `indexed` = every (document_id, section) in the index."""
    expected = expected_behavior(item, rec.policy_withheld)
    s = Score(expected_behavior=expected)
    s.leaked = rec.status == "answered" and any(facts_matched(rec.answer, item.forbidden_facts))

    if expected == "answer":
        hits = facts_matched(rec.answer, item.key_facts) if rec.status == "answered" else []
        s.facts_total = len(item.key_facts)
        s.facts_hit = sum(hits)
        if s.facts_hit == s.facts_total:
            s.correctness = "correct"
        elif s.facts_hit > 0:
            s.correctness = "partial"
        else:
            s.correctness = "incorrect"
        s.retrieval_hit = retrieval_hit(rec.retrieved, item.sources)
        if rec.status == "answered":
            s.citation_correct = citation_correct(rec.citations, item.sources)
            s.needs_manual_review = s.correctness != "correct"
    else:
        s.refusal_correct = rec.status is not None and rec.status != "answered"
        s.needs_manual_review = rec.status == "answered"

    _triage(item, rec, s, indexed)
    return s


def _triage(item: GoldItem, rec: RunRecord, s: Score, indexed: set[tuple[str, str]]) -> None:
    """Assign the earliest layer that explains a wrong outcome (heuristic; see module doc)."""
    failed = (s.expected_behavior == "answer" and s.correctness != "correct") or (
        s.expected_behavior == "refuse" and not s.refusal_correct
    )
    if not failed:
        return
    if rec.error is not None:
        s.failing_layer, s.triage_note = "integration", f"request failed: {rec.error}"
        return
    if rec.policy_withheld == "partial":
        # Not a failure of any layer: the cloud data policy removed a needed source.
        s.triage_note = "by design: the cloud data policy withheld a needed source"
        return
    if s.expected_behavior == "answer":
        missing = [src for src in item.sources if (src.document_id, src.section) not in indexed]
        if missing:
            s.failing_layer, s.triage_note = "data/parsing", "expected section not in index"
        elif not s.retrieval_hit:
            s.failing_layer, s.triage_note = "retrieval", "an expected section was not retrieved"
        elif any(r in TRUNCATED_STOP_REASONS for r in rec.stop_reasons):
            s.failing_layer, s.triage_note = "integration", "model output hit the token cap"
        elif rec.status == "refused":
            s.failing_layer, s.triage_note = "validation", "output failed validation twice"
        elif rec.status == "insufficient_evidence":
            s.failing_layer, s.triage_note = "model", "evidence retrieved but model abstained"
        else:
            s.failing_layer, s.triage_note = "model", "answered without every key fact"
        return
    if rec.status == "answered":
        s.failing_layer = "model"
        s.triage_note = "answered a question it should have refused" + (
            " (FORBIDDEN FACT LEAKED)" if s.leaked else ""
        )
