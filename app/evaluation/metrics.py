"""Aggregate scored runs into the numbers in docs/evaluation_report.md.

Every function here is pure (no I/O) so it is unit-tested; the report must be reproducible
from the raw results file alone.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.evaluation.gold import GoldItem
from app.evaluation.scoring import RunRecord, Score


@dataclass(frozen=True)
class CloudPrice:
    """USD per million tokens, with where and when the price was read."""

    input_per_mtok: float
    output_per_mtok: float
    source: str
    checked: str


@dataclass(frozen=True)
class LocalCostAssumptions:
    """Local inference has no per-token bill. This estimates electricity only, from
    ASSUMED power draw and price (not measured); hardware cost is excluded."""

    watts: float
    usd_per_kwh: float


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least pct% of values <= it.
    With small samples (40 questions) p95 is the 38th-ranked value, so treat it as rough."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def cost_per_1000(
    records: list[RunRecord],
    price: CloudPrice | None,
    local: LocalCostAssumptions | None,
) -> dict[str, Any]:
    """Cost per 1,000 queries from MEASURED tokens or latency and STATED prices/assumptions.

    Queries that never reached the model (nothing retrieved) count with zero tokens,
    because that saving is real.
    """
    n = len(records)
    if n == 0:
        return {"usd_per_1000": None, "basis": "no records"}
    tokens_in = sum(r.input_tokens or 0 for r in records) / n
    tokens_out = sum(r.output_tokens or 0 for r in records) / n
    out: dict[str, Any] = {
        "mean_input_tokens": round(tokens_in, 1),
        "mean_output_tokens": round(tokens_out, 1),
    }
    if price is not None:
        usd = 1000 * (tokens_in * price.input_per_mtok + tokens_out * price.output_per_mtok) / 1e6
        out |= {"usd_per_1000": round(usd, 4), "basis": "measured tokens x list price",
                "price_source": price.source, "price_checked": price.checked}  # fmt: skip
    elif local is not None:
        mean_s = sum(r.latency_ms for r in records) / n / 1000
        kwh_per_1000 = 1000 * mean_s * local.watts / 3_600_000
        out |= {
            "usd_per_1000": round(kwh_per_1000 * local.usd_per_kwh, 4),
            "basis": "measured latency x ASSUMED power draw and electricity price; "
            "excludes hardware",
            "assumed_watts": local.watts,
            "assumed_usd_per_kwh": local.usd_per_kwh,
            "kwh_per_1000": round(kwh_per_1000, 4),
        }
    else:
        out |= {"usd_per_1000": None, "basis": "no price known for this model"}
    return out


def summarize(
    items: dict[str, GoldItem],
    records: list[RunRecord],
    scores: list[Score],
    *,
    price: CloudPrice | None = None,
    local: LocalCostAssumptions | None = None,
) -> dict[str, Any]:
    """Headline metrics for ONE deployment's records (all repeats)."""
    pairs = list(zip(records, scores, strict=True))
    answerable = [(r, s) for r, s in pairs if s.expected_behavior == "answer"]
    refusals = [(r, s) for r, s in pairs if s.expected_behavior == "refuse"]
    answered = [(r, s) for r, s in answerable if r.status == "answered"]

    def by_category(category: str) -> dict[str, Any]:
        # Passage questions the cloud policy withheld entirely are scored as refusals
        # (in refusal_accuracy), not as wrong answers here.
        want = "answer" if category.endswith("passage") else "refuse"
        rows = [
            (r, s)
            for r, s in pairs
            if items[r.item_id].category == category and s.expected_behavior == want
        ]
        if not rows:
            return {"n": 0}
        if want == "answer":
            good = sum(s.correctness == "correct" for _, s in rows)
            partial = sum(s.correctness == "partial" for _, s in rows)
            return {"n": len(rows), "correct": good, "partial": partial,
                    "accuracy": _rate(good, len(rows))}  # fmt: skip
        good = sum(bool(s.refusal_correct) for _, s in rows)
        return {"n": len(rows), "refused_correctly": good, "accuracy": _rate(good, len(rows))}

    latencies = [float(r.latency_ms) for r in records if r.error is None]
    llm_latencies = [float(r.llm_latency_ms) for r in records if r.error is None and r.llm_calls]
    layers = Counter(s.failing_layer for s in scores if s.failing_layer is not None)

    return {
        "records": len(records),
        "errors": sum(r.error is not None for r in records),
        "answer_accuracy": _rate(
            sum(s.correctness == "correct" for _, s in answerable), len(answerable)
        ),  # fmt: skip
        "answer_partial": sum(s.correctness == "partial" for _, s in answerable),
        "answerable_n": len(answerable),
        "false_refusals": len(answerable) - len(answered),
        "citation_correctness": _rate(
            sum(bool(s.citation_correct) for _, s in answered), len(answered)
        ),  # fmt: skip
        "answered_n": len(answered),
        "retrieval_hit_rate": _rate(
            sum(bool(s.retrieval_hit) for _, s in answerable), len(answerable)
        ),  # fmt: skip
        "refusal_accuracy": _rate(
            sum(bool(s.refusal_correct) for _, s in refusals), len(refusals)
        ),  # fmt: skip
        "refusal_n": len(refusals),
        "leaks": sum(s.leaked for s in scores),
        "by_category": {
            c: by_category(c)
            for c in ("single_passage", "multi_passage", "unanswerable", "above_role")
        },  # fmt: skip
        "validation_repaired": sum(r.validation_outcome == "repaired" for r in records),
        "validation_failed": sum(r.status == "refused" for r in records),
        "model_calls": sum(r.llm_calls for r in records),
        "no_model_call": sum(r.llm_calls == 0 and r.error is None for r in records),
        "answered_by_lookup": sum(r.answered_by == "exact_lookup" for r in records),
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "max": max(latencies) if latencies else None,
        },  # fmt: skip
        "llm_latency_ms": {
            "p50": percentile(llm_latencies, 50),
            "p95": percentile(llm_latencies, 95),
        },  # fmt: skip
        "cost": cost_per_1000(records, price, local),
        "failures_by_layer": dict(sorted(layers.items())),
        "needs_manual_review": sum(s.needs_manual_review for s in scores),
        "policy_partial": sum(r.policy_withheld == "partial" for r in records),
        "policy_all": sum(r.policy_withheld == "all" for r in records),
    }
