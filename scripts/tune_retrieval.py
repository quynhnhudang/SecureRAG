"""Measure how RETRIEVAL_MIN_SIMILARITY trades recall against "don't call the model".

For each gold question (asked as its role, with the role's access filter), retrieve the
top-k chunks with NO threshold and record their cosine similarities. Then, for a sweep of
thresholds, report:

* answerable recall: share of answerable questions whose expected sections are ALL in the
  top-k and above the threshold (a miss here means a correct answer becomes impossible);
* gated: share of unanswerable / above-role questions where NOTHING clears the threshold,
  so the model is never called (cheaper, and no chance to hallucinate).

No model is called, so this is free. Caveat: tuning on the same 40 questions the
evaluation scores is optimistic; the chosen value keeps a safety margin for that reason.

    DATABASE_URL=...securerag_eval EMBEDDING_PROVIDER=ollama python -m scripts.tune_retrieval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TypedDict

from app.config import Settings
from app.db import make_engine, make_session_factory
from app.evaluation.gold import load_gold
from app.evaluation.scoring import last_heading
from app.ingestion.embed import make_embedder
from app.retrieval.search import search
from scripts.run_eval import DEFAULT_GOLD, load_users


class Row(TypedDict):
    id: str
    behavior: str
    top1: float | None
    weakest_expected: float | None
    expected_in_top_k: bool


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    p.add_argument("--json", type=Path, help="also write per-question similarities here")
    args = p.parse_args(argv)

    settings = Settings()
    if settings.embedding_provider == "hashing":
        raise SystemExit("tune with real embeddings: set EMBEDDING_PROVIDER=ollama")
    factory = make_session_factory(make_engine(settings.database_url))
    embedder = make_embedder(settings)
    users = load_users(factory)
    k = settings.retrieval_top_k

    rows: list[Row] = []
    for item in load_gold(args.gold):
        vector = embedder.embed_query(item.question)
        with factory() as session:
            hits = search(session, vector, users[item.role].allowed_levels, embedder.name, k, -1.0)
        found = [(h.document_id, last_heading(h.section), h.similarity) for h in hits]
        expected: list[float | None] = [
            max((sim for doc, sec, sim in found
                 if doc == s.document_id and sec == s.section), default=None)
            for s in item.sources
        ]  # fmt: skip
        known = [e for e in expected if e is not None]
        all_found = bool(known) and len(known) == len(expected)
        rows.append({"id": item.id, "behavior": item.expected_behavior,
                     "top1": found[0][2] if found else None,
                     # The weakest expected section decides whether ALL are retrieved.
                     "weakest_expected": min(known) if all_found else None,
                     "expected_in_top_k": None not in expected})  # fmt: skip

    answerable = [r for r in rows if r["behavior"] == "answer"]
    refusals = [r for r in rows if r["behavior"] == "refuse"]
    print(f"embedder {embedder.name}, top-k {k}, {len(answerable)} answerable, "
          f"{len(refusals)} refusal questions\n")  # fmt: skip
    print("| threshold | answerable recall | refusal questions gated (no model call) |")
    print("|---|---|---|")
    for step in range(30, 81, 5):
        t = step / 100
        recall = sum(r["weakest_expected"] is not None and r["weakest_expected"] >= t
                     for r in answerable)  # fmt: skip
        gated = sum(r["top1"] is None or r["top1"] < t for r in refusals)
        print(f"| {t:.2f} | {recall}/{len(answerable)} | {gated}/{len(refusals)} |")

    weakest = [r["weakest_expected"] for r in answerable if r["weakest_expected"] is not None]
    missing = [r["id"] for r in answerable if not r["expected_in_top_k"]]
    print(f"\nlowest similarity of a needed section: {min(weakest):.3f}" if weakest else "")
    print(f"answerable questions with a needed section outside the top-{k}: {missing or 'none'}")
    top_refusal = sorted((r["top1"], r["id"]) for r in refusals if r["top1"] is not None)
    print(f"refusal questions' best-match similarity (min..max): "
          f"{top_refusal[0][0]:.3f} ({top_refusal[0][1]}) .. "
          f"{top_refusal[-1][0]:.3f} ({top_refusal[-1][1]})")  # fmt: skip
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
