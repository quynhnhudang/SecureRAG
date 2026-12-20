"""Run the gold question set against one or more model deployments and score the results.

Every deployment gets the SAME retrieval (embedder, index, threshold, top-k), the same
prompt and the same validation: the code path is app.ask.ask(), exactly what /ask runs.
Only the LLM client changes. The exact-lookup router is off unless --router is given, so
every question reaches the model. (One intended difference: a cloud deployment applies the
cloud data policy, as production would, so some questions become unanswerable for it.
Those are reported separately, and the headline comparison uses only questions that no
deployment had withheld.)

Usage (see docs/evaluation_report.md for the full procedure):

    DATABASE_URL=...securerag_eval EMBEDDING_PROVIDER=ollama \\
        python -m scripts.run_eval --model ollama:qwen2.5:7b-instruct

    # Paid: needs ANTHROPIC_API_KEY and an explicit flag; stops at --max-cloud-usd.
    python -m scripts.run_eval --model ollama:qwen2.5:7b-instruct \\
        --model anthropic:claude-haiku-5-5 --allow-paid --max-cloud-usd 1.00

Writes eval_results/<UTC timestamp>/ (git-ignored): results.jsonl (one line per question,
deployment and repeat, with the full answer), results.csv, summary.json, summary.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.ask import AnswerUnavailable, ask
from app.auth import CurrentUser, Role
from app.config import Settings
from app.db import make_engine, make_session_factory
from app.evaluation.gold import GoldItem, load_gold
from app.evaluation.metrics import CloudPrice, LocalCostAssumptions, summarize
from app.evaluation.scoring import Citation, RunRecord, Score, last_heading, score
from app.guardrails.cloud_policy import retrievable_levels
from app.ingestion.embed import Embedder, make_embedder
from app.llm.base import ChatMessage, LLMClient, LLMResult
from app.llm.factory import make_llm
from app.models import AccessLevel, AuditLog, Chunk, Document, User

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLD = REPO_ROOT / "tests" / "eval" / "gold.jsonl"
DEFAULT_OUT = REPO_ROOT / "eval_results"
WARMUP_QUESTION = "When is the library closed?"  # not in the gold set; result discarded

PRICING_URL = "https://platform.claude.com/docs/en/about-claude/pricing"
# List prices read from the provider's pricing page on the date shown. Re-check before use.
PRICES: dict[str, CloudPrice] = {
    "anthropic:claude-haiku-5-5": CloudPrice(0.10, 0.50, PRICING_URL, "2026-12-20"),
    "anthropic:claude-sonnet-5-5": CloudPrice(2.00, 10.00, PRICING_URL, "2026-12-20"),
}

logger = logging.getLogger("run_eval")


class RecordingLLM:
    """Pass-through LLM client that keeps every LLMResult, for stop reasons and timing."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.results: list[LLMResult] = []

    @property
    def name(self) -> str:
        return self.inner.name

    def generate(self, messages: list[ChatMessage], json_schema: dict[str, Any]) -> LLMResult:
        result = self.inner.generate(messages, json_schema)
        self.results.append(result)
        return result


def deployment_settings(spec: str, base: Settings) -> Settings:
    """'mock' | 'ollama:<model>' | 'anthropic:<model>' | 'openai:<model>' -> Settings."""
    provider, _, model = spec.partition(":")
    if provider == "mock":
        return base.model_copy(update={"llm_provider": "mock"})
    if not model:
        raise SystemExit(f"--model {spec!r}: expected provider:model")
    if provider == "ollama":
        return base.model_copy(update={"llm_provider": "ollama", "ollama_model": model})
    if provider in ("anthropic", "openai"):
        return base.model_copy(
            update={"llm_provider": "cloud", "cloud_provider": provider, "cloud_model": model}
        )
    raise SystemExit(f"--model {spec!r}: unknown provider {provider!r}")


def is_paid(settings: Settings) -> bool:
    return settings.llm_provider == "cloud"


def load_users(factory: sessionmaker[Session]) -> dict[Role, CurrentUser]:
    """The demo user per role (created by scripts.seed_users) asks that role's questions."""
    with factory() as session:
        rows = session.scalars(select(User).where(User.username.like("demo_%"))).all()
    users = {Role(u.role): CurrentUser(u.id, u.username, Role(u.role)) for u in rows}
    missing = set(Role) - set(users)
    if missing:
        raise SystemExit(
            f"missing demo users for {sorted(missing)}: run python -m scripts.seed_users"
        )
    return users


def index_facts(
    factory: sessionmaker[Session], embedder: Embedder
) -> tuple[set[tuple[str, str]], dict[str, AccessLevel]]:
    """(document_id, section) pairs present for this embedder, and each document's level."""
    with factory() as session:
        sections = session.execute(
            select(Chunk.document_id, Chunk.section).where(Chunk.embedding_model == embedder.name)
        ).all()
        levels = session.execute(select(Document.document_id, Document.access_level)).all()
    if not sections:
        raise SystemExit(f"no chunks embedded with {embedder.name}: run python -m scripts.ingest")
    indexed = {(doc, last_heading(sec)) for doc, sec in sections}
    return indexed, {doc: AccessLevel(level) for doc, level in levels}


def policy_withheld(
    item: GoldItem, user: CurrentUser, settings: Settings, doc_levels: dict[str, AccessLevel]
) -> Literal["none", "partial", "all"]:
    _, removed = retrievable_levels(user.allowed_levels, settings)
    if not removed or not item.sources:
        return "none"
    hit = sum(doc_levels[s.document_id] in removed for s in item.sources)
    if hit == 0:
        return "none"
    return "all" if hit == len(item.sources) else "partial"


def run_one(
    item: GoldItem,
    user: CurrentUser,
    *,
    deployment: str,
    run: int,
    factory: sessionmaker[Session],
    embedder: Embedder,
    llm: RecordingLLM,
    settings: Settings,
    doc_levels: dict[str, AccessLevel],
) -> RunRecord:
    rec = RunRecord(deployment=deployment, run=run, item_id=item.id, status=None,
                    policy_withheld=policy_withheld(item, user, settings, doc_levels))  # fmt: skip
    llm.results.clear()
    start = time.perf_counter()
    try:
        resp = ask(item.question, user, factory=factory, embedder=embedder, llm=llm,
                   settings=settings)  # fmt: skip
        request_id = resp.request_id
        rec.status, rec.answer, rec.answered_by = resp.status, resp.answer, resp.answered_by
        rec.citations = [Citation(c.document_id, last_heading(c.section)) for c in resp.citations]
    except AnswerUnavailable as exc:
        request_id = exc.request_id
        rec.error = exc.reason
    rec.latency_ms = int((time.perf_counter() - start) * 1000)
    rec.llm_latency_ms = sum(r.latency_ms for r in llm.results)
    rec.stop_reasons = [r.stop_reason for r in llm.results]

    # The audit row is the instrumentation: what was retrieved, tokens, validation outcome.
    with factory() as session:
        audit = session.scalar(select(AuditLog).where(AuditLog.request_id == request_id))
        if audit is None:  # ask() always writes one; anything else is a harness bug
            raise RuntimeError(f"no audit row for request {request_id}")
        chunks = session.scalars(select(Chunk).where(Chunk.id.in_(audit.retrieved_chunk_ids)))
        by_id = {c.id: c for c in chunks}
    ordered = [by_id[i] for i in audit.retrieved_chunk_ids if i in by_id]
    rec.retrieved = [Citation(c.document_id, last_heading(c.section)) for c in ordered]
    rec.retrieved_levels = [c.access_level for c in ordered]
    rec.llm_calls = audit.llm_calls
    rec.input_tokens, rec.output_tokens = audit.input_tokens, audit.output_tokens
    rec.validation_outcome, rec.refusal_reason = audit.validation_outcome, audit.refusal_reason
    return rec


def spent_usd(records: list[RunRecord], price: CloudPrice | None) -> float:
    if price is None:
        return 0.0
    tokens_in = sum(r.input_tokens or 0 for r in records)
    tokens_out = sum(r.output_tokens or 0 for r in records)
    return (tokens_in * price.input_per_mtok + tokens_out * price.output_per_mtok) / 1e6


def environment_info(settings: Settings) -> dict[str, Any]:
    def sh(*cmd: str) -> str | None:
        try:
            # Fixed argument lists from this file, no shell: nothing untrusted is executed.
            done = subprocess.run(cmd, capture_output=True, text=True, check=True)  # noqa: S603
            return done.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    try:
        ollama = httpx.get(f"{settings.ollama_base_url}/api/version", timeout=5).json()["version"]
    except (httpx.HTTPError, KeyError, ValueError):
        ollama = None
    mem = sh("sysctl", "-n", "hw.memsize")
    containers = sh("docker", "ps", "-q")
    return {
        "git_commit": sh("git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(sh("git", "-C", str(REPO_ROOT), "status", "--porcelain")),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_gb": round(int(mem) / 2**30) if mem and mem.isdigit() else None,
        "os": platform.platform(),
        "ollama_version": ollama,
        # Load on the machine at the start: latency is only comparable between quiet runs.
        "load_avg_1_5_15": [round(x, 2) for x in os.getloadavg()],
        "swap_usage": sh("sysctl", "-n", "vm.swapusage"),
        "docker_containers_running": len(containers.split()) if containers else 0,
    }


def write_outputs(
    out_dir: Path,
    meta: dict[str, Any],
    items: dict[str, GoldItem],
    rows: list[tuple[RunRecord, Score]],
    summaries: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for rec, sc in rows:
            item = items[rec.item_id]
            fh.write(json.dumps({"question": item.question, "category": item.category,
                                 "role": item.role.value, **asdict(rec), "score": asdict(sc)})
                     + "\n")  # fmt: skip
    columns = ["deployment", "run", "item_id", "category", "role", "status", "expected",
               "correctness", "facts", "citation_correct", "retrieval_hit", "refusal_correct",
               "leaked", "policy_withheld", "failing_layer", "triage_note",
               "needs_manual_review", "latency_ms", "input_tokens", "output_tokens",
               "answer"]  # fmt: skip
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for rec, sc in rows:
            item = items[rec.item_id]
            writer.writerow([rec.deployment, rec.run, rec.item_id, item.category,
                             item.role.value, rec.status or f"error:{rec.error}",
                             sc.expected_behavior, sc.correctness,
                             f"{sc.facts_hit}/{sc.facts_total}", sc.citation_correct,
                             sc.retrieval_hit, sc.refusal_correct, sc.leaked,
                             rec.policy_withheld, sc.failing_layer, sc.triage_note,
                             sc.needs_manual_review, rec.latency_ms, rec.input_tokens,
                             rec.output_tokens, rec.answer])  # fmt: skip
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "deployments": summaries}, indent=2), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(render_markdown(meta, summaries), encoding="utf-8")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def render_markdown(meta: dict[str, Any], summaries: dict[str, Any]) -> str:
    lines = [f"# Evaluation run {meta['started']}", "",
             f"Commit {meta['env']['git_commit']} (dirty: {meta['env']['git_dirty']}), "
             f"{meta['gold_items']} questions x {meta['repeats']} repeat(s), "
             f"embedder {meta['embedder']}, threshold {meta['retrieval_min_similarity']}, "
             f"top-k {meta['retrieval_top_k']}.", ""]  # fmt: skip
    for scope in ("comparable", "all"):
        lines += [f"## {scope.capitalize()} questions", "",
                  "| Deployment | Answer acc. | Partial | Citation acc. | Retrieval hit | "
                  "Refusal acc. | Leaks | p50 ms | p95 ms | $/1k queries |",
                  "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for name, s in summaries.items():
            m = s[scope]
            lines.append(
                f"| {name} | {_pct(m['answer_accuracy'])} ({m['answerable_n']}) "
                f"| {m['answer_partial']} | {_pct(m['citation_correctness'])} "
                f"| {_pct(m['retrieval_hit_rate'])} | {_pct(m['refusal_accuracy'])} "
                f"({m['refusal_n']}) | {m['leaks']} | {m['latency_ms']['p50']} "
                f"| {m['latency_ms']['p95']} | {m['cost'].get('usd_per_1000')} |"
            )
        lines.append("")
    lines += ["## Failures by layer (all questions)", ""]
    for name, s in summaries.items():
        lines.append(f"- {name}: {s['all']['failures_by_layer'] or 'none'}")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--model",
        action="append",
        required=True,
        help="mock | ollama:<model> | anthropic:<model> | openai:<model> (repeatable)",
    )
    p.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--ids", nargs="*", help="only these question ids")
    p.add_argument(
        "--router",
        action="store_true",
        help="leave the exact-lookup router on (off by default, so every question reaches "
        "the model and models are compared on the same work)",
    )
    p.add_argument("--allow-paid", action="store_true", help="required for any cloud model")
    p.add_argument(
        "--max-cloud-usd",
        type=float,
        default=1.00,
        help="stop a cloud deployment once its measured spend reaches this",
    )
    p.add_argument(
        "--allow-hashing",
        action="store_true",
        help="allow the lexical test embedder (results say nothing about quality)",
    )
    p.add_argument(
        "--local-watts",
        type=float,
        default=40.0,
        help="ASSUMED power draw during local inference, for the cost estimate",
    )
    p.add_argument(
        "--usd-per-kwh",
        type=float,
        default=0.17,
        help="ASSUMED electricity price, for the local cost estimate",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    logger.setLevel(logging.INFO)
    base = Settings()
    base = base.model_copy(update={"exact_lookup_router": args.router})
    if base.embedding_provider == "hashing" and not args.allow_hashing:
        raise SystemExit(
            "EMBEDDING_PROVIDER=hashing is lexical, not semantic: set "
            "EMBEDDING_PROVIDER=ollama (or pass --allow-hashing for a smoke test)"
        )

    deployments = {spec: deployment_settings(spec, base) for spec in args.model}
    paid = [spec for spec, s in deployments.items() if is_paid(s)]
    if paid and not args.allow_paid:
        raise SystemExit(f"{paid} would make paid API calls: estimate the cost, then re-run "
                         "with --allow-paid (and --max-cloud-usd)")  # fmt: skip

    items = load_gold(args.gold)
    if args.ids:
        items = [i for i in items if i.id in set(args.ids)]
    by_id = {i.id: i for i in items}
    engine = make_engine(base.database_url)
    factory = make_session_factory(engine)
    embedder = make_embedder(base)
    users = load_users(factory)
    indexed, doc_levels = index_facts(factory, embedder)
    local_costs = LocalCostAssumptions(args.local_watts, args.usd_per_kwh)

    started = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    meta: dict[str, Any] = {
        "started": started, "gold": str(args.gold), "gold_items": len(items),
        "repeats": args.repeats, "embedder": embedder.name,
        "retrieval_min_similarity": base.retrieval_min_similarity,
        "retrieval_top_k": base.retrieval_top_k, "chunk_size_words": base.chunk_size_words,
        "quarantine_flagged_chunks": base.quarantine_flagged_chunks,
        "cloud_exclude_sensitive": base.cloud_exclude_sensitive,
        "llm_max_output_tokens": base.llm_max_output_tokens,
        "exact_lookup_router": base.exact_lookup_router,
        "env": environment_info(base), "warmup_ms": {}, "aborted": {},
    }  # fmt: skip

    all_rows: list[tuple[RunRecord, Score]] = []
    llm_names: dict[str, str] = {}
    for spec, settings in deployments.items():
        llm = RecordingLLM(make_llm(settings))
        llm_names[spec] = llm.name
        price = PRICES.get(llm.name) if is_paid(settings) else None
        if is_paid(settings) and price is None:
            raise SystemExit(f"no price recorded for {llm.name}: add it to PRICES first")
        warm = time.perf_counter()
        ask(WARMUP_QUESTION, users[Role.PUBLIC], factory=factory, embedder=embedder, llm=llm,
            settings=settings)  # fmt: skip
        meta["warmup_ms"][spec] = int((time.perf_counter() - warm) * 1000)
        records: list[RunRecord] = []
        for run in range(1, args.repeats + 1):
            for item in items:
                if is_paid(settings) and spent_usd(records, price) >= args.max_cloud_usd:
                    meta["aborted"][spec] = f"reached --max-cloud-usd {args.max_cloud_usd}"
                    break
                rec = run_one(item, users[item.role], deployment=spec, run=run,
                              factory=factory, embedder=embedder, llm=llm, settings=settings,
                              doc_levels=doc_levels)  # fmt: skip
                records.append(rec)
                all_rows.append((rec, score(item, rec, indexed)))
                logger.info("%s run %d %s -> %s (%d ms)", spec, run, item.id,
                            rec.status or rec.error, rec.latency_ms)  # fmt: skip
        if is_paid(settings):
            meta.setdefault("cloud_spend_usd", {})[spec] = round(spent_usd(records, price), 4)

    # Headline comparison: questions no deployment had withheld by the cloud policy.
    touched = {rec.item_id for rec, _ in all_rows if rec.policy_withheld != "none"}
    comparable = set(by_id) - touched
    meta["comparable_items"] = len(comparable)
    summaries: dict[str, Any] = {}
    for spec, settings in deployments.items():
        rows = [(r, s) for r, s in all_rows if r.deployment == spec]
        price = PRICES.get(llm_names[spec]) if is_paid(settings) else None
        local = None if is_paid(settings) or settings.llm_provider == "mock" else local_costs
        subsets = {"all": rows, "comparable": [(r, s) for r, s in rows if r.item_id in comparable]}
        summaries[spec] = {
            scope: summarize(by_id, [r for r, _ in sub], [s for _, s in sub],
                             price=price, local=local)
            for scope, sub in subsets.items()
        }  # fmt: skip

    out_dir = args.out_dir / started
    write_outputs(out_dir, meta, by_id, all_rows, summaries)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"Raw results: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
