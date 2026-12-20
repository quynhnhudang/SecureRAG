"""Answer exact-lookup questions from table rows, without embeddings or a model.

"What is the last day to withdraw in fall 2026?" has exactly one right answer, sitting in
one row of the academic calendar table. A keyword match on that row is faster (no model
call), free, repeatable, and can't hallucinate. See docs/when_not_to_use_ai.md.

How it stays safe and conservative:
* Rows come from chunks the caller may read, chosen by the same access-level list (role,
  narrowed by the cloud policy) and the same quarantine rule as /ask retrieval.
* Only narrow, known question shapes are routed: a calendar event (with its term), a named
  fee, or tuition for a named residency. Questions with "and", "if", "would" or more than
  one question mark are left to RAG, because a lookup would answer only part of them.
* Exactly one row must match, and every year the question mentions must appear in that
  chunk; otherwise the question falls through to the normal RAG path.
* The answer quotes the row verbatim and cites its chunk, so it carries the same
  "quote exists in a chunk you can read" guarantee as a validated model answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import AccessLevel, Chunk

ROUTE_NAME = "exact_lookup"

# Shapes a single table row cannot answer completely.
_COMPOUND = re.compile(r"\b(and|if|would|why|compare|versus|vs)\b|\?.*\?", re.IGNORECASE)
_YEAR = re.compile(r"\b(20\d\d)\b")
_TERM = re.compile(r"\b(fall|spring|summer)\b(?:\s+(?:term|semester|session)?\s*(20\d\d))?",
                   re.IGNORECASE)  # fmt: skip

# (question pattern, table-row key pattern, needs a term?)
CALENDAR_EVENTS: list[tuple[re.Pattern[str], re.Pattern[str], bool]] = [
    (re.compile(r"\bwithdraw", re.I), re.compile(r"withdraw with a W", re.I), True),
    (re.compile(r"\b(classes|semester|term|session)\s+(begin|start)|first day of class", re.I),
     re.compile(r"^(classes begin|summer session begins)$", re.I), True),
    (re.compile(r"\b(add|drop)\b.*\b(add|drop|refund)\b", re.I),
     re.compile(r"add or drop", re.I), True),
    (re.compile(r"\bfinal exams?\b", re.I), re.compile(r"^final exams$", re.I), True),
    (re.compile(r"\bfinal grades\b", re.I), re.compile(r"final grades due", re.I), True),
    (re.compile(r"\bapply\b.*\bgraduat|\bgraduation application", re.I),
     re.compile(r"apply for \w+ graduation", re.I), True),
    (re.compile(r"\bsession\s+end|\bsummer\b.*\bend", re.I),
     re.compile(r"summer session ends", re.I), False),
    (re.compile(r"\bcommencement\b", re.I), re.compile(r"^commencement$", re.I), False),
    (re.compile(r"\bspring break\b", re.I), re.compile(r"^spring break", re.I), False),
    (re.compile(r"\bthanksgiving\b", re.I), re.compile(r"^thanksgiving", re.I), False),
    (re.compile(r"\blabor day\b", re.I), re.compile(r"^labor day", re.I), False),
    (re.compile(r"\b(mlk|martin luther king)\b", re.I),
     re.compile(r"^martin luther king", re.I), False),
]  # fmt: skip

FEES: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (re.compile(r"\btechnology fee\b", re.I), re.compile(r"^technology fee$", re.I)),
    (re.compile(r"\b(student )?activity fee\b", re.I), re.compile(r"^student activity fee$", re.I)),
    (re.compile(r"\blab fee\b", re.I), re.compile(r"^lab fee", re.I)),
    (re.compile(r"\bparking permit\b", re.I), re.compile(r"^parking permit$", re.I)),
    (re.compile(r"\blate (payment )?fee\b", re.I), re.compile(r"^late payment fee$", re.I)),
    (re.compile(r"\breturned (payment|check)\b", re.I), re.compile(r"^returned payment", re.I)),
    (re.compile(r"\btranscripts?\b", re.I), re.compile(r"^transcript", re.I)),
]  # fmt: skip
_COST_WORDS = re.compile(r"\b(how much|cost|price|fee|charge)\b", re.I)

RESIDENCY: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (re.compile(r"\bin[- ]district\b", re.I), re.compile(r"^in-district$", re.I)),
    (re.compile(r"\bout[- ]of[- ]district\b|\bin[- ]state\b", re.I),
     re.compile(r"^out-of-district", re.I)),
    (re.compile(r"\bout[- ]of[- ]state\b|\binternational\b", re.I),
     re.compile(r"^out-of-state", re.I)),
]  # fmt: skip


@dataclass(frozen=True)
class TableRow:
    chunk_id: int
    document_id: str
    chunk_index: int
    section: str  # full heading path, e.g. "Academic Calendar 2026-27 > Fall 2026"
    source: str
    access_level: AccessLevel
    key: str  # first cell
    value: str  # second cell
    line: str  # the row exactly as it appears in the chunk (the citation quote)
    chunk_text: str


@dataclass(frozen=True)
class LookupAnswer:
    answer: str
    row: TableRow


def parse_rows(chunk: Chunk) -> list[TableRow]:
    """Two-or-more-cell markdown table rows, minus each table's header and divider."""
    rows: list[TableRow] = []
    header_seen = False
    for raw in chunk.content.splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            header_seen = False  # a new table starts after any non-table line
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 2 or all(set(c) <= {"-", ":", " "} for c in cells):
            continue
        if not header_seen:
            header_seen = True
            continue
        rows.append(TableRow(chunk.id, chunk.document_id, chunk.chunk_index, chunk.section,
                             chunk.source, AccessLevel(chunk.access_level), cells[0], cells[1],
                             line, chunk.content))  # fmt: skip
    return rows


def _term_matches(question: str, section: str) -> bool | None:
    """True/False if the question names a term; None if it names none."""
    m = _TERM.search(question)
    if m is None:
        return None
    term, year = m.group(1).lower(), m.group(2)
    heading = section.rsplit(">", 1)[-1].strip().lower()
    return heading.startswith(term) and (year is None or year in heading)


def _years_covered(question: str, row: TableRow) -> bool:
    return all(year in row.chunk_text or year in row.section for year in _YEAR.findall(question))


def match(question: str, rows: Iterable[TableRow]) -> LookupAnswer | None:
    """The single row that answers `question`, or None (then RAG handles it)."""
    if _COMPOUND.search(question):
        return None
    rows = [r for r in rows if _years_covered(question, r)]
    candidates: list[tuple[TableRow, str]] = []

    for q_pat, key_pat, needs_term in CALENDAR_EVENTS:
        if not q_pat.search(question):
            continue
        for row in rows:
            if not key_pat.search(row.key):
                continue
            term_ok = _term_matches(question, row.section)
            if term_ok is False or (needs_term and term_ok is None):
                continue
            heading = row.section.rsplit(">", 1)[-1].strip()
            candidates.append((row, f"{row.key} ({heading}): {row.value}."))
        break  # first matching event shape decides; don't mix event types

    if not candidates and _COST_WORDS.search(question):
        for q_pat, key_pat in FEES:
            if q_pat.search(question):
                candidates += [(r, f"{r.key}: {r.value}.") for r in rows if key_pat.search(r.key)]
                break
    if not candidates and re.search(r"\btuition\b", question, re.I):
        for q_pat, key_pat in RESIDENCY:
            if q_pat.search(question):
                candidates += [(r, f"Tuition per credit hour, {r.key}: {r.value}.")
                               for r in rows if key_pat.search(r.key)]  # fmt: skip
                break

    if len(candidates) != 1:
        return None  # nothing, or ambiguous: let RAG (and the model) handle it
    row, answer = candidates[0]
    return LookupAnswer(answer=answer, row=row)


def lookup(
    session: Session,
    question: str,
    levels: frozenset[AccessLevel],
    embedding_model: str,
    *,
    exclude_flagged: bool = True,
) -> LookupAnswer | None:
    """Try to answer from table rows the caller may read. Same filters as retrieval."""
    if not levels or _COMPOUND.search(question):
        return None
    stmt = select(Chunk).where(
        Chunk.access_level.in_(sorted(lvl.value for lvl in levels)),
        Chunk.embedding_model == embedding_model,
        Chunk.content.contains("|"),
    )
    if exclude_flagged:
        stmt = stmt.where(func.cardinality(Chunk.injection_flags) == 0)
    rows = [row for chunk in session.scalars(stmt) for row in parse_rows(chunk)]
    return match(question, rows)
