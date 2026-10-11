"""Validate model output before anything reaches the user.

Checks, in order:
1. The text parses as JSON and matches LLMAnswer exactly (no missing or extra keys).
2. If the model says it has an answer: the answer is non-empty and has >= 1 citation.
3. Every citation names a (document_id, chunk_index) that was retrieved FOR THIS REQUEST.
   A citation to anything else is fabricated, or points at a chunk the user may not see.
4. Every quote actually appears in the cited chunk (after normalising whitespace, case,
   curly quotes and table pipes, so harmless reformatting isn't punished).

What this does NOT prove: that the answer sentence is supported by its quotes. A model can
cite a real quote and still misstate it. That residual risk is measured in the Phase 4
evaluation (answer correctness), not eliminated here.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.retrieval.search import RetrievedChunk
from app.schemas import LLMAnswer

MIN_QUOTE_CHARS = 8  # stops trivially short "quotes" like "the" from passing as evidence
_TRANSLATE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                            "–": "-", "—": "-", "|": " "})  # fmt: skip
_EDGE = " \t\n\"'.,;:…"


@dataclass
class ValidationOutcome:
    answer: LLMAnswer | None
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.answer is not None and not self.errors


def normalize(text: str) -> str:
    """Canonical form for quote matching: NFKC, plain quotes/dashes, no pipes, 1 space, casefold."""
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    return re.sub(r"\s+", " ", text).strip().casefold()


def _clean_quote(quote: str) -> str:
    """Drop wrapping quote marks and ellipses models like to add around excerpts."""
    return normalize(quote.replace("...", " ")).strip(_EDGE)


def validate_answer(raw: str, retrieved: Sequence[RetrievedChunk]) -> ValidationOutcome:
    try:
        parsed = LLMAnswer.model_validate(json.loads(raw))
    except json.JSONDecodeError:
        return ValidationOutcome(None, ["output is not valid JSON"])
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'root'}: {e['msg']}" for e in exc.errors()
        )
        return ValidationOutcome(None, [f"output does not match the schema ({problems})"])

    if parsed.insufficient_evidence:
        # Nothing from the model is shown in this case (the caller uses a fixed message),
        # so its citations don't matter.
        return ValidationOutcome(parsed)

    errors: list[str] = []
    if not parsed.answer.strip():
        errors.append("answer is empty but insufficient_evidence is false")
    if not parsed.citations:
        errors.append("an answer must include at least one citation")

    by_key = {(c.document_id, c.chunk_index): c for c in retrieved}
    for i, citation in enumerate(parsed.citations):
        chunk = by_key.get((citation.document_id, citation.chunk_index))
        if chunk is None:
            errors.append(
                f"citation {i}: ({citation.document_id}, {citation.chunk_index}) "
                "is not one of the provided references"
            )
            continue
        quote = _clean_quote(citation.quote)
        if len(quote) < MIN_QUOTE_CHARS:
            errors.append(f"citation {i}: quote is too short to serve as evidence")
        elif quote not in normalize(chunk.content):
            errors.append(f"citation {i}: quote does not appear in the cited reference")

    return ValidationOutcome(parsed, errors)
