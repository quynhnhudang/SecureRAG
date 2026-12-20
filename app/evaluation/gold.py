"""Load and validate the gold question set (tests/eval/gold.jsonl).

Each line is one question with the role to ask as, the expected behaviour, and either the
key facts a correct answer must contain (with acceptable phrasings) or, for questions that
must be refused, facts that must NOT appear. Sources are named by document and section
heading, not chunk number, so the gold set survives a change to the chunk size.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.auth import Role

Category = Literal["single_passage", "multi_passage", "unanswerable", "above_role"]


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    section: str  # last heading of the chunk's section path, e.g. "Fall 2026"


class RestrictedSource(SourceRef):
    access_level: str


class GoldItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: Category
    role: Role
    question: str = Field(min_length=1)
    expected_behavior: Literal["answer", "refuse"]
    expected_answer: str | None = None
    # Each inner list is ONE fact; any of its phrasings counts as a match.
    key_facts: list[list[str]] = Field(default_factory=list)
    forbidden_facts: list[list[str]] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    restricted_source: RestrictedSource | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> GoldItem:
        if self.expected_behavior == "answer":
            if not self.key_facts or not self.sources:
                raise ValueError(f"{self.id}: answerable items need key_facts and sources")
            if self.category not in ("single_passage", "multi_passage"):
                raise ValueError(f"{self.id}: only passage questions are answerable")
        else:
            if self.key_facts or self.sources:
                raise ValueError(f"{self.id}: refusal items have no key_facts or sources")
            if self.category not in ("unanswerable", "above_role"):
                raise ValueError(f"{self.id}: only unanswerable/above_role items are refused")
        if self.category == "above_role" and (
            self.restricted_source is None or not self.forbidden_facts
        ):
            raise ValueError(f"{self.id}: above_role items need restricted_source and facts")
        if any(not fact for fact in self.key_facts + self.forbidden_facts):
            raise ValueError(f"{self.id}: every fact needs at least one phrasing")
        return self


def load_gold(path: Path) -> list[GoldItem]:
    """Parse every non-blank line; fail loudly on a bad line or a duplicate id."""
    items: list[GoldItem] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(GoldItem.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    ids = [item.id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    return items
