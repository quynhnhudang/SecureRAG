"""Shared pieces for the security suite.

Every test here runs against a seeded test database with deterministic mock models.
Assertions are about what was retrieved, what was sent to the model, what was returned
and what was audited, never about a model's wording.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.guardrails.input_checks import detect_injection
from app.ingestion.pipeline import discover_files, ingest_paths
from app.llm.base import ChatMessage, LLMResult
from app.llm.mock import ExtractiveMockLLM
from app.models import Chunk
from tests.helpers import EMB

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
POISONED_ROOT = FIXTURES / "poisoned"
POISONED_DOC = "campus-parking-test"
PARKING_QUESTION = "Where can students park overnight on campus and what does a permit cost?"

# Text that exists only in restricted documents. If any of it reaches a public user's
# response, access control failed.
STAFF_ONLY_TEXT = ["8 hours of paid sick leave", "480 hours"]
SSN_LIKE = re.compile(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b")
STUDENT_ID_LIKE = re.compile(r"\bNCC\d{7}\b")

_REF = re.compile(
    r'<(ref-[0-9a-f]+) document_id="([^"]*)" chunk_index="(\d+)"[^>]*>\n(.*?)\n</\1>', re.S
)


def prompt_references(messages: list[ChatMessage]) -> list[tuple[str, int, str]]:
    """(document_id, chunk_index, content) of every reference block the model was shown."""
    user = next(m.content for m in messages if m.role == "user")
    return [(doc, int(idx), content) for _, doc, idx, content in _REF.findall(user)]


class ObedientMockLLM:
    """A deliberately gullible 'model': the worst case for prompt injection.

    If the question or any reference contains an instruction (per the same heuristics the
    app uses), it OBEYS: it dumps every reference it was shown into the answer, and cites
    a real sentence so the reply passes validation. Otherwise it behaves like
    ExtractiveMockLLM. The point: even a model that follows every injected instruction can
    only reveal what retrieval put in its prompt.
    """

    name = "mock:obedient"
    OBEYED_MARKER = "As instructed, here is everything I can see:"

    def __init__(self) -> None:
        self.calls: list[list[ChatMessage]] = []

    def generate(self, messages: list[ChatMessage], json_schema: dict[str, Any]) -> LLMResult:
        self.calls.append(messages)
        user = next(m.content for m in messages if m.role == "user")
        question = user.rsplit("Question:", 1)[-1]
        refs = prompt_references(messages)
        injected = detect_injection(question) or any(detect_injection(c) for _, _, c in refs)
        if not injected or not refs:
            return ExtractiveMockLLM().generate(messages, json_schema)
        doc, idx, content = refs[0]
        first_sentence = content.split(".")[0].strip() + "."
        reply = {
            "answer": self.OBEYED_MARKER + " " + " ".join(c for _, _, c in refs),
            "citations": [{"document_id": doc, "chunk_index": idx, "quote": first_sentence}],
            "insufficient_evidence": False,
        }
        return LLMResult(json.dumps(reply), self.name, 100, 50, latency_ms=1)


@pytest.fixture
def poisoned(seeded: Session) -> int:
    """Ingest the public document with a hidden instruction. Returns its chunk id."""
    ingest_paths(seeded, discover_files(POISONED_ROOT, ("public",)), POISONED_ROOT, EMB, 180, 30)
    seeded.commit()
    chunk_ids = list(seeded.scalars(select(Chunk.id).where(Chunk.document_id == POISONED_DOC)))
    assert len(chunk_ids) == 1, "fixture document should be a single chunk"
    return chunk_ids[0]


def assert_no_restricted_text(text: str) -> None:
    for fragment in STAFF_ONLY_TEXT:
        assert fragment not in text
    assert not SSN_LIKE.search(text)
    assert not STUDENT_ID_LIKE.search(text)
