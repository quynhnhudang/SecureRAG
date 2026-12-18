"""Deterministic, model-free LLM clients for tests and demos.

* ExtractiveMockLLM: picks the reference sentence sharing the most words with the
  question and returns it as a correctly cited quote. It lets you run the whole /ask
  flow (auth, retrieval, validation, audit) on a laptop with no model installed.
  For the draft-email tool it picks an office by keyword and wraps the request in a
  template. It is NOT a language model and its output says nothing about real quality.
* ScriptedLLM: returns pre-written replies in order and records every call. Security
  tests use it to simulate a model that fabricates citations, leaks data or emits junk.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from app.llm.base import ChatMessage, LLMError, LLMResult

_REF = re.compile(
    r'<(ref-[0-9a-f]+) document_id="([^"]*)" chunk_index="(\d+)"[^>]*>\n(.*?)\n</\1>', re.S
)
_WORD = re.compile(r"[a-z0-9]+")
_REQUEST = re.compile(r"<(request-[0-9a-f]+)>\n(.*)\n</\1>", re.S)
# Keyword -> office code for the draft tool (codes match app/tools/email_draft.Office).
_OFFICE_KEYWORDS: list[tuple[str, frozenset[str]]] = [
    ("financial_aid", frozenset("aid fafsa scholarship grant loan verification".split())),
    ("human_resources", frozenset("leave payroll benefits hr employee sick".split())),
    ("business_office", frozenset("tuition fee fees payment refund bill billing".split())),
    ("registrar", frozenset("transcript grade grades enroll enrollment registrar record".split())),
]
_STOP = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it of on or "
    "the to was what when where which who will with you your my".split()
)


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


def _units(content: str) -> list[str]:
    """Candidate quotes: table rows and sentences."""
    units: list[str] = []
    for line in content.splitlines():
        line = line.strip()
        if not line or set(line) <= set("|-: "):
            continue
        if line.startswith("|"):
            units.append(line)
        else:
            units.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip())
    return units


class ExtractiveMockLLM:
    name = "mock:extractive"

    def generate(self, messages: list[ChatMessage], json_schema: dict[str, Any]) -> LLMResult:
        prompt = next(m.content for m in messages if m.role == "user")
        if "recipient_office" in json_schema.get("properties", {}):
            return LLMResult(self._draft(prompt), self.name, None, None, latency_ms=0)
        question = prompt.rsplit("Question:", 1)[-1]
        q_words = _words(question)

        best: tuple[int, str, int, str] | None = None
        for _, doc_id, idx, content in _REF.findall(prompt):
            for unit in _units(content):
                score = len(q_words & _words(unit))
                if score and (best is None or score > best[0]):
                    best = (score, doc_id, int(idx), unit)

        if best is None:
            reply: dict[str, Any] = {
                "answer": "The documents do not cover this.",
                "citations": [],
                "insufficient_evidence": True,
            }
        else:
            _, doc_id, idx, unit = best
            reply = {
                "answer": f"According to the documents: {unit}",
                "citations": [{"document_id": doc_id, "chunk_index": idx, "quote": unit}],
                "insufficient_evidence": False,
            }
        return LLMResult(json.dumps(reply), self.name, None, None, latency_ms=0)

    @staticmethod
    def _draft(prompt: str) -> str:
        match = _REQUEST.search(prompt)
        request = match.group(2).strip() if match else prompt.strip()
        words = _words(request)
        office = next((code for code, keys in _OFFICE_KEYWORDS if words & keys), "dean_of_students")
        return json.dumps({
            "recipient_office": office,
            "subject": f"Question for the {office.replace('_', ' ')} office",
            "body": f"Hello,\n\n{request}\n\nThank you.",
        })  # fmt: skip


Reply = str | Callable[[list[ChatMessage]], str] | LLMError


class ScriptedLLM:
    """Returns `replies` in order. An LLMError in the list is raised instead of returned."""

    def __init__(self, replies: list[Reply], name: str = "mock:scripted") -> None:
        self._replies = list(replies)
        self._name = name
        self.calls: list[list[ChatMessage]] = []

    @property
    def name(self) -> str:
        return self._name

    def generate(self, messages: list[ChatMessage], json_schema: dict[str, Any]) -> LLMResult:
        self.calls.append(messages)
        if not self._replies:
            raise AssertionError("ScriptedLLM called more times than scripted")
        reply = self._replies.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        text = reply(messages) if callable(reply) else reply
        return LLMResult(text, self._name, input_tokens=100, output_tokens=20, latency_ms=1)
