"""Embedders: deterministic test embedder, and the Ollama client's request/response handling."""

from __future__ import annotations

import math
from typing import Any

import httpx
import pytest

from app.ingestion.embed import EmbeddingError, HashingEmbedder, OllamaEmbedder


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    emb = HashingEmbedder(dim=768)
    v1 = emb.embed_query("When is the last day to withdraw?")
    v2 = emb.embed_documents(["When is the last day to withdraw?"])[0]
    assert v1 == v2
    assert len(v1) == 768
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-9)


def test_hashing_embedder_ranks_word_overlap_higher() -> None:
    emb = HashingEmbedder()
    q = emb.embed_query("sick leave accrual hours")
    related = emb.embed_query("employees accrue 8 hours of paid sick leave")
    unrelated = emb.embed_query("parking permits cost sixty dollars")
    assert cosine(q, related) > cosine(q, unrelated)


def test_hashing_embedder_handles_text_with_no_tokens() -> None:
    v = HashingEmbedder().embed_query("?!")
    assert math.isclose(sum(x * x for x in v), 1.0)


class FakeResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._payload, self.status_code = payload, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError(
                "err", request=request, response=httpx.Response(self.status_code)
            )

    def json(self) -> dict[str, Any]:
        return self._payload


def test_ollama_embedder_uses_nomic_task_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[Any] = []

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> FakeResponse:
        sent.append(json)
        return FakeResponse({"embeddings": [[0.0, 1.0, 0.0]] * len(json["input"])})

    monkeypatch.setattr(httpx, "post", fake_post)
    emb = OllamaEmbedder("http://ollama:11434", "nomic-embed-text", dim=3)
    emb.embed_documents(["doc text"])
    emb.embed_query("question")
    assert sent[0]["input"] == ["search_document: doc text"]
    assert sent[1]["input"] == ["search_query: question"]
    assert emb.name == "ollama:nomic-embed-text"


def test_ollama_embedder_rejects_wrong_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx, "post", lambda url, json, timeout: FakeResponse({"embeddings": [[0.1, 0.2]]})
    )
    with pytest.raises(EmbeddingError, match="dims"):
        OllamaEmbedder("http://o", "bge-m3", dim=768).embed_query("q")


def test_ollama_embedder_wraps_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: FakeResponse({}, status=500))
    with pytest.raises(EmbeddingError, match="failed"):
        OllamaEmbedder("http://o", "nomic-embed-text", dim=3).embed_query("q")
