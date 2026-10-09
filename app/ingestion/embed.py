"""Embedding providers behind one small interface.

* OllamaEmbedder: real semantic embeddings from a local model (default nomic-embed-text).
  Text never leaves the machine, which matters for restricted documents.
* HashingEmbedder: a deterministic, model-free *lexical* embedder (feature hashing of
  words). It is NOT semantic: "withdraw" and "drop out" share nothing. It exists so the
  unit/security tests and CI run without downloading a model, and so retrieval behaviour
  in tests is reproducible. Never use it to judge answer quality.

Queries and documents have separate methods because some models (nomic-embed-text) are
trained with different task prefixes for each side.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from app.config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its may my "
    "of on or per that the their them there this to was what when where which who will "
    "with you your".split()
)


class Embedder(Protocol):
    """Anything that can turn text into fixed-length vectors."""

    @property
    def name(self) -> str:
        """Identifier stored with each chunk, so vectors from different models never mix."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class EmbeddingError(RuntimeError):
    pass


def _check_dims(vectors: list[list[float]], dim: int, name: str) -> list[list[float]]:
    for v in vectors:
        if len(v) != dim:
            raise EmbeddingError(f"{name} returned {len(v)} dims; EMBEDDING_DIM is {dim}")
    return vectors


class HashingEmbedder:
    """Deterministic bag-of-words vectors via signed feature hashing (see module doc)."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    @property
    def name(self) -> str:
        return f"hashing-v1-{self.dim}"

    def _vector(self, text: str) -> list[float]:
        counts: dict[str, int] = {}
        for token in _TOKEN.findall(text.lower()):
            if token not in _STOPWORDS:
                counts[token] = counts.get(token, 0) + 1
        vec = [0.0] * self.dim
        for token, count in counts.items():
            # blake2b, not hash(): Python's hash() is randomised per process.
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            # Cosine similarity is undefined for a zero vector; use a fixed unit vector.
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class OllamaEmbedder:
    """Calls Ollama's /api/embed endpoint (batch input supported)."""

    def __init__(self, base_url: str, model: str, dim: int, timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.timeout_s = timeout_s
        # nomic-embed-text was trained with these task prefixes; other models ignore them.
        self._uses_prefixes = model.startswith("nomic-embed")

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        try:
            resp = httpx.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": inputs},
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Ollama embedding request failed: {exc}") from exc
        vectors = resp.json().get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(inputs):
            raise EmbeddingError("Ollama returned an unexpected embeddings payload")
        return _check_dims(vectors, self.dim, self.name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefix = "search_document: " if self._uses_prefixes else ""
        return self._embed([prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        prefix = "search_query: " if self._uses_prefixes else ""
        return self._embed([prefix + text])[0]


def make_embedder(settings: Settings) -> Embedder:
    """Build the embedder selected by EMBEDDING_PROVIDER."""
    if settings.embedding_provider == "hashing":
        return HashingEmbedder(settings.embedding_dim)
    return OllamaEmbedder(
        settings.ollama_base_url,
        settings.embedding_model,
        settings.embedding_dim,
        settings.embedding_timeout_s,
    )
