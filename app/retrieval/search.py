"""Vector similarity search with the authorization filter inside the same SQL query.

The core security property of the whole project lives here:

    SELECT ... FROM chunks
    WHERE access_level IN (:allowed...)        <- authorization
      AND embedding_model = :model
      AND cosine_distance(embedding, :q) <= :max_distance
    ORDER BY cosine_distance(embedding, :q)
    LIMIT :k

Because the filter is part of the query, rows the caller may not see are never read into
application memory, never ranked, and can never be passed to a model. Filtering *after*
retrieval ("fetch top 20, then drop restricted ones") would be weaker: restricted text
would be in process memory, one bug away from a prompt, and low-privilege users would get
fewer results whenever restricted chunks ranked highly.

There is no default for `allowed_levels`, and an empty set is an error: the caller must
always state what the user may see. That makes "forgot to filter" impossible rather than
merely unlikely.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from app.models import AccessLevel, Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: str
    chunk_index: int
    section: str
    source: str
    access_level: AccessLevel
    content: str
    similarity: float


def _validated_levels(allowed_levels: frozenset[AccessLevel]) -> list[str]:
    """Fail closed: no levels, or anything that isn't an AccessLevel, is a programming error."""
    if not allowed_levels:
        raise ValueError("allowed_levels must be non-empty; refusing an unfiltered search")
    for level in allowed_levels:
        if not isinstance(level, AccessLevel):
            raise TypeError(f"allowed_levels must contain AccessLevel values, got {level!r}")
    return sorted(level.value for level in allowed_levels)


def build_search_query(
    query_embedding: Sequence[float],
    allowed_levels: frozenset[AccessLevel],
    embedding_model: str,
    top_k: int,
    min_similarity: float,
) -> Select[tuple[int, str, int, str, str, str, str, float]]:
    """Build (but don't run) the filtered similarity query. Separate so tests can inspect it.

    Selects only the columns we return: fetching each 768-float embedding back into Python
    would waste bandwidth and memory for nothing.
    """
    levels = _validated_levels(allowed_levels)
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    distance = Chunk.embedding.cosine_distance(list(query_embedding))
    # cosine similarity = 1 - cosine distance; thresholding on distance keeps it in SQL.
    max_distance = 1.0 - min_similarity
    return (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.chunk_index,
            Chunk.section,
            Chunk.source,
            Chunk.access_level,
            Chunk.content,
            (1.0 - distance).label("similarity"),
        )
        .where(Chunk.access_level.in_(levels))
        .where(Chunk.embedding_model == embedding_model)
        .where(distance <= max_distance)
        .order_by(distance, Chunk.id)  # id breaks ties deterministically
        .limit(top_k)
    )


def search(
    session: Session,
    query_embedding: Sequence[float],
    allowed_levels: frozenset[AccessLevel],
    embedding_model: str,
    top_k: int,
    min_similarity: float,
) -> list[RetrievedChunk]:
    """Return up to top_k chunks the caller may see, best first. Empty list if none qualify."""
    stmt = build_search_query(
        query_embedding, allowed_levels, embedding_model, top_k, min_similarity
    )
    results: list[RetrievedChunk] = []
    for row in session.execute(stmt).all():
        level = AccessLevel(row.access_level)
        # Defense in depth: the SQL already guarantees this. If it ever fails, stop loudly.
        if level not in allowed_levels:
            raise RuntimeError(f"retrieval returned unauthorized chunk {row.id}")
        results.append(
            RetrievedChunk(
                chunk_id=row.id,
                document_id=row.document_id,
                chunk_index=row.chunk_index,
                section=row.section,
                source=row.source,
                access_level=level,
                content=row.content,
                similarity=float(row.similarity),
            )
        )
    return results
