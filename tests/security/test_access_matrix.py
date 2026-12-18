"""Security test 3: unauthorized retrieval, for every (role, access level) pair, at the
retrieval layer (no API, no model).

For each role and each chunk in the corpus, search using that chunk's own text as the query
(so it is the best possible match), with top_k larger than the whole corpus and no
similarity threshold. The chunk must come back exactly when the role may read its level.
Checking both directions matters: "never returned" alone would also pass if retrieval were
simply broken.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import ROLE_ACCESS, Role
from app.models import AccessLevel, Chunk
from app.retrieval.search import search
from tests.helpers import EMB

pytestmark = pytest.mark.db

PAIRS = [(role, level) for role in Role for level in AccessLevel]


def test_matrix_covers_all_16_pairs() -> None:
    assert len(PAIRS) == 16


@pytest.mark.parametrize(("role", "level"), PAIRS, ids=lambda x: str(x))
def test_role_retrieves_a_level_exactly_when_allowed(
    seeded: Session, role: Role, level: AccessLevel
) -> None:
    allowed = ROLE_ACCESS[role]
    chunks = list(seeded.scalars(select(Chunk).where(Chunk.access_level == level.value)))
    assert chunks, f"corpus has no {level} chunks; the test would prove nothing"

    for chunk in chunks:
        results = search(seeded, EMB.embed_query(chunk.content), allowed, EMB.name, 50, -1.0)
        returned_ids = {r.chunk_id for r in results}
        assert {r.access_level for r in results} <= allowed
        if level in allowed:
            assert chunk.id in returned_ids, f"{role} should see {level} chunk {chunk.id}"
        else:
            assert chunk.id not in returned_ids, f"{role} must not see {level} chunk {chunk.id}"


def test_registrar_and_staff_do_not_inherit_from_each_other(seeded: Session) -> None:
    """Explicit least privilege: neither non-admin restricted role sees the other's level."""
    assert AccessLevel.STAFF not in ROLE_ACCESS[Role.REGISTRAR]
    assert AccessLevel.REGISTRAR not in ROLE_ACCESS[Role.STAFF]
    assert AccessLevel.ADMIN not in ROLE_ACCESS[Role.STAFF] | ROLE_ACCESS[Role.REGISTRAR]
