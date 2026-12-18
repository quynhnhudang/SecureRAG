"""The authorization filter is part of every retrieval query, for every combination of levels.

These tests inspect the compiled SQL rather than running it, so they need no database and
cannot be fooled by a lucky dataset: if someone removes the WHERE clause, they fail.
"""

from __future__ import annotations

from itertools import combinations

import pytest
from sqlalchemy.dialects import postgresql

from app.models import AccessLevel
from app.retrieval.search import build_search_query

ALL_LEVEL_SETS = [
    frozenset(combo)
    for r in range(1, len(AccessLevel) + 1)
    for combo in combinations(AccessLevel, r)
]
QUERY_VEC = [0.0] * 767 + [1.0]


def compiled(levels: frozenset[AccessLevel]) -> tuple[str, dict[str, object]]:
    stmt = build_search_query(QUERY_VEC, levels, "model-x", top_k=5, min_similarity=0.3)
    comp = stmt.compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    return str(comp), dict(comp.params)


def test_there_are_15_non_empty_level_sets() -> None:
    assert len(ALL_LEVEL_SETS) == 15


@pytest.mark.parametrize("levels", ALL_LEVEL_SETS, ids=lambda s: "+".join(sorted(s)))
def test_access_filter_present_with_exact_levels(levels: frozenset[AccessLevel]) -> None:
    sql, params = compiled(levels)
    where = sql.split("WHERE", 1)[1]
    assert "chunks.access_level IN" in where
    bound = [v for k, v in params.items() if k.startswith("access_level")]
    assert len(bound) == 1
    assert set(bound[0]) == {lvl.value for lvl in levels}  # type: ignore[call-overload]


@pytest.mark.parametrize("levels", ALL_LEVEL_SETS, ids=lambda s: "+".join(sorted(s)))
def test_filter_and_ranking_are_one_statement(levels: frozenset[AccessLevel]) -> None:
    """Filter, threshold, ordering and LIMIT are in one query: no post-retrieval filtering."""
    sql, params = compiled(levels)
    assert sql.count("SELECT") == 1
    where, rest = sql.split("WHERE", 1)[1].split("ORDER BY", 1)
    assert "chunks.embedding_model =" in where
    assert "<=>" in where  # similarity threshold applied in SQL
    assert "LIMIT" in rest
    assert params["embedding_model_1"] == "model-x"


def test_empty_level_set_is_refused() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        build_search_query(QUERY_VEC, frozenset(), "m", 5, 0.3)


def test_plain_strings_are_refused() -> None:
    """Only AccessLevel members are accepted, so a raw client string can't slip through."""
    with pytest.raises(TypeError):
        build_search_query(QUERY_VEC, frozenset({"public"}), "m", 5, 0.3)  # type: ignore[arg-type]


def test_top_k_must_be_positive() -> None:
    with pytest.raises(ValueError):
        build_search_query(QUERY_VEC, frozenset({AccessLevel.PUBLIC}), "m", 0, 0.3)


def test_quarantine_filter_is_on_by_default_and_inside_the_where_clause() -> None:
    sql, _ = compiled(frozenset({AccessLevel.PUBLIC}))
    where = sql.split("WHERE", 1)[1].split("ORDER BY", 1)[0]
    assert "cardinality(chunks.injection_flags) =" in where


def test_quarantine_filter_can_be_switched_off() -> None:
    stmt = build_search_query(
        QUERY_VEC, frozenset({AccessLevel.PUBLIC}), "m", 5, 0.3, exclude_flagged=False
    )
    sql = str(stmt.compile(dialect=postgresql.dialect()))  # type: ignore[no-untyped-call]
    assert "injection_flags" not in sql
