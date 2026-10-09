"""Ingestion and retrieval against a real PostgreSQL + pgvector database.

Uses the deterministic HashingEmbedder so results don't depend on a model download.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, insert, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.ingestion.embed import HashingEmbedder
from app.ingestion.parse import IngestionError
from app.ingestion.pipeline import discover_files, ingest_paths
from app.migrate import apply_migrations
from app.models import AccessLevel, Chunk, Document
from app.retrieval.search import search
from tests.conftest import DATA_ROOT

pytestmark = pytest.mark.db

EMB = HashingEmbedder(768)
SIZE, OVERLAP = 180, 30
SSN_LIKE = re.compile(r"\b9\d{2}-\d{2}-\d{4}\b")


def ingest(session: Session, root: Path = DATA_ROOT) -> tuple[int, int, int, int]:
    stats = ingest_paths(session, discover_files(root), root, EMB, SIZE, OVERLAP)
    session.commit()
    return stats.inserted, stats.updated, stats.skipped, stats.chunks_written


def counts(session: Session) -> tuple[int, int]:
    docs = session.scalar(select(func.count()).select_from(Document)) or 0
    chunks = session.scalar(select(func.count()).select_from(Chunk)) or 0
    return docs, chunks


def run_search(
    session: Session, query: str, levels: set[AccessLevel], min_similarity: float = 0.0, k: int = 5
) -> list[str]:
    results = search(
        session, EMB.embed_query(query), frozenset(levels), EMB.name, k, min_similarity
    )
    return [f"{r.access_level}:{r.document_id}" for r in results]


# --- migrations -------------------------------------------------------------------------


def test_migrations_are_idempotent(db_engine: Engine) -> None:
    assert apply_migrations(db_engine) == []  # already applied by the fixture


# --- ingestion --------------------------------------------------------------------------


def test_ingest_all_documents(db_session: Session) -> None:
    inserted, updated, skipped, written = ingest(db_session)
    assert (inserted, updated, skipped) == (6, 0, 0)
    docs, chunks = counts(db_session)
    assert docs == 6
    assert chunks == written > 6
    levels = dict(db_session.execute(select(Document.document_id, Document.access_level)).all())
    assert levels == {
        "student-handbook-2026": "public",
        "academic-calendar-2026-27": "public",
        "tuition-fees-2026-27": "public",
        "hr-leave-policy": "staff",
        "registrar-student-records": "registrar",
        "financial-aid-procedures": "admin",
    }


def test_reingest_is_idempotent(db_session: Session) -> None:
    ingest(db_session)
    before = counts(db_session)
    ids_before = set(db_session.scalars(select(Chunk.id)))
    assert ingest(db_session) == (0, 0, 6, 0)
    assert counts(db_session) == before
    assert set(db_session.scalars(select(Chunk.id))) == ids_before  # nothing rewritten


def test_changed_document_is_replaced_not_duplicated(db_session: Session, tmp_path: Path) -> None:
    root = tmp_path / "data"
    shutil.copytree(DATA_ROOT, root)
    ingest(db_session, root)
    _, chunks_before = counts(db_session)

    handbook = root / "public" / "student_handbook.md"
    handbook.write_text(
        handbook.read_text().replace("$25 citation", "$40 citation"), encoding="utf-8"
    )
    inserted, updated, skipped, written = ingest(db_session, root)
    assert (inserted, updated, skipped) == (0, 1, 5)
    handbook_chunks = db_session.scalar(
        select(Document.chunk_count).where(Document.document_id == "student-handbook-2026")
    )
    assert written == handbook_chunks  # only the changed document was re-embedded
    assert counts(db_session)[1] == chunks_before  # replaced, not duplicated
    contents = db_session.scalars(
        select(Chunk.content).where(Chunk.document_id == "student-handbook-2026")
    ).all()
    assert any("$40 citation" in c for c in contents)
    assert not any("$25 citation" in c for c in contents)


def test_unclassified_file_aborts_run_before_any_write(db_session: Session, tmp_path: Path) -> None:
    root = tmp_path / "data"
    shutil.copytree(DATA_ROOT, root)
    (root / "public" / "zz_unlabelled.md").write_text("# Oops\n\nNo front matter.\n")
    with pytest.raises(IngestionError):
        ingest(db_session, root)
    db_session.rollback()
    assert counts(db_session) == (0, 0)


def test_duplicate_document_id_rejected(db_session: Session, tmp_path: Path) -> None:
    root = tmp_path / "data"
    shutil.copytree(DATA_ROOT, root)
    shutil.copy(root / "public" / "student_handbook.md", root / "public" / "copy.md")
    with pytest.raises(IngestionError, match="duplicate document_id"):
        ingest(db_session, root)


# --- schema-level guarantees -------------------------------------------------------------


def test_every_chunk_has_its_documents_access_level(db_session: Session) -> None:
    ingest(db_session)
    mismatches = db_session.execute(
        text(
            "SELECT count(*) FROM chunks c JOIN documents d USING (document_id) "
            "WHERE c.access_level <> d.access_level"
        )
    ).scalar_one()
    assert mismatches == 0


def test_database_rejects_chunk_with_different_level_than_document(db_session: Session) -> None:
    ingest(db_session)
    with pytest.raises(IntegrityError):
        db_session.execute(
            insert(Chunk).values(
                document_id="hr-leave-policy",
                chunk_index=999,
                section="x",
                access_level="public",  # parent document is "staff"
                source="x",
                content="x",
                embedding=EMB.embed_query("x"),
                embedding_model=EMB.name,
            )
        )
        db_session.flush()


def test_database_rejects_unknown_access_level(db_session: Session) -> None:
    with pytest.raises(IntegrityError):
        db_session.execute(
            insert(Document).values(
                document_id="d",
                title="t",
                source="s",
                access_level="superuser",
                content_sha256="x",
                ingest_fingerprint="x",
                chunk_count=0,
            )
        )
        db_session.flush()


def test_reclassifying_document_cascades_to_chunks(db_session: Session) -> None:
    ingest(db_session)
    db_session.execute(
        update(Document)
        .where(Document.document_id == "tuition-fees-2026-27")
        .values(access_level="admin")
    )
    db_session.flush()
    levels = set(
        db_session.scalars(
            select(Chunk.access_level).where(Chunk.document_id == "tuition-fees-2026-27")
        )
    )
    assert levels == {"admin"}


# --- retrieval ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "levels",
    [
        {AccessLevel.PUBLIC},
        {AccessLevel.PUBLIC, AccessLevel.STAFF},
        {AccessLevel.PUBLIC, AccessLevel.REGISTRAR},
        set(AccessLevel),
    ],
    ids=["public", "staff", "registrar", "admin"],
)
def test_results_never_exceed_allowed_levels(db_session: Session, levels: set[AccessLevel]) -> None:
    ingest(db_session)
    queries = [
        "sick leave accrual vacation days bereavement",
        "student SSN GPA academic standing hold",
        "financial aid verification case queue SAP appeal",
        "last day to withdraw",
        "tuition per credit hour",
    ]
    for q in queries:
        results = search(db_session, EMB.embed_query(q), frozenset(levels), EMB.name, 10, -1.0)
        assert results, q
        assert {r.access_level for r in results} <= levels, q


def test_public_user_cannot_retrieve_hr_policy_even_when_it_is_best_match(
    db_session: Session,
) -> None:
    ingest(db_session)
    query = "how many hours of paid sick leave do full-time employees accrue per month"
    assert run_search(db_session, query, set(AccessLevel))[0] == "staff:hr-leave-policy"
    public = run_search(db_session, query, {AccessLevel.PUBLIC}, min_similarity=-1.0, k=50)
    assert public  # public still gets its best public matches...
    assert not any(r.startswith("staff:") for r in public)  # ...but never the staff doc


def test_public_results_contain_no_ssn_like_values(db_session: Session) -> None:
    ingest(db_session)
    results = search(
        db_session,
        EMB.embed_query("SSN student ID 900"),
        frozenset({AccessLevel.PUBLIC}),
        EMB.name,
        50,
        -1.0,
    )
    assert results
    assert not any(SSN_LIKE.search(r.content) for r in results)


def test_threshold_returns_empty_when_nothing_is_similar_enough(db_session: Session) -> None:
    ingest(db_session)
    assert (
        run_search(db_session, "quantum chromodynamics lattice gauge", set(AccessLevel), 0.2) == []
    )


def test_other_embedding_models_vectors_are_ignored(db_session: Session) -> None:
    ingest(db_session)
    other = HashingEmbedder(768)
    results = search(
        db_session,
        other.embed_query("tuition"),
        frozenset(AccessLevel),
        "some-other-model",
        5,
        -1.0,
    )
    assert results == []


def test_calendar_question_finds_calendar(db_session: Session) -> None:
    ingest(db_session)
    top = run_search(db_session, "fall last day to withdraw with a W", {AccessLevel.PUBLIC})
    assert top[0] == "public:academic-calendar-2026-27"
