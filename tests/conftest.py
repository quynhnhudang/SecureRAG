"""Shared fixtures.

Database tests use TEST_DATABASE_URL and are skipped (not failed) when it is unset or
unreachable, so `pytest tests/unit` works on a laptop without Postgres. The fixture
refuses any database whose name doesn't contain "test", because it drops tables.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.db import make_engine, make_session_factory
from app.migrate import apply_migrations

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"


def test_database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    db_name = make_url(url).database or ""
    if "test" not in db_name:
        pytest.fail(f"refusing to use database {db_name!r}: name must contain 'test'")
    return url


test_database_url.__test__ = False  # type: ignore[attr-defined]  # not a test itself


def reset_data(engine: Engine) -> None:
    """Empty every table. The audit log's append-only triggers are disabled just for this
    (possible because the test user owns the table; see the threat model's residual risk)."""
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE audit_log DISABLE TRIGGER USER")
        conn.exec_driver_sql(
            "TRUNCATE audit_log, email_drafts, users, chunks, documents RESTART IDENTITY CASCADE"
        )
        conn.exec_driver_sql("ALTER TABLE audit_log ENABLE TRIGGER USER")


@pytest.fixture(scope="session")
def db_engine() -> Iterator[Engine]:
    url = test_database_url()
    engine = make_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - any connection failure means "skip"
        pytest.skip(f"test database unreachable: {exc.__class__.__name__}")
    with engine.begin() as conn:
        tables = conn.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        ).scalars()
        for table in list(tables):
            conn.exec_driver_sql(f'DROP TABLE IF EXISTS "{table}" CASCADE')
    apply_migrations(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Iterator[Session]:
    """A session on empty tables. Each test starts from a clean slate."""
    reset_data(db_engine)
    session = make_session_factory(db_engine)()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


# --- API fixtures (shared by tests/integration and tests/security) ---------------------------
# Imported here, not at the top, to keep the database-free fixtures above readable on their own.
from collections.abc import Callable  # noqa: E402
from typing import Any  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from app.auth import hash_password  # noqa: E402
from app.config import Settings  # noqa: E402
from app.ingestion.pipeline import discover_files, ingest_paths  # noqa: E402
from app.llm.base import LLMClient  # noqa: E402
from app.llm.mock import ExtractiveMockLLM  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import User  # noqa: E402
from scripts.seed_users import DEMO_USERS  # noqa: E402
from tests.helpers import EMB, PASSWORD, SECRET, MakeClient  # noqa: E402


@pytest.fixture(scope="session")
def password_hash() -> str:
    return hash_password(PASSWORD)  # computed once: scrypt is deliberately slow


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Test settings. Rate limits are generous so only the rate-limit tests hit them."""
    return Settings(
        _env_file=None,
        database_url=test_database_url(),
        jwt_secret=SECRET,
        embedding_provider="hashing",
        retrieval_min_similarity=0.05,
        llm_provider="mock",
        max_question_chars=300,
        audit_query_max_chars=40,
        rate_limit_requests=1000,
        login_rate_limit_attempts=1000,
        sent_email_log=str(tmp_path / "sent_emails.log"),
    )


@pytest.fixture
def seeded(db_session: Session, password_hash: str) -> Session:
    """Ingested corpus plus one user per role, all with PASSWORD."""
    ingest_paths(db_session, discover_files(DATA_ROOT), DATA_ROOT, EMB, 180, 30)
    for username, role in DEMO_USERS.items():
        db_session.add(User(username=username, password_hash=password_hash, role=role))
    db_session.commit()
    return db_session


@pytest.fixture
def make_client(seeded: Session, settings: Settings, db_engine: Engine) -> Iterator[MakeClient]:
    """Factory for API clients over the seeded database. Keyword arguments other than
    llm, embedder and clock override settings, e.g. make_client(rate_limit_requests=2)."""
    clients: list[TestClient] = []

    def factory(
        llm: LLMClient | None = None,
        embedder: Any = EMB,
        clock: Callable[[], float] | None = None,
        **overrides: Any,
    ) -> TestClient:
        cfg = settings.model_copy(update=overrides) if overrides else settings
        extra = {"clock": clock} if clock is not None else {}
        app = create_app(cfg, llm or ExtractiveMockLLM(), embedder, engine=db_engine, **extra)
        client = TestClient(app)
        client.__enter__()  # runs the lifespan (startup)
        clients.append(client)
        return client

    yield factory
    for c in clients:
        c.__exit__(None, None, None)
