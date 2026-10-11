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
            "TRUNCATE audit_log, users, chunks, documents RESTART IDENTITY CASCADE"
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
