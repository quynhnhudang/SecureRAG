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


@pytest.fixture(scope="session")
def db_engine() -> Iterator[Engine]:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    db_name = make_url(url).database or ""
    if "test" not in db_name:
        pytest.fail(f"refusing to use database {db_name!r}: name must contain 'test'")
    engine = make_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - any connection failure means "skip"
        pytest.skip(f"test database unreachable: {exc.__class__.__name__}")
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE IF EXISTS chunks, documents, schema_migrations CASCADE")
    apply_migrations(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Iterator[Session]:
    """A session on empty tables. Each test starts from a clean slate."""
    with db_engine.begin() as conn:
        conn.exec_driver_sql("TRUNCATE chunks, documents RESTART IDENTITY CASCADE")
    session = make_session_factory(db_engine)()
    try:
        yield session
    finally:
        session.rollback()
        session.close()
