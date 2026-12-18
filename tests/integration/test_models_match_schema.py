"""The ORM models and the SQL migrations describe the same columns."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, inspect

from app.models import AuditLog, Chunk, Document, EmailDraft, User

pytestmark = pytest.mark.db


@pytest.mark.parametrize("model", [Document, Chunk, User, AuditLog, EmailDraft])
def test_orm_columns_match_database(db_engine: Engine, model: type) -> None:
    table = model.__table__  # type: ignore[attr-defined]
    db_columns = {c["name"] for c in inspect(db_engine).get_columns(table.name)}
    assert {c.name for c in table.columns} == db_columns
