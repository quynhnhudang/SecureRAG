"""Settings validation and structured log output."""

from __future__ import annotations

import json
import logging

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.logging_config import JsonFormatter


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError):
        Settings(database_url="postgresql+psycopg://x", chunk_size_words=50, chunk_overlap_words=50)


def test_database_url_has_no_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello %s", ("x",), None)
    record.event = "ingest_document"
    record.chunks_written = 3
    line = json.loads(JsonFormatter().format(record))
    assert line["msg"] == "hello x"
    assert line["event"] == "ingest_document"
    assert line["chunks_written"] == 3
    assert line["level"] == "INFO"
