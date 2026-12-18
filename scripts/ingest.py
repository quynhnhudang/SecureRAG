"""Ingest documents from data/ into PostgreSQL.

Usage:
    python -m scripts.ingest                    # data/public + data/synthetic
    python -m scripts.ingest --data-root data --subdir public

Safe to re-run: unchanged documents are skipped (see app/ingestion/pipeline.py).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sqlalchemy import func, select

from app.config import get_settings
from app.db import make_engine, make_session_factory, session_scope
from app.ingestion.embed import make_embedder
from app.ingestion.pipeline import discover_files, ingest_paths
from app.logging_config import configure_logging
from app.models import Chunk, Document

logger = logging.getLogger("scripts.ingest")
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--subdir", action="append", help="subdirectory to ingest (repeatable)")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    embedder = make_embedder(settings)
    files = discover_files(args.data_root, args.subdir or ("public", "synthetic"))
    factory = make_session_factory(make_engine(settings.database_url))

    with session_scope(factory) as session:
        stats = ingest_paths(
            session,
            files,
            args.data_root,
            embedder,
            settings.chunk_size_words,
            settings.chunk_overlap_words,
        )
    with session_scope(factory) as session:
        docs = session.scalar(select(func.count()).select_from(Document))
        chunks = session.scalar(select(func.count()).select_from(Chunk))

    logger.info(
        "ingestion complete",
        extra={
            "event": "ingest_complete",
            "files_seen": len(files),
            "inserted": stats.inserted,
            "updated": stats.updated,
            "skipped": stats.skipped,
            "chunks_written": stats.chunks_written,
            "chunks_flagged": stats.chunks_flagged,
            "total_documents": docs,
            "total_chunks": chunks,
            "embedder": embedder.name,
        },
    )


if __name__ == "__main__":
    main()
