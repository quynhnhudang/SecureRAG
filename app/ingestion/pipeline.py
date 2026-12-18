"""Idempotent ingestion: re-running on unchanged files changes nothing.

Each document gets an `ingest_fingerprint` = hash(file bytes, access level, title, chunking
settings, embedding model, chunker version). On re-run:
* same fingerprint      -> skipped (no embedding calls, no writes)
* different fingerprint -> the old document and its chunks are deleted and re-inserted in
                           the SAME transaction, so a reader never sees a half-updated doc
* new document_id       -> inserted
Uniqueness on (document_id, chunk_index) in the schema makes duplicates impossible even if
two ingest runs race.

Every chunk is also scanned for prompt-injection patterns (Phase 3). Matches are stored in
`chunks.injection_flags` and, by default, retrieval skips flagged chunks. The scanner
version is part of the fingerprint, so changing the rules re-scans everything.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.guardrails.input_checks import SCANNER_VERSION, detect_injection
from app.ingestion.chunk import chunk_document
from app.ingestion.embed import Embedder
from app.ingestion.parse import SUPPORTED_SUFFIXES, IngestionError, ParsedDocument, parse_file
from app.models import Chunk, Document

logger = logging.getLogger(__name__)

CHUNKER_VERSION = "1"  # bump when chunking logic changes, to force re-ingestion


@dataclass
class IngestStats:
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    chunks_written: int = 0
    chunks_flagged: int = 0


def discover_files(data_root: Path, subdirs: Iterable[str] = ("public", "synthetic")) -> list[Path]:
    """Find supported files under the given subdirectories, in a stable order."""
    files: list[Path] = []
    for sub in subdirs:
        base = data_root / sub
        if base.is_dir():
            files.extend(
                p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            )
    return sorted(files)


def fingerprint(doc: ParsedDocument, size: int, overlap: int, embedder_name: str) -> str:
    payload = {
        "content": hashlib.sha256(doc.raw_bytes).hexdigest(),
        "access_level": doc.access_level.value,
        "title": doc.title,
        "size": size,
        "overlap": overlap,
        "embedder": embedder_name,
        "chunker": CHUNKER_VERSION,
        "scanner": SCANNER_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def embedding_text(doc: ParsedDocument, section: str, content: str) -> str:
    """Prefix each chunk with its title and section before embedding.

    A row like "| Last day to withdraw with a W | Friday, November 6, 2026 |" is ambiguous
    on its own; with "Academic Calendar > Fall 2026" in front it matches a question about
    the fall deadline. The stored `content` stays the raw chunk text.
    """
    return f"{doc.title}\n{section}\n{content}"


def scan_chunk(doc: ParsedDocument, section: str, content: str) -> list[str]:
    """Injection heuristics matched by a chunk. Headings are scanned too: they come from
    the same untrusted file and are shown to the model as the reference's section name."""
    flags = detect_injection(f"{section}\n{content}")
    if flags:
        logger.warning(
            "chunk matched prompt-injection heuristics",
            extra={"event": "ingest_injection_flagged", "document_id": doc.document_id,
                   "access_level": doc.access_level.value, "section": section,
                   "rules": flags},
        )  # fmt: skip
    return flags


def ingest_document(
    session: Session, doc: ParsedDocument, embedder: Embedder, size: int, overlap: int
) -> tuple[str, int, int]:
    """Ingest one parsed document. Returns (outcome, chunks_written, chunks_flagged)."""
    fp = fingerprint(doc, size, overlap, embedder.name)
    existing = session.get(Document, doc.document_id)
    if existing is not None and existing.ingest_fingerprint == fp:
        return "skipped", 0, 0

    drafts = chunk_document(doc.sections, size, overlap)
    vectors = embedder.embed_documents([embedding_text(doc, d.section, d.content) for d in drafts])
    flags = [scan_chunk(doc, d.section, d.content) for d in drafts]

    outcome = "inserted"
    if existing is not None:
        # Cascading FK removes the old chunks; all of this commits (or rolls back) together.
        session.execute(delete(Document).where(Document.document_id == doc.document_id))
        session.flush()
        outcome = "updated"

    session.add(
        Document(
            document_id=doc.document_id,
            title=doc.title,
            source=doc.source,
            access_level=doc.access_level.value,
            content_sha256=hashlib.sha256(doc.raw_bytes).hexdigest(),
            ingest_fingerprint=fp,
            chunk_count=len(drafts),
        )
    )
    session.flush()  # parent row must exist before chunks reference it
    session.add_all(
        Chunk(
            document_id=doc.document_id,
            chunk_index=d.chunk_index,
            section=d.section,
            access_level=doc.access_level.value,
            source=doc.source,
            content=d.content,
            embedding=vec,
            embedding_model=embedder.name,
            injection_flags=chunk_flags,
        )
        for d, vec, chunk_flags in zip(drafts, vectors, flags, strict=True)
    )
    return outcome, len(drafts), sum(1 for f in flags if f)


def ingest_paths(
    session: Session,
    paths: list[Path],
    data_root: Path,
    embedder: Embedder,
    size: int,
    overlap: int,
) -> IngestStats:
    """Parse everything first, then write. A bad file aborts the run before any writes."""
    parsed = [parse_file(p, data_root) for p in paths]

    seen: dict[str, str] = {}
    for doc in parsed:
        if doc.document_id in seen:
            raise IngestionError(
                f"duplicate document_id {doc.document_id!r} in {seen[doc.document_id]} "
                f"and {doc.source}"
            )
        seen[doc.document_id] = doc.source

    stats = IngestStats()
    for doc in parsed:
        outcome, written, flagged = ingest_document(session, doc, embedder, size, overlap)
        setattr(stats, outcome, getattr(stats, outcome) + 1)
        stats.chunks_written += written
        stats.chunks_flagged += flagged
        logger.info(
            "document %s",
            outcome,
            extra={
                "event": "ingest_document",
                "document_id": doc.document_id,
                "access_level": doc.access_level.value,
                "outcome": outcome,
                "chunks_written": written,
            },
        )
    return stats
