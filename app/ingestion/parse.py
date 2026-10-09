"""Turn a source file into a ParsedDocument: metadata plus a list of sections of text units.

Classification is explicit and fails closed: every file must declare its `access_level`
(front matter for .md/.txt, a `<file>.meta` sidecar for .pdf). A file with a missing or
misspelled label is rejected, never defaulted to "public". Defaulting would turn a
forgotten label into a data leak.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.models import AccessLevel

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}
ALLOWED_META_KEYS = {"document_id", "title", "access_level"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


class IngestionError(ValueError):
    """A file cannot be ingested safely (bad metadata, unsupported type, ...)."""


@dataclass(frozen=True)
class Unit:
    """Smallest piece of text the chunker will not split (unless it alone exceeds a chunk).

    A paragraph, or one table row. `table_header` holds the header + separator lines for
    table rows, so every chunk containing rows can repeat the column names.
    """

    text: str
    table_header: str | None = None


@dataclass
class Section:
    name: str
    units: list[Unit] = field(default_factory=list)


@dataclass
class ParsedDocument:
    document_id: str
    title: str
    access_level: AccessLevel
    source: str  # path relative to the data root, stored for citations
    raw_bytes: bytes
    sections: list[Section]


def parse_metadata_block(text: str, origin: str) -> dict[str, str]:
    """Parse simple `key: value` lines. Unknown keys are an error (catches typos)."""
    meta: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        key = key.strip()
        if not sep or key not in ALLOWED_META_KEYS:
            raise IngestionError(f"{origin}: unrecognised metadata line {line!r}")
        meta[key] = value.strip()
    return meta


def split_front_matter(text: str, origin: str) -> tuple[dict[str, str], str]:
    """Split `---` delimited front matter from the body. Missing front matter -> error."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise IngestionError(f"{origin}: missing front matter with access_level")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise IngestionError(f"{origin}: unterminated front matter") from None
    meta = parse_metadata_block("\n".join(lines[1:end]), origin)
    return meta, "\n".join(lines[end + 1 :])


def resolve_access_level(meta: dict[str, str], origin: str) -> AccessLevel:
    raw = meta.get("access_level", "").strip().lower()
    try:
        return AccessLevel(raw)
    except ValueError:
        allowed = ", ".join(level.value for level in AccessLevel)
        raise IngestionError(
            f"{origin}: access_level {raw!r} is missing or invalid (expected one of {allowed})"
        ) from None


def text_to_sections(body: str, default_section: str) -> list[Section]:
    """Group lines into sections by markdown heading, and into units within each section.

    Section names keep the heading path ("Academic Calendar > Fall 2026") so a chunk's
    metadata says where it came from even when the text alone is ambiguous.
    Hard-wrapped paragraph lines are joined with spaces so quotes can match across wraps.
    """
    sections: list[Section] = []
    heading_path: list[tuple[int, str]] = []
    current = Section(name=default_section)
    paragraph: list[str] = []
    table_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            current.units.append(Unit(" ".join(s.strip() for s in paragraph)))
            paragraph.clear()

    def flush_table() -> None:
        if not table_lines:
            return
        has_header = len(table_lines) >= 2 and _TABLE_SEPARATOR.match(table_lines[1].strip())
        header = "\n".join(table_lines[:2]) if has_header else None
        rows = table_lines[2:] if has_header else table_lines
        current.units.extend(Unit(row, table_header=header) for row in rows)
        table_lines.clear()

    for line in body.splitlines():
        stripped = line.strip()
        heading = _HEADING.match(stripped)
        if heading:
            flush_paragraph()
            flush_table()
            if current.units:
                sections.append(current)
            level = len(heading.group(1))
            heading_path = [(lvl, name) for lvl, name in heading_path if lvl < level]
            heading_path.append((level, heading.group(2)))
            current = Section(name=" > ".join(name for _, name in heading_path))
        elif stripped.startswith("|"):
            flush_paragraph()
            table_lines.append(stripped)
        elif not stripped:
            flush_paragraph()
            flush_table()
        else:
            flush_table()
            paragraph.append(stripped)
    flush_paragraph()
    flush_table()
    if current.units:
        sections.append(current)
    return sections


def _slug(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")


def _parse_text_file(path: Path, rel: str, raw: bytes) -> ParsedDocument:
    meta, body = split_front_matter(raw.decode("utf-8"), rel)
    level = resolve_access_level(meta, rel)
    title = meta.get("title") or path.stem
    return ParsedDocument(
        document_id=meta.get("document_id") or _slug(path),
        title=title,
        access_level=level,
        source=rel,
        raw_bytes=raw,
        sections=text_to_sections(body, default_section=title),
    )


def _parse_pdf(path: Path, rel: str, raw: bytes) -> ParsedDocument:
    from pypdf import PdfReader  # imported lazily: only needed for PDFs

    sidecar = path.with_name(path.name + ".meta")
    if not sidecar.exists():
        raise IngestionError(f"{rel}: PDFs need a sidecar {sidecar.name} with access_level")
    meta = parse_metadata_block(sidecar.read_text(encoding="utf-8"), sidecar.name)
    level = resolve_access_level(meta, rel)
    sections: list[Section] = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        sections.extend(text_to_sections(page.extract_text() or "", f"Page {page_no}"))
    # The sidecar is part of the classification, so changes to it must trigger re-ingest.
    return ParsedDocument(
        document_id=meta.get("document_id") or _slug(path),
        title=meta.get("title") or path.stem,
        access_level=level,
        source=rel,
        raw_bytes=raw + sidecar.read_bytes(),
        sections=sections,
    )


def parse_file(path: Path, data_root: Path) -> ParsedDocument:
    """Parse one supported file. Raises IngestionError for anything unsafe or unsupported."""
    rel = path.resolve().relative_to(data_root.resolve()).as_posix()
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IngestionError(f"{rel}: unsupported file type {suffix!r}")
    raw = path.read_bytes()
    if suffix == ".pdf":
        return _parse_pdf(path, rel, raw)
    return _parse_text_file(path, rel, raw)
