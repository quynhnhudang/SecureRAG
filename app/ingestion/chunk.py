"""Split sections into overlapping chunks without breaking paragraphs or table rows.

Choices, and why:
* Size is measured in words, a rough proxy for tokens that is easy to reason about.
* Chunks never cross a section boundary, so a chunk's `section` metadata is always true.
* Whole units (paragraphs, table rows) are packed together; only a single unit longer than
  the chunk size is split by words. Splitting mid-row would separate a student ID from
  the rest of its record.
* Table header lines are repeated at the start of any chunk containing rows, so the model
  can tell which column is which. (Header words are not counted toward the size limit.)
* Overlap repeats the trailing units of the previous chunk, so a fact at a boundary is
  still retrievable with its neighbouring context.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.parse import Section, Unit


@dataclass(frozen=True)
class ChunkDraft:
    chunk_index: int
    section: str
    content: str


def _words(text: str) -> int:
    return len(text.split())


def _split_oversized(unit: Unit, size: int, overlap: int) -> list[Unit]:
    """Break a single unit longer than `size` words into overlapping word windows."""
    words = unit.text.split()
    if len(words) <= size:
        return [unit]
    step = size - overlap
    return [
        Unit(" ".join(words[start : start + size]), unit.table_header)
        for start in range(0, len(words) - overlap, step)
    ]


def _render(units: list[Unit]) -> str:
    """Join units; insert a table's header before the first of its rows in this chunk."""
    out = ""
    prev: Unit | None = None
    for unit in units:
        continues_table = (
            prev is not None
            and unit.table_header is not None
            and prev.table_header == unit.table_header
        )
        if continues_table:
            out += "\n" + unit.text
        else:
            block = f"{unit.table_header}\n{unit.text}" if unit.table_header else unit.text
            out += ("\n\n" if out else "") + block
        prev = unit
    return out


def chunk_section(section: Section, size: int, overlap: int) -> list[str]:
    """Return the chunk texts for one section."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    pieces = [p for u in section.units for p in _split_oversized(u, size, overlap)]

    chunks: list[str] = []
    current: list[Unit] = []
    current_words = 0
    for unit in pieces:
        n = _words(unit.text)
        if current and current_words + n > size:
            chunks.append(_render(current))
            # Carry trailing units (up to `overlap` words) into the next chunk.
            carry: list[Unit] = []
            carried = 0
            for prev in reversed(current):
                if carried + _words(prev.text) > overlap:
                    break
                carry.insert(0, prev)
                carried += _words(prev.text)
            current, current_words = carry, carried
            if current_words + n > size:  # carry + next unit can't fit: drop the carry
                current, current_words = [], 0
        current.append(unit)
        current_words += n
    if current:
        chunks.append(_render(current))
    return chunks


def chunk_document(sections: list[Section], size: int, overlap: int) -> list[ChunkDraft]:
    """Chunk every section; chunk_index is sequential across the whole document."""
    drafts: list[ChunkDraft] = []
    for section in sections:
        for text in chunk_section(section, size, overlap):
            drafts.append(ChunkDraft(len(drafts), section.name, text))
    return drafts
