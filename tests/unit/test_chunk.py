"""Chunking: size limits, overlap, and never breaking a table row or section."""

from __future__ import annotations

import pytest

from app.ingestion.chunk import chunk_document, chunk_section
from app.ingestion.parse import Section, Unit


def para(n_words: int, tag: str) -> Unit:
    return Unit(" ".join(f"{tag}{i}" for i in range(n_words)))


def test_small_section_is_one_chunk() -> None:
    section = Section("S", [Unit("alpha beta"), Unit("gamma")])
    assert chunk_section(section, size=50, overlap=5) == ["alpha beta\n\ngamma"]


def test_chunks_respect_size_and_overlap() -> None:
    units = [para(10, f"p{i}_") for i in range(10)]  # 100 words in 10-word paragraphs
    chunks = chunk_section(Section("S", units), size=30, overlap=10)
    for chunk in chunks:
        assert len(chunk.split()) <= 30
    # Overlap: each chunk after the first starts with the last paragraph of the previous one.
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.split("\n\n")[0] == prev.split("\n\n")[-1]
    # Nothing lost: every paragraph appears in some chunk.
    joined = "\n\n".join(chunks)
    assert all(u.text in joined for u in units)


def test_oversized_unit_is_split_by_words() -> None:
    chunks = chunk_section(Section("S", [para(70, "w")]), size=30, overlap=5)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 30 for c in chunks)
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]


def test_table_rows_never_split_and_header_repeated() -> None:
    header = "| ID | Name | SSN |\n|---|---|---|"
    rows = [Unit(f"| NCC900000{i} | Person {i} | 900-00-000{i} |", header) for i in range(8)]
    chunks = chunk_section(Section("Records", rows), size=20, overlap=0)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.startswith(header)  # every chunk knows the column names
        for line in chunk.splitlines()[2:]:
            assert line in {r.text for r in rows}  # each line is a complete row


def test_chunks_do_not_cross_sections_and_indexes_are_sequential() -> None:
    sections = [Section("A", [para(5, "a")]), Section("B", [para(5, "b")])]
    drafts = chunk_document(sections, size=100, overlap=10)
    assert [(d.chunk_index, d.section) for d in drafts] == [(0, "A"), (1, "B")]


def test_chunking_is_deterministic() -> None:
    units = [para(7, f"x{i}") for i in range(20)]
    a = chunk_section(Section("S", units), 25, 5)
    b = chunk_section(Section("S", units), 25, 5)
    assert a == b


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        chunk_section(Section("S", [Unit("x")]), size=10, overlap=10)
