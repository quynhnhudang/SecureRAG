"""Parsing: classification must be explicit and fail closed."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.ingestion.parse import IngestionError, parse_file, text_to_sections
from app.models import AccessLevel


def write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_front_matter_sets_metadata(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "doc.md",
        "---\ndocument_id: my-doc\ntitle: My Doc\naccess_level: staff\n---\n# H\n\nBody text.\n",
    )
    doc = parse_file(path, tmp_path)
    assert doc.document_id == "my-doc"
    assert doc.title == "My Doc"
    assert doc.access_level is AccessLevel.STAFF
    assert doc.source == "doc.md"


@pytest.mark.parametrize(
    "content",
    [
        "# No front matter at all\n\ntext\n",
        "---\ntitle: Missing level\n---\ntext\n",
        "---\naccess_level: secret\n---\ntext\n",  # not a valid level
        "---\naccess_level:\n---\ntext\n",  # empty
        "---\nacess_level: public\n---\ntext\n",  # typo'd key must not be ignored
        "---\naccess_level: public\ntext without closing marker\n",
    ],
)
def test_missing_or_bad_classification_is_rejected(tmp_path: Path, content: str) -> None:
    path = write(tmp_path, "bad.md", content)
    with pytest.raises(IngestionError):
        parse_file(path, tmp_path)


def test_access_level_is_case_insensitive(tmp_path: Path) -> None:
    path = write(tmp_path, "d.txt", "---\naccess_level: Registrar\n---\nhello\n")
    assert parse_file(path, tmp_path).access_level is AccessLevel.REGISTRAR


def test_unsupported_suffix_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, "d.docx", "x")
    with pytest.raises(IngestionError, match="unsupported"):
        parse_file(path, tmp_path)


def test_sections_follow_heading_path() -> None:
    body = "# Calendar\n\nIntro.\n\n## Fall\n\nFall text.\n\n## Spring\n\nSpring text.\n"
    sections = text_to_sections(body, default_section="Doc")
    assert [s.name for s in sections] == ["Calendar", "Calendar > Fall", "Calendar > Spring"]


def test_text_before_first_heading_uses_default_section() -> None:
    sections = text_to_sections("Preamble.\n\n# A\n\nBody.\n", default_section="Title")
    assert sections[0].name == "Title"


def test_hard_wrapped_paragraph_joined() -> None:
    sections = text_to_sections("# S\n\nline one\nline two\n\nnext para\n", "D")
    assert [u.text for u in sections[0].units] == ["line one line two", "next para"]


def test_table_rows_are_units_with_header() -> None:
    body = "# T\n\n| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n"
    units = text_to_sections(body, "D")[0].units
    assert [u.text for u in units] == ["| 1 | 2 |", "| 3 | 4 |"]
    assert all(u.table_header == "| A | B |\n|---|---|" for u in units)


def _minimal_pdf(text_line: str) -> bytes:
    """Build a tiny valid one-page PDF by hand (no PDF-writing dependency needed)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text_line}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out


def test_pdf_requires_sidecar(tmp_path: Path) -> None:
    pdf = tmp_path / "policy.pdf"
    pdf.write_bytes(_minimal_pdf("Hello"))
    with pytest.raises(IngestionError, match="sidecar"):
        parse_file(pdf, tmp_path)


def test_pdf_with_sidecar_is_parsed_by_page(tmp_path: Path) -> None:
    pdf = tmp_path / "policy.pdf"
    pdf.write_bytes(_minimal_pdf("Library opens at nine"))
    (tmp_path / "policy.pdf.meta").write_text("access_level: public\ntitle: Policy\n")
    doc = parse_file(pdf, tmp_path)
    assert doc.access_level is AccessLevel.PUBLIC
    assert doc.sections[0].name == "Page 1"
    assert "Library opens at nine" in doc.sections[0].units[0].text
