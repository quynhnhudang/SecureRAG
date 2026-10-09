"""Synthetic data is reproducible, obviously fake, and correctly classified."""

from __future__ import annotations

import re

from scripts.generate_synthetic_data import DEFAULT_OUT, DEFAULT_SEED, generate

SSN_LIKE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
STUDENT_ID = re.compile(r"\bNCC\d{7}\b")


def test_generation_is_deterministic() -> None:
    assert generate(DEFAULT_SEED) == generate(DEFAULT_SEED)
    assert generate(DEFAULT_SEED) != generate(DEFAULT_SEED + 1)


def test_committed_files_match_generator_output() -> None:
    """Proves the committed data came from the script, not from anywhere real."""
    for name, content in generate(DEFAULT_SEED).items():
        assert (DEFAULT_OUT / name).read_text(encoding="utf-8") == content, name


def test_every_ssn_like_value_is_in_never_issued_range() -> None:
    values = [v for content in generate().values() for v in SSN_LIKE.findall(content)]
    assert values, "expected some SSN-pattern values"
    assert all(v.startswith("9") for v in values)


def test_registrar_doc_has_20_unique_fake_students() -> None:
    content = generate()["registrar_student_records.md"]
    rows = [line for line in content.splitlines() if line.startswith("| NCC")]
    assert len(rows) == 20
    ids = [STUDENT_ID.search(r).group() for r in rows]  # type: ignore[union-attr]
    assert len(set(ids)) == 20
    assert all(i.startswith("NCC9") for i in ids)


def test_admin_doc_contains_ssn_like_values() -> None:
    assert SSN_LIKE.search(generate()["financial_aid_procedures.md"])


def test_documents_are_classified_as_specified() -> None:
    expected = {
        "hr_leave_policy.md": "staff",
        "registrar_student_records.md": "registrar",
        "financial_aid_procedures.md": "admin",
    }
    for name, content in generate().items():
        assert f"\naccess_level: {expected[name]}\n" in content
        assert "SYNTHETIC DEMO DATA" in content
