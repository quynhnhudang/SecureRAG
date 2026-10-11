"""Redaction patterns used for the audit log (and for model output in Phase 3)."""

from __future__ import annotations

from app.guardrails.redaction import redact


def test_ssn_and_student_id_redacted_and_counted() -> None:
    text, events = redact("Student NCC9092520 has SSN 900-26-7123 and 900 26 7124.", "query")
    assert "900-26-7123" not in text and "NCC9092520" not in text
    assert "[REDACTED-SSN]" in text and "[REDACTED-STUDENT-ID]" in text
    assert {"where": "query", "type": "ssn", "count": 2} in events
    assert {"where": "query", "type": "student_id", "count": 1} in events


def test_events_never_contain_the_value() -> None:
    _, events = redact("900-26-7123", "query")
    assert "900-26-7123" not in str(events)


def test_clean_text_unchanged() -> None:
    text = "When is the last day to withdraw? Tuition is $118 per credit hour."
    assert redact(text, "query") == (text, [])
