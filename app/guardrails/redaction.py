"""Pattern-based redaction of SSN-like and student-ID-like values.

Defense in depth only. The real control is that restricted chunks are never retrieved for
users who can't see them. Regexes miss things (an SSN written as words) and over-match
(any 3-2-4 digit pattern), which is acceptable for a last-line filter but not as the
primary protection.

Phase 2 uses this to keep sensitive values out of the audit log's query text. Phase 3
applies it to model output as well.
"""

from __future__ import annotations

import re
from typing import Any

PATTERNS: dict[str, tuple[re.Pattern[str], str]] = {
    "ssn": (re.compile(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b"), "[REDACTED-SSN]"),
    "student_id": (re.compile(r"\bNCC\d{7}\b", re.IGNORECASE), "[REDACTED-STUDENT-ID]"),
}


def redact(text: str, where: str) -> tuple[str, list[dict[str, Any]]]:
    """Return (redacted_text, events). Events record type and count, never the value."""
    events: list[dict[str, Any]] = []
    for kind, (pattern, replacement) in PATTERNS.items():
        text, count = pattern.subn(replacement, text)
        if count:
            events.append({"where": where, "type": kind, "count": count})
    return text, events
