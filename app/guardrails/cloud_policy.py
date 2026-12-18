"""Which access levels may be sent to a third-party (cloud) model.

Role access (app/auth.py, ROLE_ACCESS) answers "may this PERSON read this text?". This
module answers a different question: "may this text LEAVE OUR INFRASTRUCTURE?". An admin is
allowed to read the fake SSN records, but sending them to a cloud provider is a separate
data-handling decision (provider retention, logging, jurisdiction).

With CLOUD_EXCLUDE_SENSITIVE=true (the default) and LLM_PROVIDER=cloud, the levels below
are removed from the caller's allowed set BEFORE retrieval, so the restriction is part of
the SQL WHERE clause, exactly like role access. The trade-off: a registrar or admin using
the cloud model gets "insufficient evidence" for questions only their restricted documents
answer. They can use the local model (LLM_PROVIDER=ollama) for those.
"""

from __future__ import annotations

from app.config import Settings
from app.models import AccessLevel

# Reviewed as a table, not as logic. Staff HR policy is internal but contains no personal
# records; registrar and admin documents contain (fake) student identifiers and SSNs.
CLOUD_SENSITIVE_LEVELS: frozenset[AccessLevel] = frozenset(
    {AccessLevel.REGISTRAR, AccessLevel.ADMIN}
)


def retrievable_levels(
    role_levels: frozenset[AccessLevel], settings: Settings
) -> tuple[frozenset[AccessLevel], frozenset[AccessLevel]]:
    """Return (levels to search, levels removed by the cloud policy)."""
    if settings.llm_provider == "cloud" and settings.cloud_exclude_sensitive:
        removed = role_levels & CLOUD_SENSITIVE_LEVELS
        return role_levels - removed, removed
    return role_levels, frozenset()
