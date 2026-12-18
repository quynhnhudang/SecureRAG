"""The hand-written JSON schemas sent to models agree with the Pydantic models that validate
the replies.

Why this matters: the JSON schema tells the provider what shape to produce; the Pydantic
model decides what we accept. If they drift apart, a model following the schema exactly
could be rejected every time (or worse, the schema could allow something we never check).
Two properties are checked:

1. Strictness rules that OpenAI strict mode and Anthropic structured outputs require:
   every object closed (additionalProperties false), every property required, no $ref.
2. Agreement with the Pydantic model: same field names, required set and JSON types,
   recursively, compared against Pydantic's own generated schema.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from app.schemas import ANSWER_JSON_SCHEMA, LLMAnswer
from app.tools.email_draft import DRAFT_JSON_SCHEMA, DraftEmailArgs


def _resolve(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Follow a Pydantic `$ref` into `$defs` (Pydantic uses refs; our schemas must not)."""
    if "$ref" in node:
        return dict(defs[node["$ref"].rsplit("/", 1)[-1]])
    return node


def assert_strict(schema: dict[str, Any], path: str = "root") -> None:
    assert "$ref" not in schema, f"{path}: $ref is not allowed"
    if schema.get("type") == "object":
        assert schema.get("additionalProperties") is False, f"{path}: object must be closed"
        assert set(schema["required"]) == set(schema["properties"]), f"{path}: all required"
        for name, sub in schema["properties"].items():
            assert_strict(sub, f"{path}.{name}")
    if schema.get("type") == "array":
        assert_strict(schema["items"], f"{path}[]")


def assert_matches_model(
    ours: dict[str, Any], theirs: dict[str, Any], defs: dict[str, Any], path: str = "root"
) -> None:
    theirs = _resolve(theirs, defs)
    if "enum" in theirs:  # Pydantic renders enums as {"enum": [...], "type": "string"}
        assert sorted(ours["enum"]) == sorted(theirs["enum"]), f"{path}: enum values differ"
    assert ours.get("type") == theirs.get("type"), f"{path}: type differs"
    if ours.get("type") == "object":
        assert set(ours["properties"]) == set(theirs["properties"]), f"{path}: fields differ"
        assert set(ours["required"]) == set(theirs.get("required", [])), f"{path}: required"
        for name, sub in ours["properties"].items():
            assert_matches_model(sub, theirs["properties"][name], defs, f"{path}.{name}")
    if ours.get("type") == "array":
        assert_matches_model(ours["items"], theirs["items"], defs, f"{path}[]")


# (schema we send, model we validate with).
PAIRS: list[tuple[dict[str, Any], type[BaseModel]]] = [
    (ANSWER_JSON_SCHEMA, LLMAnswer),
    (DRAFT_JSON_SCHEMA, DraftEmailArgs),
]


@pytest.mark.parametrize(("schema", "model"), PAIRS, ids=lambda x: getattr(x, "__name__", ""))
def test_schema_is_strict(schema: dict[str, Any], model: type[BaseModel]) -> None:
    assert_strict(schema)


@pytest.mark.parametrize(("schema", "model"), PAIRS, ids=lambda x: getattr(x, "__name__", ""))
def test_schema_matches_pydantic_model(schema: dict[str, Any], model: type[BaseModel]) -> None:
    generated = model.model_json_schema()
    assert_matches_model(schema, generated, generated.get("$defs", {}))


def test_checker_catches_drift() -> None:
    """Guard the guard: a schema missing a field must fail the comparison."""
    broken = {**ANSWER_JSON_SCHEMA, "properties": dict(ANSWER_JSON_SCHEMA["properties"])}
    del broken["properties"]["insufficient_evidence"]
    generated = LLMAnswer.model_json_schema()
    with pytest.raises(AssertionError, match="fields differ"):
        assert_matches_model(broken, generated, generated.get("$defs", {}))
