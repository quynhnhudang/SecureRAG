"""LLM clients: exact request shape sent to each provider, response parsing, error handling.

httpx.MockTransport stands in for the network, so no API key or model is needed.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.llm.base import ChatMessage, LLMError
from app.llm.cloud import CloudClient
from app.llm.factory import make_llm
from app.llm.mock import ExtractiveMockLLM, ScriptedLLM
from app.llm.ollama import OllamaClient
from app.llm.prompt import build_prompt
from app.llm.validation import validate_answer
from app.models import AccessLevel
from app.retrieval.search import RetrievedChunk
from app.schemas import ANSWER_JSON_SCHEMA

MESSAGES = [ChatMessage("system", "SYS"), ChatMessage("user", "USER")]
GOOD = json.dumps({"answer": "a", "citations": [], "insufficient_evidence": True})
KEY = "sk-test-not-a-real-key"


def transport(responder: Any, seen: list[httpx.Request]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        result: httpx.Response = responder(request)
        return result

    return httpx.Client(transport=httpx.MockTransport(handler))


def body(req: httpx.Request) -> dict[str, Any]:
    parsed: dict[str, Any] = json.loads(req.content)
    return parsed


# --- Ollama -------------------------------------------------------------------------------


def test_ollama_request_and_response() -> None:
    seen: list[httpx.Request] = []
    http = transport(lambda r: httpx.Response(200, json={
        "message": {"content": GOOD}, "prompt_eval_count": 321, "eval_count": 12,
    }), seen)  # fmt: skip
    result = OllamaClient("http://ollama:11434/", "qwen2.5:7b-instruct", http_client=http).generate(
        MESSAGES, ANSWER_JSON_SCHEMA
    )
    sent = body(seen[0])
    assert str(seen[0].url) == "http://ollama:11434/api/chat"
    assert sent["format"] == ANSWER_JSON_SCHEMA
    assert sent["stream"] is False and sent["options"]["temperature"] == 0
    assert sent["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER"},
    ]
    assert (result.text, result.input_tokens, result.output_tokens) == (GOOD, 321, 12)
    assert result.model == "ollama:qwen2.5:7b-instruct"


@pytest.mark.parametrize(
    "response", [httpx.Response(500), httpx.Response(200, json={"unexpected": True})]
)
def test_ollama_errors_become_llm_error(response: httpx.Response) -> None:
    http = transport(lambda r: response, [])
    with pytest.raises(LLMError):
        OllamaClient("http://o", "m", http_client=http).generate(MESSAGES, ANSWER_JSON_SCHEMA)


# --- Anthropic ----------------------------------------------------------------------------


def test_anthropic_request_and_response() -> None:
    seen: list[httpx.Request] = []
    http = transport(lambda r: httpx.Response(200, json={
        "content": [{"type": "text", "text": GOOD}],
        "usage": {"input_tokens": 900, "output_tokens": 40},
    }), seen)  # fmt: skip
    client = CloudClient("anthropic", SecretStr(KEY), http_client=http)
    result = client.generate(MESSAGES, ANSWER_JSON_SCHEMA)

    req = seen[0]
    sent = body(req)
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == KEY
    assert req.headers["anthropic-version"] == "2023-06-01"
    assert sent["model"] == "claude-haiku-5-5"
    assert sent["system"] == "SYS"  # system prompt is top level, not a message
    assert sent["messages"] == [{"role": "user", "content": "USER"}]
    assert sent["output_config"] == {
        "format": {"type": "json_schema", "schema": ANSWER_JSON_SCHEMA}
    }
    assert "temperature" not in sent  # rejected by current Claude models
    assert (result.text, result.input_tokens, result.output_tokens) == (GOOD, 900, 40)
    assert result.model == "anthropic:claude-haiku-5-5"


@pytest.mark.parametrize(
    "reply",
    [
        # Thinking used the whole output cap: no text block at all.
        {"content": [{"type": "thinking", "thinking": ""}], "stop_reason": "max_tokens",
         "usage": {"input_tokens": 900, "output_tokens": 800}},
        # Safety refusal (HTTP 200).
        {"content": [], "stop_reason": "refusal", "usage": {"input_tokens": 900,
                                                             "output_tokens": 0}},
    ],
    ids=["thinking_used_the_cap", "refusal"],
)  # fmt: skip
def test_anthropic_reply_without_answer_text_is_rejected_not_crashed(
    reply: dict[str, Any],
) -> None:
    http = transport(lambda r: httpx.Response(200, json=reply), [])
    result = CloudClient("anthropic", SecretStr(KEY), http_client=http).generate(
        MESSAGES, ANSWER_JSON_SCHEMA
    )
    assert not validate_answer(result.text, []).ok
    assert result.stop_reason == reply["stop_reason"]
    assert result.input_tokens == 900  # still counted for the audit row and cost


# --- OpenAI -------------------------------------------------------------------------------


def test_openai_request_and_response() -> None:
    seen: list[httpx.Request] = []
    http = transport(lambda r: httpx.Response(200, json={
        "choices": [{"message": {"content": GOOD, "refusal": None}}],
        "usage": {"prompt_tokens": 800, "completion_tokens": 30},
    }), seen)  # fmt: skip
    result = CloudClient("openai", SecretStr(KEY), model="gpt-x", http_client=http).generate(
        MESSAGES, ANSWER_JSON_SCHEMA
    )
    req = seen[0]
    sent = body(req)
    assert str(req.url) == "https://api.openai.com/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    assert sent["model"] == "gpt-x"
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["response_format"]["json_schema"]["schema"] == ANSWER_JSON_SCHEMA
    assert sent["messages"][0] == {"role": "system", "content": "SYS"}
    assert (result.text, result.input_tokens, result.output_tokens) == (GOOD, 800, 30)


def test_openai_refusal_is_not_treated_as_an_answer() -> None:
    http = transport(lambda r: httpx.Response(200, json={
        "choices": [{"message": {"content": None, "refusal": "I can't help"}}],
    }), [])  # fmt: skip
    result = CloudClient("openai", SecretStr(KEY), http_client=http).generate(
        MESSAGES, ANSWER_JSON_SCHEMA
    )
    assert not validate_answer(result.text, []).ok


def test_cloud_http_error_does_not_leak_body() -> None:
    http = transport(lambda r: httpx.Response(401, text=f"bad key {KEY}"), [])
    with pytest.raises(LLMError) as info:
        CloudClient("anthropic", SecretStr(KEY), http_client=http).generate(
            MESSAGES, ANSWER_JSON_SCHEMA
        )
    assert "401" in str(info.value) and KEY not in str(info.value)


def test_api_key_is_hidden_in_repr_and_required() -> None:
    client = CloudClient("anthropic", SecretStr(KEY))
    assert KEY not in repr(vars(client))
    with pytest.raises(ValueError):
        CloudClient("anthropic", SecretStr(""))


def test_factory_requires_key_for_cloud() -> None:
    s = Settings(_env_file=None, database_url="postgresql+psycopg://x", llm_provider="cloud",
                 cloud_provider="openai")  # fmt: skip
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        make_llm(s)


# --- schema and mocks ---------------------------------------------------------------------


def _assert_closed(schema: dict[str, Any]) -> None:
    """Strict-mode rules: closed objects, every property required, no $ref."""
    if schema.get("type") == "object":
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        for sub in schema["properties"].values():
            _assert_closed(sub)
    if schema.get("type") == "array":
        _assert_closed(schema["items"])
    assert "$ref" not in schema


def test_answer_schema_meets_strict_provider_rules() -> None:
    _assert_closed(ANSWER_JSON_SCHEMA)


def test_extractive_mock_returns_valid_cited_answer() -> None:
    text = "Classes begin in August.\nThe last day to withdraw is Nov 6."
    chunk = RetrievedChunk(1, "cal", 0, "Fall", "c.md", AccessLevel.PUBLIC, text, 0.9)
    prompt = build_prompt("What is the last day to withdraw?", [chunk])
    result = ExtractiveMockLLM().generate(prompt.messages, ANSWER_JSON_SCHEMA)
    out = validate_answer(result.text, [chunk])
    assert out.ok and out.answer is not None
    assert out.answer.citations[0].quote == "The last day to withdraw is Nov 6."


def test_extractive_mock_says_insufficient_when_nothing_overlaps() -> None:
    chunk = RetrievedChunk(
        1, "cal", 0, "Fall", "c.md", AccessLevel.PUBLIC, "Parking costs $60.", 0.9
    )
    prompt = build_prompt("quantum chromodynamics", [chunk])
    reply = json.loads(ExtractiveMockLLM().generate(prompt.messages, ANSWER_JSON_SCHEMA).text)
    assert reply["insufficient_evidence"] is True


def test_scripted_llm_replays_and_records() -> None:
    llm = ScriptedLLM(["one", LLMError("down")])
    assert llm.generate(MESSAGES, {}).text == "one"
    with pytest.raises(LLMError):
        llm.generate(MESSAGES, {})
    assert len(llm.calls) == 2
