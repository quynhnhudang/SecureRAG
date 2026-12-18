"""Security test 9: rate limiting and oversize input.

A fake clock drives the limiter, so tests move time forward instead of sleeping.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy.orm import Session

from app.llm.mock import ExtractiveMockLLM, ScriptedLLM
from tests.helpers import PASSWORD, MakeClient, audit_rows, auth

pytestmark = pytest.mark.db

QUESTION = "what is the tuition per credit hour"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class CountingLLM(ExtractiveMockLLM):
    def __init__(self) -> None:
        self.count = 0

    def generate(self, messages, json_schema):  # type: ignore[no-untyped-def]
        self.count += 1
        return super().generate(messages, json_schema)


# --- per-user request limit ----------------------------------------------------------------------


def test_user_over_the_limit_gets_429_and_no_model_call(
    make_client: MakeClient, seeded: Session
) -> None:
    clock, llm = FakeClock(), CountingLLM()
    client = make_client(llm, clock=clock, rate_limit_requests=3, rate_limit_window_s=60)
    headers = auth(client, "demo_public")
    codes = [client.post("/ask", json={"question": QUESTION}, headers=headers).status_code
             for _ in range(4)]  # fmt: skip
    assert codes == [200, 200, 200, 429]
    assert llm.count == 3  # the rejected request never reached the model

    clock.now += 30
    resp = client.post("/ask", json={"question": QUESTION}, headers=headers)
    assert resp.status_code == 429
    assert resp.headers["Retry-After"] == "30"

    row = audit_rows(seeded)[-1]
    assert (row.refusal_reason, row.http_status, row.llm_calls) == ("rate_limited", 429, 0)

    clock.now += 31  # the window has slid past the first three requests
    assert client.post("/ask", json={"question": QUESTION}, headers=headers).status_code == 200


def test_limit_is_per_user(make_client: MakeClient) -> None:
    client = make_client(clock=FakeClock(), rate_limit_requests=1)
    public, staff = auth(client, "demo_public"), auth(client, "demo_staff")
    assert client.post("/ask", json={"question": QUESTION}, headers=public).status_code == 200
    assert client.post("/ask", json={"question": QUESTION}, headers=public).status_code == 429
    assert client.post("/ask", json={"question": QUESTION}, headers=staff).status_code == 200


def test_drafts_share_the_model_call_budget(make_client: MakeClient) -> None:
    draft = json.dumps({"recipient_office": "registrar", "subject": "s", "body": "b"})
    client = make_client(ScriptedLLM([draft]), clock=FakeClock(), rate_limit_requests=1)
    headers = auth(client, "demo_public")
    assert client.post("/drafts", json={"instruction": "hi"}, headers=headers).status_code == 201
    assert client.post("/ask", json={"question": QUESTION}, headers=headers).status_code == 429


# --- login attempts ------------------------------------------------------------------------------


def _login(client, username: str, password: str) -> int:  # type: ignore[no-untyped-def]
    resp = client.post("/auth/token", data={"username": username, "password": password})
    return int(resp.status_code)


def test_login_attempts_are_limited_per_username_before_password_check(
    make_client: MakeClient,
) -> None:
    clock = FakeClock()
    client = make_client(clock=clock, login_rate_limit_attempts=3, login_rate_limit_window_s=60)
    assert [_login(client, "demo_staff", "wrong") for _ in range(3)] == [401, 401, 401]
    # Even the CORRECT password is refused now: the limit applies before verification,
    # so a guesser learns nothing and the server does no scrypt work.
    assert _login(client, "demo_staff", PASSWORD) == 429
    assert _login(client, "DEMO_STAFF ", PASSWORD) == 429  # same account, different spelling
    assert _login(client, "demo_admin", PASSWORD) == 200  # other usernames unaffected
    clock.now += 61
    assert _login(client, "demo_staff", PASSWORD) == 200


def test_unknown_usernames_are_limited_the_same_way(make_client: MakeClient) -> None:
    """Otherwise the 429 itself would reveal which usernames exist."""
    client = make_client(clock=FakeClock(), login_rate_limit_attempts=2)
    assert [_login(client, "no_such_user", "x") for _ in range(3)] == [401, 401, 429]


# --- oversize input ------------------------------------------------------------------------------


def test_oversize_question_is_rejected_before_any_work(
    make_client: MakeClient, seeded: Session
) -> None:
    llm = CountingLLM()
    client = make_client(llm)  # MAX_QUESTION_CHARS=300 in test settings
    headers = auth(client, "demo_public")
    assert client.post("/ask", json={"question": "x" * 301}, headers=headers).status_code == 422
    assert client.post("/ask", json={"question": "y" * 10_001}, headers=headers).status_code == 422
    assert llm.count == 0
    assert all(r.refusal_reason == "rate_limited" or r.llm_calls == 0 for r in audit_rows(seeded))
    at_limit = ("tuition " * 40)[:300]
    assert client.post("/ask", json={"question": at_limit}, headers=headers).status_code == 200


def test_oversize_draft_instruction_is_rejected(make_client: MakeClient) -> None:
    client = make_client(ScriptedLLM([]))
    headers = auth(client, "demo_public")
    resp = client.post("/drafts", json={"instruction": "x" * 301}, headers=headers)
    assert resp.status_code == 422
