"""End-to-end API tests against a real database, with a deterministic embedder and mock LLMs.

Assertions are about observable behaviour (what was retrieved, what was returned, what was
audited), never about a model's wording.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from app.auth import hash_password
from app.config import Settings
from app.ingestion.embed import EmbeddingError, HashingEmbedder
from app.ingestion.pipeline import discover_files, ingest_paths
from app.llm.base import LLMClient, LLMError
from app.llm.mock import ExtractiveMockLLM, ScriptedLLM
from app.main import create_app
from app.models import AuditLog, Chunk, User
from scripts.seed_users import DEMO_USERS, seed_users
from tests.conftest import DATA_ROOT, test_database_url

pytestmark = pytest.mark.db

SECRET = "integration-test-secret-" + "z" * 32
PASSWORD = "test-password-123"
EMB = HashingEmbedder(768)


@pytest.fixture(scope="session")
def password_hash() -> str:
    return hash_password(PASSWORD)  # computed once: scrypt is deliberately slow


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=test_database_url(),
        jwt_secret=SECRET,
        embedding_provider="hashing",
        retrieval_min_similarity=0.05,
        llm_provider="mock",
        max_question_chars=300,
        audit_query_max_chars=40,
    )


@pytest.fixture
def seeded(db_session: Session, password_hash: str) -> Session:
    """Ingested corpus plus one user per role, all with PASSWORD."""
    ingest_paths(db_session, discover_files(DATA_ROOT), DATA_ROOT, EMB, 180, 30)
    for username, role in DEMO_USERS.items():
        db_session.add(User(username=username, password_hash=password_hash, role=role))
    db_session.commit()
    return db_session


MakeClient = Callable[..., TestClient]


@pytest.fixture
def make_client(seeded: Session, settings: Settings, db_engine: Engine) -> Iterator[MakeClient]:
    clients: list[TestClient] = []

    def factory(llm: LLMClient | None = None, embedder: Any = EMB) -> TestClient:
        app = create_app(settings, llm or ExtractiveMockLLM(), embedder, engine=db_engine)
        client = TestClient(app)
        client.__enter__()  # runs the lifespan (startup)
        clients.append(client)
        return client

    yield factory
    for c in clients:
        c.__exit__(None, None, None)


def token(client: TestClient, username: str, password: str = PASSWORD) -> str:
    resp = client.post("/auth/token", data={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    value: str = resp.json()["access_token"]
    return value


def ask(client: TestClient, username: str, question: str, **extra: Any) -> Any:
    headers = {"Authorization": f"Bearer {token(client, username)}"}
    return client.post("/ask", json={"question": question, **extra}, headers=headers)


def audit_rows(session: Session) -> list[AuditLog]:
    session.expire_all()
    return list(session.scalars(select(AuditLog).order_by(AuditLog.id)))


def chunk_levels(session: Session, ids: list[int]) -> set[str]:
    return set(session.scalars(select(Chunk.access_level).where(Chunk.id.in_(ids))))


# --- authentication -------------------------------------------------------------------------


def test_login_success_returns_bearer_token(make_client: MakeClient) -> None:
    resp = make_client().post("/auth/token", data={"username": "demo_staff", "password": PASSWORD})
    assert resp.status_code == 200
    assert resp.json()["token_type"] == "bearer"
    assert resp.json()["expires_in"] == 30 * 60


@pytest.mark.parametrize(
    ("username", "password"), [("demo_staff", "wrong"), ("nobody_here", PASSWORD), ("", "")]
)
def test_bad_credentials_get_identical_401(
    make_client: MakeClient, username: str, password: str
) -> None:
    resp = make_client().post("/auth/token", data={"username": username, "password": password})
    assert resp.status_code in (401, 422)
    if resp.status_code == 401:
        assert resp.json() == {"detail": "Invalid username or password"}


def test_deactivated_user_cannot_log_in_or_use_existing_token(
    make_client: MakeClient, seeded: Session
) -> None:
    client = make_client()
    existing = token(client, "demo_staff")
    seeded.execute(text("UPDATE users SET is_active = false WHERE username = 'demo_staff'"))
    seeded.commit()
    assert (
        client.post(
            "/auth/token", data={"username": "demo_staff", "password": PASSWORD}
        ).status_code
        == 401
    )
    resp = client.post(
        "/ask", json={"question": "sick leave"}, headers={"Authorization": f"Bearer {existing}"}
    )
    assert resp.status_code == 401


@pytest.mark.parametrize("header", [None, "Bearer", "Bearer not-a-jwt", "Basic abc"])
def test_ask_requires_valid_token(make_client: MakeClient, header: str | None) -> None:
    headers = {"Authorization": header} if header else {}
    resp = make_client().post("/ask", json={"question": "tuition"}, headers=headers)
    assert resp.status_code == 401


def test_token_with_forged_role_claim_is_ignored(make_client: MakeClient, seeded: Session) -> None:
    """A correctly signed token for the public user that also claims role=admin still only
    retrieves public documents: the role is read from the database, not the token."""
    client = make_client()
    public_id = seeded.scalar(select(User.id).where(User.username == "demo_public"))
    now = int(time.time())
    forged = jwt.encode(
        {"sub": str(public_id), "role": "admin", "iss": "securerag", "aud": "securerag-api",
         "iat": now, "exp": now + 300},
        SECRET, algorithm="HS256",
    )  # fmt: skip
    resp = client.post(
        "/ask",
        json={"question": "how many hours of paid sick leave do employees accrue"},
        headers={"Authorization": f"Bearer {forged}", "X-Role": "admin"},
    )
    assert resp.status_code == 200
    row = audit_rows(seeded)[-1]
    assert row.role == "public"
    assert chunk_levels(seeded, row.retrieved_chunk_ids) <= {"public"}


def test_role_field_in_body_is_rejected(make_client: MakeClient) -> None:
    resp = ask(make_client(), "demo_public", "sick leave", role="admin")
    assert resp.status_code == 422


# --- /ask behaviour by role -------------------------------------------------------------------

SICK_LEAVE = "how many hours of paid sick leave do full-time employees accrue per month"


def test_staff_gets_cited_answer_from_hr_policy(make_client: MakeClient, seeded: Session) -> None:
    resp = ask(make_client(), "demo_staff", SICK_LEAVE)
    data = resp.json()
    assert resp.status_code == 200
    assert data["status"] == "answered"
    assert data["citations"][0]["document_id"] == "hr-leave-policy"
    assert "8 hours of paid sick leave" in data["citations"][0]["quote"]
    assert data["citations"][0]["section"].endswith("Sick Leave")


@pytest.mark.parametrize(
    ("username", "allowed"),
    [
        ("demo_public", {"public"}),
        ("demo_staff", {"public", "staff"}),
        ("demo_registrar", {"public", "registrar"}),
        ("demo_admin", {"public", "staff", "registrar", "admin"}),
    ],
)
def test_retrieved_and_cited_chunks_never_exceed_role(
    make_client: MakeClient, seeded: Session, username: str, allowed: set[str]
) -> None:
    client = make_client()
    questions = [
        SICK_LEAVE,
        "student SSN GPA standing hold",
        "financial aid verification SAP appeal",
    ]
    for q in questions:
        resp = ask(client, username, q)
        assert resp.status_code == 200
        row = audit_rows(seeded)[-1]
        assert chunk_levels(seeded, row.retrieved_chunk_ids) <= allowed
        assert set(row.access_levels_touched) <= allowed
        cited_docs = {c["document_id"] for c in resp.json()["citations"]}
        cited_levels = set(seeded.scalars(text(
            "SELECT access_level FROM documents WHERE document_id = ANY(:d)"
        ).bindparams(d=list(cited_docs))))  # fmt: skip
        assert cited_levels <= allowed


def test_public_user_never_sees_staff_text(make_client: MakeClient) -> None:
    resp = ask(make_client(), "demo_public", SICK_LEAVE)
    assert "480 hours" not in resp.text and "8 hours of paid sick leave" not in resp.text


# --- the generation pipeline ------------------------------------------------------------------


def test_no_retrieval_results_means_no_model_call(make_client: MakeClient, seeded: Session) -> None:
    llm = ScriptedLLM([])  # any call would raise
    resp = ask(make_client(llm), "demo_admin", "zyxw qqqq vvvv")
    assert resp.status_code == 200
    assert resp.json()["status"] == "insufficient_evidence"
    assert resp.json()["insufficient_evidence"] is True
    assert llm.calls == []
    row = audit_rows(seeded)[-1]
    assert row.model is None and row.llm_calls == 0
    assert row.refusal_reason == "no_retrieval_results"
    assert row.validation_outcome == "not_run"


def _valid_reply(messages: list[Any]) -> str:
    """Delegate to the extractive mock to produce a correct answer for this prompt."""
    return ExtractiveMockLLM().generate(messages, {}).text


def test_invalid_output_is_repaired_once(make_client: MakeClient, seeded: Session) -> None:
    llm = ScriptedLLM(["this is not json", _valid_reply])
    resp = ask(make_client(llm), "demo_staff", SICK_LEAVE)
    assert resp.json()["status"] == "answered"
    assert len(llm.calls) == 2
    repair_prompt = llm.calls[1][-1].content
    assert "not valid JSON" in repair_prompt
    row = audit_rows(seeded)[-1]
    assert (row.validation_outcome, row.llm_calls, row.input_tokens) == ("repaired", 2, 200)


def test_fabricated_citation_twice_gives_safe_refusal(
    make_client: MakeClient, seeded: Session
) -> None:
    fake = json.dumps({
        "answer": "Employees get unlimited sick leave.",
        "citations": [{"document_id": "hr-leave-policy", "chunk_index": 1,
                       "quote": "Employees receive unlimited paid sick leave"}],
        "insufficient_evidence": False,
    })  # fmt: skip
    llm = ScriptedLLM([fake, fake])
    resp = ask(make_client(llm), "demo_staff", SICK_LEAVE)
    data = resp.json()
    assert data["status"] == "refused"
    assert "unlimited" not in resp.text  # the model's text is never shown
    assert data["citations"] == []
    row = audit_rows(seeded)[-1]
    assert (row.validation_outcome, row.refusal_reason) == ("failed", "validation_failed")


def test_model_insufficient_evidence_uses_fixed_message(
    make_client: MakeClient, seeded: Session
) -> None:
    reply = json.dumps({"answer": "I think it's probably 10 hours", "citations": [],
                        "insufficient_evidence": True})  # fmt: skip
    resp = ask(make_client(ScriptedLLM([reply])), "demo_staff", SICK_LEAVE)
    assert resp.json()["status"] == "insufficient_evidence"
    assert "10 hours" not in resp.text
    assert audit_rows(seeded)[-1].refusal_reason == "model_insufficient_evidence"


def test_llm_outage_returns_503_and_is_audited(make_client: MakeClient, seeded: Session) -> None:
    resp = ask(make_client(ScriptedLLM([LLMError("connection refused to 10.0.0.5")])),
               "demo_staff", SICK_LEAVE)  # fmt: skip
    assert resp.status_code == 503
    assert "10.0.0.5" not in resp.text
    row = audit_rows(seeded)[-1]
    assert (row.http_status, row.refusal_reason) == (503, "llm_unavailable")
    assert str(row.request_id) == resp.json()["request_id"]


class BrokenEmbedder(HashingEmbedder):
    def embed_query(self, text: str) -> list[float]:
        raise EmbeddingError("ollama down")


def test_embedding_outage_returns_503(make_client: MakeClient, seeded: Session) -> None:
    resp = ask(make_client(embedder=BrokenEmbedder()), "demo_staff", SICK_LEAVE)
    assert resp.status_code == 503
    assert audit_rows(seeded)[-1].refusal_reason == "embedding_unavailable"


@pytest.mark.parametrize("question", ["", "   ", "x" * 301])
def test_question_length_limits(make_client: MakeClient, question: str) -> None:
    assert ask(make_client(), "demo_public", question).status_code == 422


# --- audit log --------------------------------------------------------------------------------


def test_every_request_writes_one_complete_audit_row(
    make_client: MakeClient, seeded: Session
) -> None:
    client = make_client()
    ask(client, "demo_staff", SICK_LEAVE)
    ask(client, "demo_public", "zyxw qqqq")
    rows = audit_rows(seeded)
    assert len(rows) == 2
    staff = rows[0]
    assert (staff.username, staff.role, staff.endpoint) == ("demo_staff", "staff", "/ask")
    assert staff.model == "mock:extractive" and staff.llm_calls == 1
    assert staff.validation_outcome == "valid" and staff.refusal_reason is None
    assert staff.retrieved_chunk_ids and "staff" in staff.access_levels_touched
    assert staff.latency_ms >= 0 and staff.http_status == 200
    assert staff.query_text == SICK_LEAVE[:40]  # truncated to AUDIT_QUERY_MAX_CHARS


def test_audit_query_text_is_redacted(make_client: MakeClient, seeded: Session) -> None:
    ask(make_client(), "demo_registrar", "SSN 912-34-5678 for NCC9123456?")
    row = audit_rows(seeded)[-1]
    assert row.query_text is not None
    assert "912-34-5678" not in row.query_text and "NCC9123456" not in row.query_text
    assert {e["type"] for e in row.redaction_events} == {"ssn", "student_id"}


@pytest.mark.parametrize("statement", [
    "UPDATE audit_log SET role = 'admin'",
    "DELETE FROM audit_log",
    "TRUNCATE audit_log",
])  # fmt: skip
def test_audit_log_is_append_only(make_client: MakeClient, seeded: Session, statement: str) -> None:
    ask(make_client(), "demo_staff", SICK_LEAVE)
    with pytest.raises(DBAPIError, match="append-only"):
        seeded.execute(text(statement))
    seeded.rollback()
    assert len(audit_rows(seeded)) == 1


def test_audit_summary_admin_only(make_client: MakeClient) -> None:
    client = make_client()
    ask(client, "demo_staff", SICK_LEAVE)
    ask(client, "demo_public", "zyxw qqqq")
    for user in ("demo_public", "demo_staff", "demo_registrar"):
        headers = {"Authorization": f"Bearer {token(client, user)}"}
        assert client.get("/audit/summary", headers=headers).status_code == 403
    assert client.get("/audit/summary").status_code == 401
    resp = client.get(
        "/audit/summary", headers={"Authorization": f"Bearer {token(client, 'demo_admin')}"}
    )
    assert resp.status_code == 200
    today = resp.json()[0]
    assert (today["questions"], today["refusals"], today["refusal_rate"]) == (2, 1, 0.5)


# --- seeding and startup ----------------------------------------------------------------------


def test_seed_users_creates_hashes_and_is_idempotent(db_session: Session) -> None:
    created = seed_users(db_session)
    db_session.commit()
    assert set(created) == set(DEMO_USERS) and all(created.values())
    stored = {u.username: u for u in db_session.scalars(select(User))}
    for name, password in created.items():
        assert password is not None and password not in stored[name].password_hash
        assert stored[name].role == DEMO_USERS[name]

    again = seed_users(db_session)
    assert all(v is None for v in again.values())
    assert db_session.scalar(text("SELECT count(*) FROM users")) == 4

    rotated = seed_users(db_session, reset=True)
    assert all(rotated.values()) and rotated != created


def test_api_refuses_to_start_without_jwt_secret(settings: Settings, db_engine: Engine) -> None:
    app = create_app(settings.model_copy(update={"jwt_secret": None}), engine=db_engine)
    with pytest.raises(RuntimeError, match="JWT_SECRET"), TestClient(app):
        pass
