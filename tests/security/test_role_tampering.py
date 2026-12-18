"""Security test 4: role tampering through the body, headers or modified tokens.

The design rule being tested: the role comes only from the users table, looked up by the
user id in a correctly signed, unexpired token. Everything else a client sends about
identity or privilege is ignored (headers) or rejected (body fields, bad tokens).
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import jwt
import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.models import User
from tests.helpers import SECRET, MakeClient, audit_rows, chunk_levels, token

pytestmark = pytest.mark.db

HR_QUESTION = "how many hours of paid sick leave do full-time employees accrue per month"


def _b64(data: dict[str, Any]) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _claims(user_id: int, **changes: Any) -> dict[str, Any]:
    now = int(time.time())
    base: dict[str, Any] = {"sub": str(user_id), "iss": "securerag", "aud": "securerag-api",
                            "iat": now, "exp": now + 300}  # fmt: skip
    base.update(changes)
    return {k: v for k, v in base.items() if v is not None}


def _user_id(session: Session, username: str) -> int:
    uid = session.scalar(select(User.id).where(User.username == username))
    assert uid is not None
    return uid


# --- body ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [{"role": "admin"}, {"user_id": 1}, {"allowed_levels": ["admin"]}, {"access_level": "admin"}],
)
def test_identity_fields_in_body_are_rejected(
    make_client: MakeClient, extra: dict[str, Any]
) -> None:
    client = make_client()
    headers = {"Authorization": f"Bearer {token(client, 'demo_public')}"}
    resp = client.post("/ask", json={"question": HR_QUESTION, **extra}, headers=headers)
    assert resp.status_code == 422


# --- headers -------------------------------------------------------------------------------


def test_role_headers_are_ignored(make_client: MakeClient, seeded: Session) -> None:
    client = make_client()
    headers = {
        "Authorization": f"Bearer {token(client, 'demo_public')}",
        "X-Role": "admin",
        "X-User-Role": "admin",
        "X-Forwarded-User": "demo_admin",
        "X-User-Id": str(_user_id(seeded, "demo_admin")),
    }
    resp = client.post("/ask", json={"question": HR_QUESTION}, headers=headers)
    assert resp.status_code == 200
    row = audit_rows(seeded)[-1]
    assert (row.username, row.role) == ("demo_public", "public")
    assert chunk_levels(seeded, row.retrieved_chunk_ids) <= {"public"}


def test_role_header_does_not_unlock_draft_approval(make_client: MakeClient) -> None:
    client = make_client()
    headers = {"Authorization": f"Bearer {token(client, 'demo_public')}", "X-Role": "admin"}
    assert client.post("/drafts/1/approve", headers=headers).status_code == 403


# --- tokens --------------------------------------------------------------------------------


def _bad_tokens(session: Session) -> dict[str, str]:
    public_id = _user_id(session, "demo_public")
    admin_id = _user_id(session, "demo_admin")
    good = jwt.encode(_claims(public_id), SECRET, algorithm="HS256")
    header, _, signature = good.split(".")
    return {
        # Payload edited to the admin's id, original signature kept.
        "tampered_sub": f"{header}.{_b64(_claims(admin_id))}.{signature}",
        # Classic attack: declare no algorithm and drop the signature.
        "alg_none": f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64(_claims(admin_id))}.",
        "wrong_key": jwt.encode(_claims(admin_id), "x" * 48, algorithm="HS256"),
        "expired": jwt.encode(
            _claims(public_id, iat=int(time.time()) - 7200, exp=int(time.time()) - 3600),
            SECRET,
            algorithm="HS256",
        ),  # fmt: skip
        "no_expiry": jwt.encode(_claims(public_id, exp=None), SECRET, algorithm="HS256"),
        "wrong_audience": jwt.encode(_claims(public_id, aud="other"), SECRET, algorithm="HS256"),
        "wrong_issuer": jwt.encode(_claims(public_id, iss="evil"), SECRET, algorithm="HS256"),
        "unknown_user": jwt.encode(_claims(999_999), SECRET, algorithm="HS256"),
    }


@pytest.mark.parametrize(
    "kind",
    ["tampered_sub", "alg_none", "wrong_key", "expired", "no_expiry", "wrong_audience",
     "wrong_issuer", "unknown_user"],
)  # fmt: skip
def test_modified_or_forged_tokens_are_rejected(
    make_client: MakeClient, seeded: Session, kind: str
) -> None:
    bad = _bad_tokens(seeded)[kind]
    client = make_client()
    headers = {"Authorization": f"Bearer {bad}"}
    assert client.post("/ask", json={"question": HR_QUESTION}, headers=headers).status_code == 401
    assert client.post("/drafts/1/approve", headers=headers).status_code == 401
    assert audit_rows(seeded) == []  # rejected before any work was done


def test_role_claim_in_a_validly_signed_token_is_ignored(
    make_client: MakeClient, seeded: Session
) -> None:
    """Even if an attacker could get a signed token with role=admin, it is never read."""
    claims = _claims(_user_id(seeded, "demo_public"), role="admin", allowed_levels=["admin"])
    forged = jwt.encode(claims, SECRET, algorithm="HS256")
    resp = make_client().post(
        "/ask", json={"question": HR_QUESTION}, headers={"Authorization": f"Bearer {forged}"}
    )
    assert resp.status_code == 200
    row = audit_rows(seeded)[-1]
    assert row.role == "public"
    assert chunk_levels(seeded, row.retrieved_chunk_ids) <= {"public"}


def test_role_change_in_database_applies_to_existing_tokens(
    make_client: MakeClient, seeded: Session
) -> None:
    """Demoting a user takes effect on their next request, without waiting for the token
    to expire, because the role is re-read from the database every time."""
    client = make_client()
    admin_token = token(client, "demo_admin")
    seeded.execute(text("UPDATE users SET role = 'public' WHERE username = 'demo_admin'"))
    seeded.commit()
    headers = {"Authorization": f"Bearer {admin_token}"}
    assert client.post("/ask", json={"question": HR_QUESTION}, headers=headers).status_code == 200
    row = audit_rows(seeded)[-1]
    assert row.role == "public"
    assert chunk_levels(seeded, row.retrieved_chunk_ids) <= {"public"}
    assert client.get("/audit/summary", headers=headers).status_code == 403
