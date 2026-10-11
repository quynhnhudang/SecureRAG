"""Password hashing, token handling and the role-to-access mapping."""

from __future__ import annotations

import base64
import json
import time

import jwt
import pytest
from pydantic import SecretStr

from app.auth import (
    ROLE_ACCESS,
    Role,
    TokenError,
    allowed_levels,
    create_access_token,
    decode_user_id,
    hash_password,
    verify_password,
)
from app.config import Settings
from app.models import AccessLevel

SECRET = "unit-test-secret-" + "x" * 32


def settings(**overrides: object) -> Settings:
    base: dict[str, object] = {"database_url": "postgresql+psycopg://x", "jwt_secret": SECRET}
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[arg-type]


# --- role mapping -------------------------------------------------------------------------

EXPECTED_ACCESS = {
    Role.PUBLIC: {"public"},
    Role.STAFF: {"public", "staff"},
    Role.REGISTRAR: {"public", "registrar"},
    Role.ADMIN: {"public", "staff", "registrar", "admin"},
}


@pytest.mark.parametrize("role", list(Role))
def test_role_access_matches_documented_table(role: Role) -> None:
    assert {lvl.value for lvl in allowed_levels(role)} == EXPECTED_ACCESS[role]


def test_no_implicit_inheritance_between_staff_and_registrar() -> None:
    assert AccessLevel.STAFF not in allowed_levels(Role.REGISTRAR)
    assert AccessLevel.REGISTRAR not in allowed_levels(Role.STAFF)


def test_every_role_is_mapped_and_only_admin_sees_admin_docs() -> None:
    assert set(ROLE_ACCESS) == set(Role)
    assert [r for r in Role if AccessLevel.ADMIN in allowed_levels(r)] == [Role.ADMIN]


# --- passwords ----------------------------------------------------------------------------


def test_password_round_trip_and_salting() -> None:
    h1, h2 = hash_password("correct horse"), hash_password("correct horse")
    assert h1 != h2  # random salt per hash
    assert h1.startswith("scrypt$")
    assert "correct horse" not in h1
    assert verify_password("correct horse", h1)
    assert not verify_password("wrong", h1)


@pytest.mark.parametrize("stored", ["", "plaintext", "bcrypt$x$y", "scrypt$1$2$3$!!$!!"])
def test_malformed_hash_never_verifies(stored: str) -> None:
    assert not verify_password("anything", stored)


# --- tokens -------------------------------------------------------------------------------


def test_token_round_trip_and_contains_no_role() -> None:
    s = settings()
    token = create_access_token(42, s)
    assert decode_user_id(token, s) == 42
    claims = jwt.decode(token, options={"verify_signature": False})
    assert "role" not in claims and "scope" not in claims
    assert set(claims) == {"sub", "iss", "aud", "iat", "exp", "jti"}


def test_expired_token_rejected() -> None:
    s = settings(jwt_ttl_minutes=1)
    token = create_access_token(1, s, now=time.time() - 120)
    with pytest.raises(TokenError):
        decode_user_id(token, s)


def test_token_signed_with_other_secret_rejected() -> None:
    token = create_access_token(1, settings(jwt_secret="another-secret-" + "y" * 32))
    with pytest.raises(TokenError):
        decode_user_id(token, settings())


def _b64(obj: dict[str, object]) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()


def test_alg_none_token_rejected() -> None:
    now = int(time.time())
    claims = {"sub": "1", "iss": "securerag", "aud": "securerag-api", "iat": now, "exp": now + 60}
    unsigned = f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64(claims)}."
    with pytest.raises(TokenError):
        decode_user_id(unsigned, settings())


def test_tampered_payload_rejected() -> None:
    """Changing the user id (or adding a role) inside a real token breaks the signature."""
    s = settings()
    header, payload, sig = create_access_token(5, s).split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    claims.update({"sub": "1", "role": "admin"})
    with pytest.raises(TokenError):
        decode_user_id(f"{header}.{_b64(claims)}.{sig}", s)


def test_wrong_audience_rejected() -> None:
    s = settings()
    now = int(time.time())
    token = jwt.encode(
        {"sub": "1", "iss": "securerag", "aud": "other-app", "iat": now, "exp": now + 60},
        SECRET,
        algorithm="HS256",
    )
    with pytest.raises(TokenError):
        decode_user_id(token, s)


@pytest.mark.parametrize("secret", ["short", "replace-with-a-long-random-value-at-least-32-chars"])
def test_weak_or_placeholder_secret_rejected(secret: str) -> None:
    with pytest.raises(ValueError):
        settings(jwt_secret=SecretStr(secret))
