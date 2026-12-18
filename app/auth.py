"""Authentication and role resolution.

Three rules shape this module:

1. **Explicit least privilege.** Each role maps to an explicit set of access levels. There
   is no inheritance: a registrar sees public + registrar documents, NOT staff HR policy.
   Only admin sees everything. Adding a level never silently grants it to anyone.

2. **The role comes from the database, never from the client.** A token carries only the
   user id (`sub`). On every request the user row is re-read, so the role in effect is
   always the server's current record. A client that edits a token, adds a `role` claim,
   sends an `X-Role` header or puts `"role": "admin"` in a JSON body changes nothing: none
   of those are ever read. (Editing the token also breaks its signature.)

3. **Standard, boring cryptography.** Passwords use salted scrypt from the standard
   library; tokens are HS256 JWTs via PyJWT with the algorithm pinned on decode (which
   blocks the classic `alg: none` and algorithm-confusion attacks) and expiry required.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import secrets
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.deps import get_session, get_settings_dep
from app.models import AccessLevel, User

logger = logging.getLogger(__name__)


class Role(StrEnum):
    PUBLIC = "public"
    STAFF = "staff"
    REGISTRAR = "registrar"
    ADMIN = "admin"


# The single source of truth for "who may read what". Reviewed as a table, not as logic.
ROLE_ACCESS: dict[Role, frozenset[AccessLevel]] = {
    Role.PUBLIC: frozenset({AccessLevel.PUBLIC}),
    Role.STAFF: frozenset({AccessLevel.PUBLIC, AccessLevel.STAFF}),
    Role.REGISTRAR: frozenset({AccessLevel.PUBLIC, AccessLevel.REGISTRAR}),
    Role.ADMIN: frozenset(AccessLevel),
}


def allowed_levels(role: Role) -> frozenset[AccessLevel]:
    """Access levels a role may retrieve. KeyError for an unknown role (fail closed)."""
    return ROLE_ACCESS[role]


# --- Password hashing ---------------------------------------------------------------------
# scrypt parameters from the OWASP Password Storage Cheat Sheet (N=2^14, r=8, p=5 is one of
# its listed equivalent configurations). Stored in the hash so they can be raised later
# without invalidating existing passwords.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 5
_SCRYPT_MAXMEM = 64 * 1024 * 1024


def hash_password(password: str) -> str:
    """Return 'scrypt$N$r$p$salt$hash' with a fresh random 16-byte salt."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM, dklen=32,
    )  # fmt: skip
    b64 = base64.b64encode
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${b64(salt).decode()}${b64(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time comparison; any malformed hash simply fails verification."""
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest_b64)
        actual = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt_b64), n=int(n), r=int(r), p=int(p),
            maxmem=_SCRYPT_MAXMEM, dklen=len(expected),
        )  # fmt: skip
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


# Verified against when the username doesn't exist, so a failed login takes the same time
# whether or not the account exists (prevents username enumeration by timing).
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


# --- Tokens -------------------------------------------------------------------------------
_ALGORITHM = "HS256"
_AUDIENCE = "securerag-api"


class TokenError(Exception):
    """Any reason a token is unacceptable. Details are logged, never returned to clients."""


def _secret(settings: Settings) -> str:
    if settings.jwt_secret is None:
        raise RuntimeError("JWT_SECRET is not configured")
    return settings.jwt_secret.get_secret_value()


def create_access_token(user_id: int, settings: Settings, now: float | None = None) -> str:
    """Issue a short-lived token. Deliberately contains no role or permission claims."""
    issued = int(now if now is not None else time.time())
    claims: dict[str, Any] = {
        "sub": str(user_id),
        "iss": settings.jwt_issuer,
        "aud": _AUDIENCE,
        "iat": issued,
        "exp": issued + settings.jwt_ttl_minutes * 60,
        "jti": secrets.token_hex(8),
    }
    return jwt.encode(claims, _secret(settings), algorithm=_ALGORITHM)


def decode_user_id(token: str, settings: Settings) -> int:
    """Verify signature, algorithm, expiry, issuer and audience; return the user id."""
    try:
        claims = jwt.decode(
            token,
            _secret(settings),
            algorithms=[_ALGORITHM],  # pinned: a token claiming another alg is rejected
            audience=_AUDIENCE,
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
        return int(claims["sub"])
    except (jwt.PyJWTError, ValueError) as exc:
        raise TokenError(type(exc).__name__) from exc


# --- Login and per-request user resolution ------------------------------------------------
@dataclass(frozen=True)
class CurrentUser:
    id: int
    username: str
    role: Role

    @property
    def allowed_levels(self) -> frozenset[AccessLevel]:
        return allowed_levels(self.role)


def authenticate(session: Session, username: str, password: str) -> User | None:
    """Return the active user if the credentials are right, else None (same cost either way)."""
    user = session.scalar(select(User).where(User.username == username))
    stored = user.password_hash if user is not None else _DUMMY_HASH
    password_ok = verify_password(password, stored)
    if user is None or not password_ok or not user.is_active:
        return None
    return user


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_current_user(
    token: Annotated[str | None, Depends(oauth2_scheme)],
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> CurrentUser:
    """FastAPI dependency: the authenticated user, with the role read from the database."""
    if not token:
        raise _UNAUTHORIZED
    try:
        user_id = decode_user_id(token, settings)
    except TokenError as exc:
        logger.warning("token rejected", extra={"event": "auth_token_rejected", "reason": str(exc)})
        raise _UNAUTHORIZED from None
    user = session.get(User, user_id)
    if user is None or not user.is_active:
        logger.warning(
            "token for missing or inactive user",
            extra={"event": "auth_inactive_user", "user_id": user_id},
        )
        raise _UNAUTHORIZED
    return CurrentUser(id=user.id, username=user.username, role=Role(user.role))


def require_role(*roles: Role) -> Any:
    """Dependency factory: 403 unless the caller has one of `roles` (listed explicitly)."""
    permitted = frozenset(roles)

    def checker(user: Annotated[CurrentUser, Depends(get_current_user)]) -> CurrentUser:
        if user.role not in permitted:
            # Logged: a logged-in user probing endpoints above their role is worth seeing.
            logger.warning(
                "role not permitted",
                extra={"event": "auth_forbidden", "user_id": user.id, "role": user.role.value,
                       "required": sorted(r.value for r in permitted)},
            )  # fmt: skip
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
        return user

    return Depends(checker)
