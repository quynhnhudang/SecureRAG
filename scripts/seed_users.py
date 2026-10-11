"""Create one demo user per role, with random passwords printed exactly once.

Usage:
    python -m scripts.seed_users           # creates missing users; existing ones untouched
    python -m scripts.seed_users --reset   # rotates every demo user's password

Passwords are generated with `secrets` at run time, shown on screen once, and stored only
as scrypt hashes. Nothing is written to disk. If you lose them, run with --reset.
"""

from __future__ import annotations

import argparse
import secrets

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import Role, hash_password
from app.config import get_settings
from app.db import make_engine, make_session_factory, session_scope
from app.models import User

DEMO_USERS: dict[str, Role] = {
    "demo_public": Role.PUBLIC,
    "demo_staff": Role.STAFF,
    "demo_registrar": Role.REGISTRAR,
    "demo_admin": Role.ADMIN,
}


def seed_users(session: Session, reset: bool = False) -> dict[str, str | None]:
    """Return {username: new_password}, or None for users left unchanged."""
    result: dict[str, str | None] = {}
    for username, role in DEMO_USERS.items():
        user = session.scalar(select(User).where(User.username == username))
        if user is not None and not reset:
            result[username] = None
            continue
        password = secrets.token_urlsafe(12)
        if user is None:
            session.add(User(username=username, password_hash=hash_password(password), role=role))
        else:
            user.password_hash = hash_password(password)
            user.role = role  # also repairs a demo account whose role was changed by hand
            user.is_active = True
        result[username] = password
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Create demo users (one per role).")
    parser.add_argument("--reset", action="store_true", help="rotate all demo passwords")
    args = parser.parse_args()

    factory = make_session_factory(make_engine(get_settings().database_url))
    with session_scope(factory) as session:
        created = seed_users(session, reset=args.reset)

    print(f"{'username':<16} {'role':<10} password")
    for username, password in created.items():
        shown = password if password else "(unchanged; run with --reset to rotate)"
        print(f"{username:<16} {DEMO_USERS[username].value:<10} {shown}")
    if any(created.values()):
        print("\nThese passwords are shown only now and are not stored anywhere in plain text.")


if __name__ == "__main__":
    main()
