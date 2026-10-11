-- 002: application users.
--
-- * The role lives ONLY here, server side. Tokens carry the user id, never the role, so a
--   client cannot claim a role by editing a token, a header or a request body.
-- * Passwords are stored as salted scrypt hashes (see app/auth.py), never in plain text.
-- * is_active lets an administrator cut off a user immediately: every request re-reads
--   this row, so an already-issued token stops working as soon as the flag flips.

CREATE TABLE users (
    id            SERIAL PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE CHECK (username ~ '^[a-z0-9_]{3,64}$'),
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('public', 'staff', 'registrar', 'admin')),
    is_active     BOOLEAN NOT NULL DEFAULT true,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
