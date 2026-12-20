# SecureRAG Campus Assistant

> **Status: Phase 3 of 4.** Ingestion, access-filtered retrieval, login, roles, `/ask`,
> structured-output validation, the audit log, guardrails (injection heuristics,
> quarantine, output redaction, a cloud data policy), an approval-gated email-draft tool,
> rate limiting, an automated security suite and a [threat model](docs/threat_model.md)
> are built and tested. The model evaluation and full documentation (Phase 4) come next.

A role-aware retrieval-augmented generation (RAG) service that answers questions about
(fictional) college policy documents. Access control is enforced in the database query
that retrieves text, before anything can reach a language model.

```mermaid
flowchart LR
    U[User] -->|username + password| T[POST /auth/token\nrate-limited per username]
    T -->|JWT: user id only| U
    U -->|question + JWT| A[POST /ask]
    A --> RL{Per-user rate limit}
    RL -->|over| R429[429]
    RL --> G[Normalize question,\nflag injection heuristics]
    G --> R{Role from users table\nminus cloud-sensitive levels\nif cloud model}
    R -->|allowed access levels| S[(pgvector search\nWHERE access_level IN allowed\nAND chunk not quarantined)]
    S -->|no chunk above threshold| IE[insufficient evidence\nmodel not called]
    S -->|chunks| P[Prompt: fixed rules +\nnonce-delimited untrusted refs]
    P --> L[LLMClient\nOllama / Anthropic / OpenAI / mock]
    L --> V{Validate JSON,\ncitations, quotes}
    V -->|fail| RP[repair once] --> V
    V -->|ok| RD[Redact SSN-like /\nstudent-ID-like values] --> OK[answer + citations]
    V -->|fails twice| RF[fixed refusal]
    A -.every outcome.-> AU[(append-only audit_log)]
```

Email drafts follow a separate path: `POST /drafts` lets the model propose
`{office, subject, body}` (allow-listed office, validated, stored as `pending_approval`);
`GET /drafts/{id}` lets the requester or an approver read it; `POST /drafts/{id}/approve`
needs a staff, registrar or admin user **other than the requester**, and only then is the
email "sent" (appended to a log file).

## Quickstart (local Python + Docker database)

```bash
cp .env.example .env
# In .env set: POSTGRES_PASSWORD, the same password inside DATABASE_URL, and JWT_SECRET.
#   python -c "import secrets; print(secrets.token_urlsafe(48))"   # random value
# No Ollama yet? Also set: EMBEDDING_PROVIDER=hashing, RETRIEVAL_MIN_SIMILARITY=0.05,
# LLM_PROVIDER=mock
# Port 5432 taken by another Postgres? Set POSTGRES_PORT=5433 and use :5433 in DATABASE_URL.

docker compose up -d db
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.lock && pip install --no-deps -e .   # exact tested versions

python -m app.migrate              # creates/updates tables (safe to re-run)
python -m scripts.ingest           # loads documents (safe to re-run)
python -m scripts.seed_users       # prints one password per demo user, ONCE

uvicorn app.main:app --reload      # then open http://localhost:8000/docs
```

In the interactive docs, click **Authorize**, log in as `demo_public` or `demo_staff`, and
try **POST /ask** with `{"question": "How many hours of paid sick leave do employees accrue?"}`.
The staff user gets a cited answer; the public user gets "insufficient evidence", because
the HR policy is never retrieved for them.

### Using a real model

| Setting | Local (private) | Cloud |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `cloud` |
| Model | `OLLAMA_MODEL` (default `qwen2.5:7b-instruct`; run `ollama pull` first) | `CLOUD_PROVIDER=anthropic` or `openai`; `CLOUD_MODEL` optional |
| Key | none | `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` |
| Where your text goes | stays on your machine | sent to the provider |

`LLM_PROVIDER=mock` is a word-matching stand-in, **not a language model**: it lets you run
the full pipeline without a model, but its answers say nothing about real quality.

## Roles

| Role | Can retrieve |
|---|---|
| public | public |
| staff | public, staff |
| registrar | public, registrar |
| admin | public, staff, registrar, admin |

No inheritance: a registrar cannot read staff HR policy. The role is read from the `users`
table on every request; tokens contain only the user id.

## Endpoints

| Method | Path | Who |
|---|---|---|
| POST | `/auth/token` | anyone (OAuth2 password form) |
| POST | `/ask` | any logged-in user (rate-limited) |
| POST | `/drafts` | any logged-in user (rate-limited, shares the `/ask` budget) |
| GET | `/drafts/{id}` | the requester, or staff, registrar or admin (others get 404) |
| POST | `/drafts/{id}/approve` | staff, registrar or admin, never the requester |
| GET | `/audit/summary` | admin only |
| GET | `/health` | anyone |

## Guardrails and limits

| Setting | Default | Effect |
|---|---|---|
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_S` | 10 / 60 | Per-user limit on `/ask` + `/drafts` (in memory, per process) |
| `LOGIN_RATE_LIMIT_ATTEMPTS` / `LOGIN_RATE_LIMIT_WINDOW_S` | 5 / 60 | Per-username login attempts, counted before the password check |
| `QUARANTINE_FLAGGED_CHUNKS` | true | Chunks matching injection heuristics at ingestion are never retrieved |
| `CLOUD_EXCLUDE_SENSITIVE` | true | With `LLM_PROVIDER=cloud`, registrar/admin documents are never retrieved, so never sent to the provider |
| `MAX_QUESTION_CHARS` | 1000 | Longer questions are rejected before any work |

Prompt-injection heuristics on questions are **recorded in the audit log, never used to
block**: authorization is already enforced in SQL, so blocking would only refuse honest
questions. Output redaction applies to every role. See the
[threat model](docs/threat_model.md) for each control, its test and its residual risk.

## Tests

```bash
pytest tests/unit                  # no database needed

# Everything else needs an EMPTY database whose name contains "test":
docker compose exec db createdb -U securerag securerag_test
TEST_DATABASE_URL=postgresql+psycopg://securerag:PASSWORD@localhost:5433/securerag_test pytest

pytest tests/security              # the security suite only (same TEST_DATABASE_URL)
pytest -m live tests/security -s   # real model from .env (LLM_PROVIDER=ollama or cloud)

ruff check . && ruff format --check . && mypy
```

Use the port from `POSTGRES_PORT` in your `.env`. Database tests drop and recreate every
table in the `TEST_DATABASE_URL` database.

## Dependencies

`pyproject.toml` lists minimum versions; `requirements.lock` (runtime, used by the
Dockerfile) and `requirements-dev.lock` (runtime + test and lint tools) pin every package to
the versions the test suite last passed with. To upgrade, run `scripts/update_lock.sh`
(needs `python3.11`, the oldest supported Python), then the full test suite, ruff and mypy,
and commit the new lock files together with any code changes.
