# SecureRAG Campus Assistant

> **Status: Phase 2 of 4.** Ingestion, access-filtered retrieval, login, roles, the `/ask`
> endpoint, structured-output validation and the audit log are built and tested.
> Guardrails, the approval-gated tool, rate limiting, the security suite and threat model
> (Phase 3), and the model evaluation and full documentation (Phase 4) come next.

A role-aware retrieval-augmented generation (RAG) service that answers questions about
(fictional) college policy documents. Access control is enforced in the database query
that retrieves text, before anything can reach a language model.

```mermaid
flowchart LR
    U[User] -->|username + password| T[POST /auth/token]
    T -->|JWT: user id only| U
    U -->|question + JWT| A[POST /ask]
    A --> R{Role from users table}
    R -->|allowed access levels| S[(pgvector search\nWHERE access_level IN allowed)]
    S -->|no chunk above threshold| IE[insufficient evidence\nmodel not called]
    S -->|chunks| P[Prompt: fixed rules +\nnonce-delimited untrusted refs]
    P --> L[LLMClient\nOllama / Anthropic / OpenAI / mock]
    L --> V{Validate JSON,\ncitations, quotes}
    V -->|fail| RP[repair once] --> V
    V -->|ok| OK[answer + citations]
    V -->|fails twice| RF[fixed refusal]
    A -.every outcome.-> AU[(append-only audit_log)]
```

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
pip install -e ".[dev]"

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
| POST | `/ask` | any logged-in user |
| GET | `/audit/summary` | admin only |
| GET | `/health` | anyone |

## Tests

```bash
pytest tests/unit                  # no database needed

# Unit + database/API tests. Needs an EMPTY database whose name contains "test":
docker compose exec db createdb -U securerag securerag_test
TEST_DATABASE_URL=postgresql+psycopg://securerag:PASSWORD@localhost:5432/securerag_test pytest

ruff check . && mypy
```

Database tests drop and recreate every table in the `TEST_DATABASE_URL` database.
