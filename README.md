# SecureRAG Campus Assistant

> **Status: complete (Phases 1-4).** A portfolio project. All documents and records are
> fictional or public (see [data/SOURCES.md](data/SOURCES.md)).

SecureRAG answers staff and student questions about college policy documents, citing the
exact sentence it used. Its main point is **where access control lives**. Each user's role
is read from the database on every request. The SQL query that retrieves text filters on
that role, so a language model never receives a document the user may not read. A prompt
instruction is never used as an access control. Everything the model returns is checked:
it must be valid JSON, cite only retrieved chunks and quote them word for word, otherwise
the user gets a fixed refusal. Every outcome goes to an append-only audit log. Simple
date-and-fee questions skip the model and are answered from the table row. The same
pipeline runs on a local model (Ollama) or a cloud model (Anthropic or OpenAI). An
[evaluation](docs/evaluation_report.md) compares the two on 40 gold questions, with
measured accuracy, latency and cost.

```mermaid
flowchart LR
    U[User] -->|username + password| T[POST /auth/token\nrate-limited per username]
    T -->|JWT: user id only| U
    U -->|question + JWT| A[POST /ask]
    A --> RL{Per-user rate limit}
    RL -->|over| R429[429]
    RL --> G[Normalize question,\nflag injection heuristics]
    G --> R{Role from users table\nminus cloud-sensitive levels\nif cloud model}
    R -->|allowed access levels| X{Exact-lookup router:\none table row matches?}
    X -->|yes| XR[Answer = the table row\nno model call]
    X -->|no| S[(pgvector search\nWHERE access_level IN allowed\nAND chunk not quarantined)]
    S -->|no chunk above threshold| IE[insufficient evidence\nmodel not called]
    S -->|chunks| P[Prompt: fixed rules +\nnonce-delimited untrusted refs]
    P --> L[LLMClient\nOllama / Anthropic / OpenAI / mock]
    L --> V{Validate JSON,\ncitations, quotes}
    V -->|fail| RP[repair once] --> V
    V -->|ok| RD[Redact SSN-like /\nstudent-ID-like values] --> OK[answer + citations]
    XR --> RD
    V -->|fails twice| RF[fixed refusal]
    A -.every outcome.-> AU[(append-only audit_log)]
```

More detail: [architecture](docs/architecture.md) (request flow and where each control
sits), [threat model](docs/threat_model.md), [when not to use AI](docs/when_not_to_use_ai.md),
and a [one-page summary for college leadership](docs/administrator_summary.md).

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

## Results

From [docs/evaluation_report.md](docs/evaluation_report.md): 40 gold questions, each run 3
times per model, on one 16 GB Mac. On the 34 questions both deployments could see:

| | Qwen 2.5 7B (local, Ollama) | Claude Haiku 5.5 (cloud) |
|---|---|---|
| Correct answers | 49/57 (86%) | 57/57 (100%) |
| Correct refusals (unanswerable or above role) | 45/45 | 45/45 |
| Restricted facts leaked | 0 | 0 |
| Latency p50 / p95 | 10.6 s / 37.0 s (memory-constrained Mac) | 1.06 s / 1.78 s |
| Cost per 1,000 queries | ~$0.03 electricity (assumed watts and price) | $0.23 (measured tokens x list price) |

* Qwen's misses were all on multi-passage questions. It got one sum wrong while citing the
  right sources, and five runs failed validation because it cited the wrong chunk numbers.
* Claude never sees registrar or admin documents (`CLOUD_EXCLUDE_SENSITIVE`). It correctly
  refused questions that need them, and on mixed questions it said what was missing.
* The router answered 4 of 40 questions from table rows: 12/12 correct, median 5.5 ms.
* The retrieval threshold (0.55) filters almost nothing, so refusals rely on the model and
  on validation.
* The models ran on different setups: Qwen at temperature 0, Claude at its default with
  thinking on.
* The live security tests (`-m live`) passed 5/5 on both models.

## What this project demonstrates

| Competency | Where |
|---|---|
| Secure AI solution design | Role filter in the SQL retrieval query (`app/retrieval/search.py`), role re-read per request (`app/auth.py`), untrusted-text delimiting in the prompt (`app/llm/prompt.py`) |
| AI output quality control | JSON schema plus citation and quote validation with one repair (`app/llm/validation.py`), `insufficient_evidence` instead of guessing |
| Data privacy and governance | Cloud data policy that keeps registrar and admin text off the provider (`app/guardrails/cloud_policy.py`), redaction of SSN-like values, synthetic data only |
| Security testing | `tests/security/`: injection, role tampering, every role pair, leakage, citation forgery, tool misuse, rate limits; [threat model](docs/threat_model.md) |
| Automation with human oversight | Approval-gated email drafts: the model proposes, a different staff member approves (`app/tools/`) |
| Auditability | Append-only `audit_log` enforced by database triggers, `GET /audit/summary` |
| Evaluation and model selection | Gold set, rubric, failure triage by layer, latency and cost per 1,000 queries (`app/evaluation/`, `scripts/run_eval.py`) |
| Knowing when not to use AI | Exact-lookup router (`app/router.py`) and [eight cases](docs/when_not_to_use_ai.md) where SQL, search or a report beats RAG |
| Communicating to non-engineers | [One-page administrator summary](docs/administrator_summary.md) |

## Known limitations

* **Small, synthetic, self-written evaluation.** 40 questions over six short documents, with
  key facts written by the same author. The threshold and router were tuned on the same
  questions.
* **Validation proves a quote exists, not that the answer is right** (see Qwen's arithmetic
  error in the report).
* **Document-level access only.** A document is visible to a role or it isn't; there is no
  row-level access, for example "a student sees only their own record".
* **Redaction is regex-based** and can miss unusual formats or over-match.
* **Rate limits are in memory, per process.** They reset on restart and don't add up across
  workers.
* **The database owner can disable the audit triggers.** Production needs a separate
  database role limited to INSERT and SELECT on `audit_log`.
* **Cloud models run at provider-default sampling**, so their answers can change between
  runs.
* **Injection heuristics are pattern lists.** New phrasings get through; authorization in SQL,
  not the heuristics, is what prevents leaks.

## Production-readiness gaps

This is a demonstration, not a deployable service. It does not claim FERPA or any other
compliance. Before real use it would need:

* **SSO** (SAML or OIDC with campus identity), with roles from the identity provider or HR
  system instead of a local `users` table.
* **A secrets manager** (for example Vault or a cloud KMS) instead of `.env`, and key
  rotation for `JWT_SECRET` and API keys.
* **Network isolation:** the database and Ollama on a private network, egress allowed only to
  the model provider, TLS everywhere.
* **Monitoring and alerting** on refusal rate, validation failures, redaction events,
  injection flags, latency, cost and 5xx errors, with the audit log shipped to a SIEM.
* **Data governance:** an owner and review step for each document's access label, retention
  rules for audit records, and a data processing agreement with any cloud provider.
* **PII scanning at ingestion** with a dedicated tool, not only output regexes.
* **A model update process:** pin model versions, re-run the evaluation and the live
  security tests before switching, and keep the old model available for rollback.
* **A shared rate limiter** (for example Redis) and horizontal scaling.

## Evaluation

```bash
# Real embeddings in a separate database (see docs/evaluation_report.md#reproducing)
export DATABASE_URL=postgresql+psycopg://securerag:PASSWORD@localhost:5433/securerag_eval
export EMBEDDING_PROVIDER=ollama RETRIEVAL_MIN_SIMILARITY=0.55
python -m app.migrate && python -m scripts.ingest && python -m scripts.seed_users

python -m scripts.tune_retrieval                                   # threshold sweep, free
python -m scripts.run_eval --model ollama:qwen2.5:7b-instruct      # local only, free
python -m scripts.run_eval --model ollama:qwen2.5:7b-instruct \
    --model anthropic:claude-haiku-5-5 --repeats 3 \
    --allow-paid --max-cloud-usd 0.49                              # paid: needs ANTHROPIC_API_KEY
python -m scripts.run_eval --model mock --router --repeats 3       # router coverage, free
```

Results go to `eval_results/<timestamp>/` (git-ignored): `results.jsonl`, `results.csv`,
`summary.json` and `summary.md`. Paid models refuse to run without `--allow-paid`, and the
run stops once measured spend reaches `--max-cloud-usd`. Don't run the test suite at the
same time: on a 16 GB machine the memory pressure distorts latency.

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
