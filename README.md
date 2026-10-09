# SecureRAG Campus Assistant

> **Status: Phase 1 of 4 (in progress).** Ingestion and access-filtered retrieval are built
> and tested. Authentication, the `/ask` endpoint, guardrails, the security suite and the
> model evaluation arrive in Phases 2-4. This README will be completed in Phase 4.

A role-aware retrieval-augmented generation (RAG) service that answers questions about
(fictional) college policy documents. Access control is enforced in the database query
that retrieves text, before anything can reach a language model.

## Phase 1 quickstart (local Python + Postgres)

```bash
cp .env.example .env              # then set POSTGRES_PASSWORD and DATABASE_URL
docker compose up -d db           # Postgres 16 + pgvector on 127.0.0.1:5432
pip install -e ".[dev]"

python -m scripts.generate_synthetic_data   # regenerates data/synthetic (deterministic)
python -m app.migrate                       # creates tables
ollama pull nomic-embed-text                # or set EMBEDDING_PROVIDER=hashing to skip
python -m scripts.ingest                    # safe to re-run; unchanged docs are skipped

python -m scripts.search "last day to withdraw in fall" --levels public
```

Or run the API container too: `docker compose up --build`, then `curl localhost:8000/health`.

## Tests

```bash
# Unit tests only (no database needed):
pytest tests/unit -m "not db"

# Unit + database tests (needs an empty Postgres database with pgvector available):
TEST_DATABASE_URL=postgresql+psycopg://USER:PASS@localhost:5432/securerag_test pytest
```

Database tests drop and recreate the tables in the `TEST_DATABASE_URL` database, so never
point it at a database you care about.
