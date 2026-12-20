# Architecture

How a request moves through SecureRAG Campus Assistant, and where each control sits.
Code paths are given so every box can be checked against the source. The
[threat model](threat_model.md) lists the test that verifies each control.

## Components

| Component | What it is | Code |
|---|---|---|
| API | FastAPI app: login, `/ask`, drafts, audit summary, health | `app/main.py` |
| Database | PostgreSQL 16 + pgvector: documents, chunks with embeddings and access levels, users, append-only audit log, email drafts | `migrations/001`-`005` |
| Embedder | `nomic-embed-text` via local Ollama (or a lexical hashing stand-in for tests) | `app/ingestion/embed.py` |
| LLM client | One interface; Ollama (local), Anthropic or OpenAI (cloud), deterministic mocks | `app/llm/` |
| Guardrails | Input normalization and injection heuristics, cloud data policy, output redaction | `app/guardrails/` |
| Exact-lookup router | Answers date/fee/tuition lookups from table rows without a model | `app/router.py` |
| Tools | Approval-gated `draft_email_to_office` | `app/tools/` |

## Ingestion (offline, `python -m scripts.ingest`)

```mermaid
flowchart LR
    F[Markdown / text / PDF files\nwith front matter: document_id,\naccess_level] --> P[Parse into sections\napp/ingestion/parse.py]
    P --> C[Chunk by section,\n~180 words, 30 overlap\nkeeps table rows whole]
    C --> S{Scan each chunk for\ninjection heuristics}
    S -->|flags recorded| E[Embed\n'search_document:' prefix]
    S -->|clean| E
    E --> DB[(chunks: text, embedding,\naccess_level, embedding_model,\ninjection_flags)]
```

* **Access level comes from the document**, set at ingestion and stored on every chunk.
  Nothing at query time can change it.
* **Idempotent:** a fingerprint of the file, chunking settings, embedder and scanner version
  decides whether a document is skipped, inserted or replaced (in one transaction).
* **Quarantine:** chunks that match an injection heuristic keep their flags and are left
  out of retrieval while `QUARANTINE_FLAGGED_CHUNKS=true`.

## `/ask` request flow

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant API as FastAPI
    participant DB as PostgreSQL + pgvector
    participant EMB as Embedder (local)
    participant LLM as LLM (local or cloud)

    U->>API: POST /ask {question} + Bearer JWT
    API->>API: verify JWT signature and expiry (user id only)
    API->>DB: load user, role, is_active
    API->>API: per-user rate limit (429 + audit row if over)
    API->>API: length check, NFKC normalize, strip invisible characters
    API->>API: injection heuristics: FLAG in audit, never block
    API->>API: allowed levels = ROLE_ACCESS[role], minus registrar/admin if cloud model
    API->>DB: exact-lookup router: table rows in allowed, unquarantined chunks
    alt one row answers it
        API-->>U: answered_by=exact_lookup, row quoted verbatim (no model call)
    else
        API->>EMB: embed question ('search_query:' prefix)
        API->>DB: vector search WHERE access_level IN allowed AND not quarantined AND similarity >= threshold
        alt nothing above threshold
            API-->>U: insufficient_evidence (model never called)
        else chunks found
            API->>LLM: fixed rules + chunks in nonce-delimited untrusted blocks + JSON schema
            LLM-->>API: JSON {answer, citations[], insufficient_evidence}
            API->>API: validate schema, citations are retrieved chunks, quotes appear in them
            opt invalid
                API->>LLM: one repair attempt with the errors
            end
            API->>API: redact SSN-like and student-ID-like values (answer and quotes)
            API-->>U: answered / insufficient_evidence / refused (fixed text)
        end
    end
    API->>DB: append-only audit row (every outcome, before the response)
```

### Where each control sits

| Step | Control | Why there | Code |
|---|---|---|---|
| 2-3 | Token holds only the user id; role re-read from the database every request | A changed or deactivated role takes effect immediately; a token can't carry a forged role | `app/auth.py` |
| 4 | Per-user sliding-window rate limit, before any embedding or model call | A flood costs one small INSERT per rejected request, not model time or credit | `app/ratelimit.py`, `app/main.py` |
| 5-6 | Normalize input; injection heuristics flag but don't block | Blocking adds no security (access is decided in SQL) and would refuse honest questions | `app/guardrails/input_checks.py` |
| 7 | Role-to-level mapping, narrowed by the cloud data policy | Restricted text is excluded before retrieval, so it can never reach the model or the provider | `app/auth.py`, `app/guardrails/cloud_policy.py` |
| 8 | Exact-lookup router uses the same levels and quarantine rule | A shortcut must not become a side door around access control | `app/router.py` |
| 11 | `WHERE access_level IN (...)` inside the similarity query | **The authorization boundary.** A prompt instruction is never an access control | `app/retrieval/search.py` |
| 12 | Threshold gate: no evidence, no model call | An empty context invites answers from the model's memory | `app/ask.py` |
| 13 | Retrieved text wrapped in blocks delimited by a per-request random nonce, labelled untrusted | Makes it harder for document text to pose as instructions (defense in depth, not a guarantee) | `app/llm/prompt.py` |
| 15 | Structured output + citation and quote validation + one repair | The answer must cite chunks the user was given and quote them exactly | `app/llm/validation.py` |
| 17 | Output redaction for every role | Last line of defense if sensitive values reach an answer | `app/guardrails/redaction.py` |
| 19 | Append-only audit row for every outcome, written before the response (fail closed) | Every answer is traceable: who, role, chunks retrieved, model, tokens, validation, redactions, route | `app/audit.py`, `migrations/003` |

## Email drafts (approval-gated tool)

```mermaid
sequenceDiagram
    participant R as Requester (any role)
    participant API as FastAPI
    participant LLM as LLM
    participant A as Approver (staff / registrar / admin, not the requester)

    R->>API: POST /drafts {instruction}
    API->>LLM: instruction (no documents retrieved) + strict JSON schema
    LLM-->>API: {recipient_office, subject, body}
    API->>API: Pydantic: office allow-list, no extra fields, one-line subject; redact
    API-->>R: draft id, status pending_approval (nothing sent)
    A->>API: GET /drafts/{id} (others get 404)
    A->>API: POST /drafts/{id}/approve
    API->>API: lock row; 404 / 409 / 403 if self-approval
    API->>API: status approved + simulated send (log file) + audit row, one transaction
```

The model has no token and no code path to the approve endpoint. The database repeats the
rules: an office allow-list `CHECK`, approver ≠ requester `CHECK`, and a trigger that allows
only `pending_approval → approved` with the content unchanged.

## Local versus cloud model

| | Local (Ollama) | Cloud (Anthropic / OpenAI) |
|---|---|---|
| Where prompts go | Stay on the machine running Ollama | Sent to the provider over HTTPS |
| Documents it can see | Everything the asker's role allows | Public and staff only (`CLOUD_EXCLUDE_SENSITIVE=true`) |
| Sampling | Temperature 0 | Provider default (current Claude models reject other values) |
| Cost | Hardware and electricity | Per token |

Measured accuracy, latency and cost for both are in the [evaluation report](evaluation_report.md).
