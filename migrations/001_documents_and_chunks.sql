-- 001: documents and their embedded chunks.
--
-- Design notes (see docs/architecture.md):
-- * access_level is stored on EVERY chunk (denormalized from the document) so the
--   authorization filter and the vector search run in one query on one table.
-- * A composite foreign key guarantees a chunk can never carry a different
--   access_level than its parent document, and ON UPDATE CASCADE means
--   reclassifying a document reclassifies all of its chunks atomically.
-- * There is deliberately NO approximate (HNSW/IVFFlat) index yet. With an ANN
--   index, pgvector applies the WHERE filter after the index returns candidates,
--   which can silently return fewer than k rows for low-privilege users. At this
--   corpus size an exact scan is fast and always correct.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    document_id        TEXT PRIMARY KEY,
    title              TEXT NOT NULL,
    source             TEXT NOT NULL,              -- path relative to the data directory
    access_level       TEXT NOT NULL
        CHECK (access_level IN ('public', 'staff', 'registrar', 'admin')),
    content_sha256     TEXT NOT NULL,              -- hash of the raw file bytes
    ingest_fingerprint TEXT NOT NULL,              -- content + chunking params + embedding model
    chunk_count        INTEGER NOT NULL CHECK (chunk_count >= 0),
    ingested_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, access_level)             -- target of the composite FK below
);

CREATE TABLE chunks (
    id              BIGSERIAL PRIMARY KEY,
    document_id     TEXT NOT NULL,
    chunk_index     INTEGER NOT NULL CHECK (chunk_index >= 0),
    section         TEXT NOT NULL,
    access_level    TEXT NOT NULL,
    source          TEXT NOT NULL,
    content         TEXT NOT NULL,
    embedding       vector(768) NOT NULL,          -- must equal EMBEDDING_DIM
    embedding_model TEXT NOT NULL,
    UNIQUE (document_id, chunk_index),
    FOREIGN KEY (document_id, access_level)
        REFERENCES documents (document_id, access_level)
        ON UPDATE CASCADE ON DELETE CASCADE
);

-- Speeds up the authorization filter; the vector scan then runs over allowed rows only.
CREATE INDEX chunks_access_level_idx ON chunks (access_level, embedding_model);
