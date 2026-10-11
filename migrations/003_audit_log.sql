-- 003: append-only audit log plus a daily summary view.
--
-- Append-only is enforced by the database, not just by application convention: triggers
-- reject UPDATE, DELETE and TRUNCATE. Residual risk (documented in docs/threat_model.md):
-- the table OWNER can still disable triggers. In production the app should connect as a
-- separate role that has only INSERT and SELECT on this table, with migrations run by a
-- different role.

CREATE TABLE audit_log (
    id                    BIGSERIAL PRIMARY KEY,
    ts                    TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_id            UUID NOT NULL UNIQUE,
    user_id               INTEGER REFERENCES users (id),
    username              TEXT,
    role                  TEXT,
    endpoint              TEXT NOT NULL,
    query_text            TEXT,              -- truncated and redacted before insert
    retrieved_chunk_ids   BIGINT[] NOT NULL DEFAULT '{}',
    access_levels_touched TEXT[] NOT NULL DEFAULT '{}',
    model                 TEXT,              -- NULL when the model was not called
    llm_calls             INTEGER NOT NULL DEFAULT 0,
    input_tokens          INTEGER,
    output_tokens         INTEGER,
    latency_ms            INTEGER NOT NULL,
    validation_outcome    TEXT NOT NULL
        CHECK (validation_outcome IN ('valid', 'repaired', 'failed', 'not_run')),
    redaction_events      JSONB NOT NULL DEFAULT '[]',
    refusal_reason        TEXT,              -- NULL means an answer was returned
    http_status           INTEGER NOT NULL
);

CREATE INDEX audit_log_ts_idx ON audit_log (ts);
CREATE INDEX audit_log_user_idx ON audit_log (user_id, ts);

CREATE OR REPLACE FUNCTION audit_log_reject_change() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only (% rejected)', TG_OP;
END;
$$;

CREATE TRIGGER audit_log_no_update_delete
    BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_reject_change();

CREATE TRIGGER audit_log_no_truncate
    BEFORE TRUNCATE ON audit_log
    FOR EACH STATEMENT EXECUTE FUNCTION audit_log_reject_change();

-- Questions per day, refusal rate and validation failures (served by GET /audit/summary).
CREATE VIEW audit_daily_summary AS
SELECT
    date_trunc('day', ts)::date                                        AS day,
    count(*)                                                           AS questions,
    count(*) FILTER (WHERE refusal_reason IS NOT NULL)                 AS refusals,
    round(count(*) FILTER (WHERE refusal_reason IS NOT NULL)::numeric
          / count(*), 3)                                               AS refusal_rate,
    count(*) FILTER (WHERE validation_outcome = 'failed')              AS validation_failures,
    count(*) FILTER (WHERE validation_outcome = 'repaired')            AS validation_repairs,
    count(*) FILTER (WHERE jsonb_array_length(redaction_events) > 0)   AS requests_with_redaction,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)::integer   AS p50_latency_ms,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::integer  AS p95_latency_ms
FROM audit_log
WHERE endpoint = '/ask'
GROUP BY 1;
