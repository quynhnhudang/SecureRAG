-- 004: Phase 3. Guardrail records, injection flags on chunks, approval-gated email drafts.

-- What the guardrails noticed on each request (prompt-injection heuristics on the question,
-- the cloud sensitivity policy narrowing retrieval). Flags are recorded, not acted on:
-- authorization never depends on them. Adding a column fires no row triggers, so the
-- append-only rules from 003 are unaffected.
ALTER TABLE audit_log ADD COLUMN guardrail_flags JSONB NOT NULL DEFAULT '[]';

-- Names of the injection heuristics a chunk matched at ingestion time (empty = clean).
-- Flagged chunks are excluded from retrieval while QUARANTINE_FLAGGED_CHUNKS=true.
ALTER TABLE chunks ADD COLUMN injection_flags TEXT[] NOT NULL DEFAULT '{}';

-- Email drafts proposed by the model. The model can only cause a row to be INSERTED as
-- pending_approval; approval needs an authenticated human (staff, registrar or admin), and
-- sending is simulated by the API after approval. Recipients are office codes from a fixed
-- allow-list; the actual addresses live in code, so a model can never choose an address.
CREATE TABLE email_drafts (
    id                  BIGSERIAL PRIMARY KEY,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_id          UUID NOT NULL UNIQUE,          -- audit_log row of the creation
    created_by          INTEGER NOT NULL REFERENCES users (id),
    recipient_office    TEXT NOT NULL CHECK (recipient_office IN
        ('registrar', 'financial_aid', 'human_resources', 'business_office',
         'dean_of_students')),
    subject             TEXT NOT NULL
        CHECK (length(subject) BETWEEN 1 AND 150 AND subject !~ '[\r\n]'),
    body                TEXT NOT NULL CHECK (length(body) BETWEEN 1 AND 4000),
    status              TEXT NOT NULL DEFAULT 'pending_approval'
        CHECK (status IN ('pending_approval', 'approved')),
    approved_by         INTEGER REFERENCES users (id),
    approved_at         TIMESTAMPTZ,
    approval_request_id UUID UNIQUE,                   -- audit_log row of the approval
    -- An approved draft always records who approved it, when, and in which request.
    CHECK ((status = 'approved') = (approved_by IS NOT NULL AND approved_at IS NOT NULL
                                    AND approval_request_id IS NOT NULL)),
    -- Separation of duties: whoever asked for the draft cannot be the one who approves it.
    -- The API checks this first (clear 403); this constraint is the backstop.
    CHECK (approved_by IS NULL OR approved_by <> created_by)
);

-- The only change ever allowed to a draft is pending_approval -> approved, with the draft's
-- content untouched. So "what was approved" is exactly "what was proposed", and an
-- approval can't be reverted or re-pointed at someone else. Deletes are rejected too.
CREATE OR REPLACE FUNCTION email_drafts_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'email_drafts rows cannot be deleted';
    END IF;
    IF OLD.status <> 'pending_approval' OR NEW.status <> 'approved'
       OR NEW.recipient_office IS DISTINCT FROM OLD.recipient_office
       OR NEW.subject IS DISTINCT FROM OLD.subject
       OR NEW.body IS DISTINCT FROM OLD.body
       OR NEW.created_by IS DISTINCT FROM OLD.created_by
       OR NEW.created_at IS DISTINCT FROM OLD.created_at
       OR NEW.request_id IS DISTINCT FROM OLD.request_id THEN
        RAISE EXCEPTION 'email_drafts: only pending_approval -> approved is allowed';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER email_drafts_guard
    BEFORE UPDATE OR DELETE ON email_drafts
    FOR EACH ROW EXECUTE FUNCTION email_drafts_guard();
