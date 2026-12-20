-- 005: Phase 4. Which path produced each /ask response.
--
-- 'rag'          embeddings + retrieval + model + validation (the default path)
-- 'exact_lookup' a table row matched an exact-lookup question (app/router.py); no
--                embedding and no model call. Lets an admin see how much traffic needs no
--                model at all (docs/when_not_to_use_ai.md).
-- Existing rows get 'rag', which is what produced them. Adding a column fires no row
-- triggers, so the append-only rules from 003 are unaffected.
ALTER TABLE audit_log ADD COLUMN answer_route TEXT NOT NULL DEFAULT 'rag'
    CHECK (answer_route IN ('rag', 'exact_lookup'));
