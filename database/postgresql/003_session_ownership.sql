BEGIN;

-- The authoritative owner of a conversation. One row per session id, inserted
-- with ON CONFLICT DO NOTHING so that exactly one of several concurrent first
-- requests becomes the owner; the row is never updated afterwards.
CREATE TABLE IF NOT EXISTS ai_session_owners (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    origin TEXT NOT NULL,
    claimed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_ai_session_owners_user ON ai_session_owners (user_id);

COMMIT;
