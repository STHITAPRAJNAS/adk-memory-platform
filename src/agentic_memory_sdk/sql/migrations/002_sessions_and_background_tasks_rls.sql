-- =============================================================================
-- Migration 002: Multi-Pod CAS Sessions, User Session State & Background Tasks
--                with Fail-Closed FORCE ROW LEVEL SECURITY for `platform_app_user`
-- =============================================================================

CREATE TABLE IF NOT EXISTS platform_agent_sessions (
    tenant_id                TEXT NOT NULL,
    app_name                 TEXT NOT NULL,
    user_id                  TEXT NOT NULL,
    session_id               TEXT NOT NULL,
    state_json               JSONB NOT NULL DEFAULT '{}'::jsonb,
    events_json              JSONB NOT NULL DEFAULT '[]'::jsonb,
    rolling_summary          TEXT NOT NULL DEFAULT '',
    compacted_event_count    INTEGER NOT NULL DEFAULT 0,
    consolidated_event_count INTEGER NOT NULL DEFAULT 0,
    revision                 INTEGER NOT NULL DEFAULT 0,
    created_at_epoch         DOUBLE PRECISION NOT NULL DEFAULT (EXTRACT(EPOCH FROM NOW())),
    last_update_epoch        DOUBLE PRECISION NOT NULL DEFAULT (EXTRACT(EPOCH FROM NOW())),
    expires_at_epoch         DOUBLE PRECISION,
    checkpoint_blob_b64      TEXT,
    PRIMARY KEY (tenant_id, app_name, user_id, session_id)
);

ALTER TABLE platform_agent_sessions
    ADD COLUMN IF NOT EXISTS revision INTEGER NOT NULL DEFAULT 0;

ALTER TABLE platform_agent_sessions
    ADD COLUMN IF NOT EXISTS checkpoint_blob_b64 TEXT;

CREATE INDEX IF NOT EXISTS idx_agent_sessions_lookup
    ON platform_agent_sessions (tenant_id, app_name, user_id, last_update_epoch ASC);

CREATE TABLE IF NOT EXISTS platform_user_session_state (
    tenant_id         TEXT NOT NULL,
    app_name          TEXT NOT NULL,
    user_id           TEXT NOT NULL,
    user_state_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at_epoch  DOUBLE PRECISION NOT NULL DEFAULT (EXTRACT(EPOCH FROM NOW())),
    PRIMARY KEY (tenant_id, app_name, user_id)
);

CREATE TABLE IF NOT EXISTS platform_background_tasks (
    task_id         TEXT PRIMARY KEY,
    task_type       TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    app_name        TEXT NOT NULL,
    user_id         TEXT NOT NULL DEFAULT 'system',
    status          TEXT NOT NULL,
    attempts        INTEGER NOT NULL DEFAULT 0,
    max_attempts    INTEGER NOT NULL DEFAULT 3,
    created_at      TEXT NOT NULL,
    started_at      TEXT,
    finished_at     TEXT,
    duration_ms     DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    payload_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    result          JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_error      TEXT
);

CREATE INDEX IF NOT EXISTS idx_bg_tasks_tenant_status
    ON platform_background_tasks (tenant_id, status, created_at DESC);

ALTER TABLE platform_agent_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_agent_sessions FORCE ROW LEVEL SECURITY;

ALTER TABLE platform_user_session_state ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_user_session_state FORCE ROW LEVEL SECURITY;

ALTER TABLE platform_background_tasks ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_background_tasks FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS sessions_tenant_isolation_policy ON platform_agent_sessions;
DROP POLICY IF EXISTS agent_sessions_tenant_policy ON platform_agent_sessions;
CREATE POLICY agent_sessions_tenant_policy ON platform_agent_sessions
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS user_session_state_tenant_isolation_policy ON platform_user_session_state;
DROP POLICY IF EXISTS user_session_state_tenant_policy ON platform_user_session_state;
CREATE POLICY user_session_state_tenant_policy ON platform_user_session_state
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS bg_tasks_tenant_isolation_policy ON platform_background_tasks;
DROP POLICY IF EXISTS bg_tasks_tenant_policy ON platform_background_tasks;
CREATE POLICY bg_tasks_tenant_policy ON platform_background_tasks
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

GRANT SELECT, INSERT, UPDATE, DELETE ON
    platform_agent_sessions,
    platform_user_session_state,
    platform_background_tasks
TO platform_app_user;
