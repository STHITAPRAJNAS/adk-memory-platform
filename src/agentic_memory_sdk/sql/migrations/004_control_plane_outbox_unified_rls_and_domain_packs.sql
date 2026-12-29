-- =============================================================================
-- Migration 004: Complete Fail-Closed RLS on Control-Plane, Outbox & Unified PG
--                Tables, Multi-Pod Outbox Lease/Backoff, Durable Domain Pack &
--                Ontology Audit Catalog, and Partition DoS Guardrails
-- =============================================================================

-- 1. Guard `provision_tenant_memory_partitions` against arbitrary tenant-ID catalog-bloat DoS
CREATE OR REPLACE FUNCTION provision_tenant_memory_partitions(p_tenant_id TEXT)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    raw_clean TEXT;
    safe_suffix TEXT;
    bound_expr TEXT;
    has_ep_part BOOLEAN;
    has_seed_part BOOLEAN;
    current_part_cnt INTEGER;
    max_parts INTEGER;
BEGIN
    IF p_tenant_id IS NULL
       OR length(btrim(p_tenant_id)) = 0
       OR length(p_tenant_id) > 128
       OR p_tenant_id ~ E'[\\x00-\\x1F]' THEN
        RAISE EXCEPTION 'Invalid tenant_id for partition provisioning';
    END IF;

    max_parts := LEAST(
        GREATEST(
            COALESCE(
                NULLIF(current_setting('app.max_tenant_partitions', true), '')::INTEGER,
                2000
            ),
            10
        ),
        10000
    );

    raw_clean := regexp_replace(lower(p_tenant_id), '[^a-z0-9_]', '_', 'g');
    safe_suffix := CASE
        WHEN length(raw_clean) > 28 OR raw_clean <> p_tenant_id
            THEN left(raw_clean, 28) || '_' || substr(md5(p_tenant_id), 1, 10)
        ELSE raw_clean
    END;
    bound_expr := format('FOR VALUES IN (%L)', p_tenant_id);

    SELECT EXISTS (
        SELECT 1
        FROM pg_inherits i
        JOIN pg_class c ON c.oid = i.inhrelid
        WHERE i.inhparent = 'public.episodic_memories'::regclass
          AND pg_get_expr(c.relpartbound, c.oid) = bound_expr
    ) INTO has_ep_part;

    IF NOT has_ep_part THEN
        SELECT COUNT(*)::INTEGER
        INTO current_part_cnt
        FROM pg_inherits
        WHERE inhparent = 'public.episodic_memories'::regclass;

        IF current_part_cnt >= max_parts THEN
            RAISE EXCEPTION 'Maximum tenant partition limit (%) reached', max_parts;
        END IF;

        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS public.episodic_memories_%s PARTITION OF public.episodic_memories FOR VALUES IN (%L)',
            safe_suffix, p_tenant_id
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS idx_episodic_%s_hnsw ON public.episodic_memories_%s USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)',
            safe_suffix, safe_suffix
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS idx_episodic_%s_tsv ON public.episodic_memories_%s USING gin (content_tsv)',
            safe_suffix, safe_suffix
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS idx_episodic_%s_scope ON public.episodic_memories_%s (app_name, user_id, created_at DESC)',
            safe_suffix, safe_suffix
        );
    END IF;

    SELECT EXISTS (
        SELECT 1
        FROM pg_inherits i
        JOIN pg_class c ON c.oid = i.inhrelid
        WHERE i.inhparent = 'public.graph_seed_index'::regclass
          AND pg_get_expr(c.relpartbound, c.oid) = bound_expr
    ) INTO has_seed_part;

    IF NOT has_seed_part THEN
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS public.graph_seed_index_%s PARTITION OF public.graph_seed_index FOR VALUES IN (%L)',
            safe_suffix, p_tenant_id
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS idx_seed_%s_hnsw ON public.graph_seed_index_%s USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)',
            safe_suffix, safe_suffix
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS idx_seed_%s_tsv ON public.graph_seed_index_%s USING gin (summary_tsv)',
            safe_suffix, safe_suffix
        );
        EXECUTE format(
            'CREATE INDEX IF NOT EXISTS idx_seed_%s_ns_class ON public.graph_seed_index_%s (namespace, entity_class)',
            safe_suffix, safe_suffix
        );
    END IF;
END;
$$;

GRANT EXECUTE ON FUNCTION provision_tenant_memory_partitions(TEXT) TO platform_app_user;

-- 2. Upgrade `graph_transactional_outbox` with multi-pod crash-safe lease & exponential backoff columns
ALTER TABLE graph_transactional_outbox
    ADD COLUMN IF NOT EXISTS locked_until TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS next_retry_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS locked_by TEXT;

CREATE INDEX IF NOT EXISTS idx_outbox_lease_ready
    ON graph_transactional_outbox (status, next_retry_at, locked_until, created_at)
    WHERE status IN ('PENDING', 'RETRY', 'PROCESSING', 'DEAD_LETTER');

-- 3. Upgrade `platform_domain_packs` (composite `(tenant_id, pack_id)` PK) & create durable `platform_ontology_audit_log`
ALTER TABLE platform_domain_packs
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT '*',
    ADD COLUMN IF NOT EXISTS certified BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

DO $$
DECLARE
    pk_cols TEXT[];
BEGIN
    SELECT array_agg(a.attname ORDER BY array_position(i.indkey, a.attnum))
    INTO pk_cols
    FROM pg_index i
    JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
    WHERE i.indrelid = 'public.platform_domain_packs'::regclass
      AND i.indisprimary;

    IF pk_cols IS DISTINCT FROM ARRAY['tenant_id', 'pack_id'] THEN
        ALTER TABLE public.platform_domain_packs DROP CONSTRAINT IF EXISTS platform_domain_packs_pkey;
        ALTER TABLE public.platform_domain_packs ADD PRIMARY KEY (tenant_id, pack_id);
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS platform_ontology_audit_log (
    entry_id     TEXT PRIMARY KEY,
    tenant_id    TEXT NOT NULL DEFAULT '*',
    pack_id      TEXT NOT NULL,
    action       TEXT NOT NULL,
    actor        TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ontology_audit_tenant_created
    ON platform_ontology_audit_log (tenant_id, created_at DESC);

-- 4. Ensure Unified-PostgreSQL Playbook & Bi-Temporal Graph tables exist with `user_id` lineage
CREATE TABLE IF NOT EXISTS platform_playbooks (
    tenant_id           TEXT NOT NULL,
    playbook_id         TEXT NOT NULL,
    namespace           TEXT NOT NULL,
    app_name            TEXT NOT NULL,
    trigger_intent      TEXT NOT NULL,
    workflow_steps      JSONB NOT NULL,
    resolution_summary  TEXT NOT NULL,
    success_count       INTEGER NOT NULL DEFAULT 1,
    embedding           VECTOR(1536),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, playbook_id)
);

CREATE TABLE IF NOT EXISTS platform_graph_vertices (
    tenant_id       TEXT NOT NULL,
    vertex_id       TEXT NOT NULL,
    namespace       TEXT NOT NULL,
    entity_class    TEXT NOT NULL,
    upper_class     TEXT NOT NULL,
    canonical_name  TEXT NOT NULL,
    summary         TEXT NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, vertex_id)
);

CREATE TABLE IF NOT EXISTS platform_graph_edges (
    tenant_id           TEXT NOT NULL,
    edge_id             TEXT NOT NULL,
    namespace           TEXT NOT NULL,
    source_vertex_id    TEXT NOT NULL,
    predicate           TEXT NOT NULL,
    target_vertex_id    TEXT NOT NULL,
    fact_summary        TEXT NOT NULL,
    t_valid             TEXT NOT NULL,
    t_invalid           TEXT NOT NULL DEFAULT 'ACTIVE',
    t_created           TEXT NOT NULL,
    confidence          DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    reinforcement_count INTEGER NOT NULL DEFAULT 1,
    source_episode_id   TEXT NOT NULL DEFAULT '',
    source_app          TEXT NOT NULL DEFAULT '',
    user_id             TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (tenant_id, edge_id)
);

CREATE INDEX IF NOT EXISTS idx_pg_graph_edges_lookup
    ON platform_graph_edges (tenant_id, namespace, source_vertex_id, target_vertex_id, t_invalid);

CREATE TABLE IF NOT EXISTS platform_reasoning_traces (
    tenant_id   TEXT NOT NULL,
    run_id      TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    app_name    TEXT NOT NULL,
    user_id     TEXT NOT NULL DEFAULT '',
    namespace   TEXT NOT NULL,
    steps_json  JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, run_id)
);

ALTER TABLE platform_reasoning_traces
    ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT '';

-- 5. Enable & Force Fail-Closed Row-Level Security Across ALL Remaining Tables
ALTER TABLE platform_app_registry ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_app_registry FORCE ROW LEVEL SECURITY;

ALTER TABLE platform_domain_packs ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_domain_packs FORCE ROW LEVEL SECURITY;

ALTER TABLE platform_ontology_audit_log ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_ontology_audit_log FORCE ROW LEVEL SECURITY;

ALTER TABLE graph_transactional_outbox ENABLE ROW LEVEL SECURITY;
ALTER TABLE graph_transactional_outbox FORCE ROW LEVEL SECURITY;

ALTER TABLE platform_playbooks ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_playbooks FORCE ROW LEVEL SECURITY;

ALTER TABLE platform_graph_vertices ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_graph_vertices FORCE ROW LEVEL SECURITY;

ALTER TABLE platform_graph_edges ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_graph_edges FORCE ROW LEVEL SECURITY;

ALTER TABLE platform_reasoning_traces ENABLE ROW LEVEL SECURITY;
ALTER TABLE platform_reasoning_traces FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS app_registry_tenant_policy ON platform_app_registry;
CREATE POLICY app_registry_tenant_policy ON platform_app_registry
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS domain_packs_tenant_policy ON platform_domain_packs;
DROP POLICY IF EXISTS domain_packs_select_policy ON platform_domain_packs;
DROP POLICY IF EXISTS domain_packs_insert_policy ON platform_domain_packs;
DROP POLICY IF EXISTS domain_packs_update_policy ON platform_domain_packs;
DROP POLICY IF EXISTS domain_packs_delete_policy ON platform_domain_packs;

CREATE POLICY domain_packs_select_policy ON platform_domain_packs
    FOR SELECT
    USING (
        NULLIF(current_setting('app.tenant_id', true), '') IS NOT NULL
        AND (
            tenant_id = current_setting('app.tenant_id', true)
            OR tenant_id IN ('*', 'platform')
            OR current_setting('app.tenant_id', true) = '*'
        )
    );

CREATE POLICY domain_packs_insert_policy ON platform_domain_packs
    FOR INSERT
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

CREATE POLICY domain_packs_update_policy ON platform_domain_packs
    FOR UPDATE
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

CREATE POLICY domain_packs_delete_policy ON platform_domain_packs
    FOR DELETE
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS ontology_audit_tenant_policy ON platform_ontology_audit_log;
DROP POLICY IF EXISTS ontology_audit_select_policy ON platform_ontology_audit_log;
DROP POLICY IF EXISTS ontology_audit_insert_policy ON platform_ontology_audit_log;

CREATE POLICY ontology_audit_select_policy ON platform_ontology_audit_log
    FOR SELECT
    USING (
        NULLIF(current_setting('app.tenant_id', true), '') IS NOT NULL
        AND (
            tenant_id = current_setting('app.tenant_id', true)
            OR tenant_id IN ('*', 'platform')
            OR current_setting('app.tenant_id', true) = '*'
        )
    );

CREATE POLICY ontology_audit_insert_policy ON platform_ontology_audit_log
    FOR INSERT
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS outbox_tenant_policy ON graph_transactional_outbox;
CREATE POLICY outbox_tenant_policy ON graph_transactional_outbox
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS playbooks_tenant_policy ON platform_playbooks;
CREATE POLICY playbooks_tenant_policy ON platform_playbooks
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS graph_vertices_tenant_policy ON platform_graph_vertices;
CREATE POLICY graph_vertices_tenant_policy ON platform_graph_vertices
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS graph_edges_tenant_policy ON platform_graph_edges;
CREATE POLICY graph_edges_tenant_policy ON platform_graph_edges
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

DROP POLICY IF EXISTS reasoning_traces_tenant_policy ON platform_reasoning_traces;
CREATE POLICY reasoning_traces_tenant_policy ON platform_reasoning_traces
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        OR current_setting('app.tenant_id', true) = '*'
    );

-- 6. Ensure `harmonic_cue_anchors` exists & supports tenant-wide GDPR sweep (`app.maintenance_sweep = 'true'`)
CREATE TABLE IF NOT EXISTS harmonic_cue_anchors (
    tenant_id          TEXT NOT NULL,
    app_name           TEXT NOT NULL,
    user_id            TEXT NOT NULL,
    cue_id             TEXT NOT NULL,
    namespace          TEXT NOT NULL,
    cue_text           TEXT NOT NULL,
    embedding          vector,
    linked_episode_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, app_name, user_id, cue_id)
);

ALTER TABLE harmonic_cue_anchors ENABLE ROW LEVEL SECURITY;
ALTER TABLE harmonic_cue_anchors FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS harmonic_cues_isolation_policy ON harmonic_cue_anchors;
CREATE POLICY harmonic_cues_isolation_policy ON harmonic_cue_anchors
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        AND user_id = current_setting('app.user_id', true)
        AND (
            app_name = current_setting('app.app_name', true)
            OR current_setting('app.maintenance_sweep', true) = 'true'
        )
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND app_name = current_setting('app.app_name', true)
        AND user_id = current_setting('app.user_id', true)
    );

GRANT SELECT, INSERT, UPDATE, DELETE ON
    platform_app_registry,
    platform_domain_packs,
    graph_transactional_outbox,
    platform_playbooks,
    platform_graph_vertices,
    platform_graph_edges,
    platform_reasoning_traces,
    harmonic_cue_anchors
TO platform_app_user;

-- Immutable append-only audit log: runtime role may only SELECT and INSERT
REVOKE UPDATE, DELETE, TRUNCATE ON platform_ontology_audit_log FROM platform_app_user;
GRANT SELECT, INSERT ON platform_ontology_audit_log TO platform_app_user;
