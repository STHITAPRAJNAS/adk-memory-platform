-- =============================================================================
-- Migration 003: Security Hardening for SECURITY DEFINER Partition Provisioning,
--                Case-Sensitive Tenant Suffixes, Episodic RLS WITH CHECK user_id,
--                and Immutable Schema-Migration Ledger Privileges
-- =============================================================================

-- 1. Harden `provision_tenant_memory_partitions(TEXT)`:
--    - Pins `SET search_path = public, pg_temp` on `SECURITY DEFINER` to prevent
--      search-path object hijacking by unprivileged callers.
--    - Compares `raw_clean <> p_tenant_id` (case-sensitive) so distinct tenants
--      like `'t1'` and `'T1'` always receive distinct MD5-suffixed partition names.
CREATE OR REPLACE FUNCTION provision_tenant_memory_partitions(p_tenant_id TEXT)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    raw_clean TEXT := regexp_replace(lower(p_tenant_id), '[^a-z0-9_]', '_', 'g');
    safe_suffix TEXT := CASE
        WHEN length(raw_clean) > 28 OR raw_clean <> p_tenant_id
            THEN left(raw_clean, 28) || '_' || substr(md5(p_tenant_id), 1, 10)
        ELSE raw_clean
    END;
    bound_expr TEXT := format('FOR VALUES IN (%L)', p_tenant_id);
    has_ep_part BOOLEAN;
    has_seed_part BOOLEAN;
BEGIN
    SELECT EXISTS (
        SELECT 1
        FROM pg_inherits i
        JOIN pg_class c ON c.oid = i.inhrelid
        WHERE i.inhparent = 'public.episodic_memories'::regclass
          AND pg_get_expr(c.relpartbound, c.oid) = bound_expr
    ) INTO has_ep_part;

    IF NOT has_ep_part THEN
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

-- 2. Enforce `user_id` isolation symmetrically on `episodic_isolation_policy` `WITH CHECK`
DROP POLICY IF EXISTS episodic_isolation_policy ON episodic_memories;
CREATE POLICY episodic_isolation_policy ON episodic_memories
    USING (
        (
            tenant_id = current_setting('app.tenant_id', true)
            AND app_name = current_setting('app.app_name', true)
            AND user_id = current_setting('app.user_id', true)
        )
        OR (
            current_setting('app.maintenance_sweep', true) = 'true'
            AND (
                tenant_id = current_setting('app.tenant_id', true)
                OR current_setting('app.tenant_id', true) = '*'
            )
        )
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND (
            (
                app_name = current_setting('app.app_name', true)
                AND user_id = current_setting('app.user_id', true)
            )
            OR current_setting('app.maintenance_sweep', true) = 'true'
        )
    );

-- 3. Ensure `platform_app_user` cannot tamper with `platform_schema_migrations` checksum history
DO $$
BEGIN
    IF to_regclass('platform_schema_migrations') IS NOT NULL
       AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'platform_app_user') THEN
        REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON platform_schema_migrations FROM platform_app_user;
    END IF;
END
$$;
