-- =============================================================================
-- Migration 005: ACT-R Base-Level Activation Columns, Read-Rehearsal Telemetry,
--                Intrinsic Importance Prior & Cold-Archival Lifecycle Indexes
-- =============================================================================
-- Adds first-class SQL telemetry columns onto partitioned `public.episodic_memories`
-- (propagating automatically in PostgreSQL 16+ to all existing and future tenant
-- LIST partitions) while preserving fail-closed `FORCE ROW LEVEL SECURITY`
-- (`platform_app_user` `NOBYPASSRLS`).
-- =============================================================================

-- 1. Add ACT-R rehearsal, importance, and cold-archival columns to partitioned parent
ALTER TABLE public.episodic_memories
    ADD COLUMN IF NOT EXISTS access_count INTEGER NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS last_accessed_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS importance_score DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    ADD COLUMN IF NOT EXISTS archived_at TIMESTAMPTZ;

-- 2. Materialize distinct `tenant_id`s into a `TEXT[]` array first under `app.tenant_id = '*'`,
--    then backfill per tenant so `episodic_isolation_policy` `WITH CHECK` succeeds even under
--    non-`BYPASSRLS` managed-cloud admin roles (`rds_superuser`, `cloudsqlsuperuser`, Azure admin).
DO $$
DECLARE
    tenant_ids TEXT[];
    tid TEXT;
    ep_rec RECORD;
    parsed_last TIMESTAMPTZ;
    parsed_arch TIMESTAMPTZ;
    parsed_acc INTEGER;
    parsed_imp DOUBLE PRECISION;
BEGIN
    PERFORM set_config('app.tenant_id', '*', true);
    PERFORM set_config('app.maintenance_sweep', 'true', true);

    SELECT COALESCE(array_agg(DISTINCT tenant_id), ARRAY[]::TEXT[])
    INTO tenant_ids
    FROM public.episodic_memories
    WHERE custom_metadata ? 'access_count'
       OR custom_metadata ? 'importance_score'
       OR custom_metadata ? 'last_accessed_at'
       OR custom_metadata ? 'archived_at';

    FOREACH tid IN ARRAY tenant_ids
    LOOP
        PERFORM set_config('app.tenant_id', tid, true);

        FOR ep_rec IN
            SELECT episode_id, access_count, importance_score, last_accessed_at, archived_at, custom_metadata
            FROM public.episodic_memories
            WHERE tenant_id = tid
              AND (
                  custom_metadata ? 'access_count'
                  OR custom_metadata ? 'importance_score'
                  OR custom_metadata ? 'last_accessed_at'
                  OR custom_metadata ? 'archived_at'
              )
        LOOP
            IF (ep_rec.custom_metadata->>'access_count') ~ '^[0-9]{1,9}$' THEN
                parsed_acc := GREATEST(1, (ep_rec.custom_metadata->>'access_count')::INTEGER);
            ELSE
                parsed_acc := GREATEST(1, COALESCE(ep_rec.access_count, 1));
            END IF;

            IF (ep_rec.custom_metadata->>'importance_score') ~ '^[0-9]{1,6}(\.[0-9]{1,12})?$' THEN
                parsed_imp := LEAST(1.0, GREATEST(0.0, (ep_rec.custom_metadata->>'importance_score')::DOUBLE PRECISION));
            ELSE
                parsed_imp := LEAST(1.0, GREATEST(0.0, COALESCE(ep_rec.importance_score, 0.5)));
            END IF;

            parsed_last := ep_rec.last_accessed_at;
            IF parsed_last IS NULL AND (ep_rec.custom_metadata ? 'last_accessed_at') THEN
                BEGIN
                    parsed_last := (ep_rec.custom_metadata->>'last_accessed_at')::TIMESTAMPTZ;
                EXCEPTION WHEN data_exception THEN
                    parsed_last := NULL;
                END;
            END IF;

            parsed_arch := ep_rec.archived_at;
            IF parsed_arch IS NULL AND (ep_rec.custom_metadata ? 'archived_at') THEN
                BEGIN
                    parsed_arch := (ep_rec.custom_metadata->>'archived_at')::TIMESTAMPTZ;
                EXCEPTION WHEN data_exception THEN
                    parsed_arch := NULL;
                END;
            END IF;

            UPDATE public.episodic_memories
            SET access_count = parsed_acc,
                importance_score = parsed_imp,
                last_accessed_at = parsed_last,
                archived_at = parsed_arch
            WHERE tenant_id = tid
              AND episode_id = ep_rec.episode_id;
        END LOOP;
    END LOOP;

    PERFORM set_config('app.tenant_id', '*', true);
END
$$;

-- 3. Partitioned partial B-Tree index accelerating Auto-Dreaming ACT-R promotion/archival
--    scans and active-only (`archived_at IS NULL`) scoped queries across all partitions
CREATE INDEX IF NOT EXISTS idx_episodic_act_r_lifecycle
    ON public.episodic_memories (app_name, user_id, access_count DESC, importance_score DESC)
    WHERE archived_at IS NULL;

-- 4. Ensure non-superuser `platform_app_user` (`NOBYPASSRLS`) retains DML rights
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'platform_app_user') THEN
        GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.episodic_memories TO platform_app_user;
    END IF;
END
$$;
