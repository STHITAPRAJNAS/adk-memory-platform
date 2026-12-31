-- =============================================================================
-- Migration 006: Maintenance-Sweep RLS Allowance on `graph_seed_index`
-- =============================================================================
-- Allows tenant-scoped Sleep-Time / Auto-Dreaming entity dossier synthesis
-- (`PostgresPgVectorAdapter.update_seed_dossier`) to read and update existing
-- `graph_seed_index` rows within `app.tenant_id` under non-superuser
-- `platform_app_user` (`NOBYPASSRLS`) when `app.maintenance_sweep = 'true'`,
-- without weakening cross-tenant isolation or regular caller namespace boundaries.

DROP POLICY IF EXISTS graph_seed_read_policy ON graph_seed_index;
CREATE POLICY graph_seed_read_policy ON graph_seed_index
    FOR SELECT USING (
        tenant_id = current_setting('app.tenant_id', true)
        AND (
            namespace = ANY (string_to_array(current_setting('app.read_namespaces', true), ','))
            OR current_setting('app.maintenance_sweep', true) = 'true'
        )
    );

DROP POLICY IF EXISTS graph_seed_update_policy ON graph_seed_index;
CREATE POLICY graph_seed_update_policy ON graph_seed_index
    FOR UPDATE USING (
        tenant_id = current_setting('app.tenant_id', true)
        AND (
            namespace = ANY (string_to_array(current_setting('app.read_namespaces', true), ','))
            OR current_setting('app.maintenance_sweep', true) = 'true'
        )
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND (
            namespace IN (
                current_setting('app.write_namespace', true),
                'app:' || current_setting('app.tenant_id', true) || ':' || current_setting('app.app_name', true),
                'user:' || current_setting('app.tenant_id', true) || ':' || current_setting('app.user_id', true)
            )
            OR current_setting('app.maintenance_sweep', true) = 'true'
        )
    );
