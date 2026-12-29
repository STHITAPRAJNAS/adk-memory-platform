# PostgreSQL + `pgvector` RLS Schema & Versioned Migrations

To eliminate schema drift between packaged wheels, Docker initialization, and documentation, all PostgreSQL DDL migrations live in a **single canonical source-of-truth directory** shipped inside the Python wheel:

- **Canonical Migrations Directory**: [`../../src/agentic_memory_sdk/sql/migrations/`](../../src/agentic_memory_sdk/sql/migrations/)
  - [`001_baseline_rls_and_partitions.sql`](../../src/agentic_memory_sdk/sql/migrations/001_baseline_rls_and_partitions.sql) — `pgvector` HNSW + GIN indexes, tenant `LIST` partitioning (`provision_tenant_memory_partitions`), non-superuser `platform_app_user` (`NOBYPASSRLS`), fail-closed `FORCE ROW LEVEL SECURITY` policies, and ACID transactional outbox.
  - [`002_sessions_and_background_tasks_rls.sql`](../../src/agentic_memory_sdk/sql/migrations/002_sessions_and_background_tasks_rls.sql) — multi-pod CAS `platform_agent_sessions`, `platform_user_session_state`, and `platform_background_tasks` with fail-closed `FORCE ROW LEVEL SECURITY`.
  - [`003_security_hardening_and_rls_fixes.sql`](../../src/agentic_memory_sdk/sql/migrations/003_security_hardening_and_rls_fixes.sql) — `SECURITY DEFINER SET search_path = public, pg_temp` + case-sensitive tenant partition suffixes on `provision_tenant_memory_partitions`, symmetric `user_id` `WITH CHECK` on `episodic_isolation_policy`, and read-only privilege hardening on `platform_schema_migrations`.
  - [`004_control_plane_outbox_unified_rls_and_domain_packs.sql`](../../src/agentic_memory_sdk/sql/migrations/004_control_plane_outbox_unified_rls_and_domain_packs.sql) — fail-closed `FORCE ROW LEVEL SECURITY` across all 8 remaining control-plane, outbox, and unified tables (`platform_app_registry`, `platform_domain_packs`, `platform_ontology_audit_log`, `graph_transactional_outbox`, `platform_playbooks`, `platform_graph_vertices`, `platform_graph_edges`, `platform_reasoning_traces`), multi-pod crash-safe outbox lease (`locked_until`, `next_retry_at`, `locked_by`), composite `(tenant_id, pack_id)` domain-pack catalog PK, `user_id` trace lineage, and partition-name input length/character DoS guards.

Apply or inspect migrations on any database via the CLI:

```bash
adk-memory migrate-db --dsn postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform
adk-memory migrate-db --status --dsn postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform
```

> **Production Credential Rotation Note**: On fresh volumes initialized via `docker-entrypoint-initdb.d`, run `adk-memory migrate-db` once as `platform_admin` to populate `platform_schema_migrations` **before** rotating `platform_app_user`'s password from the bootstrap default, so baseline migration `001` is recorded as applied and never re-executed.
