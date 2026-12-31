# PostgreSQL + `pgvector` RLS Schema & Versioned Migrations

To eliminate schema drift between packaged wheels, Docker initialization, and documentation, all PostgreSQL DDL migrations live in a **single canonical source-of-truth directory** shipped inside the Python wheel, paired with a complete column-by-column architect & developer data dictionary:

- **Complete Column-by-Column Data Dictionary (PostgreSQL 17 Tables + JSONB Sub-Schemas + Neo4j/Neptune + OpenSearch + Redis)**:
  - **[Enterprise Data Dictionary & Multi-Store Schema Reference (`../data_dictionary_and_schema_reference.md`)](../data_dictionary_and_schema_reference.md)**
- **Canonical Migrations Directory**: [`../../src/agentic_memory_sdk/sql/migrations/`](../../src/agentic_memory_sdk/sql/migrations/)
  - [`001_baseline_rls_and_partitions.sql`](../../src/agentic_memory_sdk/sql/migrations/001_baseline_rls_and_partitions.sql) — `pgvector` HNSW + GIN `TSVECTOR` indexes, tenant `LIST` partitioning (`provision_tenant_memory_partitions`), non-superuser `platform_app_user` (`NOBYPASSRLS`), baseline `FORCE ROW LEVEL SECURITY` policies, `memory_revisions`, `working_memory_blocks`, `harmonic_cue_anchors`, and ACID transactional outbox.
  - [`002_sessions_and_background_tasks_rls.sql`](../../src/agentic_memory_sdk/sql/migrations/002_sessions_and_background_tasks_rls.sql) — multi-pod optimistic CAS `platform_agent_sessions` (`revision`, `checkpoint_blob_b64`), `platform_user_session_state`, and `platform_background_tasks` with fail-closed `FORCE ROW LEVEL SECURITY`.
  - [`003_security_hardening_and_rls_fixes.sql`](../../src/agentic_memory_sdk/sql/migrations/003_security_hardening_and_rls_fixes.sql) — `SECURITY DEFINER SET search_path = public, pg_temp` + case-sensitive MD5 tenant partition suffixes on `provision_tenant_memory_partitions`, symmetric `user_id` `WITH CHECK` on `episodic_isolation_policy`, and read-only privilege hardening on `platform_schema_migrations`.
  - [`004_control_plane_outbox_unified_rls_and_domain_packs.sql`](../../src/agentic_memory_sdk/sql/migrations/004_control_plane_outbox_unified_rls_and_domain_packs.sql) — fail-closed `FORCE ROW LEVEL SECURITY` across all remaining control-plane, outbox, and unified tables (`platform_app_registry`, `platform_domain_packs`, `platform_ontology_audit_log`, `graph_transactional_outbox`, `platform_playbooks`, `platform_graph_vertices`, `platform_graph_edges`, `platform_reasoning_traces`), split `FOR SELECT` vs write/delete policies on shared catalog tables, `REVOKE UPDATE, DELETE, TRUNCATE` on immutable `platform_ontology_audit_log`, multi-pod crash-safe outbox leases (`locked_until`, `next_retry_at`, `locked_by`), composite `(tenant_id, pack_id)` domain-pack PK, `user_id` trace lineage, and clamped `app.max_tenant_partitions` DoS guards.
  - [`005_act_r_activation_and_promotion.sql`](../../src/agentic_memory_sdk/sql/migrations/005_act_r_activation_and_promotion.sql) — Petrov (2006) ACT-R rehearsal & lifecycle telemetry columns (`access_count`, `last_accessed_at`, `importance_score`, `archived_at`), safe JSONB backfill, and partitioned partial lifecycle index `idx_episodic_act_r_lifecycle` on `episodic_memories` under `FORCE ROW LEVEL SECURITY` (`platform_app_user` `NOBYPASSRLS`).
  - [`006_graph_seed_maintenance_rls.sql`](../../src/agentic_memory_sdk/sql/migrations/006_graph_seed_maintenance_rls.sql) — extends `graph_seed_read_policy` and `graph_seed_update_policy` on `graph_seed_index` with `app.maintenance_sweep = 'true'` within `app.tenant_id` so Sleep-Time / Auto-Dreaming entity dossier synthesis (`update_seed_dossier`) executes cleanly under non-superuser `platform_app_user` (`NOBYPASSRLS`).

---

## Quick Reference: All 17 PostgreSQL Tables & RLS Policies

| Table | Primary Key | Partitioned | RLS Session GUCs Checked | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| `platform_schema_migrations` | `(version)` | No | Global read-only to `platform_app_user` | Applied migration versions, SHA-256 checksums, and `embedding_dim`. |
| `platform_app_registry` | `(tenant_id, app_name)` | No | `app.tenant_id` | Onboarded app manifests, `read_namespaces`, `write_namespace`, `CompiledTBox` JSONB, and RPM/vertex quotas. |
| `platform_domain_packs` | `(tenant_id, pack_id)` | No | `app.tenant_id` (`SELECT` includes `'*'`/`'platform'`; writes strict) | Durable multi-pod Layer-1 `DomainPackSpec` catalog, OWL `.ttl`, and steward `certified` status. |
| `platform_ontology_audit_log` | `(entry_id)` | No | `app.tenant_id` (`SELECT` + `INSERT` only; `UPDATE`/`DELETE` revoked) | Append-only governance provenance ledger for Domain Pack and overflow promotions. |
| `episodic_memories` | `(tenant_id, episode_id)` | `LIST (tenant_id)` | `app.tenant_id`, `app.app_name`, `app.user_id` (+ `app.maintenance_sweep`) | PII-scrubbed turns, `[TOPICAL_EPISODE]` parent segments, `[ATOMIC_FACT]` items, and ACT-R rehearsal/importance/archival columns (`access_count`, `last_accessed_at`, `importance_score`, `archived_at`) with per-tenant HNSW + GIN FTS + lifecycle indexes. |
| `harmonic_cue_anchors` | `(tenant_id, app_name, user_id, cue_id)` | No | `app.tenant_id`, `app.user_id`, `app.app_name` (+ `app.maintenance_sweep`) | Many-to-many `[Entity + Aspect]` cue embeddings linking `linked_episode_ids`. |
| `memory_revisions` | `(revision_id)` | No | `app.tenant_id` | Immutable `ADD`/`UPDATE`/`RESOLVE`/`EXPIRE`/`MANUAL_EDIT`/`PROMOTE_ACT_R`/`ARCHIVE_ACT_R` history + salted `GDPR_PURGE` tombstones. |
| `working_memory_blocks` | `(tenant_id, app_name, user_id, label)` | No | `app.tenant_id` | Letta-style pinned self-editable core working memory scratchpad slots (`max_chars`). |
| `graph_seed_index` | `(tenant_id, neptune_vertex_id)` | `LIST (tenant_id)` | `app.tenant_id`, `app.read_namespaces`, `app.write_namespace`, `app.app_name`, `app.user_id` | Per-tenant HNSW + GIN FTS entity resolution (`>= 0.91`) & subgraph seeding bridge + entity dossiers. |
| `graph_transactional_outbox` | `(outbox_id)` | No | `app.tenant_id` | Crash-safe multi-pod leased outbox (`locked_until`, `locked_by`, `next_retry_at`, `DEAD_LETTER`) to Neo4j/Neptune. |
| `platform_playbooks` | `(tenant_id, playbook_id)` | No | `app.tenant_id` | Tier-3 Procedural Playbook SOPs (`trigger_intent`, `workflow_steps`, `embedding`) when using PostgreSQL playbooks. |
| `platform_graph_vertices` | `(tenant_id, vertex_id)` | No | `app.tenant_id` | Tier-2 ABox graph entities when running `MEMORY_BACKEND=postgres_only` / `ADK_GRAPH_BACKEND=postgres`. |
| `platform_graph_edges` | `(tenant_id, edge_id)` | No | `app.tenant_id` | Tier-2 bi-temporal directed edges (`t_valid`, `t_invalid`, `confidence`, `source_episode_id`, `user_id`). |
| `platform_reasoning_traces` | `(tenant_id, run_id)` | No | `app.tenant_id` | Tier-3 tool-call execution traces (`steps_json`) for audit and Auto-Dream playbook synthesis. |
| `platform_agent_sessions` | `(tenant_id, app_name, user_id, session_id)` | No | `app.tenant_id` | Linearizable multi-pod CAS working-window sessions (`revision`, `rolling_summary`, `checkpoint_blob_b64`). |
| `platform_user_session_state` | `(tenant_id, app_name, user_id)` | No | `app.tenant_id` | Cross-session `user:*` state and durable multi-pod `_adk_cursor:{session_id}` ingestion cursors. |
| `platform_background_tasks` | `(task_id)` | No | `app.tenant_id` | Managed background queue & 7-Stage Auto-Dreaming job lifecycle ledger. |

For every column's exact SQL type, default, index, JSONB payload structure, and cross-store equivalent in Neo4j/Neptune, OpenSearch, and Redis, see **[`docs/data_dictionary_and_schema_reference.md`](../data_dictionary_and_schema_reference.md)**.

---

## Running & Inspecting Migrations

Apply or inspect migrations on any database via the CLI (reads `POSTGRES_MIGRATION_ADMIN_DSN` or `POSTGRES_DSN` from the environment automatically so credentials never need to appear on the CLI command line):

```bash
export POSTGRES_MIGRATION_ADMIN_DSN="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform"
adk-memory migrate-db
adk-memory migrate-db --status
```

> **Production Credential Rotation Note**: On fresh volumes initialized via `docker-entrypoint-initdb.d`, run `adk-memory migrate-db` once as `platform_admin` to populate `platform_schema_migrations` **before** rotating `platform_app_user`'s password (`ALTER ROLE platform_app_user WITH PASSWORD '<strong-secret>'`), so baseline migration `001` is recorded as applied and never re-executed.
