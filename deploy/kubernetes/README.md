# Enterprise Kubernetes Deployment, PgBouncer & HA/DR Operations Guide

This directory contains production-hardened Kubernetes manifests for running **`agentic-composite-memory`** as a multi-tenant platform service owned by a central AI Platform team.

## 1. Rollout Order

1. **Create Namespace, ConfigMap & Secrets** (via External Secrets Operator / Vault / Cloud Secret Manager):
   ```bash
   kubectl apply -f deploy/kubernetes/namespace.yaml
   kubectl apply -f deploy/kubernetes/configmap.yaml
   # Populate real secrets in your secret manager; secret.example.yaml is a template:
   kubectl apply -f deploy/kubernetes/secret.example.yaml
   ```
2. **Run Idempotent Advisory-Locked Schema Migration Job (`001`..`004`) & Rotate `platform_app_user` Password**:
   - Runs as `platform_admin` (schema owner) using `pg_advisory_lock` + SHA-256 checksum verification (`platform_schema_migrations`), reading `POSTGRES_MIGRATION_ADMIN_DSN` from the environment (zero credentials on CLI argv).
   - Enforces `FORCE ROW LEVEL SECURITY` across all 12 data-plane and control-plane tables.
   - **Mandatory Production Credential Rotation**: On initial bootstrap (`001`), immediately rotate the non-superuser `platform_app_user` password via `ALTER ROLE platform_app_user WITH PASSWORD '<strong-secret>'` (or enable RDS/Cloud SQL/Entra IAM database tokens via `POSTGRES_IAM_AUTH_PROVIDER=aws_iam|gcp_iam|azure_entra`) so matches `POSTGRES_DSN` in `adk-memory-secrets`.
   ```bash
   kubectl apply -f deploy/kubernetes/migration-job.yaml
   kubectl wait --for=condition=complete job/adk-memory-migrate-db -n adk-memory-platform --timeout=120s
   ```
3. **Deploy Stateless Non-Root API + Co-Hosted MCP Replicas (`UID 10001`, `readOnlyRootFilesystem: true`)**:
   - API pods connect exclusively as **`platform_app_user`** (`NOSUPERUSER NOBYPASSRLS`) so PostgreSQL kernel RLS is enforced on every transaction.
   ```bash
   kubectl apply -f deploy/kubernetes/deployment.yaml
   kubectl apply -f deploy/kubernetes/service-hpa-pdb-netpol.yaml
   ```

---

## 2. PgBouncer / RDS Proxy Transaction-Pooling Compatibility

`PostgresPgVectorAdapter`, `PostgresUnifiedAdapter`, and `PostgresSessionStoreAdapter` scope all tenant context via **transaction-local** `SELECT set_config('app.tenant_id', $1, true)` inside explicit `async with conn.transaction():` blocks:
- **PgBouncer `pool_mode = transaction`** is **100% safe** for all normal request traffic because `set_config(..., is_local=true)` resets automatically at `COMMIT`/`ROLLBACK` before PgBouncer returns the server connection to the pool.
- **Advisory-Locked Migration & Auto-Dreaming Distributed Lock**:
  - `adk-memory migrate-db` (`pg_advisory_lock`) uses a session-level PostgreSQL advisory lock; always point `POSTGRES_MIGRATION_ADMIN_DSN` directly at the primary PostgreSQL endpoint (`:5432`) rather than a transaction-mode PgBouncer VIP (`:6432`).
  - When `REDIS_URL` is configured (the default `MEMORY_BACKEND=docker` / Kubernetes stack), Auto-Dreaming distributed leader election automatically prefers a Redis `SET NX PX` lease with Lua owner-token release (`BackgroundTaskManager.run_dream_with_distributed_lock`), making runtime pods 100% compatible with transaction-mode PgBouncer! If running `MEMORY_BACKEND=postgres_only` without Redis behind PgBouncer, route Auto-Dreaming pods through a session-pooled DSN.

---

## 3. Multi-Pod Outbox Lease, Dead-Letter Queue (DLQ) & Multi-Store HA/DR

- **Crash-Safe Multi-Pod Outbox Relay**:
  - Multiple API replicas safely run the background outbox relay concurrently: `fetch_pending_outbox` atomically claims rows (`FOR UPDATE SKIP LOCKED`) into `status = 'PROCESSING'` with a `locked_until` lease and `next_retry_at` exponential backoff.
  - If a pod is OOM-killed or preempted mid-relay, expired `PROCESSING` leases are automatically reclaimed by surviving pods.
  - Operations failing `>= 5` attempts transition to `DEAD_LETTER` (`adk_memory_outbox_dead_letter_total`). Inspect via `GET /v1/outbox/status` and replay after graph recovery via `POST /v1/outbox/replay-dlq`.
- **Cross-Store Backup & Point-in-Time Disaster Recovery (HA/DR)**:
  1. **PostgreSQL (Source of Truth for Registry, Domain Packs, Audit Log, Episodes, Cues, Revisions, Sessions & Outbox)**: Enable continuous WAL archiving / cloud PITR (RDS Multi-AZ, Cloud SQL HA, or Patroni).
  2. **Graph Store (Neo4j / Amazon Neptune)**: Take scheduled snapshots. Because `graph_transactional_outbox` stores the canonical vertex/edge payloads in PostgreSQL, any post-snapshot delta between a restored graph backup and PostgreSQL PITR can be re-reconciled by replaying outbox rows from the snapshot timestamp (`UPDATE graph_transactional_outbox SET status = 'PENDING', attempts = 0 WHERE created_at >= '<graph_snapshot_ts>'`) and invoking `POST /v1/outbox/flush` (all graph `MERGE` mutations are idempotent).
  3. **Redis (Playbooks, Rate Limiters, Semantic Cache)**: Enable AOF (`appendonly yes`) or Redis Enterprise replication; semantic cache entries rebuild automatically on cache miss.
