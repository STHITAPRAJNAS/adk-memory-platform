# Enterprise Data Dictionary & Multi-Store Schema Reference

This reference provides a complete **table-by-table, column-by-column, JSONB sub-schema, property-graph, OpenSearch mapping, and Redis keyspace specification** for **Enterprise Architects**, **Database Administrators (DBAs)**, **Security Auditors**, and **Platform / Agent Developers** operating `agentic-composite-memory` (`v1.0.0+`).

Every schema definition below corresponds directly to the canonical migrations and adapters shipped inside the package:
- **PostgreSQL 16+ (`pgvector` + Fail-Closed RLS)**: [`src/agentic_memory_sdk/sql/migrations/001`–`005`](../src/agentic_memory_sdk/sql/migrations/) ([`postgres_pgvector.py`](../src/agentic_memory_sdk/adapters/postgres_pgvector.py), [`postgres_unified.py`](../src/agentic_memory_sdk/adapters/postgres_unified.py), [`session_stores.py`](../src/agentic_memory_sdk/adapters/session_stores.py))
- **Neo4j 5+ & Amazon Neptune (`openCypher`)**: [`neptune_cypher.py`](../src/agentic_memory_sdk/adapters/neptune_cypher.py), [`neo4j_cypher.py`](../src/agentic_memory_sdk/adapters/neo4j_cypher.py)
- **OpenSearch 2.18+ (`knn_vector` Lucene HNSW)**: [`opensearch_seed.py`](../src/agentic_memory_sdk/adapters/opensearch_seed.py)
- **Redis 7+ (Hashes, Strings & Atomic Lua CAS Scripts)**: [`redis_playbook.py`](../src/agentic_memory_sdk/adapters/redis_playbook.py), [`redis_unified.py`](../src/agentic_memory_sdk/adapters/redis_unified.py), [`session_stores.py`](../src/agentic_memory_sdk/adapters/session_stores.py)
- **Pydantic Domain & Wire Contracts**: [`models.py`](../src/agentic_memory_sdk/models.py), [`server/schemas.py`](../src/agentic_memory_sdk/server/schemas.py)

---

## Table of Contents
1. [Storage Architecture, ER Diagram & Identifier Conventions](#1-storage-architecture-er-diagram--identifier-conventions)
2. [PostgreSQL Session GUCs, Partitioning & RLS Overview (All 17 Tables)](#2-postgresql-session-gucs-partitioning--rls-overview-all-17-tables)
3. [PostgreSQL Control-Plane & Migration Schemas (`4` Tables)](#3-postgresql-control-plane--migration-schemas-4-tables)
4. [PostgreSQL Tier-1 Dual-Fidelity Episodic, Cue & Curation Schemas (`4` Tables)](#4-postgresql-tier-1-dual-fidelity-episodic-cue--curation-schemas-4-tables)
5. [PostgreSQL Tier-2 Graph Seed, Outbox & Unified Graph/Playbook Schemas (`6` Tables)](#5-postgresql-tier-2-graph-seed-outbox--unified-graphplaybook-schemas-6-tables)
6. [PostgreSQL Active CAS Sessions & Managed Background Task Schemas (`3` Tables)](#6-postgresql-active-cas-sessions--managed-background-task-schemas-3-tables)
7. [Structured `JSONB` Column Sub-Schemas (Developer Payload Contracts)](#7-structured-jsonb-column-sub-schemas-developer-payload-contracts)
8. [Neo4j 5 & Amazon Neptune (`openCypher`) Property-Graph Schema](#8-neo4j-5--amazon-neptune-opencypher-property-graph-schema)
9. [OpenSearch 2.18+ (`knn_vector`) Index & Field Mappings (`4` Indices)](#9-opensearch-218-knn_vector-index--field-mappings-4-indices)
10. [Redis 7+ Keyspace, Hash Structures & Atomic Lua Scripts](#10-redis-7-keyspace-hash-structures--atomic-lua-scripts)
11. [GDPR Lineage Purge & TTL Retention Lifecycle Matrix](#11-gdpr-lineage-purge--ttl-retention-lifecycle-matrix)

---

## 1. Storage Architecture, ER Diagram & Identifier Conventions

```mermaid
erDiagram
    PLATFORM_DOMAIN_PACKS ||--o{ PLATFORM_APP_REGISTRY : "compiled into ontology_schema"
    PLATFORM_DOMAIN_PACKS ||--o{ PLATFORM_ONTOLOGY_AUDIT_LOG : "provenance audited in"
    PLATFORM_APP_REGISTRY ||--o{ EPISODIC_MEMORIES : "scopes (tenant_id, app_name)"
    PLATFORM_APP_REGISTRY ||--o{ PLATFORM_AGENT_SESSIONS : "governs active sessions"
    PLATFORM_USER_SESSION_STATE ||--o{ PLATFORM_AGENT_SESSIONS : "persists cross-session user state"
    EPISODIC_MEMORIES ||--o{ HARMONIC_CUE_ANCHORS : "many-to-many linked_episode_ids"
    EPISODIC_MEMORIES ||--o{ MEMORY_REVISIONS : "immutable audit trail"
    EPISODIC_MEMORIES ||--o{ GRAPH_TRANSACTIONAL_OUTBOX : "atomic ACID outbox commit"
    GRAPH_SEED_INDEX ||--|| GRAPH_VERTICES : "vertex_id <-> neptune_vertex_id"
    GRAPH_VERTICES ||--o{ GRAPH_EDGES : "source_vertex_id / target_vertex_id"
    EPISODIC_MEMORIES ||--o{ GRAPH_EDGES : "source_episode_id lineage"
    AGENT_RUN_TRACES ||--o{ GRAPH_VERTICES : "touched_vertex_ids"
```

### 1.1 Canonical Namespace Grammar
Every shared semantic seed, graph vertex, graph edge, and procedural playbook carries a `namespace` string controlling visibility across applications within the same `tenant_id`:

| Namespace Pattern | Scope Enum (`MemoryScope`) | Visibility & Write Rules |
| :--- | :--- | :--- |
| `app:{tenant_id}:{app_name}` | `app_private` | **App-Private / Bucket-2 Quarantine**: Visible only to `{app_name}`. Holds raw episodic turns, Tier-0/Tier-1 entities, and unpromoted Bucket-2 emergent overflow candidates. |
| `user:{tenant_id}:{user_id}` | `user_global` | **Cross-App User Persona Scope**: Automatically appended to `read_namespaces` for `{user_id}` across all apps in `{tenant_id}`. Stores `p:UserPreference`, `p:PolicyGuardrail`, `p:EpisodicLesson`, and `p:ProspectiveGoal` facts belonging to that user. |
| `domain:{tenant_id}:{domain_name}` | `domain_shared` | **Tier-2 Domain-Shared Scope**: Shared across all apps in `{tenant_id}` subscribed to `{domain_name}` (`GovernanceTier.TIER2_DOMAIN_SHARED`) when extraction confidence $\ge$ `min_domain_confidence` (default `0.85`). |
| `global:{tenant_id}:core` | `tenant_global` | **Tier-3 Enterprise Core Reference Scope**: Readable by all apps in `{tenant_id}`; writable only by `TIER3_ENTERPRISE_CORE` publishers or human stewards. |

### 1.2 Deterministic & Prefixed Primary Key Conventions

| Entity / Record | ID Format | Generation Formula & Architectural Rationale |
| :--- | :--- | :--- |
| **Episode (`episode_id`)** | UUIDv4 (`TEXT` / `UUID`) | `uuid.uuid4()` — globally unique immutable primary key for raw turns, topical parent segments, and distilled atomic facts. |
| **Graph Vertex (`vertex_id` / `neptune_vertex_id`)** | `v_{tenant_id}_{sha256[:16]}` | `SHA-256("{tenant_id}:{namespace}:{entity_class}:{canonical_name.lower()}")[:16]` — **idempotent across concurrent pods**; prevents duplicate vertices during parallel ingestion without distributed locks. |
| **Cue Anchor (`cue_id`)** | `cue_{sha256[:16]}` | `SHA-256("{tenant_id}:{app_name}:{user_id}:{normalized_cue_text}")[:16]` — enables $O(1)$ `ON CONFLICT DO UPDATE` merging of `linked_episode_ids` when multiple turns mention the same semantic facet. |
| **Playbook (`playbook_id`)** | `pb_{hex12}` | `pb_` + 12 hex chars; deduplicated/reinforced by `(tenant_id, namespace, lower(trigger_intent))`. |
| **Working Block (`block_id`)** | `blk_{hex10}` | `blk_` + 10 hex chars; keyed uniquely by `(tenant_id, app_name, user_id, label)`. |
| **Memory Revision (`revision_id`)** | `rev_{hex12}` | `rev_` + 12 hex chars; immutable append-only audit row per memory mutation. |
| **Ontology Audit (`entry_id` / `audit_id`)** | `aud_{hex12}` | `aud_` + 12 hex chars; immutable append-only control-plane governance ledger ID. |
| **Background Task (`task_id`)** | `tsk_{hex14}` | `tsk_` + 14 hex chars; tracks async queue jobs and Auto-Dreaming runs. |
| **Outbox Operation (`outbox_id`)** | UUIDv4 (`UUID` / `TEXT`) | `uuid.uuid4()` — idempotency key for ACID transactional outbox relay. |

---

## 2. PostgreSQL Session GUCs, Partitioning & RLS Overview (All 17 Tables)

### 2.1 Database Roles & Privilege Separation
- **`platform_admin`** *(Migration Owner)*: Executes `adk-memory migrate-db` (`POSTGRES_MIGRATION_ADMIN_DSN`) under `pg_advisory_lock(748291045)`. Owns tables, RLS policies, and the `SECURITY DEFINER` function `provision_tenant_memory_partitions(TEXT)`.
- **`platform_app_user`** *(Runtime Pod Role)*: Created with **`NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS`**. All API, worker, and MCP pods connect as `platform_app_user` (`POSTGRES_DSN`). Because `FORCE ROW LEVEL SECURITY` is enabled on all 16 tenant tables, **unscoped queries with no `app.tenant_id` set fail closed and return `0` rows**.

### 2.2 Transaction-Local Session GUC Variables (`PgBouncer` Safe)
Every database operation executes inside an explicit transaction (`async with conn.transaction():`) using `SELECT set_config('<guc>', $1, true)` (`is_local = true`), which automatically resets on `COMMIT`/`ROLLBACK` and is **100% safe behind transaction-mode PgBouncer / RDS Proxy**:

| PostgreSQL GUC Variable | Example Value | Purpose in RLS Policies & Stored Functions |
| :--- | :--- | :--- |
| `app.tenant_id` | `'acme_retail'` or `'*'` | Mandatory tenant isolation discriminator across all 16 RLS-enforced tables (`'*'` is set only for verified global `PLATFORM_ADMIN` operations). |
| `app.app_name` | `'store_ops_agent'` | Application-level isolation discriminator on `episodic_memories`, `harmonic_cue_anchors`, and `graph_seed_index` write policies. |
| `app.user_id` | `'ops_lead_1'` | End-user isolation discriminator on `episodic_memories`, `harmonic_cue_anchors`, and `user:{tenant}:{user_id}` seed writes. |
| `app.read_namespaces` | `'app:t1:bot,domain:t1:retail,user:t1:u1,global:t1:core'` | Comma-delimited list parsed via `string_to_array(..., ',')` in `graph_seed_read_policy` / `graph_seed_update_policy`. |
| `app.write_namespace` | `'domain:t1:retail'` | Primary governed target namespace permitted by `graph_seed_write_policy` (alongside app-private and user-private namespaces). |
| `app.maintenance_sweep` | `'true'` or unset | Set transaction-locally only during tenant-scoped Sleep-Time / Auto-Dreaming sweeps and GDPR tenant-wide cue-anchor purges. |
| `app.max_tenant_partitions` | `'2000'` *(clamped `[10, 10000]`)* | Maximum tenant partitions allowed by `provision_tenant_memory_partitions(TEXT)` to prevent catalog-bloat DoS. |

### 2.3 Master Catalog of All 17 PostgreSQL Tables

| # | Table Name | Plane / Tier | Partitioning | `FORCE RLS` | `platform_app_user` Grants |
| :-: | :--- | :--- | :--- | :---: | :--- |
| 1 | `platform_schema_migrations` | Control Plane (DDL Ledger) | Unpartitioned | N/A *(Global DDL)* | `SELECT` only (`INSERT/UPDATE/DELETE/TRUNCATE` **REVOKED**) |
| 2 | `platform_app_registry` | Control Plane (App Manifests) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 3 | `platform_domain_packs` | Control Plane (Layer-1 Packs) | Unpartitioned | **Yes** *(Split `SELECT` vs Write/Delete)* | `SELECT, INSERT, UPDATE, DELETE` |
| 4 | `platform_ontology_audit_log` | Control Plane (Immutable Audit) | Unpartitioned | **Yes** *(Split `SELECT` vs `INSERT`)* | `SELECT, INSERT` (`UPDATE/DELETE/TRUNCATE` **REVOKED**) |
| 5 | `episodic_memories` | Tier 1 (Episodes / Segments / Facts) | **`LIST (tenant_id)`** | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 6 | `harmonic_cue_anchors` | Tier 1 (Cue Anchor Index) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 7 | `memory_revisions` | Tier 1/2/3 (Revision Audit & GDPR Tombstones) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 8 | `working_memory_blocks` | Tier 3 (Pinned Core Working Blocks) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 9 | `graph_seed_index` | Tier 2 Bridge (Vector/FTS Entity Seeds) | **`LIST (tenant_id)`** | **Yes** *(4 Split Namespace Policies)* | `SELECT, INSERT, UPDATE, DELETE` |
| 10 | `graph_transactional_outbox` | Tier 2 Bridge (ACID Fenced Outbox) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 11 | `platform_playbooks` | Tier 3 (PG Playbook / Unified Stack) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 12 | `platform_graph_vertices` | Tier 2 (PG Unified Graph Entities) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 13 | `platform_graph_edges` | Tier 2 (PG Unified Bi-Temporal Edges) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 14 | `platform_reasoning_traces` | Tier 3 (PG Unified Tool Traces) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 15 | `platform_agent_sessions` | Active Working Window (CAS Sessions) | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 16 | `platform_user_session_state` | Cross-Session User State & ADK Cursors | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |
| 17 | `platform_background_tasks` | Managed Async Queue & Auto-Dream Jobs | Unpartitioned | **Yes** | `SELECT, INSERT, UPDATE, DELETE` |

---

## 3. PostgreSQL Control-Plane & Migration Schemas (`4` Tables)

### 3.1 `platform_schema_migrations`
Tracks applied numbered SQL migrations (`001`..`005`) and verifies SHA-256 DDL integrity on startup/deploy. If an applied `.sql` file is modified on disk, `run_migrations()` raises `RuntimeError` immediately.

- **Primary Key**: `(version)`
- **Privileges**: Writable only by `platform_admin`; `INSERT, UPDATE, DELETE, TRUNCATE` explicitly revoked from `platform_app_user`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `version` | `TEXT` | `NOT NULL` (PK) | Zero-padded numeric migration prefix (e.g. `'001'`, `'002'`, `'003'`, `'004'`). |
| `filename` | `TEXT` | `NOT NULL` | Canonical SQL filename (e.g. `'004_control_plane_outbox_unified_rls_and_domain_packs.sql'`). |
| `checksum_sha256` | `TEXT` | `NOT NULL` | Lowercase hex SHA-256 digest of the dimension-rendered SQL executed at migration time. |
| `embedding_dim` | `INTEGER` | `NOT NULL` | Vector dimensionality (`ADK_EMBEDDING_DIM`, default `1536`) substituted into `VECTOR(...)` columns. |
| `applied_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | UTC timestamp when the migration transaction committed. |

---

### 3.2 `platform_app_registry`
Stores onboarded agent application manifests (`POST /v1/apps/register`), compiled Stratified Ontology TBoxes, namespace entitlements, and per-app quotas.

- **Primary Key**: `(tenant_id, app_name)`
- **RLS Policy (`app_registry_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'` (`USING` and `WITH CHECK`).

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning enterprise tenant identifier (e.g. `'acme_retail'`). Triggers `provision_tenant_memory_partitions(tenant_id)` on registration. |
| `app_name` | `TEXT` | `NOT NULL` (PK) | Logical application name within the tenant (e.g. `'order_concierge'`). |
| `domain_namespace` | `TEXT` | `NOT NULL` | Primary logical domain namespace (equals `write_namespace`, e.g. `'domain:acme_retail:retail'` or `'app:acme_retail:order_concierge'`). |
| `read_namespaces` | `TEXT[]` | `NOT NULL` | Ordered PostgreSQL text array of namespaces this app is authorized to read (always augmented at runtime with `'user:{tenant_id}:{user_id}'`). |
| `write_namespace` | `TEXT` | `NOT NULL` | Target namespace for high-confidence ($\ge$ `min_domain_confidence`) TBox-conforming graph facts. |
| `ontology_schema` | `JSONB` | `NOT NULL` | Serialized `CompiledTBox` JSON object (merged Layer-0 Upper Ontology + subscribed Layer-1 Domain Packs + app custom classes/relations + `MemoryRetentionPolicy`; see [§7.2](#72-platform_app_registryontology_schema-compiledtbox)). |
| `max_rpm` | `INTEGER` | `NOT NULL DEFAULT 600` | Maximum memory ingestion/search requests per minute permitted for `(tenant_id, app_name)` by `TenantRateLimiter`. |
| `max_active_vertices` | `INTEGER` | `NOT NULL DEFAULT 500000` | Per-app graph vertex quota ceiling protecting downstream graph clusters. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Last manifest registration or bottom-up ontology evolution timestamp. |

---

### 3.3 `platform_domain_packs`
Durable multi-pod catalog of Layer-1 Federated Domain Packs registered via JSON/YAML, Python, OWL/SHACL `.ttl`, SQL DDL, Apache Ossie YAML, or Cold-Start Transcript Induction.

- **Primary Key**: `(tenant_id, pack_id)` *(upgraded in migration `004` from `(pack_id)` so tenants can maintain private packs without colliding with global `'*'` packs)*
- **RLS Policies (Split Read vs. Write/Delete)**:
  - `domain_packs_select_policy` (`FOR SELECT`): Allows reading own `tenant_id` rows **plus** shared global catalog rows (`tenant_id IN ('*', 'platform')`) whenever `app.tenant_id` is non-empty.
  - `domain_packs_insert_policy` / `domain_packs_update_policy` / `domain_packs_delete_policy`: Strictly restricts mutations and deletions to `tenant_id = current_setting('app.tenant_id', true)` (only a global `'*'` admin can mutate or delete `'*'` packs).

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL DEFAULT '*'` (PK) | `' * '` for platform-wide shared Domain Packs, or a specific `tenant_id` for tenant-private Domain Packs. |
| `pack_id` | `TEXT` | `NOT NULL` (PK) | Versioned pack identifier (`'{domain_name}@{version}'`, e.g. `'retail_fulfillment@1.0.0'`). |
| `domain_name` | `TEXT` | `NOT NULL` | Short domain slug used in `domain:{tenant_id}:{domain_name}` graph namespaces. |
| `version` | `TEXT` | `NOT NULL` | Semantic version string (e.g. `'1.0.0'`). |
| `tbox_spec` | `JSONB` | `NOT NULL` | Complete serialized `DomainPackSpec` (`classes`, `disjoint_classes`, `relations`, `synonyms`, `certified`, `certified_by`; see [§7.3](#73-platform_domain_packstbox_spec-domainpackspec)). |
| `turtle_source` | `TEXT` | `NULL` | Optional raw W3C OWL 2 / SHACL Turtle (`.ttl`) document preserved when ingested via `POST /v1/domains/packs/turtle`. |
| `certified` | `BOOLEAN` | `NOT NULL DEFAULT FALSE` | `TRUE` once approved by a human Domain Steward (`POST /v1/domains/packs/certify`). |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Initial registration timestamp. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Last steward refinement, certification, or version update timestamp. |

---

### 3.4 `platform_ontology_audit_log`
Immutable, append-only schema-governance ledger recording every Domain Pack registration, LLM steward refinement, certification, cold-start induction, and bottom-up Bucket-2 overflow promotion.

- **Primary Key**: `(entry_id)`
- **Indexes**: `idx_ontology_audit_tenant_created ON (tenant_id, created_at DESC)`
- **Immutability & RLS**: `UPDATE, DELETE, TRUNCATE` are **revoked at the PostgreSQL role level** from `platform_app_user`. `ontology_audit_select_policy` permits reading own-tenant + `'*'`/`'platform'` entries; `ontology_audit_insert_policy` enforces `tenant_id = current_setting('app.tenant_id', true)` (plus application-layer anti-forgery verification against `get_current_principal()`).

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `entry_id` | `TEXT` | `NOT NULL` (PK) | Unique audit record ID (`aud_<12-hex>`, maps to `OntologyAuditLogEntry.audit_id`). |
| `tenant_id` | `TEXT` | `NOT NULL DEFAULT '*'` | Tenant scope of the ontology change (`'*'` for platform-wide pack operations). |
| `pack_id` | `TEXT` | `NOT NULL` | Target `pack_id` or `app_name` (`OntologyAuditLogEntry.target_id`) modified by the action. |
| `action` | `TEXT` | `NOT NULL` | Governance verb: `'REGISTER_DOMAIN_PACK'`, `'REGISTER_APP_MANIFEST'`, `'LLM_REVIEW_AND_REFINE'`, `'AUTO_EVOLVE_FROM_OVERFLOW'`, `'CERTIFY_DOMAIN_PACK'`, or `'INDUCE_DOMAIN_PACK'`. |
| `actor` | `TEXT` | `NOT NULL` | Human steward ID, API principal subject, or `'auto_dream_worker'` (`OntologyAuditLogEntry.triggered_by`). |
| `payload_json` | `JSONB` | `NOT NULL` | Full `OntologyAuditLogEntry` JSON including `previous_version`, `new_version`, `added_or_modified_classes`, `added_or_modified_relations`, `modifications_summary`, and `source_episode_ids`. |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Server-side UTC creation timestamp. |

---

## 4. PostgreSQL Tier-1 Dual-Fidelity Episodic, Cue & Curation Schemas (`4` Tables)

### 4.1 `episodic_memories` (`PARTITION BY LIST (tenant_id)`)
Primary Tier-1 store holding PII-scrubbed conversational turns, hierarchical document sections, multi-turn `[TOPICAL_EPISODE: ...]` parent segments, and LLM-distilled `[ATOMIC_FACT]` items. Partitioned by `tenant_id` (`episodic_memories_<safe_suffix>`) so HNSW vector search never suffers cross-tenant post-filter starvation.

- **Primary Key**: `(tenant_id, episode_id)`
- **Per-Partition Local Indexes** (auto-created by `provision_tenant_memory_partitions` & migration `005`):
  - `idx_episodic_<suffix>_hnsw`: `USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)`
  - `idx_episodic_<suffix>_tsv`: `USING gin (content_tsv)`
  - `idx_episodic_<suffix>_scope`: `BTREE (app_name, user_id, created_at DESC)`
  - `idx_episodic_act_r_lifecycle`: `BTREE (app_name, user_id, access_count DESC, importance_score DESC) WHERE archived_at IS NULL`
- **RLS Policy (`episodic_isolation_policy`)**: Strictly requires `tenant_id = app.tenant_id AND app_name = app.app_name AND user_id = app.user_id` on both `USING` and `WITH CHECK` (with tenant-scoped `app.maintenance_sweep = 'true'` override for Sleep-Time / TTL maintenance).

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `episode_id` | `UUID` | `NOT NULL` (PK) | Unique UUIDv4 identifier for the episode, parent segment, or atomic fact. |
| `tenant_id` | `TEXT` | `NOT NULL` (PK, Partition Key) | Tenant partition key (`FOR VALUES IN ('<tenant_id>')`). |
| `app_name` | `TEXT` | `NOT NULL` | Agent application name within `tenant_id`. |
| `user_id` | `TEXT` | `NOT NULL` | End-user identifier owning this episodic lineage. |
| `session_id` | `TEXT` | `NOT NULL` | Conversation or document ingestion session ID grouping sequential turns. |
| `namespace` | `TEXT` | `NOT NULL` | Visibility namespace (`'app:{tenant_id}:{app_name}'` by default). |
| `author` | `TEXT` | `NOT NULL` | Turn speaker (`'user'`, `'agent'`, named speaker, `'segment_summary'`, `'atomic_fact'`, `'concept_consolidation'`, or `'document_ingestor'`). |
| `content_text` | `TEXT` | `NOT NULL` | DLP/PII-scrubbed verbatim text, topical parent block, or self-contained atomic fact statement. |
| `content_tsv` | `TSVECTOR` | `GENERATED ALWAYS AS (to_tsvector('english', content_text)) STORED` | Auto-maintained full-text search vector powering hybrid SQL FTS + Okapi BM25 lexical recall. |
| `embedding` | `VECTOR(N)` | `NOT NULL` | Dense semantic embedding (`N = ADK_EMBEDDING_DIM`, default `1536`) indexed via per-tenant HNSW cosine index. |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Episode timestamp used for chronological ordering, exponential/ACT-R activation decay, and `created_after`/`created_before` filters. |
| `access_count` | `INTEGER` | `NOT NULL DEFAULT 1` | *(Migration `005`)* Cumulative ACT-R presentations $n \ge 1$ (initial encoding + atomic read-recall and write-reinforcement rehearsals). |
| `last_accessed_at` | `TIMESTAMPTZ` | `NULL` | *(Migration `005`)* UTC timestamp of the most recent read-recall or duplicate-turn reinforcement rehearsal. |
| `importance_score` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 0.5` | *(Migration `005`)* Deterministic or caller-supplied intrinsic cognitive importance prior $I_i \in [0.0, 1.0]$ weighting ACT-R activation $\beta \cdot (I_i - 0.5)$. |
| `archived_at` | `TIMESTAMPTZ` | `NULL` | *(Migration `005`)* Set when Auto-Dreaming ACT-R cold archival soft-archives an aged low-activation unpinned episode (`archived_at IS NULL` filters active HNSW & FTS queries). |
| `custom_metadata` | `JSONB` | `DEFAULT '{}'::jsonb` | Rich cognitive, dual-fidelity, ACT-R ring-buffer (`access_timestamps`), reconciliation, TTL, and parent/child linkage metadata (see full field dictionary in [§7.1](#71-episodic_memoriescustom_metadata-keys)). |

---

### 4.2 `harmonic_cue_anchors`
Many-to-many Dual-Fidelity Cue Anchor index mapping short `[Main Entity + Key Aspect]` semantic phrases (`cue_text`) and their embeddings to one or more `EpisodicRecord` UUIDs (`linked_episode_ids`). Enables `IterativePolicyRetriever` and `GRPORetrievalController` to hop across related episodes that share an entity/aspect without sharing full-sentence surface wording.

- **Primary Key**: `(tenant_id, app_name, user_id, cue_id)`
- **Indexes**: `idx_harmonic_cues_scope ON (tenant_id, app_name, user_id)`
- **RLS Policy (`harmonic_cues_isolation_policy`)**: Enforces `tenant_id = app.tenant_id AND user_id = app.user_id AND (app_name = app.app_name OR app.maintenance_sweep = 'true')` so GDPR `purge_user_data` can sweep all cue anchors for a user across apps within the tenant.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning tenant ID. |
| `app_name` | `TEXT` | `NOT NULL` (PK) | Owning application name. |
| `user_id` | `TEXT` | `NOT NULL` (PK) | Owning user ID (cue anchors never leak across users). |
| `cue_id` | `TEXT` | `NOT NULL` (PK) | Deterministic hash ID `cue_<16-hex>` derived from `(tenant_id, app_name, user_id, lower(cue_text))`. |
| `namespace` | `TEXT` | `NOT NULL` | Scoped namespace (`'app:{tenant_id}:{app_name}'`). |
| `cue_text` | `TEXT` | `NOT NULL` | Normalized 2–5 word `[Entity + Aspect]` semantic hook (e.g. `'store-seattle-101 primary fulfillment'`). |
| `embedding` | `vector` | `NULL` | Dense vector embedding of `cue_text` used for cosine cue matching during `HarmonicQueryMode.BOTH` / `CUE_ONLY`. |
| `linked_episode_ids` | `JSONB` | `NOT NULL DEFAULT '[]'::jsonb` | JSON array of UUID strings (`["<episode_id_1>", "<episode_id_2>", ...]`) referencing `episodic_memories.episode_id`. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Timestamp when this cue anchor was created or linked to a new episode. |

---

### 4.3 `memory_revisions`
Durable lifecycle audit table recording every `ADD`, `UPDATE`, `RESOLVE`, `DELETE`, `EXPIRE`, `MANUAL_EDIT`, `GRAPH_FACT_INVALIDATE`, `PLAYBOOK_DELETE`, `AUTO_DREAM_PLAYBOOK`, `CONSOLIDATE_CONCEPT`, and PII-free `GDPR_PURGE` tombstone event.

- **Primary Key**: `(revision_id)`
- **Indexes**: `idx_memory_revisions_scope ON (tenant_id, app_name, user_id, timestamp_iso DESC)`
- **RLS Policy (`memory_revisions_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `revision_id` | `TEXT` | `NOT NULL` (PK) | Unique revision identifier (`rev_<12-hex>`). |
| `tenant_id` | `TEXT` | `NOT NULL` | Owning tenant ID. |
| `app_name` | `TEXT` | `NOT NULL` | Application where the memory mutation occurred. |
| `user_id` | `TEXT` | `NOT NULL` | User owning the affected memory (set to `'__gdpr_tombstone__'` on `GDPR_PURGE` tombstones after deleting all PII-bearing rows for the purged user). |
| `memory_id` | `TEXT` | `NOT NULL` | Target `episode_id`, `'block:{label}'`, `'edge:{src}->{pred}->{tgt}'`, `'playbook:{id}'`, or HMAC-SHA256 salted `'gdpr_purge:{hmac16}'` token. |
| `action` | `TEXT` | `NOT NULL` | Mutation type (`'ADD'`, `'UPDATE'`, `'RESOLVE'`, `'DELETE'`, `'EXPIRE'`, `'MANUAL_EDIT'`, `'PROMOTE_HYPOTHESIS'`, `'GRAPH_FACT_INVALIDATE'`, `'PLAYBOOK_DELETE'`, `'AUTO_DREAM_PLAYBOOK'`, `'CONSOLIDATE_CONCEPT'`, `'PROMOTE_ACT_R'`, `'ARCHIVE_ACT_R'`, `'GDPR_PURGE'`). |
| `previous_content` | `TEXT` | `NULL` | Prior PII-scrubbed text before `UPDATE` / `MANUAL_EDIT` / `DELETE` / `EXPIRE` (`NULL` on `ADD` and `GDPR_PURGE`). |
| `new_content` | `TEXT` | `NULL` | New PII-scrubbed text after `ADD` / `UPDATE` / `MANUAL_EDIT` (`NULL` on `DELETE`, `EXPIRE`, and `GDPR_PURGE`). |
| `reason` | `TEXT` | `NOT NULL DEFAULT ''` | Human operator note or automated reconciliation/TTL explanation. |
| `actor` | `TEXT` | `NOT NULL DEFAULT 'memory_service'` | Principal or subsystem that performed the mutation (`'user'`, `'agent'`, `'memory_reconciliation_engine'`, `'retention_policy_sweeper'`, `'compliance_officer'`, etc.). |
| `timestamp_iso` | `TEXT` | `NOT NULL` | UTC ISO-8601 timestamp string (`MemoryRevisionRecord.timestamp`). |

---

### 4.4 `working_memory_blocks`
Stores Letta / MemGPT-style pinned Core Working Memory Blocks (`GET` / `POST /v1/memory/blocks`, MCP `edit_working_memory_block`) that are always injected into Layer 1 of `hydrate_session_prompt` and `search_memory`.

- **Primary Key**: `(tenant_id, app_name, user_id, label)`
- **RLS Policy (`working_blocks_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning tenant ID. |
| `app_name` | `TEXT` | `NOT NULL` (PK) | Owning application name. |
| `user_id` | `TEXT` | `NOT NULL` (PK) | Owning user ID. |
| `label` | `TEXT` | `NOT NULL` (PK) | Logical slot name (e.g. `'customer_profile'`, `'active_ticket'`, `'escalation_guardrails'`). |
| `block_id` | `TEXT` | `NOT NULL` | Stable block identifier (`blk_<10-hex>`). |
| `value` | `TEXT` | `NOT NULL DEFAULT ''` | Current DLP/PII-scrubbed block text, truncated/bounded to `max_chars`. |
| `max_chars` | `INTEGER` | `NOT NULL DEFAULT 2000` | Enforced character budget (`64`..`32000`) preventing unbounded prompt growth. |
| `updated_by` | `TEXT` | `NOT NULL DEFAULT 'agent'` | Last actor that modified the block (`'agent'`, `'operator'`, principal subject). |
| `updated_at` | `TEXT` | `NOT NULL` | UTC ISO-8601 timestamp of last modification. |

---

## 5. PostgreSQL Tier-2 Graph Seed, Outbox & Unified Graph/Playbook Schemas (`6` Tables)

### 5.1 `graph_seed_index` (`PARTITION BY LIST (tenant_id)`)
Hybrid Vector (`pgvector` HNSW) + Full-Text (`GIN TSVECTOR`) entity resolution and subgraph-seeding table bridging Tier-1 vector search to Tier-2 graph traversal (`Neo4j`, `Amazon Neptune`, or `PostgresGraphAdapter`). Also stores consolidated entity dossiers updated during Stage 7 of Auto-Dreaming.

- **Primary Key**: `(tenant_id, neptune_vertex_id)`
- **Per-Partition Local Indexes**:
  - `idx_seed_<suffix>_hnsw`: `USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)`
  - `idx_seed_<suffix>_tsv`: `USING gin (summary_tsv)`
  - `idx_seed_<suffix>_ns_class`: `BTREE (namespace, entity_class)`
- **RLS Policies (4 Operation-Specific Namespace Policies)**:
  - `graph_seed_read_policy` (`FOR SELECT`): `tenant_id = app.tenant_id AND namespace = ANY(string_to_array(app.read_namespaces, ','))`
  - `graph_seed_write_policy` (`FOR INSERT`): `tenant_id = app.tenant_id AND namespace IN (app.write_namespace, 'app:'||tenant||':'||app, 'user:'||tenant||':'||user)`
  - `graph_seed_update_policy` (`FOR UPDATE`) & `graph_seed_delete_policy` (`FOR DELETE`): Enforces read visibility + permitted target write namespaces.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `neptune_vertex_id` | `TEXT` | `NOT NULL` (PK) | Canonical deterministic vertex ID (`v_{tenant_id}_{sha256[:16]}`) shared 1-to-1 with Neo4j / Neptune / PG Graph vertices. |
| `tenant_id` | `TEXT` | `NOT NULL` (PK, Partition Key) | Tenant partition key (`FOR VALUES IN ('<tenant_id>')`). |
| `namespace` | `TEXT` | `NOT NULL` | Cross-app sharing scope (`'app:...'`, `'user:...'`, `'domain:...'`, or `'global:...'`). |
| `entity_class` | `TEXT` | `NOT NULL` | Concrete TBox ontology class (e.g. `'RetailStore'`, `'FulfillmentCenter'`, `'Microservice'`). |
| `upper_class` | `TEXT` | `NOT NULL DEFAULT 'p:Concept'` | Resolved Layer-0 `UpperConceptType` (`'p:Actor'`, `'p:Object'`, `'p:Event'`, `'p:SpatialLocation'`, `'p:UserPreference'`, `'p:CandidateConcept'`, etc.). |
| `canonical_name` | `TEXT` | `NOT NULL` | Normalized human-readable entity name (guarded against sibling-ID collisions like `ORD-101` vs `ORD-102` by `EntityResolutionGuard`). |
| `summary_text` | `TEXT` | `NOT NULL` | Atomic entity description or Auto-Dream synthesized `[ENTITY_DOSSIER]` summary. |
| `summary_tsv` | `TSVECTOR` | `GENERATED ALWAYS AS (to_tsvector('english', canonical_name || ' ' || summary_text)) STORED` | Generated FTS vector indexing both entity name and summary for RRF seed discovery. |
| `embedding` | `VECTOR(N)` | `NOT NULL` | Dense embedding (`N = ADK_EMBEDDING_DIM`) of `"{entity_class}: {canonical_name}. {summary}"`. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Last entity upsert or dossier refresh timestamp. |

---

### 5.2 `graph_transactional_outbox`
ACID Transactional Outbox guaranteeing eventual consistency between PostgreSQL episodic/seed commits and external graph stores (`Neo4j` / `Amazon Neptune`). Supports concurrent multi-pod relays via `FOR UPDATE SKIP LOCKED` leases, worker-ID fencing, exponential backoff, and Dead-Letter Queue (`DEAD_LETTER`) replay.

- **Primary Key**: `(outbox_id)`
- **Indexes**:
  - `idx_outbox_pending ON (status, created_at) WHERE status IN ('PENDING', 'RETRY')`
  - `idx_outbox_lease_ready ON (status, next_retry_at, locked_until, created_at) WHERE status IN ('PENDING', 'RETRY', 'PROCESSING', 'DEAD_LETTER')`
- **RLS Policy (`outbox_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'` (background relay workers run under `app.tenant_id = '*'` to drain ready batches across tenants).

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `outbox_id` | `UUID` | `NOT NULL` (PK) | Unique outbox mutation UUID. |
| `tenant_id` | `TEXT` | `NOT NULL` | Owning tenant ID routed to the tenant's graph partition/endpoint. |
| `operation_type` | `TEXT` | `NOT NULL` | `'UPSERT_GRAPH_BATCH'`, `'RECORD_TRACE'`, or `'PURGE_LINEAGE'`. |
| `payload` | `JSONB` | `NOT NULL` | Serialized vertices/edges, reasoning trace steps, or GDPR purge lineage IDs (see [§7.4](#74-graph_transactional_outboxpayload-variants)). |
| `status` | `TEXT` | `NOT NULL DEFAULT 'PENDING'` | Lifecycle state: `'PENDING'` $\rightarrow$ `'PROCESSING'` $\rightarrow$ `'PROCESSED'` (or `'RETRY'` $\rightarrow$ `'DEAD_LETTER'` after `attempts >= 5`). |
| `attempts` | `INTEGER` | `NOT NULL DEFAULT 0` | Number of failed delivery attempts so far. |
| `last_error` | `TEXT` | `NULL` | Most recent exception string from the target graph driver (`NULL` when healthy). |
| `locked_until` | `TIMESTAMPTZ` | `NULL` | Multi-pod lease expiration timestamp (`NOW() + 60s`). If a pod crashes mid-relay, surviving pods reclaim the row once `locked_until <= NOW()`. |
| `next_retry_at` | `TIMESTAMPTZ` | `NULL` | Exponential backoff gate (`NOW() + min(300, 2 * 2^attempts)` seconds) before a `'RETRY'` row becomes eligible again. |
| `locked_by` | `TEXT` | `NULL` | Fencing token (`pod_<pid>_<hex8>`) of the worker holding the current lease; `mark_outbox_processed` and `mark_outbox_failed` reject stale workers whose lease was reclaimed. |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Transaction commit timestamp (used for FIFO ordering and PITR graph delta replay). |
| `processed_at` | `TIMESTAMPTZ` | `NULL` | Timestamp when the graph mutation was acknowledged (`status = 'PROCESSED'`). |

---

### 5.3 `platform_playbooks` *(PostgreSQL Playbook / `postgres_only` Stack)*
Relational Tier-3 Procedural Playbook SOP store used when `ADK_PLAYBOOK_BACKEND=postgres`, `MEMORY_BACKEND=postgres_only`, or `postgres_neptune` / `opensearch_neptune` without `REDIS_URL`.

- **Primary Key**: `(tenant_id, playbook_id)`
- **RLS Policy (`playbooks_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning tenant ID. |
| `playbook_id` | `TEXT` | `NOT NULL` (PK) | Unique playbook identifier (`pb_<12-hex>`). |
| `namespace` | `TEXT` | `NOT NULL` | `'domain:{tenant}:{domain}'` when `share_in_domain=True`, else `'app:{tenant}:{app}'`. |
| `app_name` | `TEXT` | `NOT NULL` | Originating agent application that registered or synthesized the SOP. |
| `trigger_intent` | `TEXT` | `NOT NULL` | Natural-language problem/intent trigger (deduplicated case-insensitively within `(tenant_id, namespace)`). |
| `workflow_steps` | `JSONB` | `NOT NULL` | Ordered JSON string array of procedural steps (`["1. Verify...", "2. Execute..."]`). |
| `resolution_summary` | `TEXT` | `NOT NULL` | Expected outcome / resolution criteria injected into agent prompts. |
| `success_count` | `INTEGER` | `NOT NULL DEFAULT 1` | Reinforcement counter incremented each time an equivalent SOP succeeds. |
| `embedding` | `VECTOR(N)` | `NULL` | Dense vector embedding of `trigger_intent + resolution_summary` for semantic playbook matching. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Last registration or reinforcement timestamp. |

---

### 5.4 `platform_graph_vertices` *(Single-Stack PostgreSQL Graph — `PostgresGraphAdapter`)*
Stores Tier-2 ABox knowledge-graph vertices directly in PostgreSQL when `MEMORY_BACKEND=postgres_only` or `ADK_GRAPH_BACKEND=postgres`.

- **Primary Key**: `(tenant_id, vertex_id)`
- **RLS Policy (`graph_vertices_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning tenant ID. |
| `vertex_id` | `TEXT` | `NOT NULL` (PK) | Deterministic canonical vertex ID (`v_{tenant_id}_{sha256[:16]}`). |
| `namespace` | `TEXT` | `NOT NULL` | Sharing scope (`app:*`, `user:*`, `domain:*`, `global:*`). |
| `entity_class` | `TEXT` | `NOT NULL` | Validated TBox class name. |
| `upper_class` | `TEXT` | `NOT NULL` | Root Layer-0 `UpperConceptType`. |
| `canonical_name` | `TEXT` | `NOT NULL` | Normalized entity display name. |
| `summary` | `TEXT` | `NOT NULL` | 1–2 sentence entity summary. |
| `updated_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Last vertex upsert timestamp. |

---

### 5.5 `platform_graph_edges` *(Single-Stack PostgreSQL Bi-Temporal Graph — `PostgresGraphAdapter`)*
Stores Tier-2 bi-temporal directed relationship edges (`t_valid`, `t_invalid`) directly in PostgreSQL when `ADK_GRAPH_BACKEND=postgres`. Functional predicates automatically close superseded active edges (`SET t_invalid = new_t_valid`) instead of overwriting history.

- **Primary Key**: `(tenant_id, edge_id)`
- **Indexes**: `idx_pg_graph_edges_lookup ON (tenant_id, namespace, source_vertex_id, target_vertex_id, t_invalid)`
- **RLS Policy (`graph_edges_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning tenant ID. |
| `edge_id` | `TEXT` | `NOT NULL` (PK) | Unique edge identifier (`e_<uuid/hash>`). |
| `namespace` | `TEXT` | `NOT NULL` | Visibility namespace (`app:*`, `user:*`, `domain:*`, `global:*`); endpoints and edge must all belong to `ctx.read_namespaces` during traversal. |
| `source_vertex_id` | `TEXT` | `NOT NULL` | Source entity `vertex_id` in `platform_graph_vertices`. |
| `predicate` | `TEXT` | `NOT NULL` | Normalized `UPPER_SNAKE_CASE` TBox relationship name (e.g. `'PRIMARY_FULFILLMENT_CENTER'`). |
| `target_vertex_id` | `TEXT` | `NOT NULL` | Target entity `vertex_id` in `platform_graph_vertices`. |
| `fact_summary` | `TEXT` | `NOT NULL` | Human-readable sentence summarizing the relationship assertion. |
| `t_valid` | `TEXT` | `NOT NULL` | ISO-8601 validity start timestamp (*when the fact became true in the business domain*). |
| `t_invalid` | `TEXT` | `NOT NULL DEFAULT 'ACTIVE'` | `'ACTIVE'` while currently true, or an ISO-8601 end timestamp when superseded by a newer functional edge or manually invalidated by a steward (`POST /v1/graph/facts/invalidate`). |
| `t_created` | `TEXT` | `NOT NULL` | ISO-8601 transaction ingestion timestamp (*when the platform learned the fact*). |
| `confidence` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 1.0` | Extraction confidence in `[0.0, 1.0]`; reinforced by `+0.03` (capped at `1.0`) on repeated confirmations. |
| `reinforcement_count` | `INTEGER` | `NOT NULL DEFAULT 1` | Count of corroborating episodes that asserted this same active edge. |
| `source_episode_id` | `TEXT` | `NOT NULL DEFAULT ''` | Provenance pointer back to `episodic_memories.episode_id` (used for citations and GDPR lineage deletion). |
| `source_app` | `TEXT` | `NOT NULL DEFAULT ''` | `app_name` that extracted the edge. |
| `user_id` | `TEXT` | `NOT NULL DEFAULT ''` | `user_id` whose interaction produced the edge (ensures complete GDPR deletion even if episodic rows were already compacted). |

---

### 5.6 `platform_reasoning_traces` *(Single-Stack PostgreSQL Traces — `PostgresGraphAdapter`)*
Stores Tier-3 agent tool-call execution traces (`POST /v1/traces`) when `ADK_GRAPH_BACKEND=postgres`, powering Stage 5 of Auto-Dreaming (implicit procedural playbook synthesis from recurring successful tool chains).

- **Primary Key**: `(tenant_id, run_id)`
- **RLS Policy (`reasoning_traces_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning tenant ID. |
| `run_id` | `TEXT` | `NOT NULL` (PK) | Unique agent invocation / trace run ID. |
| `session_id` | `TEXT` | `NOT NULL` | Conversation session ID associated with the run. |
| `app_name` | `TEXT` | `NOT NULL` | Agent application name. |
| `user_id` | `TEXT` | `NOT NULL DEFAULT ''` | End-user ID (added/enforced in `004` for complete GDPR trace lineage purge). |
| `namespace` | `TEXT` | `NOT NULL` | App-private namespace (`'app:{tenant_id}:{app_name}'`). |
| `steps_json` | `JSONB` | `NOT NULL` | DLP-scrubbed JSON array of `ReasoningTraceStep` objects (`step_index`, `tool_name`, `tool_input_summary`, `tool_output_summary`, `touched_vertex_ids`, `status`). |
| `created_at` | `TIMESTAMPTZ` | `NOT NULL DEFAULT NOW()` | Trace recording timestamp. |

---

## 6. PostgreSQL Active CAS Sessions & Managed Background Task Schemas (`3` Tables)

### 6.1 `platform_agent_sessions`
Linearizable multi-pod active working-window store backing `CompositeAdkSessionService` (Google ADK 2.x `BaseSessionService`), `CompositeLangGraphCheckpointer` (LangGraph thread checkpoints), and `/v1/sessions/*`. Concurrent writes serialize via `SELECT ... FOR UPDATE` + monotonic `revision` Compare-And-Swap (`StaleSessionRevisionError` / HTTP `409 Conflict`).

- **Primary Key**: `(tenant_id, app_name, user_id, session_id)`
- **Indexes**: `idx_agent_sessions_lookup ON (tenant_id, app_name, user_id, last_update_epoch ASC)`
- **RLS Policy (`agent_sessions_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning tenant ID. |
| `app_name` | `TEXT` | `NOT NULL` (PK) | Owning agent application name. |
| `user_id` | `TEXT` | `NOT NULL` (PK) | End-user ID owning the session. |
| `session_id` | `TEXT` | `NOT NULL` (PK) | Session ID or LangGraph `thread_id` (supports slash/query-bearing IDs over REST via `{session_id:path}`). |
| `state_json` | `JSONB` | `NOT NULL DEFAULT '{}'::jsonb` | DLP-scrubbed session-local key/value state dict (`app:*` and session keys; `user:*` keys are automatically split into `platform_user_session_state`). |
| `events_json` | `JSONB` | `NOT NULL DEFAULT '[]'::jsonb` | Active verbatim working-window turns (`list[ActiveSessionTurn]`, bounded by `max_verbatim_events` / `max_window_tokens`). |
| `rolling_summary` | `TEXT` | `NOT NULL DEFAULT ''` | Incrementally compacted summary of older evicted turns so long sessions retain early context within a fixed token budget. |
| `compacted_event_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Cumulative count of older turns folded into `rolling_summary`. |
| `consolidated_event_count` | `INTEGER` | `NOT NULL DEFAULT 0` | High-water mark cursor tracking how many turns have already been promoted into 3-tier long-term memory (prevents duplicate promotion across 50+ concurrent pods). |
| `revision` | `INTEGER` | `NOT NULL DEFAULT 0` | Monotonically increasing optimistic CAS counter (`1, 2, 3, ...`) incremented on every turn append, consolidation, or checkpoint write. |
| `created_at_epoch` | `DOUBLE PRECISION` | `NOT NULL` | Session creation Unix epoch timestamp (seconds with sub-millisecond precision). |
| `last_update_epoch` | `DOUBLE PRECISION` | `NOT NULL` | Last mutation Unix epoch timestamp. |
| `expires_at_epoch` | `DOUBLE PRECISION` | `NULL` | Optional session TTL expiration Unix epoch timestamp (`NULL` = no automatic session expiry). |
| `checkpoint_blob_b64` | `TEXT` | `NULL` | Base64-encoded LangGraph `CheckpointTuple` binary/JSON snapshot written by `CompositeLangGraphCheckpointer` (`PUT /v1/sessions/{session_id}/checkpoint`). |

---

### 6.2 `platform_user_session_state`
Persists cross-session user-scoped state (`user:*` ADK state keys and durable multi-pod `CompositeMemoryAdkPlugin` `_adk_cursor:{session_id}` ingestion cursors) shared across all sessions of `(tenant_id, app_name, user_id)`.

- **Primary Key**: `(tenant_id, app_name, user_id)`
- **RLS Policy (`user_session_state_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `tenant_id` | `TEXT` | `NOT NULL` (PK) | Owning tenant ID. |
| `app_name` | `TEXT` | `NOT NULL` (PK) | Owning application name. |
| `user_id` | `TEXT` | `NOT NULL` (PK) | Owning user ID. |
| `user_state_json` | `JSONB` | `NOT NULL DEFAULT '{}'::jsonb` | DLP-scrubbed JSON dictionary merged automatically into hydrated ADK sessions and storing `_adk_cursor:{session_id}` integer cursors across stateless pods. |
| `updated_at_epoch` | `DOUBLE PRECISION` | `NOT NULL` | Unix epoch timestamp of last user-state patch. |

---

### 6.3 `platform_background_tasks`
Durable tenant-scoped job ledger for `BackgroundTaskManager` (`GET /v1/tasks`, `POST /v1/tasks/dream`, `POST /v1/tasks/{task_id}/retry`), tracking asynchronous ingestion (`background=True`), trace recording, outbox flushes, ontology evolution, and 7-Stage Auto-Dreaming runs.

- **Primary Key**: `(task_id)`
- **Indexes**: `idx_bg_tasks_tenant_status ON (tenant_id, status, created_at DESC)`
- **RLS Policy (`bg_tasks_tenant_policy`)**: `tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*'`.

| Column | SQL Type | Null / Default | Description |
| :--- | :--- | :--- | :--- |
| `task_id` | `TEXT` | `NOT NULL` (PK) | Unique background job ID (`tsk_<14-hex>`). |
| `task_type` | `TEXT` | `NOT NULL` | `'INGEST_EVENTS'`, `'INGEST_DOCUMENT'`, `'RECORD_TRACE'`, `'AUTO_DREAM_CYCLE'`, `'OUTBOX_FLUSH'`, or `'ONTOLOGY_EVOLVE'`. |
| `tenant_id` | `TEXT` | `NOT NULL` | Owning tenant ID (`'*'` for global platform maintenance jobs). |
| `app_name` | `TEXT` | `NOT NULL` | Target application name (`'*'` when tenant-wide). |
| `user_id` | `TEXT` | `NOT NULL DEFAULT 'system'` | Associated user ID (purged on GDPR `purge_user_lineage`). |
| `status` | `TEXT` | `NOT NULL` | `'QUEUED'`, `'RUNNING'`, `'RETRYING'`, `'SUCCEEDED'`, or `'FAILED'`. |
| `attempts` | `INTEGER` | `NOT NULL DEFAULT 0` | Execution attempts consumed so far. |
| `max_attempts` | `INTEGER` | `NOT NULL DEFAULT 3` | Maximum retry budget before transitioning to `'FAILED'`. |
| `created_at` | `TEXT` | `NOT NULL` | UTC ISO-8601 enqueue timestamp. |
| `started_at` | `TEXT` | `NULL` | UTC ISO-8601 worker pickup timestamp. |
| `finished_at` | `TEXT` | `NULL` | UTC ISO-8601 completion/failure timestamp. |
| `duration_ms` | `DOUBLE PRECISION` | `NOT NULL DEFAULT 0.0` | Wall-clock execution time in milliseconds. |
| `payload_summary` | `JSONB` | `NOT NULL DEFAULT '{}'::jsonb` | Redacted summary of input parameters (e.g. `{"events_count": 4, "session_id": "s1"}`). |
| `result` | `JSONB` | `NOT NULL DEFAULT '{}'::jsonb` | Structured task output (e.g. full `AutoDreamReport` metrics on `AUTO_DREAM_CYCLE`). |
| `last_error` | `TEXT` | `NULL` | Error message if the most recent attempt raised an exception. |

---

## 7. Structured `JSONB` Column Sub-Schemas (Developer Payload Contracts)

### 7.1 `episodic_memories.custom_metadata` Keys
In addition to any caller-supplied `custom_metadata` fields (all recursively DLP-scrubbed via `PIIScrubber.scrub_value`), the engine populates the following reserved keys inside `custom_metadata`:

| JSON Key | Type | When Present | Meaning & Retrieval Behavior |
| :--- | :--- | :--- | :--- |
| `content_sha256` | `string` | All turns | `SHA-256("{tenant}:{app}:{user}:{author}:{norm_text}")` enabling zero-LLM pre-dedup (`NOOP`) before embedding or extraction. |
| `session_turn_index` | `int` | All turns | Zero-based chronological position within the ingested batch/session. |
| `extraction_profile` | `string` | All turns | Active `ExtractionProfile` (`"full_ontology"`, `"discrete_facts"`, `"preferences_only"`, `"rolling_summary"`, `"custom_schema"`). |
| `ephemeral` | `bool` | Chitchat turns | `true` when `SmartMemoryClassifier` flags pure greeting/acknowledgment chitchat (skipped from graph extraction and pruned during Auto-Dreaming). |
| `cognitive_types` | `list[str]` | Cognitive turns | Detected Layer-0 cognitive markers (`"p:UserPreference"`, `"p:PolicyGuardrail"`, `"p:WorkingHypothesis"`, `"p:EpisodicLesson"`, `"p:ProspectiveGoal"`). |
| `pinned_cognitive` | `bool` | Guardrails / Preferences / Lessons | `true` when exempt from exponential recency decay so durable user preferences and safety guardrails never fade over time. |
| `extraction_pending` | `bool` | `SLEEP_TIME` writes | `true` until Sleep-Time maintenance / Auto-Dreaming Stage 1 batch-extracts entities and facts into Tier 2. |
| `primary_abstraction` | `string` | Non-ephemeral turns | 6–10 word entity-anchored topic phrase distilled by `HarmonicDistiller`. |
| `cue_anchors` | `list[str]` | Non-ephemeral turns | 2–5 word `[Entity + Aspect]` hooks indexed into `harmonic_cue_anchors`. |
| `topics` / `entities` | `list[str]` | Filtered turns | Normalized topic and entity tags matched by `search_memory(..., topics=[...], entities=[...])`. |
| `expires_at` | `string` (ISO-8601) | TTL-governed items | Computed from `MemoryRetentionPolicy` (e.g. `14d` for `p:WorkingHypothesis`, `30d` for resolved `p:ProspectiveGoal`) or explicit caller TTL; swept in Auto-Dreaming Stage 3. |
| `reconciled_status` | `string` | Superseded / Resolved / Cold-Archived items | `"SUPERSEDED"` (replaced by newer conflicting preference/state; excluded from active recall), `"RESOLVED"` (completed goal scheduled for TTL expiry), or `"ARCHIVED_ACT_R"` (aged low-activation unpinned episode cold-archived during Auto-Dreaming). |
| `access_count` | `int` | All turns | Mirrors `episodic_memories.access_count` ($n \ge 1$) across SQL and non-SQL adapters (`OpenSearch`, `Redis`, `InMemory`). |
| `last_accessed_at` | `string` (ISO-8601) | Rehearsed turns | UTC ISO-8601 timestamp of most recent read-recall or duplicate-write reinforcement. |
| `access_timestamps` | `list[float]` | All turns | Bounded $O(1)$ ring buffer of the **$k \le 16$ most recent presentation Unix epoch timestamps** powering Petrov's (2006) hybrid ACT-R base-level equation $B_i(t) = \ln(S_{\text{recent}} + S_{\text{older}}) + \beta(I_i - 0.5)$. |
| `importance_score` | `float` | All turns | Intrinsic cognitive importance prior $I_i \in [0.0, 1.0]$ derived from Layer-0 cognitive taxonomy (`p:PolicyGuardrail`, `p:EpisodicLesson`, `p:UserPreference`, `p:ProspectiveGoal`, `p:WorkingHypothesis`) or caller `custom_metadata["importance"]`. |
| `act_r_promoted` | `bool` | Auto-promoted core memories | `true` once Auto-Dreaming promotes a high-activation rehearsed episode ($n \ge \text{min\_accesses}$, $B_i \ge \text{promote\_threshold}$) into `pinned_cognitive=True`, Tier-3 `WorkingMemoryBlock(label="promoted_core_memories")`, and Tier-2 `SemanticStoreAdapter` (`act_r_promoted_at`, `act_r_activation`, `act_r_probability`). |
| `archived_at` | `string` (ISO-8601) | Cold-archived items | UTC timestamp when Auto-Dreaming cold-archived a low-activation aged memory (`act_r_archived_activation`). |
| `reconciled_from_episode_id` | `string` | Replacement turns | UUID of the older episode that this turn updated or resolved (`reconciliation_action` = `"UPDATE"` \| `"RESOLVE"`). |
| `prev_episode_id` / `next_episode_id` | `string` | Multi-turn sessions | Bidirectional linked-list pointers enabling `hydrate_session_window=True` neighbor context expansion. |
| `is_parent_segment` | `bool` | `segment_topically=True` | `true` on `[TOPICAL_EPISODE: <topic>]` parent records; accompanied by `segment_index`, `segment_topic`, `shift_reason`, and `child_episode_ids: list[str]`. |
| `parent_segment_id` | `string` | Child turns | Back-pointer from a raw dialogue turn to its `[TOPICAL_EPISODE]` parent UUID. |
| `is_atomic_fact` | `bool` | `extract_atomic_facts=True` | `true` on pronoun- and calendar-date-resolved `[ATOMIC_FACT]` records; accompanied by `parent_segment_id`, `parent_segment_ids`, and `source_episode_ids` for submodular parent hydration (`hydrate_parent_segments=True`, `max_hydration_tokens="auto"`). |
| `consolidated_concept` | `bool` | `consolidate_concepts=True` | `true` on higher-order `[CONCEPT_SYNTHESIS]` records produced by `ConceptAbstractionConsolidator`. |

### 7.2 `platform_app_registry.ontology_schema` (`CompiledTBox`)
```json
{
  "version": "1.0.0",
  "governance_tier": "tier2_domain_shared",
  "extraction_mode": "hot",
  "extraction_profile": "full_ontology",
  "enable_content_hash_dedup": true,
  "allow_emergent_overflow": true,
  "min_domain_confidence": 0.85,
  "classes": {
    "p:Actor": "owl:Thing",
    "p:SpatialLocation": "owl:Thing",
    "RetailStore": "p:SpatialLocation",
    "FulfillmentCenter": "p:SpatialLocation"
  },
  "disjoint_classes": [["RetailStore", "CustomerAccount"]],
  "relations": {
    "PRIMARY_FULFILLMENT_CENTER": {
      "predicate": "PRIMARY_FULFILLMENT_CENTER",
      "domain_class": "RetailStore",
      "range_class": "FulfillmentCenter",
      "is_functional": true,
      "is_transitive": false,
      "description": "Active primary fulfillment warehouse serving a retail store"
    }
  },
  "retention_policy": {
    "default_episode_ttl_days": null,
    "hypothesis_ttl_days": 14,
    "completed_goal_ttl_days": 30,
    "enable_recency_decay": true,
    "decay_model": "exponential",
    "decay_half_life_days": 30.0,
    "recency_boost_weight": 0.15,
    "record_read_rehearsal": true,
    "act_r_decay_d": 0.5,
    "act_r_threshold_tau": -4.5,
    "act_r_noise_s": 1.2,
    "act_r_importance_weight": 1.5,
    "act_r_promote_min_accesses": 3,
    "act_r_promote_threshold": -4.5,
    "act_r_archive_threshold": null,
    "act_r_archive_min_age_days": 30.0
  },
  "custom_extraction_topics": [],
  "few_shot_examples": []
}
```

### 7.3 `platform_domain_packs.tbox_spec` (`DomainPackSpec`)
```json
{
  "pack_id": "retail_fulfillment@1.0.0",
  "domain_name": "retail_fulfillment",
  "version": "1.0.0",
  "classes": {"RetailStore": "p:SpatialLocation", "FulfillmentCenter": "p:SpatialLocation"},
  "disjoint_classes": [],
  "relations": {
    "PRIMARY_FULFILLMENT_CENTER": {
      "predicate": "PRIMARY_FULFILLMENT_CENTER",
      "domain_class": "RetailStore",
      "range_class": "FulfillmentCenter",
      "is_functional": true,
      "is_transitive": false,
      "description": "Active primary warehouse"
    }
  },
  "synonyms": {"FulfillmentCenter": ["warehouse", "DC", "distribution center"]},
  "certified": true,
  "certified_by": "principal_steward@enterprise.internal"
}
```

### 7.4 `graph_transactional_outbox.payload` Variants
- **`operation_type = 'UPSERT_GRAPH_BATCH'`**:
  `{"vertices": [<GraphVertexUpsert without embedding>], "edges": [<GraphEdgeMutation>]}`
- **`operation_type = 'RECORD_TRACE'`**:
  `{"ctx": <PlatformTenantContext>, "run_id": "...", "session_id": "...", "steps": [<ReasoningTraceStep>]}`
- **`operation_type = 'PURGE_LINEAGE'`**:
  `{"tenant_id": "...", "user_id": "...", "episode_ids": ["<uuid>", ...]}`

---

## 8. Neo4j 5 & Amazon Neptune (`openCypher`) Property-Graph Schema

`NeptuneOpenCypherAdapter` and `Neo4jGraphAdapter` execute identical parameterized `openCypher` queries (`Neo4jGraphAdapter` rewrites Neptune's `` `~id` `` token to standard `vertex_id` and creates `CREATE INDEX entity_tenant_vid IF NOT EXISTS FOR (n:Entity) ON (n.tenant_id, n.vertex_id)`).

### 8.1 Vertex Labels & Properties

| Node Label | Primary Key / Identity | Property | Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`:Entity`** | ``(`~id` / vertex_id, tenant_id)`` | `` `~id` `` *(Neptune)* / `vertex_id` *(Neo4j)* | `String` | Deterministic canonical ID `v_{tenant_id}_{sha256[:16]}` matching `graph_seed_index.neptune_vertex_id`. |
| | | `tenant_id` | `String` | Mandatory tenant isolation filter on every `MATCH` and `MERGE`. |
| | | `namespace` | `String` | Visibility scope (`app:*`, `user:*`, `domain:*`, `global:*`); filtered by `IN $read_ns`. |
| | | `canonical_name` | `String` | Normalized entity display name (e.g. `'Store-Seattle-101'`). |
| | | `entity_class` | `String` | Concrete TBox class (e.g. `'RetailStore'`). |
| | | `upper_class` | `String` | Layer-0 `UpperConceptType` (e.g. `'p:SpatialLocation'`). |
| | | `summary` | `String` | Latest entity summary updated via `ON MATCH SET`. |
| | | `updated_at` | `String` (ISO-8601) | Last upsert timestamp. |
| **`:AgentRun`** | ``(`~id` / vertex_id, tenant_id)`` | `` `~id` `` / `vertex_id` | `String` | `run_id` of a recorded Tier-3 reasoning trace. |
| | | `tenant_id`, `app_name`, `user_id`, `session_id`, `namespace`, `created_at` | `String` | Full multi-tenant & GDPR user lineage metadata for the agent invocation. |
| **`:ToolCall`** | ``(`~id` / vertex_id, tenant_id)`` | `` `~id` `` / `vertex_id` | `String` | `"{run_id}_{step_index}"`. |
| | | `tenant_id`, `namespace`, `tool_name`, `input_summary`, `output_summary`, `status` | `String` | DLP-scrubbed tool execution step (`status` in `'SUCCESS'`, `'ERROR'`, `'FALLBACK'`). |

### 8.2 Relationship Types & Bi-Temporal Edge Properties

| Relationship Pattern | Property | Type | Description |
| :--- | :--- | :--- | :--- |
| **`(:Entity)-[r:RELATES]->(:Entity)`** | `edge_id` | `String` | Unique edge mutation ID set on creation. |
| | `tenant_id` | `String` | Mandatory tenant filter on every traversal and GDPR purge. |
| | `namespace` | `String` | Visibility scope (`r.namespace IN $read_ns`). |
| | `predicate` | `String` | Governed TBox predicate (e.g. `'PRIMARY_FULFILLMENT_CENTER'`) or `'RELATED_TO'` in Bucket-2 overflow. |
| | `fact_summary` | `String` | Natural-language summary of the assertion. |
| | `t_valid` | `String` (ISO-8601) | Effective business start timestamp. |
| | `t_invalid` | `String` | **`'ACTIVE'`** while current, or an ISO-8601 timestamp when closed by functional invalidation (`WHERE old_t.id <> fe.target_vertex_id SET r.t_invalid = fe.t_valid`) or steward invalidation. Point-in-time queries (`as_of_iso`) evaluate `r.t_valid <= $as_of AND (r.t_invalid = 'ACTIVE' OR r.t_invalid > $as_of)`. |
| | `t_created` | `String` (ISO-8601) | Ingestion timestamp when the edge was first recorded. |
| | `confidence` | `Float` | Extraction confidence (`[0.0, 1.0]`), incremented by `+0.03` on corroborating `ON MATCH`. |
| | `reinforcement_count` | `Integer` | Number of times this active fact was re-confirmed (`1, 2, ...`). |
| | `source_episode_id` | `String` | Provenance link to `episodic_memories.episode_id`. |
| | `source_app` | `String` | Application that wrote the edge. |
| | `user_id` | `String` | End-user ID for direct GDPR edge deletion (`WHERE r.source_episode_id IN $ep_ids OR r.user_id = $uid`). |
| **`(:AgentRun)-[:EXECUTED_STEP {step_index}]->(:ToolCall)`** | `step_index` | `Integer` | Zero/one-based execution order of tool calls within an `AgentRun`. |
| **`(:ToolCall)-[:TOUCHED_ENTITY]->(:Entity)`** | *(none)* | — | Links a tool execution step to every `:Entity` vertex inspected or mutated during that step. |

---

## 9. OpenSearch 2.18+ (`knn_vector`) Index & Field Mappings (`4` Indices)

When `ADK_EPISODIC_BACKEND=opensearch` / `ADK_SEMANTIC_BACKEND=opensearch` or `MEMORY_BACKEND=opensearch_neptune`, `OpenSearchSeedAdapter.ensure_indices(embedding_dim)` creates 4 indices using the Lucene HNSW cosine engine (`space_type: "cosinesimil"`, `engine: "lucene"`), pre-filtered by mandatory `bool.filter` `tenant_id` terms on every query:

| Default Index Name | Document `_id` | Field Name | OpenSearch Mapping Type | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`platform_episodic_memories`** (`index.knn: true`) | `episode_id` | `episode_id`, `tenant_id`, `app_name`, `user_id`, `session_id`, `namespace`, `author`, `expires_at` | `keyword` | Exact-match security pre-filtering (`tenant_id`, `app_name`, `user_id`), TTL filtering, and `search_after` cursor pagination (>10,000 docs). |
| | | `content_text`, `primary_abstraction`, `cue_anchors` | `text` | BM25 lexical recall channels combined with k-NN cosine in Weighted RRF. |
| | | `embedding` | `knn_vector` (`HNSW`, `cosinesimil`) | Dense semantic vector (`dimension = ADK_EMBEDDING_DIM`). |
| | | `created_at` | `date` | ISO-8601 date range filtering & chronological sorting. |
| | | `metadata` | `object` (`enabled: false`) | Stored verbatim without dynamic field explosion (holds all [§7.1](#71-episodic_memoriescustom_metadata-keys) keys). |
| **`platform_graph_seeds`** (`index.knn: true`) | `vertex_id` | `vertex_id`, `tenant_id`, `namespace`, `entity_class`, `upper_class` | `keyword` | Pre-filtered by `tenant_id` + `terms: {namespace: ctx.read_namespaces}` + `entity_class`. |
| | | `canonical_name` | `text` + `.keyword` subfield | Supports both fuzzy lexical matching and exact canonical lookup. |
| | | `summary` | `text` | Entity summary / dossier text for BM25 hybrid seeding. |
| | | `embedding` | `knn_vector` (`HNSW`, `cosinesimil`) | Dense entity embedding for entity resolution (`>= 0.91`) and subgraph seeding. |
| **`platform_harmonic_cues`** (`index.knn: true`) | `cue_id` | `cue_id`, `tenant_id`, `app_name`, `user_id`, `namespace`, `linked_episode_ids` | `keyword` | Multi-valued `keyword` array on `linked_episode_ids` allows fast reverse lookup and unlinking during reconciliation/GDPR purge. |
| | | `cue_text` | `text` | Cue phrase text. |
| | | `embedding` | `knn_vector` (`HNSW`, `cosinesimil`) | Dense cue vector for Dual-Fidelity Cue-Anchored RRF. |
| **`platform_graph_outbox`** | `outbox_id` | `outbox_id`, `tenant_id`, `operation_type`, `status` | `keyword` | Outbox status lifecycle (`PENDING`, `PROCESSING`, `RETRY`, `PROCESSED`, `DEAD_LETTER`), leased via `_seq_no` / `_primary_term` optimistic CAS + Painless `locked_by` worker fencing (`locked_until`, `locked_by`, `next_retry_at`). |
| | | `attempts` | `integer` | Delivery attempt counter (`< 5`). |
| | | `last_error` | `text` | Last relay failure message. |
| | | `created_at`, `processed_at` | `date` | FIFO sort and completion timestamps. |
| | | `payload` | `object` (`enabled: false`) | Stored JSON mutation payload without dynamic sub-field indexing. |

---

## 10. Redis 7+ Keyspace, Hash Structures & Atomic Lua Scripts

Depending on which ports are bound to Redis (`playbook` only in `MEMORY_BACKEND=docker`, `session` + `playbook` + rate-limiting/locks in multi-pod Kubernetes, or all ports in `MEMORY_BACKEND=redis_only`), the platform uses the following namespace-prefixed keys (default `key_prefix = "adk_memory"` or `"adk_memory:playbook"`):

| Key Pattern | Redis Type | Hash Field | Value Format & Atomic Concurrency / TTL Behavior |
| :--- | :--- | :--- | :--- |
| `{playbook_prefix}:{tenant_id}` | `HASH` | `{playbook_id}` | `PlaybookRecord` JSON (`RedisPlaybookAndWorkingAdapter`); refreshed with `EXPIRE default_ttl_sec` (`30` days default). |
| `{prefix}:sess:{tenant_id}:{app_name}:{user_id}:{session_id}` | `STRING` | — | `ManagedSessionRecord` JSON (`RedisSessionStoreAdapter`). Updated atomically via embedded **Lua CAS script (`_LUA_CAS_UPSERT`)** verifying `expected_revision == cur_rev`, incrementing `revision`, and preserving `PTTL` / applying `EX ttl_sec`. |
| `{prefix}:ustate:{tenant_id}:{app_name}:{user_id}` | `STRING` | — | Cross-session `user_state` JSON dict (`_adk_cursor:{session_id}` and `user:*` state keys), merged atomically via **Lua JSON patch script**. |
| `{prefix}:registry:{tenant_id}` | `HASH` | `{app_name}` | `{"tenant_id", "app_name", "read_namespaces", "write_namespace", "tbox": <CompiledTBox>}` JSON (`RedisRegistryAdapter`). |
| `{prefix}:domain_packs:{tenant_id_or_*}` | `HASH` | `{pack_id}` | `DomainPackSpec` JSON (`RedisRegistryAdapter`). |
| `{prefix}:ontology_audit:{tenant_id_or_*}` | `HASH` | `{audit_id}` | `OntologyAuditLogEntry` JSON (`RedisRegistryAdapter`). |
| `{prefix}:episodes:{tenant_id}` | `HASH` | `{episode_id}` | `EpisodicRecord` JSON (`RedisEpisodicAndSeedAdapter`, committed via `MULTI/EXEC` pipeline). |
| `{prefix}:harmonic_cues:{tenant_id}` | `HASH` | `{app}:{user}:{cue_id}` | `HarmonicCueAnchorRecord` JSON (`RedisEpisodicAndSeedAdapter`). |
| `{prefix}:vertices:{tenant_id}` | `HASH` | `{vertex_id}` | `GraphVertexUpsert` JSON (`RedisEpisodicAndSeedAdapter` / `RedisGraphAdapter`). |
| `{prefix}:edges:{tenant_id}` | `HASH` | `{edge_id}` | `GraphEdgeMutation` JSON (`RedisGraphAdapter`, with bi-temporal `t_invalid` closing on functional predicates). |
| `{prefix}:traces:{tenant_id}` | `HASH` | `{run_id}` | Tier-3 reasoning trace JSON (`RedisGraphAdapter`). |
| `{prefix}:outbox:global` | `HASH` | `{outbox_id}` | `OutboxOperation` JSON (`RedisEpisodicAndSeedAdapter`). |
| `adk_memory:ratelimit:{len(tenant)}:{tenant}:{subject}:{minute_bucket}` | `STRING` (`INT`) | — | Per-principal sliding-minute request counter incremented atomically via **Lua `INCR` + `EXPIRE 120`** (`ApiRateLimiter`). |
| `adk_memory:revoked_jti:{jti}` | `STRING` | — | `"1"` with `EX ttl_sec` (`86400s` default); checked across pods during JWT/OIDC verification after `auth_policy.async_revoke_jti(jti)`. |
| `{prefix}:auto_dream_lock:{advisory_lock_id}` | `STRING` | — | Distributed leader-election lease token (`uuid4().hex`) acquired via `SET NX PX <lease_ms>` (`>= 300,000 ms`), renewed via **Lua `_LUA_RENEW_LOCK`**, and released atomically via **Lua `_LUA_RELEASE_LOCK`** (`PgBouncer` transaction-mode safe). |

---

## 11. GDPR Lineage Purge & TTL Retention Lifecycle Matrix

Calling `POST /v1/lineage/purge` (`service.purge_user_lineage(app_name, user_id)`, role `COMPLIANCE_ADMIN` or `PLATFORM_ADMIN`) executes a cascading deletion across **every active and historical tier**:

| Storage Table / Index / Key | Action Executed on `purge_user_lineage(tenant:app, user_id)` | Action Executed on Auto-Dream / `run_memory_maintenance()` TTL Sweep |
| :--- | :--- | :--- |
| **Episodic Store** (`episodic_memories`, OpenSearch `platform_episodic_memories`, Redis `:episodes:`) | Deletes **100%** of episodes, parent segments, and atomic facts for `(tenant_id, app_name, user_id)` (using `search_after` pagination on OpenSearch for >10,000 docs) and collects `purged_episode_ids`. | Deletes ephemeral turns (`metadata.ephemeral = true`) and expired turns (`expires_at <= now`), logging `MemoryRevisionRecord(action="EXPIRE")`. |
| **Cue Anchors** (`harmonic_cue_anchors`, OpenSearch `platform_harmonic_cues`, Redis `:harmonic_cues:`) | Deletes **all** cue anchor rows for `(tenant_id, user_id)` directly (eliminating any orphan cues even if an episode was previously deleted). | Unlinks expired/compacted `episode_id` values from `linked_episode_ids` and deletes empty cue rows. |
| **Semantic Seeds** (`graph_seed_index`, OpenSearch `platform_graph_seeds`, Redis `:vertices:`) | Deletes all user-scoped entity seeds in `namespace = 'user:{tenant_id}:{user_id}'`. | Refreshes top-degree entity `summary_text` with `[ENTITY_DOSSIER]` syntheses (Stage 7). |
| **Transactional Outbox** (`graph_transactional_outbox`, OpenSearch `platform_graph_outbox`, Redis `:outbox:global`) | Purges any queued/retry/dead-letter outbox operations referencing `user_id` or `purged_episode_ids` so un-relayed mutations cannot resurrect purged facts, then enqueues a `PURGE_LINEAGE` graph operation. | Flushes `PENDING` / due `RETRY` operations to the graph store (Stage 2). |
| **Bi-Temporal Knowledge Graph & Traces** (`Neo4j`, `Neptune`, `platform_graph_*`, `platform_reasoning_traces`) | Deletes all `:RELATES` edges matching `source_episode_id IN purged_episode_ids OR user_id = uid`, deletes all `:AgentRun` + `:ToolCall` traces for `(tenant_id, user_id)`, and `DETACH DELETE`s disconnected vertices in `'user:{tenant_id}:{user_id}'`. | Prunes low-confidence (`< min_overflow_confidence`) unreinforced Bucket-2 overflow edges and synthesizes playbooks from recurring traces (Stage 5). |
| **Working Memory Blocks** (`working_memory_blocks`) | Deletes **all** pinned blocks for `(tenant_id, app_name, user_id)`. | Retained (bounded by `max_chars`). |
| **Active Sessions & User State** (`platform_agent_sessions`, `platform_user_session_state`, Redis `:sess:` / `:ustate:`) | Deletes all active sessions, LangGraph checkpoints, and cross-session `user_state` for `(tenant_id, app_name, user_id)`. | Compacts long rolling windows and promotes unconsolidated turn deltas (Stage 4). |
| **Background Tasks & Semantic Cache** (`platform_background_tasks`, `FactAwareSemanticCache`) | Deletes user-associated task records (`purge_user_tasks`) and invalidates all semantic cache entries + bumps scope watermarks for `(tenant_id, app_name, user_id)`. | Evicts expired semantic cache entries (`expires_at <= now`). |
| **Memory Revisions** (`memory_revisions`) | Deletes **100%** of PII-bearing revision rows for `(tenant_id, user_id)` and inserts **one PII-free compliance tombstone** (`user_id = '__gdpr_tombstone__'`, `memory_id = 'gdpr_purge:' + HMAC_SHA256(tenant_id, user_id)[:16]`, `action = 'GDPR_PURGE'`, `previous_content = NULL`, `new_content = NULL`). | Appends `EXPIRE`, `AUTO_DREAM_PLAYBOOK`, and `CONSOLIDATE_CONCEPT` audit entries. |
