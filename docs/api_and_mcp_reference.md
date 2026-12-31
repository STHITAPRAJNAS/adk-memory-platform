# FastAPI REST, Model Context Protocol (MCP) & CLI Reference

Running `adk-memory serve-api` (or mounting `create_memory_platform_app` in Uvicorn/Gunicorn) starts a **Unified Enterprise Memory-as-a-Service Pod** that co-hosts both:
1. **The FastAPI REST Control & Data Plane (`/v1/...`)** — consumed by `RemoteCompositeMemoryService`, microservices, CI/CD pipelines, and admin dashboards.
2. **The Model Context Protocol (MCP) Server (`/mcp/http`, `/mcp/sse`, `/v1/mcp/...`)** — compliant with the latest **`2026-07-28`** Stateless Request/Response Core (with `Mcp-Method` / `Mcp-Name` header routing and `structuredContent`) as well as **`2025-11-25`** Streamable HTTP, SSE, and `stdio`.

---

## 1. Complete Platform Parity Matrix (SDK vs. FastAPI vs. MCP)

Every Data-Plane, Control-Plane, Playbook, and Maintenance capability is accessible across all three surfaces:

| Platform Capability | In-Process Python SDK (`CompositeMemoryService` / `Registrar`) | FastAPI REST (`api.py`) & `RemoteCompositeMemoryService` | MCP Server Tool / Resource (`mcp_server.py`) |
| :--- | :--- | :--- | :--- |
| **Health, Readiness & Governance Inspection** | `service.check_readiness`, `service.circuit_breaker`, `registry.resolve_context` | `GET /health`, `GET /healthz`, `GET /readyz`, `GET /v1/apps/{tenant}/{app}` | Tool: `inspect_platform_governance`<br>Resource: `memory://governance/health` |
| **List / Read Domain Packs** | `registrar._domain_packs` | `GET /v1/domains/packs` | Resource: `memory://domains/packs` |
| **Register Domain Pack (JSON/Dict)** | `registrar.register_domain_pack(pack)` | `POST /v1/domains/packs` (`/v1/domains/register`) | Tool: `register_domain_pack` |
| **Steward Review & Refine Domain Pack** | `registrar.review_and_refine_domain_pack(pack)` | `POST /v1/domains/packs/review` | Tool: `register_domain_pack(..., review_with_steward=True)` |
| **Cold-Start Autonomous Domain Induction** | `service.induce_domain_pack(domain_name, transcripts=..., app_name=...)` | `POST /v1/domains/packs/induce` | Tool: `induce_domain_pack` |
| **Register W3C OWL/SHACL Turtle (`.ttl`)** | `DomainPackLoader.from_turtle_file(...)` | `POST /v1/domains/packs/turtle` | *(Via `register_domain_pack` or REST)* |
| **Register SQL DDL (`CREATE TABLE`)** | `DomainPackLoader.from_sql_ddl(pack_id, sql_ddl)` | `POST /v1/domains/packs/sql-ddl` | Tool: `register_domain_pack(..., sql_ddl=...)` |
| **Register Apache Ossie Semantic YAML** | `DomainPackLoader.from_ossie_yaml(pack_id, ossie_yaml)` | `POST /v1/domains/packs/ossie` | Tool: `register_domain_pack(..., ossie_yaml=...)` |
| **Certify Domain Pack (`certified=True`)** | `registrar.certify_domain_pack(pack_id)` | `POST /v1/domains/packs/certify` | Tool: `certify_domain_pack` |
| **Pre-Flight Answerability & Coverage** | `service.check_answerable(app_name, user_id, query)` | `POST /v1/memory/check-answerable` | Tool: `check_answerable` |
| **Onboard / Register Agent App** | `registrar.register_adk_app(manifest)` | `POST /v1/apps/register` (`/v1/apps/onboard`) | Tool: `register_app_manifest` |
| **Inspect App Compiled TBox** | `registry.resolve_context(tenant, app, user)` | `GET /v1/apps/{tenant_id}/{app_name}` | Tool: `inspect_platform_governance(app_name=...)`<br>Resource: `memory://apps/{tenant_id}/{app_name}/tbox` |
| **Ingest Turns (Hot-Path, Sleep-Time, or Topical Segmentation)** | `service.add_events_to_memory(..., extraction_mode=..., segment_topically=...)` | `POST /v1/memory/events` | Tool: `commit_episode` / `ingest_memory` |
| **Ingest Hierarchical Documents & Runbook SOPs** | `service.ingest_document(..., content=..., filename=...)` | `POST /v1/memory/documents` | Tool: `ingest_document` |
| **3-Tier Harmonic Recall + Iterative/GRPO Policy + ACT-R Activation** | `service.search_memory` / `search_memory_with_trace(..., query_mode=..., retrieval_strategy=..., decay_mode='auto'\|'act_r'\|'exponential'\|'none', record_rehearsal=...)` | `POST /v1/memory/search`, `POST /v1/memory/prompt` | Tools: `recall_context`, `hydrate_agent_prompt`<br>Prompt: `memory_grounded_assistant` |
| **Record Tier-3 Reasoning Trace** | `service.record_decision_trace(...)` | `POST /v1/traces` (`/v1/traces/record`) | Tool: `record_decision_trace` |
| **Register / Reinforce Tier-3 Playbook** | `service.register_playbook(...)` | `POST /v1/playbooks/register` | Tool: `register_playbook` |
| **Bottom-Up Ontology Auto-Evolution** | `service.evolve_app_ontology_from_overflow(...)` | `POST /v1/ontology/evolve` (`/v1/domains/evolve/{app}`) | Tool: `evolve_app_ontology` |
| **Sleep-Time Maintenance & Dossiers** | `service.run_memory_maintenance(...)` | `POST /v1/maintenance/run` | Tool: `run_memory_maintenance` |
| **7-Stage Auto-Dreaming & Managed Background Tasks** | `service.run_auto_dream_cycle(...)`, `service.enqueue_events_to_memory(...)`, `service.background_tasks` | `GET /v1/tasks/status`, `GET /v1/tasks`, `GET /v1/tasks/{id}`, `POST /v1/tasks/dream`, `POST /v1/tasks/{id}/retry` | Tools: `trigger_auto_dream`, `inspect_background_tasks`<br>Resource: `memory://tasks/status` |
| **Human-in-the-Loop Graph & Overflow Governance** | `service.inspect_app_ontology_overflow(...)`, `service.query_graph_facts(...)`, `service.invalidate_graph_fact(...)` | `GET /v1/ontology/overflow`, `GET /v1/graph/facts`, `POST /v1/graph/facts/invalidate` | Tools: `inspect_ontology_overflow`, `inspect_graph_facts`, `invalidate_graph_fact` |
| **Flush Transactional Outbox** | `service.process_outbox_batch(...)` | `POST /v1/outbox/flush` | *(Automatic background worker + `run_memory_maintenance`)* |
| **Ontology Audit Provenance Log** | `registrar.audit_log` | `GET /v1/audit/ontology` | Resource: `memory://audit/ontology` |
| **GDPR Right-to-be-Forgotten Purge** | `service.purge_user_lineage(...)` | `POST /v1/lineage/purge` | Tool: `purge_user_lineage` |
| **Inspect / Edit / Delete Memories** | `service.list_user_memories(...)` / `edit_user_memory(...)` | `GET/PUT/DELETE /v1/memory/items` | Tool: `list_user_memories` |
| **Immutable Memory Revisions** | `service.async_get_memory_revisions(...)` | `GET /v1/memory/revisions` | Tool: `get_memory_revisions` |
| **Letta-Style Working Memory Blocks** | `service.async_upsert_working_memory_block(...)` | `GET/POST /v1/memory/blocks` | Tool: `edit_working_memory_block` |
| **Visual Governance Console & Metrics** | `service.observability.snapshot()` | `GET /ui`, `GET /v1/metrics`, `GET /metrics` | — |

---

## 2. CLI Commands & Environment Variables

### CLI (`adk-memory`)

```bash
# 1. Start the unified FastAPI REST + MCP + Console UI Server (loopback dev, in-memory)
adk-memory serve-api --host 127.0.0.1 --port 8095 --backend memory

# 2. Start in production/Docker mode on 0.0.0.0 (pass secrets strictly via env vars, never CLI args)
MEMORY_JWT_SECRET="replace-with-32-plus-byte-random-secret" \
  adk-memory serve-api --host 0.0.0.0 --port 8095 --backend docker --enable-maintenance-worker

# 3. Start standalone MCP server over stdio (for Claude Desktop / Cursor / Windsurf / local MCP hosts)
adk-memory serve-mcp --backend memory

# 4. Run versioned, SHA-256 checksum-verified PostgreSQL + pgvector RLS migrations (tracked in platform_schema_migrations)
adk-memory migrate-db --dsn postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform

# 5. Inspect applied vs. pending SQL schema migrations and verify checksums without mutating DDL
adk-memory migrate-db --status --dsn postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform
```

### Environment Variables (`agentic_memory_sdk/server/main.py`)

| Variable | Values / Default | Description |
| :--- | :--- | :--- |
| `ADK_MEMORY_MODE` | `in_memory` (default), `postgres_stack`, `redis_stack`, `production` | Selects overall storage stack mode |
| `ADK_REGISTRY_BACKEND` | `postgres`, `redis`, `memory` | Per-port override for `RegistryStoreAdapter` |
| `ADK_EPISODIC_BACKEND` | `postgres`, `opensearch`, `redis`, `memory` | Independent per-port override for `EpisodicStoreAdapter` (falls back to `ADK_SEED_BACKEND`) |
| `ADK_SEMANTIC_BACKEND` | `postgres`, `opensearch`, `redis`, `memory` | Independent per-port override for `SemanticStoreAdapter` (falls back to `ADK_SEED_BACKEND`) |
| `ADK_SEED_BACKEND` | `postgres`, `opensearch`, `redis`, `memory` | Unified fallback override for both `EpisodicStoreAdapter` and `SemanticStoreAdapter` |
| `ADK_GRAPH_BACKEND` | `neo4j`, `neptune`, `postgres`, `redis`, `memory` | Independent per-port override for `GraphStoreAdapter` |
| `ADK_PLAYBOOK_BACKEND` | `redis`, `postgres`, `memory` | Independent per-port override for `PlaybookStoreAdapter` |
| `ADK_LLM_PROVIDER` | `gemini`, `bedrock`, `openai`, `ollama`, `mock` | Selects `OntologyExtractorAdapter` |
| `ADK_EMBEDDING_PROVIDER` | `gemini`, `bedrock`, `openai`, `ollama`, `local`, `hash` | Selects `EmbeddingAdapter` |
| `ADK_EMBEDDING_DIM` | `1536` (or `64` in `in_memory`) | Target vector dimension |
| `POSTGRES_DSN` | `postgresql://platform_app_user:...@host:5432/db` | PostgreSQL runtime connection string (defaults to non-superuser `platform_app_user` so RLS is enforced) |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://localhost:7687` | Neo4j Bolt connection settings |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `MEMORY_AUTH_ENABLED` | `true` / `false` (auto-enabled when secrets set) | Enables JWT / API-Key / BYOA RBAC & tenant isolation |
| `MEMORY_JWT_SECRET` | `>= 32`-byte secret string | HS256 JWT verification secret (never pass via CLI args) |
| `MEMORY_JWT_ISSUER` / `MEMORY_JWT_AUDIENCE` | Optional strings | Expected `iss` and `aud` JWT claims |
| `MEMORY_ADMIN_API_KEY` / `MEMORY_AGENT_API_KEY` | Optional API keys | Convenience `PLATFORM_ADMIN` (`tenant_id="*"`) and `AGENT` keys |
| `MEMORY_API_KEYS_JSON` | JSON map `{key: AuthPrincipal}` | Multi-principal static API-key map with roles & scopes |
| `MEMORY_API_RATE_LIMIT_RPM` | Optional integer (e.g. `600`) | Enables per-principal API rate limiting (uses Redis atomic counters when Redis is configured) |
| `MEMORY_RATE_LIMIT_FAIL_CLOSED` | `false` (default) / `true` | When `true`, rejects requests with `429` if Redis rate-limit backend is unreachable instead of falling back to per-pod memory |
| `MCP_ENABLE_DNS_REBINDING_PROTECTION` | `false` / `true` (auto-enabled if hosts/origins set) | Enables MCP Streamable HTTP `Host` / `Origin` DNS-rebinding protection |
| `MCP_ALLOWED_HOSTS` / `MCP_ALLOWED_ORIGINS` | Comma-separated allowlists | Allowed `Host` patterns (e.g. `memory.internal:*,127.0.0.1:*`) and `Origin` values for `/mcp/http` |
| `ENABLE_MAINTENANCE_WORKER` / `ENABLE_AUTO_DREAM` | `false` (default) / `true` | Starts built-in multi-replica-safe (`pg_try_advisory_lock` / Redis `SET NX PX`) Auto-Dreaming & Sleep-Time scheduler |
| `AUTO_DREAM_INTERVAL_SEC` / `MAINTENANCE_INTERVAL_SEC` | `300` | Interval in seconds between scheduled Auto-Dreaming consolidation runs |
| `AUTO_DREAM_WRITE_THRESHOLD` | `12` | Wakes Auto-Dreaming reactively as soon as `N` writes accumulate |
| `AUTO_DREAM_EVOLVE_OVERFLOW` | `false` (default) / `true` | When `true`, Stage-6 Ontology Dreaming auto-promotes qualifying Bucket-2 concepts instead of staging recommendations |
| `ADK_GRPO_CHECKPOINT_PATH` | Optional `.pt` path | Loads a trained PyTorch `GRPOPolicyNetwork` checkpoint into `CompositeMemoryService` for `retrieval_strategy="grpo_policy"` |

---

## 3. Detailed FastAPI REST Endpoint Reference (`/v1/...`)

### 3.1 Health & Governance Inspection

#### `GET /health` & `GET /healthz`
Returns lightweight process liveness, circuit-breaker state, maintenance worker status, and all registered Layer-1 Domain Pack IDs.
```json
{
  "status": "ok",
  "circuit_breaker_state": "CLOSED",
  "maintenance_worker_running": false,
  "maintenance_last_stats": null,
  "registered_domain_packs": ["retail_omnichannel@1.0.0", "sre_infra@v1.2"]
}
```

#### `GET /readyz`
Deep Kubernetes/ECS readiness probe verifying live connectivity concurrently across every configured storage adapter (`PostgreSQL SELECT 1`, `Neo4j RETURN 1`, `Redis PING`, `OpenSearch ping`, `Neptune openCypher`) with per-component latency (`ms`) and sanitized public error details (`backend_unavailable` / `timeout`). Returns HTTP `200` when all active adapters pass and HTTP `503 Service Unavailable` when any backing store is unreachable.
- **`RemoteCompositeMemoryService` method**: `await client.check_readiness()` (returns structured JSON for both `200` and `503`).

#### `GET /v1/domains/packs`
Lists all registered `DomainPackSpec` schemas in the platform catalog.

#### `GET /v1/apps/{tenant_id}/{app_name}`
Inspects a specific ADK app's compiled `CompiledTBox`, governance tier, and active read/write namespaces.
- **`RemoteCompositeMemoryService` method**: `await client.inspect_app_governance(tenant_id="nordstrom_global", app_name="order_concierge")`
```json
{
  "tenant_id": "nordstrom_global",
  "app_name": "order_concierge",
  "read_namespaces": [
    "user:nordstrom_global: inspector",
    "app:nordstrom_global:order_concierge",
    "domain:nordstrom_global:retail_omnichannel",
    "global:nordstrom_global:core"
  ],
  "write_namespace": "domain:nordstrom_global:retail_omnichannel",
  "tbox": {
    "version": "1.0.0",
    "classes": { "RetailCustomer": "Customer profile...", "CustomerOrder": "Order..." },
    "relations": { "PLACED_ORDER": { "predicate": "PLACED_ORDER", "domain": "RetailCustomer", "range": "CustomerOrder" } }
  }
}
```

#### `GET /v1/audit/ontology`
Returns the immutable `OntologyAuditLogEntry` trail for all top-down Steward reviews and bottom-up overflow promotions.

---

### 3.2 Control Plane: Domain Pack & App Onboarding

#### `POST /v1/domains/packs` (alias `POST /v1/domains/register`)
Registers a Layer-1 Federated Domain Pack (`DomainPackSpec`).
- **`RemoteCompositeMemoryService` method**: `await client.register_domain_pack(pack_spec, review_with_steward=False)`
```bash
curl -X POST http://localhost:8095/v1/domains/packs \
  -H "Content-Type: application/json" \
  -d '{
    "pack_id": "retail_omnichannel@1.0.0",
    "domain_name": "retail_omnichannel",
    "version": "1.0.0",
    "classes": {
      "RetailCustomer": "Omnichannel shopper profile",
      "LoyaltyTier": "Membership tier"
    },
    "relations": {
      "ENROLLED_IN_TIER": {
        "predicate": "ENROLLED_IN_TIER",
        "domain": "RetailCustomer",
        "range": "LoyaltyTier",
        "is_functional": true,
        "description": "Current loyalty tier (functional: new tier invalidates prior tier)"
      }
    }
  }'
```

#### `POST /v1/domains/packs/review?auto_register=true`
Passes a proposed `DomainPackSpec` through the **Ontology Intelligence Steward** (roots unanchored classes under Layer 0 Upper Ontology, normalizes predicates to `UPPER_SNAKE_CASE`, infers functional/transitive flags, and logs an `OntologyAuditLogEntry`).
- **`RemoteCompositeMemoryService` method**: `await client.register_domain_pack(pack_spec, review_with_steward=True)`

#### `POST /v1/domains/packs/induce`
**Cold-Start Autonomous Ontology Induction**: synthesizes a complete Layer-1 `DomainPackSpec` (canonicalized `PascalCase` singular classes anchored under Layer 0 Upper Ontology, `UPPER_SNAKE_CASE` domain/range relations, and empirical + lexical `is_functional` / `is_transitive` rules) directly from sample conversation transcripts or stored app episodes.
- **`RemoteCompositeMemoryService` method**: `await client.induce_domain_pack(domain_name="supply_chain", transcripts=[...], min_support_count=2, auto_register=True)`
```json
{
  "domain_name": "supply_chain",
  "transcripts": [
    "Order ORD-501 shipped from FC-Seattle-01 and includes SKU-100 and SKU-200.",
    "Order ORD-502 shipped from FC-Reno-02 and includes SKU-300."
  ],
  "min_support_count": 1,
  "min_confidence": 0.70,
  "auto_register": true
}
```

#### `POST /v1/domains/packs/turtle`
Compiles and registers a W3C OWL/RDFS/SHACL Turtle (`.ttl`) file into a Layer-1 `DomainPackSpec`.
```json
{
  "pack_id": "retail_omnichannel@1.0.0",
  "turtle_content": "@prefix : <http://example.org/retail#> ...\n:RetailCustomer a owl:Class ; rdfs:subClassOf p:Actor ."
}
```

#### `POST /v1/apps/register` (alias `POST /v1/apps/onboard`)
Registers an agent application's `AppMemoryManifest`, compiling its `CompiledTBox` from Layer 0 + subscribed Layer 1 Domain Packs + Layer 2 app-local extensions.
- **`RemoteCompositeMemoryService` method**: `await client.register_app_manifest(manifest)`
```json
{
  "tenant_id": "nordstrom_global",
  "app_name": "order_concierge",
  "governance_tier": "DOMAIN_SHARED",
  "subscribed_domain_packs": ["retail_omnichannel@1.0.0"]
}
```

---

### 3.3 Data Plane: Ingest, 3-Tier Recall, Traces, Playbooks & Maintenance

#### `POST /v1/memory/events`
Ingests conversation turns into Tier-1 Harmonic Episodic Memory (`PIIScrubber` + `SmartMemoryClassifier`), optionally grouping multi-turn conversations into coherent topical episodes (`segment_topically=true`), distilling pronoun-resolved, weekday/ISO-date-anchored atomic factual memories (`extract_atomic_facts=true`), consolidating intra-batch and cross-session atomic facts sharing the same primary concept abstraction (`consolidate_concepts=true`), and triggering either immediate (`"hot"`) or deferred (`"sleep_time"`) ontology extraction.
- **`RemoteCompositeMemoryService` method**: `await client.add_events_to_memory(app_name, user_id, events, session_id=..., extraction_mode="hot", segment_topically=False, extract_atomic_facts=False, consolidate_concepts=True)`
```json
{
  "app_name": "nordstrom_global:order_concierge",
  "user_id": "shopper_maya_lin",
  "session_id": "chat_session_101",
  "extraction_mode": "hot",
  "segment_topically": true,
  "extract_atomic_facts": false,
  "consolidate_concepts": true,
  "events": [
    {
      "author": "user",
      "text": "Always ship my orders to my Seattle locker and never substitute organic items. Order ORD-88410 is delayed."
    }
  ]
}
```

#### `POST /v1/memory/documents`
Ingests structured documents or operational runbooks (Markdown, Text, HTML, CSV/TSV, JSON, YAML, Word `.docx`, PowerPoint `.pptx`, Excel `.xlsx`, or `.pdf`, via UTF-8 `content` or `content_base64`) into hierarchical `Document > H1 > H2` Harmonic Memories, Tier-2 Ontology Graph facts, and auto-registered Tier-3 Procedural Playbooks (`PlaybookRecord`).
- **`RemoteCompositeMemoryService` method**: `await client.ingest_document(app_name, user_id, content=..., document_title=..., filename=...)`
```json
{
  "app_name": "nordstrom_global:order_concierge",
  "user_id": "shopper_maya_lin",
  "document_title": "Cryo Container Emergency Manual",
  "filename": "cryo_runbook.md",
  "content": "# Cryo Container Emergency Manual\n## Dry Ice Failover Runbook\n1. Seal blast dampers.\n2. Dispatch LN2 tanker."
}
```

#### `POST /v1/memory/search`
Executes 3-Tier Harmonic & Bi-Temporal Hybrid Recall:
1. Injects pinned **Letta-style Core Working Memory Blocks** (`[WORKING_MEMORY_BLOCKS]`) and matches reusable **Tier-3 Procedural Playbooks** (`[MATCHED_PROCEDURAL_PLAYBOOKS]`).
2. Runs **Tier-1 Dual-Fidelity Weighted RRF** (`query_mode`: `"both"` [`3.5:0.6:0.7` Primary + Cue Anchors + Okapi BM25 with `max(3*K, 24)` per-channel over-retrieval], `"primary_only"`, or `"cue_only"`) — or, when `retrieval_strategy="iterative_policy"` or `retrieval_strategy="grpo_policy"` (PyTorch `GRPORetrievalController`), runs the **Iterative Frontier Policy Loop** (`INIT_RETRIEVE -> EXPAND | RE_QUERY | STOP`, up to `max_policy_steps`) across the Cue & Session-Adjacency Frontier (`HarmonicFrontierExpander`, optionally hydrating parent topical segments under `max_hydration_tokens` submodular marginal-utility budgeting and collapsing covered children) and returns `retrieval_trace`.
3. Expands **Tier-2 Bi-Temporal Knowledge Graph** up to `max_hops` (`t_valid` / `t_invalid`, or historical `as_of_iso` time travel).
- **`RemoteCompositeMemoryService` methods**:
  - `await client.search_memory(app_name, user_id, query, as_of_iso=None, max_hops=2, query_mode="both", retrieval_strategy="harmonic_rrf", max_policy_steps=3, decompose_query=False, enable_relevance_filter=False, hydrate_parent_segments=False, max_hydration_tokens=None)`
  - `await client.search_memory_with_trace(...) -> tuple[SearchMemoryResponse, list[dict]]`
```json
{
  "app_name": "nordstrom_global:order_concierge",
  "user_id": "shopper_maya_lin",
  "query": "Which customs agency handles ORD-99002, and what are Maya's preferences?",
  "as_of_iso": null,
  "max_hops": 2,
  "query_mode": "both",
  "retrieval_strategy": "grpo_policy",
  "max_policy_steps": 3,
  "decompose_query": true,
  "enable_relevance_filter": true,
  "hydrate_parent_segments": true,
  "max_hydration_tokens": 900,
  "topics": ["inventory", "routing"],
  "entities": ["ORD-88410"],
  "created_after": "2026-01-01T00:00:00Z",
  "recency_weight": 0.20,
  "recency_half_life_days": 14.0
}
```

#### `POST /v1/memory/prompt`
Single-call token-budgeted 5-layer prompt hydration merging Core Working Memory Blocks, Matched Procedural Playbooks, Active Bi-Temporal Knowledge Graph facts, Recency-Weighted Dual-Fidelity Episodes, and Rolling Session Summary + Active Verbatim Session Turns under `max_tokens` (propagating an explicit `truncated` boolean when budget limits are reached).
- **`RemoteCompositeMemoryService` method**: `await client.hydrate_session_prompt(app_name, user_id, query, session_id=..., max_tokens=2000)`

#### Active Sessions & Rolling Window (`/v1/sessions/*`)
Durable multi-pod active session endpoints backing `CompositeAdkSessionService` (`BaseSessionService`) and `CompositeLangGraphCheckpointer` (`BaseCheckpointSaver`) across PostgreSQL (`FORCE ROW LEVEL SECURITY` + `SELECT ... FOR UPDATE`), Redis (native TTL + atomic Lua `EVAL` CAS), or In-Memory with optimistic-CAS revision locking (`ManagedSessionRecord.revision`, `expected_revision`, `409 Conflict` on `StaleSessionRevisionError`):
- **`POST /v1/sessions`** / **`GET /v1/sessions`** / **`GET /v1/sessions/{session_id}`** / **`DELETE /v1/sessions/{session_id}`**
- **`POST /v1/sessions/{session_id}/events`**: Appends a turn, updates non-`temp:` session and cross-session `user:*` state, compacts older turns into `rolling_summary` when exceeding `max_verbatim_events` / `max_window_tokens`, and automatically promotes delta turns to 4-Tier Long-Term Memory every `auto_consolidate_every_n` events.
- **`POST /v1/sessions/{session_id}/consolidate`**: Explicitly flushes remaining unconsolidated delta turns into 4-Tier Memory.
- **`GET /v1/sessions/user-state`** & **`PUT /v1/sessions/user-state`**: Reads/updates cross-session `user:*` state.

#### Fact-Aware Semantic Cache & Sub-10ms Intent Router (`/v1/router/*` & `/v1/cache/*`)
- **`POST /v1/router/routes`** (`client.register_intent_route(...)`): Registers fast embedding + lexical intent routes.
- **`POST /v1/router/classify`** (`client.classify_intent_and_cache(...)`): Classifies a query across registered Intent Routes, Tier-3 Playbooks, and Fact-Aware Semantic Cache (`SERVE_CACHE` | `EXECUTE_PLAYBOOK` | `DELEGATE_ROUTE` | `FULL_REASONING`).
- **`POST /v1/cache/store`**, **`POST /v1/cache/lookup`**, **`POST /v1/cache/invalidate`**: Stores and looks up tenant/user-isolated semantic Q&A entries guarded against sibling-ID collisions (`ORD-101` vs `ORD-102`) and automatically evicted whenever referenced bi-temporal graph entities or user memories mutate.

#### `POST /v1/traces` (alias `POST /v1/traces/record`)
Records Tier-3 Procedural Reasoning Traces (`AgentRun -> ToolCall -> Entity`) for auditability and explainability.
- **`RemoteCompositeMemoryService` method**: `await client.record_decision_trace(app_name, user_id, run_id, session_id, steps)`
```json
{
  "app_name": "nordstrom_global:order_concierge",
  "user_id": "shopper_maya_lin",
  "run_id": "run_ord_88410_reroute",
  "session_id": "chat_session_101",
  "steps": [
    {
      "step_index": 1,
      "tool_name": "reroute_fulfillment_center",
      "input_summary": "order=ORD-88410, target_fc=FC-Reno-02",
      "output_summary": "Rerouted via FedEx Priority Overnight",
      "referenced_entities": ["ORD-88410", "FC-Reno-02"]
    }
  ]
}
```

#### `POST /v1/playbooks/register`
Registers or reinforces a reusable Tier-3 Procedural Playbook (`trigger_intent -> workflow_steps`).
- **`RemoteCompositeMemoryService` method**: `await client.register_playbook(app_name, user_id, trigger_intent, workflow_steps, resolution_summary)`
```json
{
  "app_name": "nordstrom_global:order_concierge",
  "user_id": "shopper_maya_lin",
  "trigger_intent": "Inventory stockout at primary fulfillment center for Diamond VIP order",
  "workflow_steps": [
    "1. Query secondary regional fulfillment center inventory.",
    "2. Rebind SHIPPED_FROM_PRIMARY functional edge to backup FC.",
    "3. Upgrade carrier to Priority Overnight at zero charge."
  ],
  "resolution_summary": "Zero-cost VIP split-shipment failover SOP",
  "share_in_domain": true
}
```

#### `POST /v1/ontology/evolve` (alias `POST /v1/domains/evolve/{app_name}`)
Scans quarantined overflow in `app:{tenant}:{app}`, promotes recurring high-confidence candidate classes and predicates into the governed TBox and domain ABox, and records provenance back to originating `source_episode_ids`.
- **`RemoteCompositeMemoryService` method**: `await client.evolve_app_ontology(app_name, min_confidence_to_promote=0.75)`

#### `POST /v1/maintenance/run`
Triggers Sleep-Time Memory Maintenance:
1. Drains deferred `SLEEP_TIME` episodes and runs batch ontology extraction.
2. Compacts older raw episodic turns into `[AUTO_SESSION_SUMMARY]` records while preserving `[PINNED_PREFERENCE]` records untouched.
3. Prunes low-confidence overflow graph edges below `min_overflow_confidence`.
4. Synthesizes Layer-3 `[Dossier: ...]` entity summaries from active graph assertions.
- **`RemoteCompositeMemoryService` method**: `await client.run_memory_maintenance(min_episodes_to_compact=4, min_overflow_confidence=0.55)`

#### `POST /v1/lineage/purge`
Executes a cascading GDPR / CCPA Right-to-be-Forgotten lineage deletion across Episodic Memories, Harmonic Cue Anchors (`harmonic_cue_anchors`), Seed Index, Bi-Temporal Graph, Working Memory Blocks (`working_memory_blocks`), and Memory Revision History (`memory_revisions`).
- **`RemoteCompositeMemoryService` method**: `await client.purge_user_lineage(app_name, user_id)`

---

### 3.4 Human-in-the-Loop Platform, Graph, Overflow, Playbook & Outbox Governance (OpenAPI 3.1)

The platform exposes a typed **OpenAPI 3.1 specification** at `GET /openapi.json` (with interactive Swagger UI at `GET /docs`, ReDoc at `GET /redoc`, `BearerAuth` + `ApiKeyAuth` `securitySchemes`, and 9 structured tag groups) covering every human-steward and platform-admin lifecycle operation:

- **`GET /v1/platform/topology`** (`client.get_platform_topology()`): Inspects live hexagonal adapters (`registry_adapter`, `seed_store_adapter`, `graph_adapter`, `playbook_adapter`, `embedding_adapter`, `extractor_adapter`), background worker flags, and PostgreSQL RLS status.
- **`GET /v1/apps`** (`client.list_registered_apps(tenant_id=None)`): Lists all registered agent applications (`AppMemoryManifest` / compiled TBox counts) scoped to the authenticated caller's tenant.
- **`GET /v1/ontology/overflow?app_name=...`** (`client.inspect_ontology_overflow(app_name)`): Returns the human-steward quarantine queue (`Bucket-2` in `app:{tenant}:{app}`) of novel `[ProposedClass]` entities and `[ProposedPredicate]` relations with support counts and sample facts prior to `POST /v1/ontology/evolve`.
- **`GET /v1/graph/facts?app_name=...&user_id=...&query=...&as_of_iso=...&include_historical=false`** (`client.list_graph_facts(...)`): Queries structured `GraphFactReadResult` triples across active or historical bi-temporal graph edges.
- **`POST /v1/graph/facts/invalidate`** (`client.invalidate_graph_fact(...)`, requires `ontology_steward`): Manually closes `t_invalid` on an erroneous or revoked active graph edge `(source_name, predicate, target_name)` across Neo4j, Amazon Neptune, PostgreSQL, or In-Memory and logs an immutable `GRAPH_FACT_INVALIDATE` revision.
- **`GET /v1/playbooks?app_name=...`** & **`DELETE /v1/playbooks/{playbook_id}?app_name=...`** (`client.list_playbooks(...)`, `client.delete_playbook(...)`, `DELETE` requires `ontology_steward`): Lists active Tier-3 Procedural Playbook SOPs and retires outdated playbooks (logging a `PLAYBOOK_DELETE` revision).
- **`GET /v1/outbox/status`** & **`POST /v1/outbox/flush`** (`client.get_outbox_status()`, requires global `platform_admin` with `tenant_id="*"`): Inspects `PENDING` / `RETRY` / `DEAD_LETTER` ACID graph outbox counts and flushes pending relays.

---

## 4. Model Context Protocol (MCP) Reference (`2026-07-28` & `2025-11-25`)

Our MCP server (`create_mcp_server` in [`mcp_server.py`](../src/agentic_memory_sdk/server/mcp_server.py)) is built on `mcp >= 2.3.0` and implements the latest **MCP `2026-07-28`** specification as well as **`2025-11-25`**, **`2025-06-18`**, and **`2025-03-26`**:

1. **Stateless Request/Response Core (`2026-07-28`) & Header Routing**:
   - Supports zero-handshake stateless JSON-RPC 2.0 requests with `MCP-Protocol-Version: 2026-07-28`, `Mcp-Method`, and `Mcp-Name` headers (allowing API gateways and Kubernetes Ingress load balancers to route and authorize MCP calls without sticky sessions).
   - Also supports standard `2025-11-25` Streamable HTTP (`/mcp/http/`), SSE (`/mcp/sse`), `stdio` (`adk-memory serve-mcp`), and our ultra-lightweight REST-to-MCP bridge (`POST /v1/mcp/call`).
2. **Rich `ToolAnnotations` & `structuredContent` (`outputSchema`)**:
   - Every tool declares explicit `ToolAnnotations` (`title`, `readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) and `structured_output=True` so MCP hosts receive both human-readable `TextContent` and machine-typed `structuredContent`.
3. **Full 3-Primitive Coverage + Context-Saving `compact` Search Mode**:
   - **27 Annotated MCP Tools** (`tools/list`, `tools/call`), configurable via `ADK_MCP_TOOL_PROFILE=full|data_plane|compact` (`tool_profile="compact"` exposes only 4 tools—`hydrate_agent_prompt`, `commit_episode`, `search_memory_tools`, and RBAC/scope-guarded `execute_memory_tool`—reducing MCP tool-schema prompt tokens by **`83.24%`**, from `~7,420` tokens down to `~1,244` tokens).
   - **5 Live MCP Resources & URI Templates** (`resources/list`, `resources/templates/list`, `resources/read`)
   - **2 MCP Workflow Prompts** (`prompts/list`, `prompts/get`)

---

### 4.1 All 27 MCP Tools & Their `ToolAnnotations`

| Tool Name | Title | `readOnlyHint` | `destructiveHint` | `idempotentHint` | Key Arguments | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `recall_context` | 3-Tier Hybrid Memory Recall | `true` | `false` | `true` | `app_name`, `user_id`, `query`, `as_of_timestamp=None`, `max_hops=2`, `query_mode="both"`, `retrieval_strategy="harmonic_rrf"`, `max_policy_steps=3`, `decompose_query=False`, `enable_relevance_filter=False`, `hydrate_parent_segments=False` | Recalls Working Blocks + Playbooks + Weighted RRF / Iterative Frontier Policy (`retrieval_trace`) + 2-hop Bi-Temporal Graph + Episodes |
| `check_answerable` | Pre-Flight Ontology & Memory Coverage Check | `true` | `false` | `true` | `app_name`, `user_id`, `query`, `as_of_timestamp=None`, `max_hops=2` | Evaluates ontology/memory concept coverage (`ANSWERABLE`, `PARTIAL`, `UNANSWERABLE`) |
| `commit_episode` | Commit Interaction Episode | `false` | `false` | `false` | `app_name`, `user_id`, `raw_payload`, `author="agent"`, `session_id="mcp_session"`, `extraction_mode=None` | Scrubs PII, stores episode, and runs hot-path or sleep-time extraction |
| `ingest_memory` | Ingest Memory Turn | `false` | `false` | `false` | `app_name`, `user_id`, `text`, `author="user"`, `session_id="mcp_session"`, `extraction_mode=None` | Convenience alias for `commit_episode` using `text` |
| `ingest_document` | Ingest Hierarchical Document & Procedural Runbook | `false` | `false` | `false` | `app_name`, `user_id`, `content=""`, `content_base64=None`, `document_title="Document"`, `filename=""`, `register_playbooks=True` | Ingests Markdown/Text/HTML/CSV/JSON/YAML/DOCX/PPTX/XLSX/PDF into Harmonic Memories, Graph facts & Tier-3 SOP Playbooks |
| `record_decision_trace` | Record Procedural Reasoning Trace | `false` | `false` | `true` | `app_name`, `user_id`, `run_id`, `session_id`, `steps` | Writes `AgentRun -> ToolCall -> Entity` procedural graph trace |
| `register_playbook` | Register or Reinforce Procedural Playbook | `false` | `false` | `true` | `app_name`, `user_id`, `trigger_intent`, `workflow_steps`, `resolution_summary`, `share_in_domain=True` | Codifies or increments `success_count` on a Tier-3 SOP Playbook |
| `register_domain_pack` | Register Layer-1 Federated Domain Pack | `false` | `false` | `true` | `pack_id`, `classes=None`, `relations=None`, `sql_ddl=None`, `ossie_yaml=None`, `review_with_steward=True` | Registers a Layer-1 Domain Pack from JSON, SQL DDL, or Apache Ossie YAML |
| `induce_domain_pack` | Cold-Start Autonomous Domain Pack Induction | `false` | `false` | `true` | `domain_name`, `transcripts=None`, `app_name=None`, `min_support_count=1`, `min_confidence=0.70`, `auto_register=True` | Induces & registers a Layer-1 Domain Pack from raw transcripts or stored app episodes |
| `certify_domain_pack` | Certify Layer-1 Domain Pack | `false` | `false` | `true` | `pack_id`, `certified_by="domain_steward"` | Marks a Domain Pack as steward-certified (`certified=True`) in the audit log |
| `register_app_manifest` | Register Agent App Governance Manifest | `false` | `false` | `true` | `tenant_id`, `app_name`, `governance_tier="DOMAIN_SHARED"`, `subscribed_domain_packs=None` | Onboards an agent app and compiles its `CompiledTBox` |
| `evolve_app_ontology` | Evolve App Ontology from Overflow | `false` | `false` | `true` | `app_name`, `min_confidence_to_promote=0.75`, `min_support_count=1` | Canonicalizes & promotes overflow candidates meeting confidence and support thresholds |
| `run_memory_maintenance` | Run Sleep-Time Memory Maintenance | `false` | `false` | `true` | `min_episodes_to_compact=4`, `min_overflow_confidence=0.55` | Runs batch extraction, session compaction, pruning & dossier synthesis |
| `inspect_platform_governance` | Inspect Platform & App Governance | `true` | `false` | `true` | `app_name=None` | Returns circuit breaker state, Domain Packs, audit count & app TBox |
| `purge_user_lineage` | GDPR Right-to-be-Forgotten Lineage Purge | `false` | **`true`** | `true` | `app_name`, `user_id` | Cascading deletion across Episodic, Harmonic Cues, Seed, Graph, Working Blocks & Revisions (`destructiveHint=true`) |
| `edit_working_memory_block` | Edit Core Working Memory Block (Letta-style) | `false` | `false` | `true` | `app_name`, `user_id`, `label`, `content`, `operation="replace"`, `limit_chars=2000` | Creates, replaces, or appends to a pinned Core Working Memory Block injected at recall |
| `list_user_memories` | List User Episodic & Cognitive Memories | `true` | `false` | `true` | `app_name`, `user_id`, `include_expired=False`, `limit=50` | Lists stored episodic items including `primary_abstraction`, `cue_anchors`, cognitive markers & TTL |
| `get_memory_revisions` | Get Immutable Memory Revisions Audit Trail | `true` | `false` | `true` | `app_name=None`, `user_id=None`, `limit=100` | Returns tenant-scoped immutable `ADD`/`UPDATE`/`RESOLVE`/`EXPIRE`/`DELETE`/`MANUAL_EDIT`/`GRAPH_FACT_INVALIDATE` revision log |
| `trigger_auto_dream` | Trigger 7-Stage Auto-Dreaming Consolidation Cycle | `false` | `false` | `true` | `app_name=None`, `wait=True` | Runs or enqueues 7-stage Auto-Dreaming (including Stage-5 implicit SOP Playbook synthesis from tool traces) |
| `inspect_background_tasks` | Inspect Managed Background Tasks & Auto-Dreaming Status | `true` | `false` | `true` | `app_name=None`, `status=None`, `limit=20` | Inspects worker pool health, queue depth, last Auto-Dreaming report, and recent jobs |
| `inspect_graph_facts` | Inspect Bi-Temporal Knowledge Graph Facts | `true` | `false` | `true` | `app_name`, `user_id="inspector"`, `query=""`, `as_of_timestamp=None`, `include_historical=False` | Queries active or point-in-time structured ontology graph facts |
| `invalidate_graph_fact` | Invalidate Erroneous Active Graph Fact | `false` | **`true`** | `true` | `app_name`, `source_name`, `predicate`, `target_name`, `reason=...` | Closes `t_invalid` on an erroneous active graph edge and bumps semantic-cache watermarks (`ontology_steward`) |
| `inspect_ontology_overflow` | Inspect Bucket-2 Ontology Overflow Quarantine | `true` | `false` | `true` | `app_name` | Lists quarantined novel candidate classes and predicates awaiting promotion |
| `hydrate_agent_prompt` | Single-Call 5-Layer Token-Budgeted Prompt Hydration | `true` | `false` | `true` | `app_name`, `user_id`, `query`, `session_id=None`, `max_tokens=2000` | Packs Working Blocks + Playbooks + Graph + Recency Episodes + Rolling Session under `max_tokens` |
| `classify_intent_and_cache` | Classify Intent Route, Playbook & Fact-Aware Semantic Cache | `true` | `false` | `true` | `app_name`, `user_id`, `query`, `check_cache=True` | Sub-10ms classification returning `SERVE_CACHE`, `EXECUTE_PLAYBOOK`, `DELEGATE_ROUTE`, or `FULL_REASONING` |
| `search_memory_tools` | Discover MCP Memory Tools (Context-Saving Search Mode) | `true` | `false` | `true` | `query=""`, `category=None`, `limit=10` | Searches the 27-tool catalog filtered by the caller's RBAC permissions |
| `execute_memory_tool` | Execute Discovered MCP Memory Tool | `false` | `false` | `false` | `tool_name`, `arguments=None` | Dynamically invokes any discovered MCP tool with full inner-tool RBAC and tenant/app/user scope enforcement |

---

### 4.2 All 5 MCP Resources (`resources/list`, `resources/templates/list`, `resources/read`)

| Resource URI | Name | MIME Type | Description |
| :--- | :--- | :--- | :--- |
| `memory://governance/health` | `platform_governance_health` | `application/json` | Live health status, circuit-breaker state, registered Domain Packs, and audit log count |
| `memory://domains/packs` | `domain_packs_catalog` | `application/json` | Complete catalog of all registered Layer-1 Federated Domain Packs (classes & relations) |
| `memory://audit/ontology` | `ontology_audit_log` | `application/json` | Immutable provenance trail of all top-down Steward reviews and bottom-up overflow promotions |
| `memory://tasks/status` | `background_tasks_and_dream_status` | `application/json` | Live worker pool health, pending queue depth, outbox relay status, and last 7-stage Auto-Dreaming report |
| `memory://apps/{tenant_id}/{app_name}/tbox` | `app_compiled_tbox` | `application/json` | **Dynamic Resource Template**: inspects any tenant/app's compiled `CompiledTBox` and active read/write namespaces |

---

### 4.3 All 2 MCP Prompts (`prompts/list`, `prompts/get`)

| Prompt Name | Arguments | Description |
| :--- | :--- | :--- |
| `memory_grounded_assistant` | `app_name`, `user_id`, `query` | Executes 3-Tier hybrid recall (`recall_context`) and returns a ready-to-use system/user prompt pre-populated with `[MATCHED_PROCEDURAL_PLAYBOOKS]` and `[COMPOSITE_MEMORY_CONTEXT]` |
| `ontology_steward_domain_designer` | `domain_name`, `sample_transcript` | Guides an LLM Ontology Steward to synthesize a Layer-1 `DomainPackSpec` anchored under Layer 0 Upper Ontology classes and invoke `register_domain_pack` |

---

### 4.4 Protocol Examples (`2026-07-28` vs. `2025-11-25` vs. `/v1/mcp/call`)

#### Example A: Latest MCP `2026-07-28` Stateless Core over Streamable HTTP (`/mcp/http/`)
```bash
curl -X POST http://localhost:8095/mcp/http/ \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -H "MCP-Protocol-Version: 2026-07-28" \
  -H "Mcp-Method: tools/call" \
  -H "Mcp-Name: inspect_platform_governance" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {
      "name": "inspect_platform_governance",
      "arguments": { "app_name": "nordstrom_global:order_concierge" },
      "_meta": {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}
      }
    }
  }'
```

#### Example B: MCP `2025-11-25` Streamable HTTP (`tools/list`, `resources/read`, `prompts/get`)
```bash
# Read live governance health resource via MCP JSON-RPC 2.0
curl -X POST http://localhost:8095/mcp/http/ \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -H "MCP-Protocol-Version: 2025-11-25" \
  -d '{
    "jsonrpc": "2.0",
    "id": 2,
    "method": "resources/read",
    "params": { "uri": "memory://governance/health" }
  }'
```

#### Example C: Lightweight Stateless REST-to-MCP RPC (`POST /v1/mcp/call`)
Ideal for microservices, webhook workers, or non-MCP HTTP clients that want to invoke any of the 27 MCP tools with plain JSON:
```bash
curl -X POST http://localhost:8095/v1/mcp/call \
  -H "Content-Type: application/json" \
  -d '{
    "tool_name": "recall_context",
    "arguments": {
      "app_name": "nordstrom_global:order_concierge",
      "user_id": "shopper_maya_lin",
      "query": "Where is ORD-88410 shipping from?"
    }
  }'
```

---

## 5. Ready-to-Copy Client Adoption Configs

### 5.1 Claude Desktop / Cursor / Windsurf / Antigravity (`mcpServers` Config)

**Option 1: Local `stdio` Mode (Zero Infrastructure)**
```json
{
  "mcpServers": {
    "agentic-composite-memory": {
      "command": "uvx",
      "args": [
        "--from",
        "agentic-composite-memory",
        "adk-memory",
        "serve-mcp",
        "--backend",
        "memory"
      ]
    }
  }
}
```

**Option 2: Remote Kubernetes / Docker Streamable HTTP Mode**
```json
{
  "mcpServers": {
    "agentic-composite-memory-remote": {
      "type": "streamable-http",
      "url": "http://localhost:8095/mcp/http/"
    }
  }
}
```

### 5.2 Google ADK Agent (`McpToolset` or `get_adk_memory_tools`)

```python
from google.adk.agents import LlmAgent
from agentic_composite_memory import RemoteCompositeMemoryService, get_adk_memory_tools

remote_memory = RemoteCompositeMemoryService(base_url="http://localhost:8095")

agent = LlmAgent(
    name="retail_concierge",
    model="gemini-2.5-flash",
    tools=get_adk_memory_tools(
        remote_memory,
        default_app_name="nordstrom_global:order_concierge",
    ),
)
```
