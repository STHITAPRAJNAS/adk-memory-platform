# Enterprise Adoption & Step-by-Step Multi-Domain Rollout Guide

This guide provides a practical, end-to-end blueprint for **Platform Engineering**, **Domain Data Stewards**, **Security/Compliance Teams**, and **Product Agent Teams** adopting `agentic-composite-memory` as a centralized Enterprise Memory Platform across dozens of connected AI agents and business domains.

---

## 1. How the Graph Layer Works Automatically Across Any Domain

A common question from platform architects is: *"Does the platform manage the Knowledge Graph automatically for any domain—even when a new product team connects an agent for a domain we haven't modeled yet?"*

**Yes.** Every agent turn passes through a **3-Layer Stratified Ontology & Two-Bucket Governance Pipeline** so the graph never blocks new teams and never pollutes shared enterprise state:

```text
Incoming Agent Turn / Document (ADK · LangGraph · REST · MCP)
   │
   ├──► 1. PIIScrubber + SmartMemoryClassifier + Batch Cognitive Reconciliation
   │       (Redacts secrets/PII, filters chitchat, supersedes outdated user preferences)
   │
   ├──► 2. Tier-1 Dual-Fidelity Episodic + Cue-Anchor Commit (PostgreSQL pgvector / OpenSearch / Redis)
   │       (Atomic commit of raw turns, parent segments, cue anchors, revisions & graph outbox)
   │
   └──► 3. Automatic Tier-2 Bi-Temporal Ontology Graph Pipeline (Neo4j / Amazon Neptune / PostgreSQL)
           │
           ├──► Has Subscribed Layer-1 Domain Pack? (e.g., `retail_omnichannel@1.0.0`, `sre_infra@v1.2`)
           │      • Validated TBox entities & relations write directly to `domain:{tenant}:{domain}`
           │      • `EntityResolutionGuard` blocks sibling false-merges (`FC-Seattle-01` vs `FC-Seattle-02`)
           │      • Functional updates (`is_functional=True`) auto-close `t_invalid` on stale edges
           │
           └──► Brand-New / Unmodeled Domain Concepts? (Cold-Start Team or Emergent Concept)
                  • Layer-0 12-Class Upper & Cognitive Ontology (`p:Actor`, `p:Object`, `p:Event`,
                    `p:UserPreference`, `p:PolicyGuardrail`, `p:ProspectiveGoal`, etc.) anchors known primitives
                  • Novel classes/predicates are safely quarantined in `app:{tenant}:{app}` (`Bucket 2`)
                    with `[ProposedClass=...]` / `[ProposedPredicate=...]` provenance tags
                  • Human Stewards inspect `GET /v1/ontology/overflow` (or `GET /ui`) and promote recurring
                    concepts via `POST /v1/ontology/evolve` — OR bootstrap a full Domain Pack from transcripts
                    via `POST /v1/domains/packs/induce` + `POST /v1/domains/packs/certify`!
```

**Cross-Domain User Continuity Within a Tenant:**
- Structured domain facts stay isolated in `domain:{tenant}:{domain}` (so HR facts never mix with SRE topology), while **`p:UserPreference` memories automatically route to `user:{tenant}:{user_id}`** so an executive's timezone, formatting, or accessibility preference is honored across every agent in that tenant.

---

## 2. Phase-by-Phase Enterprise Rollout Playbook

### Phase 1: Select & Provision Your Storage Topology (Platform Infra Team)

Install only the modular extras matching your cloud/on-prem standards:

| Enterprise Stack | Install Command | `MEMORY_BACKEND` / Python Factory | Storage Layer Assignment |
| :--- | :--- | :--- | :--- |
| **AWS Aurora/RDS + Amazon Neptune** | `pip install "agentic-composite-memory[postgres,aws,server]"` | `MEMORY_BACKEND=postgres_neptune` (`CompositeMemoryService.from_postgres_neptune_stack`) | **Postgres (`pgvector` + RLS)**: Registry, Tier-1 Semantic/Cues, Revisions, Outbox, Playbooks *(or set `REDIS_URL` for ElastiCache)*<br>**Amazon Neptune (openCypher + IAM SigV4)**: Tier-2 Bi-Temporal Graph & Traces |
| **AWS OpenSearch + Amazon Neptune + RDS** | `pip install "agentic-composite-memory[postgres,opensearch,neptune,aws,server]"` | `MEMORY_BACKEND=opensearch_neptune` (`CompositeMemoryService.from_opensearch_neptune_stack`) | **Postgres**: Tenant Registry & Revisions<br>**OpenSearch (k-NN + BM25)**: Tier-1 Semantic/Cues & Outbox<br>**Neptune**: Tier-2 Graph |
| **Polyglot Kubernetes / Docker** | `pip install "agentic-composite-memory[postgres,neo4j,redis,server]"` | `MEMORY_BACKEND=docker` | **Postgres (`pgvector` + RLS)** + **Neo4j 5** + **Redis 7** |
| **Single-Database PostgreSQL** | `pip install "agentic-composite-memory[postgres,server]"` | `MEMORY_BACKEND=postgres_only` (`CompositeMemoryService.from_postgres_stack`) | All 3 tiers + RLS + Revisions + Playbooks on **PostgreSQL 16+** |
| **Custom Per-Layer Mix-and-Match** | Pick per-adapter extras | `ADK_REGISTRY_BACKEND`, `ADK_EPISODIC_BACKEND`, `ADK_SEMANTIC_BACKEND`, `ADK_GRAPH_BACKEND`, `ADK_PLAYBOOK_BACKEND` (`CompositeMemoryService.from_modular_adapters`) | Independently assign **Episodic** (`postgres`, `opensearch`, `redis`, `memory`), **Semantic** (`postgres`, `opensearch`, `redis`, `memory`), **Graph** (`neo4j`, `neptune`, `postgres`, `redis`, `memory`), and **Playbooks** (`redis`, `postgres`, `memory`) |

#### Bootstrap PostgreSQL Fail-Closed RLS (Run Once as Admin DDL Role)
```bash
# Creates partitioned HNSW + GIN tables, fail-closed FORCE ROW LEVEL SECURITY policies,
# and the least-privilege `platform_app_user` (NOSUPERUSER NOBYPASSRLS) runtime login:
adk-memory init-db \
  --dsn "postgresql://db_admin:<ADMIN_SECRET>@pg-prod.internal:5432/adk_memory_platform" \
  --embedding-dim 1536 \
  --tenant "acme_prod"

# On future SDK upgrades (idempotent, non-destructive):
adk-memory migrate-db --dsn "postgresql://db_admin:<ADMIN_SECRET>@pg-prod.internal:5432/adk_memory_platform"
```
> [!IMPORTANT]
> Runtime API pods must connect strictly as **`platform_app_user`** (`NOBYPASSRLS`)—never as a PostgreSQL superuser—so database-kernel Row-Level Security is enforced on every transaction.

---

### Phase 2: Configure Enterprise Authentication, RBAC & OpenAPI Security (Security Team)

`adk-memory serve-api` refuses to bind `0.0.0.0` unless authentication is enabled. Every caller resolves to an `AuthPrincipal(subject, tenant_id, roles, allowed_apps, allowed_users)` enforced inside `CompositeMemoryService`:

| RBAC Role (`MemoryRole`) | Permitted Operations | Typical Assignee |
| :--- | :--- | :--- |
| `reader` | Search memory, `check-answerable`, inspect apps, graph facts, overflow queue, playbooks, items, revisions, working blocks | Read-only audit dashboards, evaluation pipelines |
| `agent` | `reader` + ingest turns/documents, update working blocks, record traces & playbooks | Production ADK / LangGraph / MCP agent service accounts (scope with `allowed_apps`) |
| `ontology_steward` | `reader` + register/review/induce/certify Domain Packs, onboard apps, promote overflow, manually invalidate graph facts, retire playbooks | Domain architects & knowledge engineers |
| `compliance_admin` | `reader` + manual memory edit/delete (`PUT/DELETE /v1/memory/items/{id}`) and cascading GDPR `POST /v1/lineage/purge` | Privacy / DSR automation & Trust & Safety |
| `platform_admin` (`tenant_id="*"`) | All roles + cross-tenant `GET /v1/outbox/status`, `POST /v1/outbox/flush`, and `POST /v1/maintenance/run` | Central Platform SRE / CronJobs |

#### Launch the Co-Hosted REST + OpenAPI 3.1 + MCP `2026-07-28` Server
```bash
export MEMORY_BACKEND="docker"   # or "postgres_neptune", "opensearch_neptune", "postgres_only"
export POSTGRES_DSN="postgresql://platform_app_user:<APP_SECRET>@pg-prod.internal:5432/adk_memory_platform"
export NEO4J_URI="bolt://neo4j-prod.internal:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="<NEO4J_SECRET>"
export REDIS_URL="redis://redis-prod.internal:6379/0"

# Model providers ("bedrock" | "gemini" | "openai" | "ollama" | "local_st")
export ADK_EMBEDDING_PROVIDER="bedrock"
export ADK_EMBEDDING_MODEL="amazon.titan-embed-text-v2:0"
export ADK_LLM_PROVIDER="bedrock"
export ADK_LLM_MODEL="us.anthropic.claude-3-5-sonnet-20241022-v2:0"
export AWS_REGION="us-east-1"

# Security (inject from Vault / K8s Secret; >= 32-byte JWT secret)
export MEMORY_AUTH_ENABLED="true"
export MEMORY_JWT_SECRET="<32_PLUS_BYTE_SIGNING_SECRET>"

adk-memory serve-api --host 0.0.0.0 --port 8095 --enable-auto-dream --maintenance-interval-sec 300 --dream-write-threshold 12
```

Once running:
- **Interactive OpenAPI 3.1 Docs (with `BearerAuth` & `ApiKeyAuth` Authorize modal)**: `http://<host>:8095/docs` and `http://<host>:8095/redoc`
- **Machine-readable OpenAPI 3.1 JSON (for client SDK codegen)**: `http://<host>:8095/openapi.json`
- **Visual Human Steward & Governance Console**: `http://<host>:8095/ui`
- **Live Topology Verification**: `curl -H "Authorization: Bearer $TOKEN" http://<host>:8095/v1/platform/topology`

*(For Okta/Entra ID OIDC JWKS or Istio/Envoy/Kong gateway headers, pass `custom_token_verifier` or `custom_request_authenticator` to `AuthPolicyConfig`—see [README.md](../README.md#bring-your-own-auth-byoa-for-enterprise-idps--api-gateways).)*

---

### Phase 3: Seed or Auto-Induce Domain Ontologies & SOP Runbooks (Domain Stewards)

Domain stewards can onboard a business vertical in **any of 3 ways** (or skip straight to Phase 4 for zero-ontology cold start):

#### Option A: Register & Steward-Review a Domain Pack (JSON, OWL/SHACL `.ttl`, SQL DDL, or Ossie YAML)
```bash
curl -X POST http://memory.internal:8095/v1/domains/packs/review?auto_register=true \
  -H "Authorization: Bearer $STEWARD_JWT" \
  -H "Content-Type: application/json" \
  -d '{
    "pack_id": "retail_omnichannel@1.0.0",
    "domain_name": "retail_omnichannel",
    "version": "1.0.0",
    "classes": {
      "RetailCustomer": "Omnichannel shopper",
      "CustomerOrder": "E-commerce or store order",
      "FulfillmentCenter": "Regional warehouse or locker"
    },
    "relations": {
      "FULFILLED_BY": {
        "predicate": "FULFILLED_BY",
        "domain": "CustomerOrder",
        "range": "FulfillmentCenter",
        "is_functional": true,
        "description": "Active fulfillment node (rerouting auto-closes prior edge)"
      }
    }
  }'
```

#### Option B: Cold-Start Autonomous Induction from Historical Transcripts + Human Certification
```bash
# 1. Induce schema from sample tickets/chats
curl -X POST http://memory.internal:8095/v1/domains/packs/induce \
  -H "Authorization: Bearer $STEWARD_JWT" \
  -H "Content-Type: application/json" \
  -d '{
    "domain_name": "workforce_compliance",
    "version": "1.0.0",
    "min_support_count": 1,
    "auto_register": true,
    "transcripts": [
      "Employee EMP-402 completed SOC2-Security-Training and reports to Dept-CloudEng.",
      "Employee EMP-409 completed SOC2-Security-Training and reports to Dept-DataPlatform."
    ]
  }'

# 2. Human Steward reviews and certifies the induced pack
curl -X POST http://memory.internal:8095/v1/domains/packs/certify \
  -H "Authorization: Bearer $STEWARD_JWT" \
  -H "Content-Type: application/json" \
  -d '{"pack_id": "workforce_compliance@1.0.0", "certified_by": "chief_data_steward"}'
```

#### Option C: Upload Operational SOP Runbooks (`.md`, `.pdf`, `.docx`, `.xlsx`, `.html`)
```bash
curl -X POST http://memory.internal:8095/v1/memory/documents \
  -H "Authorization: Bearer $AGENT_OR_STEWARD_JWT" \
  -H "Content-Type: application/json" \
  -d '{
    "app_name": "acme_prod:sre_commander",
    "user_id": "sre_steward",
    "document_title": "Database Failover SOP",
    "filename": "db_failover_sop.md",
    "content": "# Database Failover SOP\n## Primary Region Drain\n1. Fence primary writer.\n2. Promote standby replica.\n3. Verify RLS healthcheck."
  }'
```

---

### Phase 4: Onboard Product Agent Teams Across Domains & Frameworks (Agent Teams)

#### 4.1 Register Each Agent Application (`POST /v1/apps/register`)
```bash
curl -X POST http://memory.internal:8095/v1/apps/register \
  -H "Authorization: Bearer $STEWARD_JWT" \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "acme_prod",
    "app_name": "order_concierge",
    "governance_tier": "DOMAIN_SHARED",
    "subscribed_domain_packs": ["retail_omnichannel@1.0.0"]
  }'
```
*(Teams can verify all onboarded apps in their tenant at any time via `GET /v1/apps`.)*

#### 4.2 Connect Agents (Zero DB Credentials Required in Agent Pods)

1. **Google ADK Agent — Durable `CompositeAdkSessionService` + Zero-Boilerplate `CompositeMemoryAdkPlugin` (`pip install "agentic-composite-memory[adk]"`)**:
   ```python
   from google.adk.agents import LlmAgent
   from google.adk.runners import Runner
   from agentic_composite_memory import (
       CompositeAdkSessionService,
       CompositeMemoryAdkPlugin,
       RemoteCompositeMemoryService,
       get_adk_memory_tools,
   )

   memory = RemoteCompositeMemoryService(
       base_url="http://memory.internal:8095",
       api_key=AGENT_JWT,  # scoped to tenant_id="acme_prod", allowed_apps=["order_concierge"]
   )
   # Durable multi-pod BaseSessionService with rolling working-window compaction,
   # cross-session `user:*` state, and automatic session -> 4-tier long-term consolidation!
   session_service = CompositeAdkSessionService(
       memory,
       max_verbatim_events=12,
       auto_consolidate_every_n=4,
       consolidate_in_background=True,
   )
   memory_plugin = CompositeMemoryAdkPlugin(
       memory,
       default_app_name="acme_prod:order_concierge",
       background_commit=True,
   )
   agent = LlmAgent(
       name="order_concierge",
       model="gemini-2.5-flash",
       tools=get_adk_memory_tools(memory, default_app_name="acme_prod:order_concierge"),
   )
   runner = Runner(
       app_name="acme_prod:order_concierge",
       agent=agent,
       session_service=session_service,
       memory_service=memory,
       plugins=[memory_plugin],
   )
   ```

2. **LangGraph Agent — Durable `CompositeLangGraphCheckpointer` + `pre_model_hook` / `post_model_hook` & `BaseStore` (`pip install "agentic-composite-memory[langgraph]"`)**:
   ```python
   from langgraph.prebuilt import create_react_agent
   from agentic_composite_memory import (
       CompositeLangGraphCheckpointer,
       LangGraphCompositeMemoryStore,
       RemoteCompositeMemoryService,
       create_langgraph_memory_nodes,
       create_langgraph_model_hooks,
   )

   memory = RemoteCompositeMemoryService(base_url="http://memory.internal:8095", api_key=AGENT_JWT)
   store = LangGraphCompositeMemoryStore(memory, default_app_name="acme_prod:sre_commander", background_commit=True)
   checkpointer = CompositeLangGraphCheckpointer(
       memory,
       default_app_name="acme_prod:sre_commander",
       max_verbatim_messages=12,
       consolidate_every_n_messages=6,
   )
   hooks = create_langgraph_model_hooks(memory, default_app_name="acme_prod:sre_commander", background_commit=True)

   # Native ReAct wiring: cross-pod checkpointer + 3-tier memory recall & paired ToolMessage trace commits!
   graph = create_react_agent(
       model,
       tools=sre_tools,
       store=store,
       checkpointer=checkpointer,
       pre_model_hook=hooks.pre_model_hook,
       post_model_hook=hooks.post_model_hook,
   )
   # Or use explicit StateGraph nodes (`nodes.recall_node`, `nodes.commit_node`, `nodes.dream_node`)
   nodes = create_langgraph_memory_nodes(memory, default_app_name="acme_prod:sre_commander")
   ```

3. **Polyglot / MCP `2026-07-28` Agents (TypeScript, Go, Java, Claude, Cursor)**:
   - Connect any Streamable HTTP MCP client to `http://memory.internal:8095/mcp/http/` with `Authorization: Bearer <AGENT_JWT>`, or invoke stateless JSON RPC via `POST /v1/mcp/call`.

---

### Phase 5: Human-in-the-Loop Governance & Day-2 Operations API Reference

Every operation where human judgment, steward review, incident correction, or privacy compliance is needed is exposed both in the **Visual Governance Console (`GET /ui`)** and as typed **OpenAPI 3.1 REST endpoints**:

| Human Workflow | HTTP Endpoint | Required Role | What It Does |
| :--- | :--- | :--- | :--- |
| **Inspect Storage Topology** | `GET /v1/platform/topology` | `reader` | Reports live adapters (`Registry`, `Seed`, `Graph`, `Playbook`, `Embedder`, `Extractor`), worker states, and RLS backing. |
| **List Onboarded Apps** | `GET /v1/apps` | `reader` | Lists all registered agent applications, namespaces, TBox versions, and class/relation counts in the caller's tenant. |
| **Review Quarantined Overflow (`Bucket-2`)** | `GET /v1/ontology/overflow?app_name=...` | `reader` | Shows novel `[ProposedClass]` entities and `[ProposedPredicate]` relations quarantined from cold-start or emergent agent turns, with support counts and sample facts. |
| **Promote Approved Overflow to Graph TBox** | `POST /v1/ontology/evolve` | `ontology_steward` | Promotes candidate classes/predicates meeting `min_support_count` & `min_confidence_to_promote` from `app:{tenant}:{app}` into governed `domain:{tenant}:{domain}`. |
| **Inspect Bi-Temporal Graph Facts** | `GET /v1/graph/facts?app_name=...&query=...&as_of_iso=...&include_historical=true` | `reader` | Returns structured `GraphFactReadResult` triples (`source_name`, `predicate`, `target_name`, `t_valid`, `t_invalid`, `confidence`, `source_episode_id`). |
| **Manually Invalidate a Wrong Graph Fact** | `POST /v1/graph/facts/invalidate` | `ontology_steward` | Closes `t_invalid` on an erroneous or revoked active graph edge `(source_name, predicate, target_name)` and writes an immutable `GRAPH_FACT_INVALIDATE` revision. |
| **Inspect Managed Background Tasks & Auto-Dream Status** | `GET /v1/tasks/status`, `GET /v1/tasks`, `GET /v1/tasks/{task_id}` | `reader` | Reports worker pool health, queue depth, last Auto-Dreaming report, and tenant-scoped async jobs (`platform_background_tasks`). |
| **Trigger 7-Stage Auto-Dreaming Consolidation** | `POST /v1/tasks/dream` | `agent` / `ontology_steward` | Runs (`wait=true`) or enqueues (`wait=false`) Sleep-Time extraction, outbox drain, TTL sweep, session compaction, implicit SOP Playbook synthesis from recurring tool traces, overflow consensus scan, and Layer-3 entity dossiers. |
| **Replay Failed Background Task** | `POST /v1/tasks/{task_id}/retry` | `agent` / `ontology_steward` | Re-queues a failed background task onto the managed worker pool. |
| **Curate Episodic User Memories** | `GET /v1/memory/items`<br>`PUT /v1/memory/items/{episode_id}`<br>`DELETE /v1/memory/items/{episode_id}` | `reader` (`GET`)<br>`compliance_admin` (`PUT`/`DELETE`) | Inspects, inline-edits (with automatic re-embedding), or deletes individual user memories, recording `MANUAL_EDIT` / `DELETE` revisions. |
| **Curate Procedural Playbook SOPs** | `GET /v1/playbooks?app_name=...`<br>`DELETE /v1/playbooks/{playbook_id}?app_name=...` | `reader` (`GET`)<br>`ontology_steward` (`DELETE`) | Lists active Tier-3 SOP playbooks and retires outdated procedures (logging a `PLAYBOOK_DELETE` revision). |
| **Edit Core Working Memory Blocks** | `GET /v1/memory/blocks`<br>`POST /v1/memory/blocks` | `reader` (`GET`)<br>`agent` (`POST`) | Reads, replaces, or appends pinned `[WORKING_MEMORY_BLOCKS]` context for a user/app. |
| **Audit All Revisions & Schema Changes** | `GET /v1/memory/revisions`<br>`GET /v1/audit/ontology` | `reader` | Full immutable audit trail across memory edits, graph invalidations, playbook retirements, and ontology steward promotions. |
| **Monitor, Flush & Replay Graph Outbox** | `GET /v1/outbox/status`<br>`POST /v1/outbox/flush`<br>`POST /v1/outbox/replay-dlq` | `platform_admin` (`tenant_id="*"`) | Read-only inspection of `PENDING` / `PROCESSING` / `RETRY` / `DEAD_LETTER` outbox counts, immediate relay flush, and dead-letter queue replay. |
| **Atomic Multi-Pod Session Checkpoint (CAS)** | `PUT /v1/sessions/{session_id}/checkpoint` | `agent` | Optimistic Compare-And-Swap (`expected_revision`) LangGraph/agent checkpoint persistence (returns `409 Conflict` on concurrent stale writes). |
| **Run Sleep-Time Compaction & TTL Sweep** | `POST /v1/maintenance/run` | `platform_admin` (`tenant_id="*"`) | Runs deferred ontology extraction, TTL expiration, session compaction (`[AUTO_SESSION_SUMMARY]`), and entity dossier synthesis across PostgreSQL, Redis, OpenSearch, or custom adapters. |
| **GDPR Right-to-be-Forgotten Purge** | `POST /v1/lineage/purge` | `compliance_admin` | Cascade-deletes a user's episodes, >1,000-doc paginated OpenSearch records, cue anchors, semantic seeds, pending outbox entries, bi-temporal graph edges, reasoning traces, background tasks, working blocks, sessions, semantic cache, and PII-bearing revisions—recording one PII-free hashed `GDPR_PURGE` compliance tombstone. |

---

## 3. Extending the Platform: Pluggable DB, Auth, IAM & DLP Adapter Pattern

Every external dependency in `agentic-composite-memory` sits behind a `@runtime_checkable` Hexagonal Port (`ports.py`) and is resolved dynamically through **`ADAPTER_REGISTRY`** (`PlatformAdapterRegistry` in `adapter_registry.py`). Platform teams can extend the platform to custom databases (e.g., Qdrant, MongoDB, Memgraph, Spanner, AlloyDB), custom enterprise IdPs (SAML, SPIFFE/SPIRE, Envoy mTLS, Google IAP), cloud IAM credential providers, or custom DLP engines (Microsoft Presidio, Google Cloud DLP) **with zero edits to core SDK files**.

### 3.1 Programmatic Registration (`ADAPTER_REGISTRY`)

```python
from agentic_composite_memory import (
    ADAPTER_REGISTRY,
    AuthPrincipal,
    JwksOidcTokenVerifier,
    MemoryRole,
    hash_api_key,
)

# 1. Register a custom Graph, Episodic, Semantic, Playbook, Registry, or Session DB adapter
ADAPTER_REGISTRY.register_graph_adapter(
    "memgraph",
    lambda env: MyMemgraphAdapter(uri=env["MEMGRAPH_URI"]),
)

# 2. Register a custom Bearer Token Verifier (or use built-in OIDC/JWKS: MEMORY_OIDC_ISSUER / MEMORY_OIDC_JWKS_URL)
async def verify_spiffe_svid(token: str) -> AuthPrincipal | None:
    claims = validate_spiffe_jwt_svid(token)
    return AuthPrincipal(subject=claims["sub"], tenant_id=claims["tenant"], roles=[MemoryRole.AGENT])

ADAPTER_REGISTRY.register_auth_verifier("spiffe", lambda _env: verify_spiffe_svid)

# 3. Register a custom Enterprise DLP Scrubber (e.g. Microsoft Presidio)
ADAPTER_REGISTRY.register_dlp_scrubber(
    "presidio",
    lambda _env: lambda text: presidio_anonymizer.anonymize(text),
)
```

Once registered, select your custom adapters via environment variables or CLI flags:
```bash
export ADK_GRAPH_BACKEND="memgraph"
export MEMORY_AUTH_VERIFIER="spiffe"
export MEMORY_DLP_PROVIDER="presidio"
adk-memory serve-api --host 0.0.0.0 --port 8095 --graph-backend memgraph
```

### 3.2 Zero-Code Python Packaging Plugin Discovery (`entry-points`)

Distribute internal org adapters as a separate wheel (`my-org-memory-adapters`) and declare an entry point in its `pyproject.toml`:

```toml
[project.entry-points."agentic_composite_memory.adapters"]
my_org = "my_org_memory_adapters:register_adapters"
```

```python
# my_org_memory_adapters/__init__.py
from agentic_composite_memory import PlatformAdapterRegistry

def register_adapters(registry: PlatformAdapterRegistry) -> None:
    registry.register_episodic_adapter("qdrant", build_qdrant_episodic_adapter)
    registry.register_request_authenticator("envoy_mtls", build_envoy_mtls_authenticator)
    registry.register_dlp_scrubber("corp_dlp", build_corp_dlp_scrubber)
```

`ADAPTER_REGISTRY` automatically discovers and loads all `agentic_composite_memory.adapters` entry points at startup.

### 3.3 Built-In OIDC/JWKS (`RS256` / `ES256`), `sha256:` Hashed API Keys & Kubernetes Deployment

- **OIDC / JWKS (`Okta`, `Microsoft Entra ID`, `Auth0`, `Keycloak`)**: Set `MEMORY_OIDC_ISSUER` (auto-discovers `.well-known/openid-configuration` -> `jwks_uri` with TTL caching & single-flight `kid`-miss rotation) or `MEMORY_OIDC_JWKS_URL`, plus `MEMORY_OIDC_AUDIENCE`, `MEMORY_OIDC_TENANT_CLAIM`, `MEMORY_OIDC_ROLES_CLAIM`, and optional `MEMORY_REVOKED_JTIS`.
- **Constant-Time `sha256:` Hashed API Keys**: Generate pre-hashed keys via `hash_api_key(raw_secret)` (`"sha256:<64-hex>"`) for `MEMORY_API_KEYS_JSON` so raw secrets are never stored in config maps or environment dumps.
- **Production Container & Kubernetes Manifests**: Build the hardened non-root (`UID 10001`) image from [`Dockerfile`](../Dockerfile) and deploy with [`deploy/kubernetes/`](../deploy/kubernetes/README.md) (`Namespace`, `ConfigMap`, `Secret` template, advisory-locked `Migration Job`, 3-replica `Deployment` with `/healthz` + `/readyz` & `readOnlyRootFilesystem: true`, `Service`, `HPA`, `PDB`, and `NetworkPolicy`).
