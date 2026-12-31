# Agentic Composite Memory (`agentic-composite-memory`)

A lightweight-first, **Dual-Fidelity Conversational & Composite Memory SDK** for Python AI agents—built around **measured retrieval quality/cost tradeoffs** and **atomic write consistency**, with modular opt-in adapters for **PostgreSQL (`pgvector` + RLS)**, **Redis**, **Neo4j**, **Google ADK**, **LangGraph**, **FastAPI**, and **Model Context Protocol (MCP)**.

[![PyPI version](https://img.shields.io/pypi/v/agentic-composite-memory.svg)](https://pypi.org/project/agentic-composite-memory/)
[![Python Versions](https://img.shields.io/pypi/pyversions/agentic-composite-memory.svg)](https://pypi.org/project/agentic-composite-memory/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

> **Core Center of Gravity — Why Teams Adopt `agentic-composite-memory` (`v1.0.0` Production/Stable):**
> 1. **Dual-Fidelity Retrieval + Zero-Query-LLM GRPO Policy + ACT-R Cognitive Activation (`harmonic*.py`, `grpo_policy.py`, `act_r.py`):** Indexes verbatim conversational segments alongside atomic cue-anchored facts, resolves 2–3 hop chronological bridges and adaptive parent-segment hydration (`max_hydration_tokens="auto"`) with **`0` query-time LLM calls** (`16×–18×` faster retrieval than prompted-LLM memory policies), models human-like **Petrov (2006) bounded-`O(1)` ACT-R power-law rehearsal activation & Auto-Dreaming core memory promotion** (`decay_mode="act_r"`), supports additive `preset` modes (`fast`, `balanced`, `deep_multihop`), and bounds prompt tokens via submodular selection.
> 2. **Fail-Closed 17-Table Multi-Tenant Durability, OIDC/JWKS & Multi-Pod Session CAS (`postgres_pgvector.py`, `security.py`):** Enforces database-kernel PostgreSQL Row-Level Security (`NOBYPASSRLS`, `FORCE ROW LEVEL SECURITY`) across all tenant-scoped data-plane, control-plane, session, and outbox tables (17 PostgreSQL tables documented column-by-column in [`docs/data_dictionary_and_schema_reference.md`](./docs/data_dictionary_and_schema_reference.md)), fenced multi-pod outbox leases + DLQ replay (`POST /v1/outbox/replay-dlq`), OIDC/JWKS `RS256`/`ES256` + hashed API keys + 27-tool MCP RBAC, Luhn-aware DLP + cascading GDPR tombstones, and 50-pod linearizable session CAS (`409` `StaleSessionRevisionError`) across Google ADK, LangGraph, and remote HTTP pods.
> 3. **Pluggable `ADAPTER_REGISTRY` & Opt-In Modular Layers (`adapter_registry.py`, `deploy/kubernetes/`):** Base install is **only `pydantic` + `httpx`** (`Typing :: Typed` / PEP 561 `py.typed`). Extend any database, OIDC/SPIFFE auth verifier, cloud DB IAM provider, or DLP scrubber via `ADAPTER_REGISTRY` / Python `entry_points`, and deploy centrally with the bundled non-root `--read-only` `Dockerfile` and Kubernetes (`HPA` / `PDB` / `NetworkPolicy` / pre-upgrade migration `Job`) manifests.

---

## Documentation Hub (`docs/`)

- **[Documentation Index](./docs/README.md)** · **[Runnable Examples & Learning Path (`examples/`)](./examples/README.md)**
- **[Enterprise Adoption & Step-by-Step Multi-Domain Rollout Guide (Infra, BYOA/RBAC, Auto-Graph & Human Steward APIs)](./docs/enterprise_adoption_and_rollout_guide.md)**
- **[Domain Pack Authoring & Ontology Engineering Guide (6 Creation Methods + Retail & Payment Processing Blueprints)](./docs/domain_pack_authoring_guide.md)**
- **[Enterprise Best Practices & Production Go-Live Guide](./docs/best_practices_guide.md)**
- **[Architecture, 3-Layer Ontology & 3-Tier Context Graph Guide](./docs/architecture_and_ontology_guide.md)**
- **[Real-World Usage, Retail/SRE Domain Suites & The 3 Agent Consumption Patterns (SDK, FastAPI, MCP)](./docs/real_world_usage_and_recipes.md)**
- **[FastAPI REST, MCP Protocol (`2026-07-28` / `2025-11-25`) & CLI Reference](./docs/api_and_mcp_reference.md)**
- **[Local Setup, Docker Stack & PyPI Testing Guide](./docs/local_setup_and_testing.md)**
- **[Open-Source Competitor Benchmark: `agentic-composite-memory` vs. Microsoft Memora vs. Zep Graphiti vs. Mem0 vs. LangMem](./docs/benchmarks_competitors.md)**
- **[Enterprise Platform-as-a-Service & Multi-ADK-Agent Cross-Agent Memory Benchmark (HTTP Service + 5 ADK Agent Apps + 20-Probe Zero-Leakage Audit)](./docs/benchmarks_multi_agent_platform.md)**
- **[LoCoMo Public Benchmark: Flat RAG vs. Dual-Fidelity RRF vs. Iterative & PyTorch GRPO Policy](./docs/benchmarks_locomo.md)**
- **[LongMemEval-S Unmodified Public Benchmark (~122K-Token Multi-Session Haystacks)](./docs/benchmarks_longmemeval.md)**
- **[Enterprise Data Dictionary & Multi-Store Schema Reference (All 17 PostgreSQL Tables, Columns, JSONB Sub-Schemas, Neo4j/Neptune, OpenSearch & Redis)](./docs/data_dictionary_and_schema_reference.md)**
- **[PostgreSQL RLS + `pgvector` HNSW Partitioned DDL & Versioned Migrations](./docs/sql/README.md)** ([`src/agentic_memory_sdk/sql/migrations/`](./src/agentic_memory_sdk/sql/migrations/))

---

## Installation (Lightweight Core + Modular Extras)

The base package installs **only `pydantic` and `httpx`** so you can prototype dual-fidelity retrieval, iterative frontier expansion, and atomic in-memory reconciliation with zero database or web-framework bloat, then opt into production backends and agent frameworks via extras:

```bash
# Minimal core SDK (pydantic + httpx only)
pip install agentic-composite-memory

# Production storage backends (pick only what your stack uses)
pip install "agentic-composite-memory[postgres]"             # PostgreSQL + pgvector + RLS (asyncpg)
pip install "agentic-composite-memory[postgres,neo4j,redis]" # Multi-backend 3-tier stack

# Co-hosted FastAPI REST + MCP Server + Visual Governance UI
pip install "agentic-composite-memory[server]"               # or [mcp] for standalone stdio MCP

# Agent framework, RL policy & cloud integrations
pip install "agentic-composite-memory[adk]"                  # Google ADK + A2A
pip install "agentic-composite-memory[langgraph]"            # LangGraph BaseStore + StateGraph nodes
pip install "agentic-composite-memory[rl]"                   # PyTorch GRPO neural retrieval policy & trainer
pip install "agentic-composite-memory[aws,gcp,azure,ontology]"

# Everything included
pip install "agentic-composite-memory[all]"
```

Both import names are supported out of the box:
```python
from agentic_composite_memory import CompositeMemoryService, RemoteCompositeMemoryService
# or
from agentic_memory_sdk import CompositeMemoryService, RemoteCompositeMemoryService
```

---

## 60-Second Quickstart (Zero Infrastructure Required)

Run dual-fidelity cue-anchored memory, multi-hop bridge retrieval (`iterative_policy`), PII scrubbing, and single-call 5-layer prompt hydration locally in seconds using only the base install (`pydantic` + `httpx`), then swap one line for PostgreSQL (`pgvector` + RLS) or local Ollama (`qwen3:8b` + `nomic-embed-text`) — full runnable script in [`examples/01_minimal_quickstart.py`](./examples/01_minimal_quickstart.py):

```python
import asyncio
from agentic_composite_memory import (
    CompositeMemoryService, DeterministicHashEmbeddingAdapter,
    Event, InMemoryUnifiedAdapter, RuleBasedMockExtractorAdapter, types,
)

def turn(text: str, author: str = "user") -> Event:
    return Event(author=author, content=types.Content(role=author, parts=[types.Part.from_text(text=text)]))

async def main() -> None:
    store = InMemoryUnifiedAdapter()
    # In production: CompositeMemoryService.from_postgres_stack(dsn="postgresql://...", ...)
    memory = CompositeMemoryService(
        registry_adapter=store, seed_store_adapter=store, graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=128),  # or OllamaEmbeddingAdapter()
        extractor_adapter=RuleBasedMockExtractorAdapter(),             # or OllamaOntologyExtractorAdapter()
    )

    await memory.add_events_to_memory(
        app_name="retail:concierge", user_id="maya", session_id="s1",
        events=[
            turn("Order ORD-88410 ships from FC-Seattle-01."),
            turn("FC-Seattle-01 clears cold-chain freight via Kuehne-Nagel-01."),
            turn("I prefer UPS Next Day Air delivery."),
        ],
    )

    # Zero-LLM multi-hop bridge recall (`ORD-88410 -> FC-Seattle-01 -> Kuehne-Nagel-01`)
    recalled, trace = await memory.search_memory_with_trace(
        app_name="retail:concierge", user_id="maya",
        query="Which customs broker handles ORD-88410 and what shipping speed do I prefer?",
        retrieval_strategy="iterative_policy",
    )
    hydrated = await memory.hydrate_session_prompt(
        app_name="retail:concierge", user_id="maya",
        query="Summarize ORD-88410 routing and delivery preferences.", max_tokens=900,
    )
    print(
        f"Recalled {len(recalled.memories)} blocks ({[s.action for s in trace]}) | "
        f"Prompt tokens: {hydrated.estimated_tokens} (layers={hydrated.layers_included})"
    )

asyncio.run(main())
```

> **Next Starter Scripts:** Run [`examples/01_minimal_quickstart.py`](./examples/01_minimal_quickstart.py) and [`examples/02_adk_and_langgraph_v07.py`](./examples/02_adk_and_langgraph_v07.py), or browse the **[Progressive Examples Guide](./examples/README.md)**.

---

## Why `agentic-composite-memory`?

```text
+-----------------------------------------------------------------------------------+
| LAYER 0: PLATFORM UPPER ONTOLOGY & COGNITIVE MEMORY TAXONOMY (Zero-Config)        |
|   World Classes:     p:Actor, p:Object, p:Event, p:Concept, p:SpatialLocation,    |
|                      p:QuantitativeMetric                                         |
|   Cognitive Classes: p:UserPreference, p:PolicyGuardrail, p:WorkingHypothesis,    |
|                      p:EpisodicLesson, p:ProspectiveGoal, p:CandidateConcept      |
+-----------------------------------------+-----------------------------------------+
                                          | rdfs:subClassOf / Extends
          +-------------------------------+-------------------------------+
          v                                                               v
+-----------------------------------------+     +-----------------------------------+
| LAYER 1: FEDERATED DOMAIN PACKS         |     | LAYER 2: APP-LOCAL EXTENSIONS     |
| (Plug-and-Play Shared Business TBoxes)  |     | (Self-Service / Emergent Schema)  |
|   - retail_omnichannel@1.0.0 (.json/.ttl)|    |   - Quarantined overflow in       |
|   - sre_infra@v1.2 (JSON / YAML)        |     |     `app:{tenant}:{app}`          |
|   - customer_crm@v2.0 (Pydantic)        |     |   - Auto-evolution to Domain TBox |
+-----------------------------------------+     +-----------------------------------+
```

1. **3-Layer Domain-Agnostic & Cognitive Ontology**:
   - **Layer 0 (12-Class Platform Upper Ontology & Cognitive Memory Taxonomy)**: Built-in meta-graph combining core world classes (`p:Actor`, `p:Object`, `p:Event`, `p:Concept`, `p:SpatialLocation`, `p:QuantitativeMetric`) with 6 cognitive memory primitives—**`p:UserPreference`** (auto-routed to `user:{tenant}:{user_id}`), **`p:PolicyGuardrail`** (compaction-immune safety/compliance boundaries with `+0.35` salience priority), **`p:WorkingHypothesis`** (epistemic collapse protection—unconfirmed hypotheses never invalidate confirmed functional facts), **`p:EpisodicLesson`** (Reflexion/experiential user corrections & postmortems), **`p:ProspectiveGoal`** (active follow-ups & SLAs), and **`p:CandidateConcept`** (Bucket-2 quarantine).
   - **Layer 1 (Federated Domain Packs)**: Register domain ontologies for **Retail & Supply Chain**, **SRE & Cloud Ops**, **Healthcare**, **FinOps**, or **Customer CRM** via **JSON/YAML**, **Python Pydantic models**, or **W3C OWL/SHACL Turtle (`.ttl`)** files using `DomainPackLoader`.
   - **Layer 2 (Two-Bucket Runtime Governance & Auto-Evolution)**: `TBoxRuntimeValidator` routes validated facts to `domain:{tenant}:{domain}` and quarantines novel/low-confidence extractions in `app:{tenant}:{app}`, with automated promotion via `evolve_app_ontology_from_overflow()`.

2. **3-Tier Context Graph + Procedural Playbooks**:
   - **Tier 1 (Harmonic Episodic & Seed Store)**: Decouples episodic turns into an embedded **Primary Abstraction** (6–10 word canonical index), embedded many-to-many **Cue Anchors** (`harmonic_cue_anchors`), and a lossless unindexed **Memory Value** (`content_text`), fused via Weighted Reciprocal Rank Fusion (`pgvector` HNSW + Cue Anchor dereferencing + BM25 GIN) with pinned cross-app user preferences (`user:{tenant}:{user_id}`) and `PIIScrubber`.
   - **Tier 2 (Bi-Temporal Semantic Knowledge Graph)**: Multi-hop reasoning (`max_hops=2`), automatic functional edge invalidation (`t_valid`, `t_invalid`), point-in-time historical queries (`as_of_iso`), and `EntityResolutionGuard` (preventing false merges of numbered/regional siblings like `FC-Seattle-01` vs `FC-Seattle-02`).
   - **Tier 3 (Procedural Reasoning Traces & Playbooks)**: Records agent tool-call trajectories and caches high-reward reusable workflows (`[MATCHED_PROCEDURAL_PLAYBOOKS]`).

3. **Hot-Path vs. Sleep-Time Batch Extraction (`ExtractionMode`)**:
   - `ExtractionMode.HOT`: Immediate LLM/rule ontology extraction on every turn.
   - `ExtractionMode.SLEEP_TIME`: Sub-10ms raw episodic write on the hot path, with background batch ontology extraction, session compaction (`[AUTO_SESSION_SUMMARY]`), and Layer-3 Entity Dossier synthesis (`[Dossier: ...]`) during `run_memory_maintenance()`.

4. **Independent Per-Port or Readymade Stack Database Adapters + Cloud Auth**:
   - Run **100% on PostgreSQL** (`CompositeMemoryService.from_postgres_stack` / `MEMORY_BACKEND=postgres_only`), **100% on Redis** (`CompositeMemoryService.from_redis_stack` / `MEMORY_BACKEND=redis_only`), **PostgreSQL + `pgvector` + Amazon Neptune** (`CompositeMemoryService.from_postgres_neptune_stack` / `MEMORY_BACKEND=postgres_neptune`), **PostgreSQL + Amazon OpenSearch + Amazon Neptune** (`CompositeMemoryService.from_opensearch_neptune_stack` / `MEMORY_BACKEND=opensearch_neptune`), or **Mix-and-Match** per port (`ADK_REGISTRY_BACKEND`, `ADK_SEED_BACKEND=postgres|opensearch|redis|memory`, `ADK_GRAPH_BACKEND=neo4j|neptune|postgres|redis|memory`, `ADK_PLAYBOOK_BACKEND`).
   - Built-in **Enterprise Cloud DB Auth** (`AwsIamDatabaseAuthProvider` for RDS/Aurora/Neptune/OpenSearch/ElastiCache + STS `AssumeRole`, `GcpCloudSqlIamAuthProvider`, `AzureEntraDatabaseAuthProvider`, `VaultOrSecretManagerAuthProvider`, and `EnterpriseTlsConfig` mTLS).

5. **Multi-Provider LLM & Embedding Adapters**:
   - Google **Gemini**, **Amazon Bedrock** (Converse API + Titan/Cohere Embeddings), **OpenAI / Azure OpenAI / vLLM**, **Ollama**, and local **SentenceTransformers**.

6. **100% Data-Plane + Control-Plane Parity Across SDK, FastAPI & MCP (`2026-07-28` / `2025-11-25`)**:
   - `adk-memory serve-api` co-hosts REST (`/v1/...`), the latest **MCP `2026-07-28` Stateless Request/Response Core & `2025-11-25` Streamable HTTP** (`/mcp/http/`, `/mcp/sse`, `/v1/mcp/tools`, `/v1/mcp/call`) with **27 Annotated Tools** (plus a context-saving **`ADK_MCP_TOOL_PROFILE=compact` Search Mode** exposing 4 lightweight discovery/execution tools that cut MCP schema prompt tokens by **`83.24%`**), **5 Live Resources**, and **2 Workflow Prompts**, plus a bundled **Visual Memory & Ontology Governance Console UI (`GET /ui`)**.
   - **Native Two-Tier Active Session + Long-Term Memory Management (`CompositeAdkSessionService` & `CompositeLangGraphCheckpointer`)**: Drop-in Google ADK `BaseSessionService` and LangGraph `BaseCheckpointSaver` backed by PostgreSQL (`FORCE ROW LEVEL SECURITY` + `SELECT ... FOR UPDATE`), Redis (native TTL + atomic Lua `EVAL` CAS), or In-Memory—with **optimistic-CAS multi-pod revision locking (`ManagedSessionRecord.revision`, `StaleSessionRevisionError` verified under 50-pod parallel stress)**, rolling working-window compaction, cross-session `user:*` state, and CAS-claimed zero-duplicate session-to-long-term memory consolidation.
   - **Fact-Aware Semantic Cache, Intent Router & Single-Call Prompt Hydration (`FactAwareSemanticCache`, `SemanticIntentRouter`, `POST /v1/memory/prompt`)**: Sub-10ms intent/playbook routing and neural semantic Q&A caching (`116x` speedup on live Ollama `qwen3:8b`) tagged with bi-temporal entity & user-revision watermarks so cached answers auto-invalidate (`0%` stale answers) whenever graph facts or episodes mutate, plus single-call 5-layer token-budgeted prompt hydration.

7. **Enterprise Governance, BYOA Security & Observability Layers (`v0.2.0`–`v0.3.0`)**:
   - **Free-Text Cognitive Reconciliation & Immutable Memory Revisions (`MemoryReconciliationEngine`, `MemoryRevisionRecord`)**: Reconciles non-functional preferences, goals, and lessons (`ADD / UPDATE / RESOLVE / DELETE / NOOP`), supports manual inline edit/delete (`PUT/DELETE /v1/memory/items/{id}`), and tracks immutable revisions (`GET /v1/memory/revisions`).
   - **Configurable Retention TTL & Few-Shot Custom Topics (`MemoryRetentionPolicy`, `FewShotExtractionExample`)**: Per-app TTL expiration sweeps in `run_memory_maintenance()` (or via the built-in `--enable-maintenance-worker` advisory-locked loop), exponential recency decay, and Vertex AI Memory Bank-style custom extraction topics + few-shot prompt examples.
   - **Letta-Style Self-Editable Core Working Memory Blocks (`WorkingMemoryBlock`)**: Agents or operators can `replace` or `append` pinned working blocks (`POST /v1/memory/blocks`, MCP `edit_working_memory_block`) automatically injected as `[WORKING_MEMORY_BLOCKS]`.
   - **Bring-Your-Own-Auth (BYOA), Service-Layer AuthZ, Rate Limiting & Observability (`security.py`)**: Plug in API Gateway / mTLS headers (`custom_request_authenticator`), OIDC/JWKS (`custom_token_verifier`), HS256 JWTs (`MEMORY_JWT_SECRET` `>= 32` bytes), or API keys with service-layer `AuthPrincipal` tenant/app/user enforcement, bounded + Redis-backed `ApiRateLimiter`, `adk-memory migrate-db` schema upgrades, and `GET /v1/metrics` + `GET /metrics` (Prometheus).
   - **Synthetic 6-Category Memory Evaluation Harness (`examples/locomo_longmemeval_harness.py`)**: Lightweight 6-scenario synthetic check covering LoCoMo/LongMemEval-inspired reasoning categories (single-hop, multi-hop, temporal updates, contradiction reconciliation, unanswerable abstention, TTL retention; not the official external datasets), supporting `--mode deterministic`, `--mode gemini`, `--mode openai`, and `--mode ollama`.

8. **Dual-Fidelity Cue-Anchored Memory, Atomic Write Consistency & Measured Cost/Quality Tradeoffs (`v0.4.0`+ — Core Center of Gravity)**:

   > [!TIP]
   > **Public LoCoMo Production-Backend Benchmarks ([`docs/benchmarks_locomo.md`](./docs/benchmarks_locomo.md)):** Evaluated strictly on **unseen held-out LoCoMo conversations** against live **PostgreSQL 16 (`pgvector` HNSW + FTS + `platform_app_user` RLS)** using `nomic-embed-text`, `qwen3:8b` as answerer, and an **independent `qwen2.5:14b` judge** (audited against 50-question human samples, `92.7%–94.0%` agreement):
   > - **LLM-Distilled Dual-Layer Mode (`extract_atomic_facts=True`, `hydrate_parent_segments=True`, `top-K = 15`, identical CoT prompt across all arms, held-out `conversations 2..5`, `n = 652`)**:
   >   - `flat_rag` (`top-K = 15` + CoT): **66.56%** `[62.86, 70.08]` · Token F1 `0.4371` · Verbatim Evidence Recall@15 `0.7106` · `1,043` prompt tokens · `73.6 ms`
   >   - `harmonic_rrf` (`top-K = 15` + CoT): **70.40%** `[66.78, 73.78]` (`+3.83 pp`, $p = 0.0614$) · **Token F1 `0.4488`** · **`1,010` prompt tokens (`-3.2%` fewer than `flat_rag`)** · `241.9 ms`
   >   - **`iterative_policy` (`IterativePolicyRetriever` + Parent-Segment Hydration)**: **72.55%** `[69.00, 75.83]` (**`+5.98 pp`**, 100 wins vs. 61 losses, exact McNemar **$p = 0.002635$**; **Multi-Hop `+10.85 pp`** [$p = 0.0243$], **Open-Domain `+10.00 pp`**, **Temporal `+6.84 pp`**, **Single-Hop `+3.55 pp`**) · **Strict Verbatim Evidence Recall@K `0.8436` (`+13.30 pp`, 94 vs. 22 full-hit wins, $p < 10^{-11}$; `91.94%` on Single-Hop, `91.24%` on Temporal)**, at `3,759` prompt tokens (`3.60×`) and `749.1 ms` SQL latency.
   > - **Zero-LLM Fast-Path Mode (`0` LLM calls at ingest or retrieval, `top-K = 10`, all 8 held-out `conversations 2..9`, `n = 1,307`)**:
   >   - `flat_rag` **58.68%** (F1 `0.4252`, Recall `0.6384`) $\rightarrow$ `harmonic_rrf` **60.67%** (`+1.99 pp`, $p = 0.0563$) $\rightarrow$ **`iterative_policy` 63.96%** (**`+5.28 pp`**, 146 wins vs. 77 losses, **$p = 4 \times 10^{-6}$**, **Token F1 `0.4582`**, **Evidence Recall `0.7224` [`+8.40 pp`, $p < 10^{-17}$]**) at `1,557` prompt tokens (`2.14×`) and `445.4 ms` SQL retrieval latency.
   > - **PyTorch `grpo_policy` + Concept Consolidation + Token-Budgeted Hydration across Categories 1–5 (`include_adversarial=True`, `consolidate_concepts=True`, `max_hydration_tokens=900`, `top-K = 10`, held-out `conversation 2`, `n = 193`)**:
   >   - **`grpo_policy` (`GRPORetrievalController`, trained strictly on disjoint Conversations 0–1)** reaches **`72.54%`** (`+6.74 pp` over `flat_rag` `65.80%` [31W/18L, $p = 0.0854$], `+2.07 pp` over `iterative_policy` `70.47%` [9W/5L]), **`#1` Evidence Recall@10 `0.7396`**, and **`80.49%` Category 5 Adversarial Abstention (`+7.32 pp`)**, while cutting prompt tokens by **`-58.1%` (`3,759 -> 1,573.4` tokens)** and frontier `EXPAND` hops by **`-54.8%`** (`66.3%` learned early `STOP`).
   > - **Unmodified `LongMemEval-S` (~121,838-Token / ~50-Session Haystacks, `n = 63` stratified across all 7 capability buckets on PostgreSQL RLS, [`docs/benchmarks_longmemeval.md`](./docs/benchmarks_longmemeval.md))**: `96.5%–98.3%` context compression (`121.8K -> 2.1K–4.3K` tokens) and `94.8%–96.5%` Session Recall@10; `harmonic_rrf` lifts `temporal-reasoning` by **`+22.22 pp`** (`77.78%` vs. `55.56%`), zero-shot `grpo_policy` cuts prompt tokens by **`-28.6%`** vs. `iterative_policy` (and beats `iterative_policy` by **`+14.29 pp`, $p = 0.0490$** under tight `2,050`-token prompt windows), while single-pass `flat_rag` leads overall Zero-LLM raw-turn accuracy (`73.02%` vs. `71.43%` `harmonic_rrf` / `68.25%` `grpo_policy`, non-significant $p = 0.45–1.00$) on long single-session ShareGPT essays.
   > - **Head-to-Head Open-Source Competitor Shootout (`agentic-composite-memory==0.7.0` vs. `microsoft/Memora@dec3f8f2444e` vs. `graphiti-core==1.0.1` [Zep] vs. `mem0ai==2.2.1` vs. `langmem==0.0.30` on identical Docker DBs + `nomic-embed-text` + `qwen3:8b` + independent `qwen2.5:14b` judge, [`docs/benchmarks_competitors.md`](./docs/benchmarks_competitors.md))**:
   >   - **Held-Out LoCoMo Categories 1–5 (`n = 193`, including Adversarial Abstention)**: At conversational hydration budget (`max_hydration_tokens=900`), **`acm_grpo_dual` (`74.09%`) ranks `#1` across all 7 systems**—outperforming **`microsoft/Memora` Prompted Policy (`69.95%`) by `+4.14 pp`** (`+12.91 pp` Multi-Hop, `+11.11 pp` Temporal) with **`0` vs. `2.18` query-time LLM calls (`3.84×` faster retrieval)** and **`7.05×` fewer ingest LLM calls (`143` vs. `1,008`)**, and statistically significantly beating **Zep Graphiti (`63.21%`, `+10.88 pp`, $p = 0.0139$)**, **Flat RAG (`65.80%`, `+8.29 pp`, $p = 0.0402$)**, **Mem0 v2 (`48.19%`, `+25.90 pp`, $p < 10^{-8}$)**, and **LangMem (`24.87%`, `+49.22 pp`, $p < 10^{-16}$)**. Under generous `top-K = 15` (`12,800` chars), **`acm_zero_llm` jumps to `72.54%` (`#1` Token F1 `0.5275`, `#1` Single-Hop `84.88%`, Multi-Hop `+19.35 pp` $\rightarrow$ `61.29%`) in `7.5 s` with `0` LLM calls** (statistically tied $p = 0.7709$ with `microsoft/Memora`'s `74.09%` ceiling, which required `9,609.5 ms` = `9.6 s`/query and `1,484` LLM calls; short-turn `2,800`-token over-hydration sensitivity `68.91%` reported symmetrically).
   >   - **Unmodified `MemoryAgentBench` `Conflict_Resolution` & Forgetting-Aware `FAMA` (`n = 100`, `455` counterfactual updates across `19` sessions)**: Under generous `top-K = 15`, **`acm_grpo_dual` (`87.00%` Judge Acc. / `87.00%` Official Substring EM / `0.8683` F1 / `92.73%` `#1` Overwritten `FAMA` / `5.45%` `#1` lowest stale leakage / `70.00%` `#1` Multi-Hop Conflict / `100%` Retention Control) ranks `#1` across all 7 systems and statistically significantly ($p < 0.05$) beats EVERY competitor and `flat_rag`**—**`+9.00 pp` over `microsoft/Memora` (`78.00%`, $p = 0.0490$, `+16.67 pp` Multi-Hop `70.00%` vs. `53.33%`, `0` vs. `1.06` query LLM calls, `9.01×` faster retrieval, `2.41×` fewer tokens)**, **`+9.00 pp` over `flat_rag` (`78.00%`, $p = 0.0225$)**, **`+11.00 pp` over `Mem0 v2` (`76.00%`, $p = 0.0074$)**, **`+15.00 pp` over `Zep Graphiti` (`72.00%`, $p = 0.0015$)**, and **`+86.00 pp` over `LangMem` (`1.00%`, $p < 10^{-16}$)**—while **`acm_zero_llm` (`81.00%` Judge Acc. / `82.00%` EM / `63.33%` Multi-Hop) ranks `#2` overall in `4.4 s` with `0` LLM calls** (`94.55%` `#1` Overwritten `FAMA` at `top-K = 10`).
   >   - **Unmodified `LongMemEval` (`n = 21` across all 7 official capabilities) & 6-Axis Enterprise Scorecard**: Under generous `2,800`-token parent hydration, **`acm_grpo_dual` ranks `#1` at `85.71%` (`#1` Token F1 `0.3612`, `100.00%` on 5 of 7 buckets, `0` losses to `microsoft/Memora`, Graphiti, Mem0, or LangMem)**—beating **`microsoft/Memora` (`76.19%`, `+9.52 pp`, `4.75×` fewer write LLM calls, `0` vs. `1.14` query LLM calls)**, **`flat_rag` (`80.95%`, `+4.76 pp`)**, **`Zep Graphiti` (`47.62%`, `+38.09 pp`, $p = 0.0078$)**, **`Mem0 v2` (`47.62%`, `+38.09 pp`, $p = 0.0078$)**, and **`LangMem` (`33.33%`, `+52.38 pp`, $p = 0.0010$)**, with **`acm_zero_llm` at `71.43%` in `6.6 s` (`0` LLM calls)**—and **`agentic-composite-memory` passes `6/6` Enterprise Production & Security axes** (vs. `3/6` Graphiti and `2/6` each for `microsoft/Memora`, Mem0, and LangMem).
   > - **Atomic Single-Transaction Writes & `21.8×` Fewer Reconciliation Reads:** `add_events_to_memory` and `ingest_document` reconcile against a single-fetch per-batch working pool (`234` SQL reads vs. `5,094` across `5,094` turns, `1.26 ms`/turn) and commit episodes, reconciliation patches, cue anchors, `memory_revisions`, and outbox events inside **one ACID transaction** (`11.45 ms`/turn on HNSW-indexed PostgreSQL). Full category wins/losses & audit samples: **[docs/benchmarks_competitors.md](./docs/benchmarks_competitors.md)**, **[docs/benchmarks_locomo.md](./docs/benchmarks_locomo.md)** & **[docs/benchmarks_longmemeval.md](./docs/benchmarks_longmemeval.md)**.

   - **3-Part Dual-Fidelity Cue-Anchored Memory Across All 4 Backends (`InMemory`, `PostgreSQL + pgvector RLS`, `Redis`, `OpenSearch 2.18` with tenant pre-filtered Lucene k-NN)**: Preserves speaker-attributed turn semantics on `ep.embedding` alongside many-to-many **`cue_anchors`** (2–5 word `[Main Entity] + [Key Aspect]` hooks stored in RLS-isolated `harmonic_cue_anchors`), bidirectional session-turn adjacency links (`prev_episode_id` / `next_episode_id`), and lossless `content_text`.
   - **Multi-Channel Weighted RRF (`HarmonicWeightedRRF`, `HarmonicQueryMode`)**: Configurable `query_mode="both"` (`3.5` Primary + `0.6` Cue-to-Memory dereferencing + `0.7` IDF-weighted Okapi BM25 with `max(3*K, 24)` per-channel candidate over-retrieval and `[0, 1]` score normalization), `"primary_only"`, or `"cue_only"`.
   - **Cue-Graph Frontier Expander, Chronological Multi-Hop Bridge Resolver & PyTorch GRPO Policy (`HarmonicFrontierExpander`, `IterativePolicyRetriever`, `GRPOPolicyNetwork`, `GRPORetrievalController`, `GRPOTrainer`)**: Set `retrieval_strategy="iterative_policy"` or `retrieval_strategy="grpo_policy"` (`ADK_GRPO_CHECKPOINT_PATH`) on `search_memory()` / `search_memory_with_trace()`, `POST /v1/memory/search`, or MCP `recall_context` to run multi-step `INIT_RETRIEVE -> EXPAND | RE_QUERY | STOP` reasoning—traversing shared cue anchors and adjacent conversation turns (`EXPAND`), resolving multi-hop bridge entities (`A -> B -> C` following the latest chronologically dated anchor) and relative/pointer facts like *"ORD-99002 uses the same agency as ORD-88410"* (`RE_QUERY`) with zero query-time LLM calls, firing learned early `STOP` actions when evidence coverage is sufficient, and returning a step-by-step `retrieval_trace`.
   - **Bounded Topical Conversation Segmentation, Atomic-Fact Distillation, Concept Consolidation & Corpus-Adaptive Hydration (`TopicalConversationSegmenter`, `HarmonicAtomicFactDistiller`, `ConceptAbstractionConsolidator`, `consolidate_concepts=True`, `max_hydration_tokens="auto"`)**: Splits multi-topic chats and long essays (`max_segment_chars=3200`) into coherent parent episodes, distills pronoun-resolved and weekday/ISO-timestamp-anchored atomic factual memories, merges evolving intra-batch and cross-session atomic facts sharing the same primary concept abstraction (guarded against sibling-ID collisions), and hydrates parent segments via submodular marginal-utility-per-token selection under `max_hydration_tokens="auto"` (auto-scaling between `900` and `2,800` tokens from median parent segment length, with query-focused passage windowing so oversized multi-paragraph parents never starve).
   - **Pre-Retrieval Multi-Query Decomposition (`decompose_query=True`) & Post-Retrieval 1–3 Relevance Filter (`enable_relevance_filter=True`)**: Runs parallel Cross-Query Weighted RRF across compound questions and prunes `score == 1` off-topic noise while pinning active `p:PolicyGuardrail` safety rules.
   - **Hierarchical Multi-Format Document & Runbook Builder (`service.ingest_document`, `POST /v1/memory/documents`, MCP `ingest_document`)**: Zero-hard-dependency ingestion for Markdown, Text, HTML, CSV/TSV, JSON, YAML, Word (`.docx`), PowerPoint (`.pptx`), Excel (`.xlsx`), and PDF (`.pdf`), preserving `Document > H1 > H2` breadcrumbs in `primary_abstraction` and auto-registering numbered SOPs into Tier-3 Procedural Playbooks.

---

## The 3 Agent Consumption Patterns

### Pattern 1: Direct In-Process Python SDK (`CompositeMemoryService`)
```python
from agentic_composite_memory import (
    AwsIamDatabaseAuthProvider,
    BedrockEmbeddingAdapter,
    BedrockOntologyExtractorAdapter,
    CompositeMemoryService,
)

auth = AwsIamDatabaseAuthProvider(
    region="us-east-1",
    service="rds-db",
    db_user="memory_iam_user",
    host="mydb.cluster-xyz.us-east-1.rds.amazonaws.com",
)
service = CompositeMemoryService.from_postgres_stack(
    dsn="postgresql://mydb.cluster-xyz.us-east-1.rds.amazonaws.com:5432/memory",
    embedding_adapter=BedrockEmbeddingAdapter(region="us-east-1", target_dim=1536),
    extractor_adapter=BedrockOntologyExtractorAdapter(region="us-east-1"),
    auth_provider=auth,
)
```

### Pattern 2: Native Google ADK `BasePlugin` + Durable `BaseSessionService` (`v0.7+`)
```python
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from agentic_composite_memory import (
    CompositeAdkSessionService,
    CompositeMemoryAdkPlugin,
    RemoteCompositeMemoryService,
    get_adk_memory_tools,
)

remote_memory = RemoteCompositeMemoryService(base_url="http://memory-platform:8095")

# Durable multi-pod ADK session store with rolling window compaction & auto-consolidation
session_service = CompositeAdkSessionService(
    remote_memory, max_verbatim_events=12, auto_consolidate_every_n=4
)

# Zero-boilerplate plugin: auto-recalls before model, records tool traces, commits in background
memory_plugin = CompositeMemoryAdkPlugin(
    remote_memory,
    default_app_name="nordstrom_global:order_concierge",
    retrieval_strategy="iterative_policy",
)

agent = LlmAgent(
    name="order_concierge",
    model="gemini-2.5-flash",
    tools=get_adk_memory_tools(remote_memory, default_app_name="nordstrom_global:order_concierge"),
)

runner = Runner(
    app_name="nordstrom_global:order_concierge",
    agent=agent,
    session_service=session_service,
    memory_service=remote_memory,
    plugins=[memory_plugin],
)
```

### Pattern 3: LangGraph Checkpointer, Model Hooks, `BaseStore` & Tools (`v0.7+`)
```python
from agentic_composite_memory import (
    CompositeLangGraphCheckpointer,
    LangGraphCompositeMemoryStore,
    RemoteCompositeMemoryService,
    create_langgraph_memory_nodes,
    create_langgraph_model_hooks,
    get_langgraph_memory_tools,
)

remote_memory = RemoteCompositeMemoryService(base_url="http://memory-platform:8095")

# A) Durable JSON+base64 (zero-pickle) multi-pod Checkpointer + LangGraph BaseStore
checkpointer = CompositeLangGraphCheckpointer(
    remote_memory,
    default_app_name="nordstrom_global:order_concierge",
    default_user_id="shopper_maya_lin",
)
lg_store = LangGraphCompositeMemoryStore(
    remote_memory,
    default_app_name="nordstrom_global:order_concierge",
    default_user_id="shopper_maya_lin",
    retrieval_strategy="iterative_policy",
)

# B) Zero-boilerplate pre/post model hooks for `create_react_agent`
hooks = create_langgraph_model_hooks(
    remote_memory,
    default_app_name="nordstrom_global:order_concierge",
    default_user_id="shopper_maya_lin",
)
# graph = create_react_agent(model, tools, checkpointer=checkpointer, store=lg_store,
#                            pre_model_hook=hooks.pre_model_hook, post_model_hook=hooks.post_model_hook)

# C) Or explicit StateGraph Nodes (`recall_node`, `commit_node`, `dream_node`) & StructuredTools
nodes = create_langgraph_memory_nodes(remote_memory, default_app_name="nordstrom_global:order_concierge")
tools = get_langgraph_memory_tools(remote_memory, default_app_name="nordstrom_global:order_concierge")
```

### Pattern 4: Model Context Protocol (MCP `2026-07-28` & `2025-11-25` Server)
```bash
# Start unified FastAPI REST (/v1/*) + MCP (/mcp/http/, /mcp/sse, /v1/mcp/*) server on port 8095
# Local dev (loopback only)
adk-memory serve-api --host 127.0.0.1 --port 8095 --backend memory

# Production / public bind (pass secrets strictly via env vars, never CLI args)
MEMORY_JWT_SECRET="replace-with-32-plus-byte-random-secret" \
  adk-memory serve-api --host 0.0.0.0 --port 8095 --backend docker --enable-maintenance-worker

# Or run standalone stdio MCP server for Claude Desktop / Cursor / Windsurf
adk-memory serve-mcp --backend memory
```

### Bring-Your-Own-Auth (BYOA) for Enterprise IdPs & API Gateways
The SDK separates **Authentication (AuthN — owned by your org's IdP/gateway)** from **Authorization & Tenant Isolation (AuthZ — enforced inside `CompositeMemoryService`, MCP, and PostgreSQL RLS)**. Plug in any enterprise auth pattern and return an `AuthPrincipal`:

```python
from agentic_composite_memory import (
    AuthPolicyConfig, AuthPrincipal, MemoryRole,
    create_memory_platform_app, set_current_principal, reset_current_principal,
)

# Pattern A: API Gateway / Istio mTLS / Kong / Cloud IAP trusted headers (no Bearer token needed)
async def gateway_header_auth(headers):
    sub, tenant = headers.get("x-auth-subject"), headers.get("x-auth-tenant")
    if not (sub and tenant):
        return None
    return AuthPrincipal(subject=sub, tenant_id=tenant, roles=[MemoryRole.AGENT])

# Pattern B: Okta / Entra ID / Auth0 / Cognito OIDC JWKS token verification
async def oidc_token_verifier(token: str):
    claims = await my_jwks_verify(token)
    return AuthPrincipal(subject=claims["sub"], tenant_id=claims["tid"], roles=[MemoryRole.AGENT])

app = create_memory_platform_app(
    service,
    auth_policy=AuthPolicyConfig(
        enabled=True,
        custom_request_authenticator=gateway_header_auth,  # or custom_token_verifier=oidc_token_verifier
    ),
)

# Pattern C: Embedded SDK inside your own authenticated service
tok = set_current_principal(AuthPrincipal(subject="svc-1", tenant_id="acme", roles=[MemoryRole.AGENT]))
try:
    await service.search_memory(app_name="concierge", user_id="u1", query="...")
finally:
    reset_current_principal(tok)
```

**Claude Desktop / Cursor / Windsurf `mcpServers` Config (`Streamable HTTP` or `stdio`)**:
```json
{
  "mcpServers": {
    "agentic-composite-memory": {
      "command": "uvx",
      "args": ["--from", "agentic-composite-memory", "adk-memory", "serve-mcp", "--backend", "memory"]
    }
  }
}
```

---

## Complete Platform Parity Matrix (SDK vs. FastAPI vs. MCP)

| Platform Capability | In-Process SDK (`CompositeMemoryService` / `Registrar`) | FastAPI REST (`api.py`) & `RemoteCompositeMemoryService` | MCP Server Tool / Resource (`mcp_server.py`) |
| :--- | :--- | :--- | :--- |
| **Health, Readiness, Topology & Governance Inspection** | `service.check_readiness`, `service.get_platform_topology`, `registry.resolve_context` | `GET /health`, `GET /healthz`, `GET /readyz`, `GET /v1/platform/topology`, `GET /v1/apps`, `GET /v1/apps/{tenant}/{app}`, `GET /openapi.json`, `GET /docs` | Tool: `inspect_platform_governance`<br>Resource: `memory://governance/health` |
| **List / Register Domain Pack (JSON, `.ttl`, SQL DDL, Ossie YAML)** | `registrar.register_domain_pack`, `DomainPackLoader.from_sql_ddl` / `from_ossie_yaml` | `GET /v1/domains/packs`, `POST /v1/domains/packs`, `POST /v1/domains/packs/turtle`, `POST /v1/domains/packs/sql-ddl`, `POST /v1/domains/packs/ossie` | Tool: `register_domain_pack`<br>Resource: `memory://domains/packs` |
| **Cold-Start Autonomous Domain Induction** | `service.induce_domain_pack(...)` | `POST /v1/domains/packs/induce` | Tool: `induce_domain_pack` |
| **Certify Domain Pack (`certified=True`)** | `registrar.certify_domain_pack(pack_id)` | `POST /v1/domains/packs/certify` | Tool: `certify_domain_pack` |
| **Onboard / Inspect Agent App** | `registrar.register_adk_app(manifest)` | `POST /v1/apps/register`, `GET /v1/apps/{tenant}/{app}` | Tool: `register_app_manifest`<br>Resource: `memory://apps/{tenant_id}/{app_name}/tbox` |
| **Pre-Flight Answerability & Coverage** | `service.check_answerable(app_name, user_id, query)` | `POST /v1/memory/check-answerable` | Tool: `check_answerable` (`readOnlyHint=true`) |
| **Ingest Turns (Per-App `ExtractionProfile`, SHA-256 Pre-Dedup, Hot/Sleep-Time, Topical Segmentation, Atomic Facts)** | `service.add_events_to_memory(..., extraction_profile=..., extraction_mode=..., segment_topically=..., extract_atomic_facts=...)` | `POST /v1/memory/events` | Tool: `commit_episode` / `ingest_memory` |
| **Ingest Hierarchical Documents & Runbook SOPs** | `service.ingest_document(..., content=..., filename=...)` | `POST /v1/memory/documents` | Tool: `ingest_document` |
| **3-Tier Harmonic Recall + Structured Filters + Recency Decay** | `service.search_memory` / `search_memory_with_trace(..., topics=..., entities=..., created_after=..., created_before=..., recency_weight=...)` | `POST /v1/memory/search` | Tool: `recall_context`<br>Prompt: `memory_grounded_assistant` |
| **Single-Call 5-Layer Token-Budgeted Prompt Hydration** | `service.hydrate_session_prompt(..., max_tokens=2000)` | `POST /v1/memory/prompt` | Tool: `hydrate_agent_prompt` |
| **Durable Active Sessions, Rolling Window & Auto-Consolidation** | `CompositeAdkSessionService` (`BaseSessionService`), `CompositeLangGraphCheckpointer` (`BaseCheckpointSaver`), `service.create_managed_session` / `append_managed_session_turn` / `consolidate_managed_session` | `POST /v1/sessions`, `GET /v1/sessions`, `GET/DELETE /v1/sessions/{id}`, `POST /v1/sessions/{id}/events`, `POST /v1/sessions/{id}/consolidate`, `GET/PUT /v1/sessions/user-state` | — |
| **Fact-Aware Semantic Cache & Sub-10ms Intent Router** | `service.register_intent_route` / `classify_intent_and_cache` / `store_semantic_cache` / `lookup_semantic_cache` / `invalidate_semantic_cache` | `POST /v1/router/routes`, `POST /v1/router/classify`, `POST /v1/cache/store`, `POST /v1/cache/lookup`, `POST /v1/cache/invalidate` | Tool: `classify_intent_and_cache` |
| **Context-Saving MCP Tool Discovery (`compact` Search Mode)** | `create_mcp_server(..., tool_profile="compact")` (`ADK_MCP_TOOL_PROFILE=compact`) | `POST /v1/mcp/call` (`search_memory_tools`, `execute_memory_tool`) | Tools: `search_memory_tools`, `execute_memory_tool` |
| **Record Trace & Curate Tier-3 Playbooks** | `service.record_decision_trace` / `register_playbook` / `list_playbooks` / `delete_playbook` | `POST /v1/traces`, `GET /v1/playbooks`, `POST /v1/playbooks/register`, `DELETE /v1/playbooks/{playbook_id}` | Tools: `record_decision_trace`, `register_playbook` |
| **Human-in-the-Loop Graph & Overflow Governance** | `service.inspect_app_ontology_overflow` / `evolve_app_ontology_from_overflow` / `query_graph_facts` / `invalidate_graph_fact` | `GET /v1/ontology/overflow`, `POST /v1/ontology/evolve`, `GET /v1/graph/facts`, `POST /v1/graph/facts/invalidate` | Tools: `evolve_app_ontology`, `inspect_ontology_overflow`, `inspect_graph_facts`, `invalidate_graph_fact` |
| **7-Stage Auto-Dreaming & Managed Background Tasks** | `service.run_auto_dream_cycle` / `enqueue_events_to_memory` / `background_tasks` | `GET /v1/tasks/status`, `GET /v1/tasks`, `GET /v1/tasks/{task_id}`, `POST /v1/tasks/dream`, `POST /v1/tasks/{task_id}/retry` | Tools: `trigger_auto_dream`, `inspect_background_tasks`<br>Resource: `memory://tasks/status` |
| **Sleep-Time Maintenance, Outbox & Dossiers** | `service.run_memory_maintenance` / `get_outbox_status` / `process_outbox_batch` | `POST /v1/maintenance/run`, `GET /v1/outbox/status`, `POST /v1/outbox/flush` | Tool: `run_memory_maintenance` |
| **Ontology Audit Provenance Log** | `registrar.audit_log` | `GET /v1/audit/ontology` | Resource: `memory://audit/ontology` |
| **Inspect / Edit / Delete Memories** | `service.list_user_memories(...)` / `edit_user_memory(...)` | `GET/PUT/DELETE /v1/memory/items` | Tool: `list_user_memories` |
| **Immutable Memory Revisions** | `service.async_get_memory_revisions(...)` | `GET /v1/memory/revisions` | Tool: `get_memory_revisions` |
| **Letta-Style Working Memory Blocks** | `service.async_upsert_working_memory_block(...)` | `GET/POST /v1/memory/blocks` | Tool: `edit_working_memory_block` |
| **Visual Governance Console & Metrics** | `service.observability.snapshot()` | `GET /ui`, `GET /v1/metrics`, `GET /metrics` | — |
| **GDPR Right-to-be-Forgotten Purge** | `service.purge_user_lineage(...)` | `POST /v1/lineage/purge` | Tool: `purge_user_lineage` (`destructiveHint=true`) |

See **[docs/api_and_mcp_reference.md](./docs/api_and_mcp_reference.md)** for full request/response schemas and `curl` examples.

---

## Local Setup & Testing the Package (Docker Postgres + Neo4j + Redis)

You can test the full multi-backend platform locally using the included [`docker-compose.yml`](./docker-compose.yml):

```bash
# 0. Run the zero-infrastructure 60-second quickstarts (<2 seconds, no Docker required)
uv run python examples/01_minimal_quickstart.py
uv run python examples/02_adk_and_langgraph_v07.py

# 1. Start PostgreSQL 16 (pgvector + RLS), Neo4j 5, Redis 7, and OpenSearch 2.18
docker compose up -d --wait

# 2. Run static type checks (mypy) & the standalone unit, adversarial, GRPO, local Neptune SigV4 wire, SQL migration, 50-writer CAS & statistical regression suite (41 tests across 5 domain suites)
uv run --extra dev mypy src/agentic_memory_sdk src/agentic_composite_memory
uv run --extra dev pytest tests/ --ignore=tests/test_a2a_docker_e2e.py -v

# 3. Run the live 4-container Docker + GPU Ollama + OpenSearch 2.18 + 50-Pod CAS + Native ADK/LangGraph/MCP E2E suite (9 tests)
uv run --extra all --extra dev pytest tests/test_a2a_docker_e2e.py -v -s

# 4. Run the 4-Agent Omnichannel Retail Suite & 3 Consumption Patterns (SDK, FastAPI, MCP) Demo
uv run python examples/retail_omnichannel_suite.py
uv run python examples/three_consumption_patterns_demo.py

# 5. Run the 5-Agent Enterprise Stress & Maturity Benchmark against live Docker (supports ADK_LLM_PROVIDER=ollama)
ADK_LLM_PROVIDER=ollama ADK_LLM_MODEL=qwen3:8b uv run python examples/realistic_enterprise_stress_test.py

# 6. Run the Head-to-Head A/B Enterprise Agent Lift Benchmark (ADK + LangGraph + FastAPI + MCP 2026-07-28 + Ollama qwen3:8b)
ADK_LLM_PROVIDER=ollama ADK_LLM_MODEL=qwen3:8b uv run python examples/enterprise_agent_lift_benchmark.py

# 7. Test the published PyPI package in an isolated environment against live Docker
uv run --isolated --no-project --refresh --with "agentic-composite-memory[all]" \
  python examples/realistic_enterprise_stress_test.py
```

See **[docs/local_setup_and_testing.md](./docs/local_setup_and_testing.md)** for a complete breakdown of the 5-agent enterprise benchmark and measured latencies.

---

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](./LICENSE) and [NOTICE](./NOTICE).
