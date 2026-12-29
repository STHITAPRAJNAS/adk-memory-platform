# Local Setup, Docker Stack & PyPI Testing Guide

This guide walks through setting up the complete local multi-backend infrastructure on your machine (`PostgreSQL + pgvector`, `Neo4j`, and `Redis`), running the test suites, and testing the **published PyPI release (`agentic-composite-memory`)** against a realistic 5-agent enterprise simulation.

---

## 1. Local Docker Infrastructure Setup

The repository includes a ready-to-run [`docker-compose.yml`](../docker-compose.yml) that provisions all 4 production storage engines with healthchecks and automatic PostgreSQL Row-Level Security (RLS) + `pgvector` HNSW initialization from the single canonical migrations directory ([`src/agentic_memory_sdk/sql/migrations/`](../src/agentic_memory_sdk/sql/migrations/)):

| Container | Image | Host Port | Credentials / URI | Role in Platform |
| :--- | :--- | :--- | :--- | :--- |
| **`adk-memory-postgres`** | `pgvector/pgvector:pg16` | `5433 -> 5432` | Runtime (RLS-enforced): `postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform` · Admin DDL (`init-db` / `migrate-db`): `platform_admin` | Tenant Registry, Episodic & Seed Store (`pgvector` HNSW + BM25 GIN + RLS), Sessions, Revisions, Transactional Outbox |
| **`adk-memory-neo4j`** | `neo4j:5-community` | `7687` (Bolt), `7474` (HTTP) | `bolt://127.0.0.1:7687` (`neo4j` / `platform_secret`) | Tier-2 Bi-Temporal Knowledge Graph (`t_valid`, `t_invalid`) & Tier-3 Reasoning Traces |
| **`adk-memory-redis`** | `redis:7-alpine` | `6379` | `redis://127.0.0.1:6379/0` | Sub-5ms Tier-3 Procedural Playbook Cache, Semantic Cache, Lua-CAS Sessions & Working Memory |
| **`adk-memory-opensearch`** | `opensearchproject/opensearch:2.18.0` | `9200` | `http://127.0.0.1:9200` | Optional Lucene k-NN + BM25 Episodic/Semantic Seed Store (`ADK_SEED_BACKEND=opensearch`) |

### Start the Containers
```bash
# Start all 4 containers and wait until healthchecks pass
docker compose up -d --wait

# Verify container health
docker compose ps
```

---

## 2. Running the Test Suites (Unit + Live Docker Multi-Agent A2A)

### A. Standalone Unit, Wire-Protocol, SQL Migration & Statistical Suite (41 Tests Across 5 Domain Suites, No Docker Required)
Tests are organized into 5 focused domain test files (`test_ontology_graph_and_governance.py`, `test_server_mcp_and_security.py`, `test_harmonic_retrieval_and_grpo.py`, `test_sessions_adapters_and_dreaming.py`, and `test_benchmark_stats.py`) covering all ontology formats (JSON, Pydantic, OWL/SHACL `.ttl`, SQL DDL, Apache Ossie YAML), bi-temporal conflict invalidation, point-in-time historical queries (`as_of_iso`), Two-Bucket overflow quarantine, bottom-up schema evolution, PII/Bearer scrubbing, circuit-breaker degradation, GDPR purge, FastAPI + MCP `2026-07-28` co-hosting, Cloud Auth providers, local Amazon Neptune `/opencypher` AWS SigV4 wire verification, SHA-256 checksum-verified SQL migrations (`platform_schema_migrations`), LLM/Embedding adapters (`qwen3:8b` `<think>` JSON parsing), BYOA/RBAC security hardening, Dual-Fidelity Cue-Anchored Representation & Iterative/GRPO Policy Retrieval (`max_hydration_tokens="auto"`, chronological multi-hop bridge `RE_QUERY`, 50-pod parallel session CAS, `FactAwareSemanticCache`), atomic write rollback + single-fetch batch reconciliation, minimal zero-extra base imports (`pydantic` + `httpx` only), and Wilson/McNemar statistical helpers:

```bash
uv run --extra dev mypy src/agentic_memory_sdk src/agentic_composite_memory
uv run --extra dev pytest tests/ --ignore=tests/test_a2a_docker_e2e.py -v
```

### B. Live 4-Container Docker + Split Adapters + Multi-Domain ADK/LangGraph/MCP + Auto-Dreaming End-to-End Suite (9 Tests)
Spins up live `adk-memory-postgres` (`platform_app_user`, `NOBYPASSRLS` + `FORCE ROW LEVEL SECURITY`), `adk-memory-neo4j`, and `adk-memory-redis` connections alongside 3 live Google ADK A2A agents (`platform_concierge`, `sre_specialist`, `crm_specialist`), single-stack Postgres/Redis parity, the 5-agent enterprise maturity benchmark, **Test #4 (`test_live_docker_postgres_rls_neo4j_redis_with_ollama_qwen3`)**, **Test #5 (`test_live_docker_postgres_atomic_rollback_and_single_fetch_batch_reconciliation`)**, **Test #6 (`test_live_docker_enterprise_multi_domain_connected_agents_human_governance_and_openapi`)**, and **Test #7 (`test_live_docker_split_adapters_adk_plugin_langgraph_hooks_mcp_and_auto_dreaming`)** testing independent Episodic (`PostgresEpisodicAdapter`) + Semantic (`RedisSemanticAdapter`) + Graph (`Neo4jGraphAdapter`) adapters, native Google ADK `CompositeMemoryAdkPlugin`, native LangGraph `create_langgraph_model_hooks`, MCP `2026-07-28` background writes, and 7-Stage Auto-Dreaming consolidation:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:8b
uv run --extra all --extra dev pytest tests/test_a2a_docker_e2e.py -v -s
```

---

## 3. Testing the Published PyPI Package in an Isolated Environment

To verify the exact wheel published on **PyPI (`agentic-composite-memory`)** without importing local `src/` files, use `uv run --isolated --no-project`:

```bash
# 1. Ensure Docker containers are running
docker compose up -d --wait

# 2. Run the 5-Agent Enterprise Simulation using ONLY the PyPI wheel from pypi.org
uv run --isolated --no-project --refresh --with "agentic-composite-memory[all]" python -c "
import agentic_composite_memory, agentic_memory_sdk, importlib.metadata, runpy
print('=== PYPI PACKAGE VERIFICATION ===')
print('Installed Version:', importlib.metadata.version('agentic-composite-memory'))
print('agentic_composite_memory.__file__:', agentic_composite_memory.__file__)
assert 'site-packages' in agentic_memory_sdk.__file__, 'Must be imported from PyPI site-packages!'
runpy.run_path('examples/realistic_enterprise_stress_test.py', run_name='__main__')
"
```

> **Tip: Running with Live Local Ollama (`qwen3:8b` + `nomic-embed-text`) or Live Gemini**
> By default, both `examples/realistic_enterprise_stress_test.py` and `examples/enterprise_agent_lift_benchmark.py` can run offline without external API keys. Set `ADK_LLM_PROVIDER=ollama` (or `MEMORY_LIVE_OLLAMA=1`) to run against local **Ollama `qwen3:8b`** (`think=False`, structured JSON) + **`nomic-embed-text`**, or set `GOOGLE_API_KEY` for live **Gemini 2.5 Flash**:
> ```bash
> ADK_LLM_PROVIDER=ollama ADK_LLM_MODEL=qwen3:8b ADK_EMBEDDING_MODEL=nomic-embed-text \
>   uv run python examples/enterprise_agent_lift_benchmark.py
> ```

---

## 4. What `examples/realistic_enterprise_stress_test.py` Simulates & Verifies

The benchmark simulates **5 collaborating and competing agents** operating against live Docker PostgreSQL (`:5433`), Neo4j (`:7687`), and Redis (`:6379`):

1. **`sre_commander` (`t_bench`)**:
   - Ingests multi-hop topology (`api-edge-gw -> payment-router-01 -> aurora-ledger-01`) alongside sibling canary service (`payment-router-02` in `eu-west-1`) and raw credentials (`Bearer eyJ...`, SSN `123-45-6789`).
   - Tests that an unconfirmed proposal (`"Should we drain us-east-1 and fail payment-router-01 over to eu-central-1?"`) does **not** prematurely mutate the graph, whereas user confirmation (`"Yes, fail payment-router-01 over to eu-central-1 immediately"`) closes `t_invalid` on `us-east-1` and activates `eu-central-1`.
2. **`finops_economist` (`t_bench`)**:
   - Onboards with `PlatformOntologyRegistrar` auto-inferring `OWNED_BY_PRIMARY` as a functional relation (`is_functional=True`).
   - Records `alice_vp`'s executive preference (`UTC-Executive-Bullets`) in `user:t_bench:alice_vp` and transfers `payment-router-01` ownership from `CC-104-Core` to `CC-209-Global`.
3. **`secops_auditor` (`t_bench`)**:
   - Ingests an emergent security advisory (`CVE-2026-9981` of class `ZeroDayVulnerability` and predicate `MITIGATED_BY_WAF_RULE`).
   - Triggers `evolve_app_ontology_from_overflow()` to promote `ZeroDayVulnerability` and `MITIGATED_BY_WAF_RULE` from `app:t_bench:secops_auditor` into the governed ontology.
4. **`incident_scribe` (`t_bench`)**:
   - Benchmarks `ExtractionMode.SLEEP_TIME` (<10ms hot-path episodic write) followed by `run_memory_maintenance()` batch extraction, session compaction (`[AUTO_SESSION_SUMMARY]`), and Layer-3 Entity Dossier synthesis (`[Dossier: ...]`).
5. **`spy_agent` (`t_rival`)**:
   - Hostile tenant probe attempting to query `payment-router-01`, `aurora-ledger-01`, and `CC-209-Global` across PostgreSQL RLS, Neo4j, and Redis.

### Verified Benchmark Output ([`docs/maturity_observation_report.json`](./maturity_observation_report.json))

| Verification Check | Result | Measured Value / Behavior |
| :--- | :--- | :--- |
| **`entity_resolution_guard_sibling_separation`** | `true` | `payment-router-01` and `payment-router-02` remain separate vertices |
| **`bitemporal_functional_failover_active_eu_central_1`** | `true` | `us-east-1` closed (`t_invalid`), `eu-central-1` active |
| **`multihop_dependency_preservation`** | `true` | 2-hop chain `api-edge-gw -> payment-router-01 -> aurora-ledger-01` recalled |
| **`cross_app_user_preference_recall`** | `true` | `alice_vp` preference written in FinOps recalled automatically in SRE Commander |
| **`pii_and_bearer_token_redacted`** | `true` | JWT & SSN scrubbed to `[REDACTED_SECRET]` and `[REDACTED_SSN]` |
| **`steward_auto_functional_cost_center_invalidation`** | `true` | `CC-104-Core` superseded by `CC-209-Global` |
| **`bottom_up_ontology_evolution_promoted_classes`** | `true` | `ZeroDayVulnerability` promoted to TBox |
| **`cross_tenant_zero_leakage`** | `true` | `0` bytes leaked to `t_rival` |
| **`matched_procedural_playbook_in_context`** | `true` | `[MATCHED_PROCEDURAL_PLAYBOOKS]` injected at top of context window |
| **`postgres_neo4j_maintenance_compaction_and_dossiers`** | `true` | `compacted_raw_episodes: 3`, `summaries_created: 1`, `synthesized_entity_dossiers: 5` |
| **Sleep-Time Hot-Path Ingest Latency** | **`~8.5 – 10.8 ms`** | Sub-11ms PostgreSQL `pgvector` write with zero LLM blocking |
| **Redis Playbook Match Latency** | **`~4.7 – 4.9 ms`** | Sub-5ms cosine lookup and reinforcement |

---

## 5. Head-to-Head A/B Enterprise Agent Lift Benchmark (`examples/enterprise_agent_lift_benchmark.py`)

To quantify the exact accuracy and reliability **Lift** that enterprise agent applications get from `agentic-composite-memory` compared to a **Baseline Agent (Flat Vector-Only Top-K Chunk RAG)**, run [`examples/enterprise_agent_lift_benchmark.py`](../examples/enterprise_agent_lift_benchmark.py) against the live Docker stack:

```bash
docker compose up -d --wait
uv run python examples/enterprise_agent_lift_benchmark.py
```

The benchmark executes **4 collaborating agent frameworks** (**Google ADK**, **LangGraph `BaseStore` + `StateGraph` Nodes + `StructuredTool`s**, **FastAPI Remote Client**, and **MCP `2026-07-28` Streamable HTTP**) against live **PostgreSQL 16 (`pgvector` + RLS :5433) + Neo4j 5 (`:7687`) + Redis 7 (`:6379`)** and saves the report to **[`docs/enterprise_agent_lift_report.json`](./enterprise_agent_lift_report.json)**:

| Enterprise Evaluation Scenario | Arm A: Baseline Agent (Flat Vector-Only RAG) | Arm B: Enterprise Agent with `agentic-composite-memory` | Measured Agent Lift |
| :--- | :---: | :---: | :--- |
| **1. Active State Precision (Stale-Fact Elimination)** (`ORD-88410` re-routed `FC-Seattle-01` $\rightarrow$ `FC-Reno-02` $\rightarrow$ `FC-Dallas-03`) | **33.3%** *(2 stale chunks retrieved)* | **100.0%** *(0% stale functional edge contamination)* | **`+66.7%` Active State Precision Lift** |
| **2. Point-in-Time Historical Audit Accuracy** (`as_of_iso="2026-11-06T00:00:00Z"`) | **0.0%** | **100.0%** *(Exact `FC-Reno-02` historical state)* | **`+100.0%` Historical Audit Lift** |
| **3. Multi-Hop (2-Hop) Blast-Radius Discovery** (`mobile-checkout-bff` $\rightarrow$ `payment-router-01` $\rightarrow$ `aurora-ledger-01`) | **0.0%** | **100.0%** *(Neo4j 2-hop Cypher traversal)* | **`+100.0%` Multi-Hop Discovery Lift** |
| **4. Sibling Entity Disambiguation** (`payment-router-01` vs. `payment-router-02`) | **50.0%** | **100.0%** *(`EntityResolutionGuard`)* | **`+50.0%` Disambiguation Lift** |
| **5. Cross-App Persona Survival Under Churn** *(12 telemetry turns + session compaction)* | **100.0%** *(Degrades as turn volume grows)* | **100.0%** *(Pinned in `user:{tenant}:{user_id}`)* | **Guaranteed Cross-App Persona Retention** |
| **6. Zero-Shot Procedural Playbook SOP Recall** *(Redis Tier-3 Playbook cache)* | **0.0%** | **100.0%** *(`[MATCHED_PROCEDURAL_PLAYBOOKS]`)* | **`+100.0%` Procedural SOP Adherence Lift** |
| **7. Pre-Flight Hallucination Gate (`check_answerable`)** *(Detects `"return on ad spend"` gap & unanswerable queries)* | **0.0%** | **100.0%** *(`ANSWERABLE` / `PARTIAL` / `UNANSWERABLE`)* | **`+100.0%` Pre-Flight Hallucination Prevention** |
| **8. Autonomous Schema Induction & Evolution** *(SQL DDL + Ossie YAML + Steward Certify + `min_support_count=2` promotion)* | **N/A** | **100.0% Verified** *(Promoted `ColdChainShipment`, synthesized Entity Dossiers)* | **Zero-Touch Ontology Evolution** |
| **9. Layer-0 Cognitive Memory Contracts** *(`p:PolicyGuardrail` & `p:EpisodicLesson` compaction immunity + `p:WorkingHypothesis` epistemic collapse protection)* | **0.0%** | **100.0% Verified** *(Pinned in Postgres + Neo4j active fact protected)* | **Compaction-Safe Guardrails & Epistemic Safety** |
| **10. Enterprise Parity Layers (`v0.2.x`–`v0.7.x`)** *(Cognitive reconciliation `ADD/UPDATE/RESOLVE/EXPIRE/MANUAL_EDIT`, TTL sweep, Working Blocks, `/ui`, `/metrics`, 27 MCP tools + `compact` Search Mode)* | **0.0%** | **100.0% Verified** *(Live Postgres revisions & TTL sweep)* | **Full Lifecycle Governance & Observability** |
| **11. Dual-Fidelity Cue-Anchored & Iterative Policy Retrieval** *(`harmonic_cue_anchors` fail-closed RLS under `platform_app_user`, `cue_only` dereferencing, `iterative_policy` relative-pointer resolution)* | **0.0%** *(Single-shot misses pointer target)* | **100.0% Verified** *(`INIT_RETRIEVE -> EXPAND -> RE_QUERY -> STOP` resolves `Kuehne-Nagel-Broker-01`)* | **`+100.0%` Relative-Pointer & Multi-Cue Recall Lift** |
| **12. Topical Segmentation, Multi-Query, 1–3 Filter, Runbook Builder & Redis Cues** *(`segment_topically`, `decompose_query`, `enable_relevance_filter`, `ingest_document` SOP -> Redis Playbook, live Redis `cue_only` + GDPR purge)* | **0.0%** | **100.0% Verified** *(Multi-clause recall + Redis SOP auto-registration + 0 residual cues post-purge)* | **Full Multi-Backend & Multi-Format Parity** |

> [!IMPORTANT]
> The 12-scenario enterprise lift benchmark verifies architectural mechanisms against live Docker (`PostgreSQL 16 + pgvector + fail-closed RLS`, `Neo4j 5`, `Redis 7`) in both offline mode and live **Ollama `qwen3:8b` + `nomic-embed-text`** mode (`"all_assertions_passed": true`). For paired statistical evaluation on an unmodified public conversational dataset (including both the historical `v0.4.0` baseline failure and the `v0.4.1` held-out results), see **[LoCoMo Public Benchmark](./benchmarks_locomo.md)** and reproduce with `python benchmarks/locomo_ablation.py`.
