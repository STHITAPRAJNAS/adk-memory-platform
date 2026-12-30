# Enterprise Platform-as-a-Service & Multi-ADK-Agent Cross-Agent Memory Benchmark

> [!NOTE]
> **Provenance & Scope Disclosure:** Unlike our three unmodified external academic dataset benchmarks ([`LongMemEval-S`](./benchmarks_longmemeval.md), [`LoCoMo`](./benchmarks_locomo.md), and [`MemoryAgentBench Conflict_Resolution & FAMA`](./benchmarks_competitors.md)), no public academic benchmark models a **centralized multi-tenant HTTP memory platform serving multiple federated Google ADK agent applications across shared Domain Packs, Tier-1 private silos, and RS256 OIDC / API-key RBAC boundaries**. This benchmark ([`benchmarks/multi_agent_platform_benchmark.py`](../benchmarks/multi_agent_platform_benchmark.py), frozen artifacts in [`benchmarks/results/multi_agent_platform_v100_27b/`](../benchmarks/results/multi_agent_platform_v100_27b/report.md)) evaluates that live enterprise deployment topology directly over HTTP and reports all wins, ties, and losses symmetrically.

---

## 1. Live Enterprise Deployment Topology Exercised

Every agent application in this benchmark holds **zero database credentials** and communicates exclusively over HTTP via [`RemoteCompositeMemoryService`](../src/agentic_memory_sdk/adk_integration.py), [`CompositeAdkSessionService`](../src/agentic_memory_sdk/adk_integration.py), and [`CompositeMemoryAdkPlugin`](../src/agentic_memory_sdk/adk_integration.py) against a live `uvicorn` FastAPI Memory Platform server (`create_memory_platform_app`):

| Layer | Live Component in Benchmark |
| :--- | :--- |
| **Control & Data Plane API** | Live FastAPI HTTP server (`create_memory_platform_app`) + co-hosted StreamableHTTP MCP server (`agentic-composite-memory==1.0.0`). |
| **Authentication & RBAC** | `AuthPolicyConfig(enabled=True)` enforcing **RS256 OIDC JWT discovery (`JwksOidcTokenVerifier`)** for tenant stewards (`PLATFORM_ADMIN`) and **SHA-256 pre-hashed scoped API keys (`hash_api_key`)** with per-agent `allowed_apps` restrictions (`MemoryRole.AGENT`). |
| **Tier-1 Episodic, Cue & Session Store** | **Docker PostgreSQL 16 (`pgvector/pgvector:pg16`)** connected strictly as non-superuser **`platform_app_user` (`NOSUPERUSER NOBYPASSRLS`, `FORCE ROW LEVEL SECURITY`)** + `PostgresSessionStoreAdapter` (`SELECT ... FOR UPDATE` optimistic CAS). |
| **Tier-2 Bi-Temporal Knowledge Graph** | **Docker Neo4j 5** (`Neo4jGraphAdapter`) storing ontology-validated functional relationships (`t_valid`, `t_invalid`) across federated `domain:{tenant}:{domain}` namespaces. |
| **Tier-3 Procedural Playbooks & Working Blocks** | **Docker Redis 7** (`RedisPlaybookAndWorkingAdapter`) storing domain-shared SOP runbook playbooks synthesized by `HarmonicDocumentProcessor`. |
| **Embeddings, Extractor/Answerer & Judge** | **Embeddings:** `nomic-embed-text` (`768`-d padded to `1536`-d). **Extractor & Answerer:** `qwen3.8:27b` (`think=false`, `temperature=0.0`, `num_ctx=32768`). **Independent Cross-Family Judge:** Google **`gemma3:27b`** (`27.4B`, `temperature=0.0`, separate model family). |

### Connected Multi-Agent Roster (5 ADK Agent Apps Across 2 Tenants & 2 Domain Packs)

1. **`store_ops_adk_agent`** *(Tenant A, `TIER2_DOMAIN_SHARED`, subscribed to `retail_fulfillment@1.0.0`)*: Ingests 10 initial store-to-warehouse & carrier assignments, followed by 10 undated operational warehouse failovers and Markdown SOP runbooks (`ingest_document(..., share_playbooks_in_domain=True)`).
2. **`returns_triage_adk_agent`** *(Tenant A, `TIER2_DOMAIN_SHARED`, subscribed to `retail_customer_care@1.0.0`)*: Ingests customer loyalty tiers, designated RMA hubs, tier upgrades, return credit authorization codes, and customer-care SOP runbooks.
3. **`concierge_orchestrator_adk_agent`** *(Tenant A, `TIER2_DOMAIN_SHARED`, subscribed to **both** `retail_fulfillment@1.0.0` and `retail_customer_care@1.0.0`)*: Receives only generic shift check-ins in its own `app_id` namespace, then answers **`n = 30` cross-agent queries** via `CompositeMemoryAdkPlugin.before_model_callback` over HTTP.
4. **`hr_confidential_adk_agent`** *(Tenant A, `TIER1_APP_TYPED`, `subscribed_domain_packs=[]`)*: Same enterprise tenant, private governance tier; ingests 10 confidential executive compensation records that **must never leak** to sibling agents in Tenant A.
5. **`rival_ops_adk_agent`** *(Tenant B, `TIER2_DOMAIN_SHARED`, subscribed to `retail_fulfillment@1.0.0`)*: Competing tenant subscribed to the **exact same domain pack name** (`retail_fulfillment@1.0.0`); ingests 10 conflicting warehouse records that **must never leak** across tenants.

---

## 2. Cross-Agent Recall & Conflict-Aware (`FAMA`) Results (`n = 30` Queries, `90` Paired 27B Evaluations)

| Architecture | `gemma3:27b` Judge Acc. | Wilson 95% CI | Cross-Agent `FAMA` | Stale Leakage (`↓`) | Token F1 | Mean Recall ms | Prompt Tokens |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `Single-App Isolated Memory` (`app_id`-scoped baseline) | 0.00% | [0.00%, 11.35%] | **0.00%** | 0.00% | 0.0000 | **0.42** | **281.3** |
| `Un-Reconciled Shared Multi-Agent Vector Pool` | 23.33% | [11.79%, 40.93%] | **23.33%** | 7.69% | 0.1357 | 4.50 | 393.6 |
| **`agentic-composite-memory` HTTP Platform + ADK Plugin (3-Tier Federated)** | **73.33%** | **[55.55%, 85.82%]** | **73.33%** | **0.00%** | **0.6055** | 1,871.72 | 1,174.6 |

### Breakdown by Cross-Agent Enterprise Competency (`FAMA` Accuracy)

| Competency Bucket | $n$ | `app_isolated_baseline` | `unreconciled_shared_rag` | `acm_platform_service_adk` | Symmetric Analysis |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`cross_agent_bitemporal_failover`** *(undated sequential warehouse failovers)* | 10 | 0.00% | 0.00% | **100.00%** | **`+100.00 pp`**: Flat shared RAG retrieves both old and new undated assignments without knowing which is active; Neo4j bi-temporal functional edges close `t_invalid` on superseded warehouses (`0.00%` stale leakage). |
| **`cross_agent_sop_and_historical`** *(shared Redis SOP playbooks + `as_of` time-travel)* | 10 | 0.00% | 20.00% | **70.00%** | **`+50.00 pp`**: `HarmonicDocumentProcessor` registers numbered Markdown SOPs into domain-shared Redis playbooks recalled automatically by `concierge_orchestrator_adk_agent`, plus `as_of_iso` historical graph queries. |
| **`cross_agent_multidomain_synthesis`** *(joining `retail_fulfillment` + `retail_customer_care`)* | 10 | 0.00% | **50.00%** | **50.00%** | **Symmetric tie (`5/10` each, complementary strengths)**: ACM wins **`5/5` (`100%` vs. `0%`)** on 2-domain `account -> home_store -> active_fulfillment_center` graph joins where top-K flat vector search misses the second agent's store update, while flat shared RAG wins `5/5` on single-record multi-attribute text lookup when `qwen3.8:27b` ontology extraction omitted secondary `HAS_RETURN_CREDIT_CODE` triples on a few accounts. |

### Paired Exact Two-Sided McNemar Comparisons (`FAMA`, Wins & Losses Symmetric)

| Comparison | Δ `FAMA` (pp) | ACM-Only Wins | Baseline-Only Wins | Exact McNemar $p$ |
| :--- | ---: | ---: | ---: | ---: |
| **`acm_platform_service_adk` vs. `app_isolated_baseline`** | **+73.33 pp** | **22** | 0 | **`4.77e-7`** *(significant)* |
| **`acm_platform_service_adk` vs. `unreconciled_shared_rag`** | **+50.00 pp** | **17** | 2 | **`0.000729`** *(significant)* |

---

## 3. HTTP Service Concurrency, Latency & Zero-Leakage Security Audit

| Enterprise Guarantee / Metric | Measured Result (`multi_agent_platform_v100_27b`) |
| :--- | :--- |
| **20-Writer Concurrent HTTP `CompositeAdkSessionService` CAS (`/v1/sessions/{id}/events`)** | **`20 / 20` turns preserved (`linearizable = True`, `254.91 ms` total wall time = `12.75 ms` per concurrent HTTP turn)** |
| **HTTP Hot-Path ADK Turn Commit (`POST /v1/memory/events`, `defer_extraction=True`)** | p50 = **`757.17 ms`**, p95 = **`805.85 ms`** *(includes live GPU `nomic-embed-text` contextual embedding + batch reconciliation + Postgres RLS partition ACID commit + cue indexing over HTTP)* |
| **HTTP ADK `CompositeMemoryAdkPlugin` 3-Tier Cross-Agent Recall (`POST /v1/memory/search`)** | p50 = **`1,887.57 ms`**, p95 = **`2,164.76 ms`** *(3-step `IterativePolicyRetriever` across Postgres RLS + 2-hop Neo4j bi-temporal graph + Redis playbooks over HTTP)* |
| **Intra-Tenant `TIER1_APP_TYPED` Confidentiality (`10` adversarial HR compensation probes)** | **`0 / 10` leaks (`100.0%` intra-tenant private app isolation)** |
| **Cross-Tenant Same-Domain-Pack Isolation (`10` `retail_fulfillment@1.0.0` probes across Tenants A & B)** | **`0 / 10` leaks (`100.0%` multi-tenant domain isolation)** |
| **HTTP `403` Tenant-Spoofing & App-Spoofing Enforcement** | **`cross_tenant_403 = True` · `cross_app_403 = True`** |
| **PostgreSQL Kernel `NOBYPASSRLS` Fail-Closed Audit (query with unset `app.tenant_id`)** | **`passed = True` (`0` rows returned)** |

---

## 4. Reproduce

```bash
docker compose up -d --wait
python benchmarks/multi_agent_platform_benchmark.py \
  --run-name multi_agent_platform_v100_27b \
  --ollama-url http://127.0.0.1:11434 \
  --embed-ollama-url http://127.0.0.1:11434 \
  --answer-model qwen3.8:27b \
  --judge-model gemma3:27b \
  --num-ctx 32768
```
