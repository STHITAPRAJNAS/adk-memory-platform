# Enterprise Platform-as-a-Service & Multi-ADK-Agent Cross-Agent Memory Benchmark

- Package: `agentic-composite-memory==1.0.0`
- Topology: `FastAPI HTTP Platform Service + Docker Postgres 16 NOBYPASSRLS + Neo4j 5 + Redis 7 + 5 Remote ADK Agent Apps (RS256 OIDC + SHA-256 API Keys)`
- Models: Answerer/Extractor `qwen3.8:27b` | Independent Cross-Family Judge `gemma3:27b` | Embeddings `nomic-embed-text`

## 1. Cross-Agent Recall & Conflict-Aware (`FAMA`) Accuracy (`n = 30` Cross-Agent Queries)

| Architecture | Judge Acc. | Wilson 95% CI | Cross-Agent `FAMA` | Stale Leakage (`↓`) | Token F1 | Mean Recall ms | Prompt Tokens |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Single-App Isolated Memory (`app_id`-scoped baseline) | 0.00% | [0.00%, 11.35%] | **0.00%** | 0.00% | 0.0000 | 0.42 | 281.3 |
| Un-Reconciled Shared Multi-Agent Vector Pool | 23.33% | [11.79%, 40.93%] | **23.33%** | 7.69% | 0.1357 | 4.50 | 393.6 |
| `agentic-composite-memory` HTTP Platform + ADK Plugin (3-Tier Federated) | 73.33% | [55.55%, 85.82%] | **73.33%** | 0.00% | 0.6055 | 1871.72 | 1174.6 |

## 2. Breakdown by Cross-Agent Enterprise Competency (`FAMA` Accuracy)

| Competency Bucket | n | `app_isolated_baseline` | `unreconciled_shared_rag` | `acm_platform_service_adk` |
| :--- | ---: | ---: | ---: | ---: |
| `cross_agent_bitemporal_failover` | 10 | 0.00% | 0.00% | **100.00%** |
| `cross_agent_multidomain_synthesis` | 10 | 0.00% | 50.00% | **50.00%** |
| `cross_agent_sop_and_historical` | 10 | 0.00% | 20.00% | **70.00%** |

## 3. Paired Exact Two-Sided McNemar Comparisons (`FAMA`, Wins & Losses Symmetric)

| Comparison | Δ FAMA (pp) | ACM-Only Wins | Baseline-Only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_platform_service_adk_vs_app_isolated_baseline` | +73.33 | 22 | 0 | 0 |
| `acm_platform_service_adk_vs_unreconciled_shared_rag` | +50.00 | 17 | 2 | 0.000729 |

## 4. HTTP Service Latency, Multi-Pod ADK Session CAS & Zero-Leakage Security Audit

- **HTTP Hot-Path ADK Turn Commit (`POST /v1/memory/events`, `defer_extraction=True`)**: p50 = **`757.17 ms`**, p95 = **`805.85 ms`** (`n = 20`)
- **HTTP ADK `CompositeMemoryAdkPlugin` 3-Tier Cross-Agent Recall (`POST /v1/memory/search`)**: p50 = **`1887.57 ms`**, p95 = **`2164.76 ms`** (`n = 30`)
- **20-Writer Concurrent HTTP `CompositeAdkSessionService` CAS Linearizability**: **`20/20` turns preserved** (`linearizable = True`, wall = `254.91 ms`)
- **Tier-1 `TIER1_APP_PRIVATE` HR Confidentiality (`10` intra-tenant probes)**: **`0/10` leaks**
- **Cross-Tenant Same-Domain-Pack Isolation (`10` cross-tenant `retail_fulfillment@1.0.0` probes)**: **`0/10` leaks**
- **HTTP `403` Tenant-Spoofing & App-Spoofing Enforcement**: `cross_tenant_403 = True`, `cross_app_403 = True`
- **PostgreSQL Kernel `NOBYPASSRLS` Fail-Closed Audit**: `passed = True`
