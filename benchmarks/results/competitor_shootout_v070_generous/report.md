# Head-to-Head Competitor Benchmark Results (`agentic-composite-memory` vs. Mem0 vs. LangMem vs. Zep Graphiti vs. Microsoft Memora)

- Package Versions: `agentic-composite-memory==0.7.0` | `mem0ai==2.2.1` | `langmem==0.0.30` | `graphiti-core==1.0.1` | `microsoft/Memora@dec3f8f2444e`
- Answerer: `qwen3:8b` (`think=false`, `temp=0.0`) | Independent Judge: `qwen2.5:14b` | Embeddings: `nomic-embed-text` (`768`-d)

## LoCoMo Held-Out Categories 1-5 (Including Adversarial Abstention) (`n = 193`)

| System | Judge Acc. | Wilson 95% CI | Token F1 | Prompt Tokens | Retrieval ms | Query LLM Calls | Ingest LLM Calls | Ingest Time (s) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Flat Vector RAG | 69.95% | [63.14%, 75.98%] | 0.5241 | 1023.4 | 93.24 | 0.00 | 0 | 0.1 |
| Mem0 v2 (`mem0ai` + PG `pgvector`) | 47.67% | [40.74%, 54.69%] | 0.2815 | 938.5 | 89.14 | 0.00 | 38 | 155.6 |
| LangMem (`langmem` + LangGraph `BaseStore`) | 25.91% | [20.24%, 32.52%] | 0.1061 | 1471.5 | 47.91 | 0.00 | 39 | 198.4 |
| Zep Graphiti (`graphiti-core` + Neo4j 5) | 55.96% | [48.91%, 62.78%] | 0.3667 | 2676.1 | 134.94 | 0.00 | 389 | 1796.2 |
| Microsoft Memora (`microsoft/Memora` Prompted Policy) | 74.09% | [67.48%, 79.76%] | 0.5130 | 3219.1 | 9609.48 | 2.56 | 990 | 1949.9 |
| `agentic-composite-memory` (Zero-LLM Iterative) | 72.54% | [65.85%, 78.35%] | 0.5275 | 1948.1 | 1456.18 | 0.00 | 0 | 7.5 |
| `agentic-composite-memory` (Dual-Layer + PyTorch GRPO) | 68.91% | [62.07%, 75.02%] | 0.5073 | 2778.1 | 687.77 | 0.00 | 143 | 465.3 |

### Paired Exact Two-Sided McNemar Comparisons (Wins AND Losses Reported)

| Comparison (`ACM vs. Competitor`) | Acc Delta (pp) | ACM-only Wins | Competitor-only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_grpo_dual_vs_flat_rag` | -1.04 | 26 | 28 | 0.8919 |
| `acm_grpo_dual_vs_mem0_v2` | +21.24 | 66 | 25 | 2e-05 |
| `acm_grpo_dual_vs_langmem` | +43.00 | 99 | 16 | 0 |
| `acm_grpo_dual_vs_zep_graphiti` | +12.95 | 50 | 25 | 0.005228 |
| `acm_grpo_dual_vs_microsoft_memora` | -5.18 | 20 | 30 | 0.2026 |
| `acm_grpo_dual_vs_acm_zero_llm` | -3.63 | 21 | 28 | 0.3916 |
| `acm_zero_llm_vs_flat_rag` | +2.59 | 22 | 17 | 0.5224 |
| `acm_zero_llm_vs_mem0_v2` | +24.87 | 64 | 16 | 0 |
| `acm_zero_llm_vs_langmem` | +46.63 | 102 | 12 | 0 |
| `acm_zero_llm_vs_zep_graphiti` | +16.58 | 49 | 17 | 0.000101 |
| `acm_zero_llm_vs_microsoft_memora` | -1.55 | 22 | 25 | 0.7709 |

### Per-Category Accuracy Breakdown

| Category | n | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `acm_zero_llm` | `acm_grpo_dual` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_multi_hop` | 31 | 58.06% | 41.94% | 6.45% | 38.71% | 70.97% | 61.29% | 51.61% |
| `2_temporal` | 27 | 66.67% | 11.11% | 0.00% | 29.63% | 66.67% | 55.56% | 55.56% |
| `3_open_domain` | 8 | 12.50% | 37.50% | 12.50% | 37.50% | 37.50% | 25.00% | 50.00% |
| `4_single_hop` | 86 | 81.40% | 41.86% | 8.14% | 60.47% | 79.07% | 84.88% | 82.56% |
| `5_adversarial` | 41 | 68.29% | 90.24% | 97.56% | 80.49% | 78.05% | 75.61% | 65.85% |

## LongMemEval Unmodified Public Dataset (Stratified Across All 7 Official Capabilities) (`n = 21`)

| System | Judge Acc. | Wilson 95% CI | Token F1 | Prompt Tokens | Retrieval ms | Query LLM Calls | Ingest LLM Calls | Ingest Time (s) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Flat Vector RAG | 80.95% | [60.00%, 92.33%] | 0.3216 | 3011.9 | 3.09 | 0.00 | 0 | 0.1 |
| Mem0 v2 (`mem0ai` + PG `pgvector`) | 47.62% | [28.34%, 67.63%] | 0.2059 | 669.5 | 47.86 | 0.00 | 75 | 360.8 |
| LangMem (`langmem` + LangGraph `BaseStore`) | 33.33% | [17.19%, 54.63%] | 0.1348 | 613.6 | 40.52 | 0.00 | 86 | 548.1 |
| Zep Graphiti (`graphiti-core` + Neo4j 5) | 47.62% | [28.34%, 67.63%] | 0.2525 | 1563.8 | 81.40 | 0.00 | 643 | 2520.1 |
| Microsoft Memora (`microsoft/Memora` Prompted Policy) | 76.19% | [54.91%, 89.37%] | 0.2463 | 1919.8 | 992.54 | 1.14 | 727 | 1937.8 |
| `agentic-composite-memory` (Zero-LLM Iterative) | 71.43% | [50.04%, 86.19%] | 0.3192 | 3104.7 | 222.34 | 0.00 | 0 | 6.6 |
| `agentic-composite-memory` (Dual-Layer + PyTorch GRPO) | 85.71% | [65.36%, 95.02%] | 0.3612 | 2958.2 | 562.95 | 0.00 | 153 | 1070.3 |

### Paired Exact Two-Sided McNemar Comparisons (Wins AND Losses Reported)

| Comparison (`ACM vs. Competitor`) | Acc Delta (pp) | ACM-only Wins | Competitor-only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_grpo_dual_vs_flat_rag` | +4.76 | 2 | 1 | 1 |
| `acm_grpo_dual_vs_mem0_v2` | +38.09 | 8 | 0 | 0.007812 |
| `acm_grpo_dual_vs_langmem` | +52.38 | 11 | 0 | 0.000977 |
| `acm_grpo_dual_vs_zep_graphiti` | +38.09 | 8 | 0 | 0.007812 |
| `acm_grpo_dual_vs_microsoft_memora` | +9.52 | 2 | 0 | 0.5 |
| `acm_grpo_dual_vs_acm_zero_llm` | +14.28 | 4 | 1 | 0.375 |
| `acm_zero_llm_vs_flat_rag` | -9.52 | 1 | 3 | 0.625 |
| `acm_zero_llm_vs_mem0_v2` | +23.81 | 5 | 0 | 0.0625 |
| `acm_zero_llm_vs_langmem` | +38.10 | 9 | 1 | 0.02148 |
| `acm_zero_llm_vs_zep_graphiti` | +23.81 | 5 | 0 | 0.0625 |
| `acm_zero_llm_vs_microsoft_memora` | -4.76 | 3 | 4 | 1 |

### Per-Category Accuracy Breakdown

| Category | n | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `acm_zero_llm` | `acm_grpo_dual` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention` | 3 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| `knowledge-update` | 3 | 100.00% | 33.33% | 33.33% | 33.33% | 100.00% | 33.33% | 100.00% |
| `multi-session` | 3 | 33.33% | 0.00% | 0.00% | 0.00% | 33.33% | 33.33% | 33.33% |
| `single-session-assistant` | 3 | 100.00% | 33.33% | 0.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| `single-session-preference` | 3 | 66.67% | 66.67% | 66.67% | 33.33% | 66.67% | 66.67% | 66.67% |
| `single-session-user` | 3 | 100.00% | 100.00% | 33.33% | 66.67% | 66.67% | 100.00% | 100.00% |
| `temporal-reasoning` | 3 | 66.67% | 0.00% | 0.00% | 0.00% | 66.67% | 66.67% | 100.00% |

## Objective 6-Axis Enterprise Production & Adversarial Scorecard

| Capability Axis | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `agentic-composite-memory` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Point-in-Time Historical (`as_of`) Query | FAIL | FAIL | PASS | FAIL | PASS |
| Numbered Sibling-ID Disambiguation (`ORD-99201` vs `99202`) | PASS | PASS | PASS | PASS | PASS |
| DB-Kernel Fail-Closed Tenant Isolation (`NOBYPASSRLS`) | FAIL | FAIL | FAIL | FAIL | PASS |
| 20-Pod Parallel Active Session CAS Linearizability | FAIL | FAIL | FAIL | FAIL | PASS |
| Sub-100ms Zero-LLM Hot-Path Ingestion Option | FAIL | FAIL | FAIL | FAIL | PASS |
| Complete GDPR Lineage Purge (`0` Survivors) | PASS | PASS | PASS | PASS | PASS |
| **Total Enterprise Axes Passed** | **2/6** | **2/6** | **3/6** | **2/6** | **6/6** |

