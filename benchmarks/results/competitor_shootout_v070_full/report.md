# Head-to-Head Competitor Benchmark Results (`agentic-composite-memory` vs. Mem0 vs. LangMem vs. Zep Graphiti vs. Microsoft Memora)

- Package Versions: `agentic-composite-memory==0.7.0` | `mem0ai==2.2.1` | `langmem==0.0.30` | `graphiti-core==1.0.1` | `microsoft/Memora@dec3f8f2444e`
- Answerer: `qwen3:8b` (`think=false`, `temp=0.0`) | Independent Judge: `qwen2.5:14b` | Embeddings: `nomic-embed-text` (`768`-d)

## LoCoMo Held-Out Categories 1-5 (Including Adversarial Abstention) (`n = 193`)

| System | Judge Acc. | Wilson 95% CI | Token F1 | Prompt Tokens | Retrieval ms | Query LLM Calls | Ingest LLM Calls | Ingest Time (s) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Flat Vector RAG | 65.80% | [58.86%, 72.13%] | 0.4928 | 811.6 | 83.53 | 0.00 | 0 | 0.1 |
| Mem0 v2 (`mem0ai` + PG `pgvector`) | 48.19% | [41.24%, 55.20%] | 0.2827 | 743.5 | 48.90 | 0.00 | 38 | 150.2 |
| LangMem (`langmem` + LangGraph `BaseStore`) | 24.87% | [19.30%, 31.42%] | 0.0725 | 1289.0 | 39.91 | 0.00 | 39 | 347.5 |
| Zep Graphiti (`graphiti-core` + Neo4j 5) | 63.21% | [56.21%, 69.70%] | 0.4833 | 1605.7 | 95.74 | 0.00 | 496 | 1856.0 |
| Microsoft Memora (`microsoft/Memora` Prompted Policy) | 69.95% | [63.14%, 75.98%] | 0.5058 | 1954.9 | 2260.46 | 2.18 | 1008 | 2009.0 |
| `agentic-composite-memory` (Zero-LLM Iterative) | 69.95% | [63.14%, 75.98%] | 0.5443 | 1502.4 | 372.81 | 0.00 | 0 | 6.6 |
| `agentic-composite-memory` (Dual-Layer + PyTorch GRPO) | 74.09% | [67.48%, 79.76%] | 0.4912 | 1473.6 | 588.92 | 0.00 | 143 | 606.7 |

### Paired Exact Two-Sided McNemar Comparisons (Wins AND Losses Reported)

| Comparison (`ACM vs. Competitor`) | Acc Delta (pp) | ACM-only Wins | Competitor-only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_grpo_dual_vs_flat_rag` | +8.29 | 35 | 19 | 0.04022 |
| `acm_grpo_dual_vs_mem0_v2` | +25.90 | 64 | 14 | 0 |
| `acm_grpo_dual_vs_langmem` | +49.22 | 104 | 9 | 0 |
| `acm_grpo_dual_vs_zep_graphiti` | +10.88 | 44 | 23 | 0.01393 |
| `acm_grpo_dual_vs_microsoft_memora` | +4.14 | 30 | 22 | 0.3317 |
| `acm_grpo_dual_vs_acm_zero_llm` | +4.14 | 27 | 19 | 0.302 |
| `acm_zero_llm_vs_flat_rag` | +4.15 | 26 | 18 | 0.2912 |
| `acm_zero_llm_vs_mem0_v2` | +21.76 | 58 | 16 | 1e-06 |
| `acm_zero_llm_vs_langmem` | +45.08 | 96 | 9 | 0 |
| `acm_zero_llm_vs_zep_graphiti` | +6.74 | 35 | 22 | 0.1112 |
| `acm_zero_llm_vs_microsoft_memora` | +0.00 | 27 | 27 | 1 |

### Per-Category Accuracy Breakdown

| Category | n | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `acm_zero_llm` | `acm_grpo_dual` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_multi_hop` | 31 | 48.39% | 41.94% | 3.23% | 48.39% | 51.61% | 41.94% | 64.52% |
| `2_temporal` | 27 | 55.56% | 18.52% | 0.00% | 40.74% | 62.96% | 59.26% | 74.07% |
| `3_open_domain` | 8 | 12.50% | 37.50% | 25.00% | 25.00% | 37.50% | 37.50% | 37.50% |
| `4_single_hop` | 86 | 76.74% | 43.02% | 6.98% | 74.42% | 79.07% | 82.56% | 81.40% |
| `5_adversarial` | 41 | 73.17% | 85.37% | 95.12% | 73.17% | 75.61% | 78.05% | 73.17% |

## LongMemEval Unmodified Public Dataset (Stratified Across All 7 Official Capabilities) (`n = 21`)

| System | Judge Acc. | Wilson 95% CI | Token F1 | Prompt Tokens | Retrieval ms | Query LLM Calls | Ingest LLM Calls | Ingest Time (s) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Flat Vector RAG | 71.43% | [50.04%, 86.19%] | 0.2894 | 2260.9 | 2.74 | 0.00 | 0 | 1.2 |
| Mem0 v2 (`mem0ai` + PG `pgvector`) | 47.62% | [28.34%, 67.63%] | 0.2059 | 669.5 | 47.86 | 0.00 | 75 | 360.8 |
| LangMem (`langmem` + LangGraph `BaseStore`) | 33.33% | [17.19%, 54.63%] | 0.1348 | 613.6 | 40.52 | 0.00 | 86 | 548.1 |
| Zep Graphiti (`graphiti-core` + Neo4j 5) | 47.62% | [28.34%, 67.63%] | 0.2525 | 1563.8 | 81.40 | 0.00 | 643 | 2520.1 |
| Microsoft Memora (`microsoft/Memora` Prompted Policy) | 76.19% | [54.91%, 89.37%] | 0.2463 | 1919.8 | 992.54 | 1.14 | 727 | 1937.8 |
| `agentic-composite-memory` (Zero-LLM Iterative) | 57.14% | [36.55%, 75.53%] | 0.3138 | 1747.1 | 175.15 | 0.00 | 0 | 5.1 |
| `agentic-composite-memory` (Dual-Layer + PyTorch GRPO) | 42.86% | [24.47%, 63.45%] | 0.1733 | 1348.4 | 464.07 | 0.00 | 90 | 2005.8 |

### Paired Exact Two-Sided McNemar Comparisons (Wins AND Losses Reported)

| Comparison (`ACM vs. Competitor`) | Acc Delta (pp) | ACM-only Wins | Competitor-only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_grpo_dual_vs_flat_rag` | -28.57 | 1 | 7 | 0.07031 |
| `acm_grpo_dual_vs_mem0_v2` | -4.76 | 1 | 2 | 1 |
| `acm_grpo_dual_vs_langmem` | +9.53 | 3 | 1 | 0.625 |
| `acm_grpo_dual_vs_zep_graphiti` | -4.76 | 2 | 3 | 1 |
| `acm_grpo_dual_vs_microsoft_memora` | -33.33 | 0 | 7 | 0.01562 |
| `acm_grpo_dual_vs_acm_zero_llm` | -14.28 | 1 | 4 | 0.375 |
| `acm_zero_llm_vs_flat_rag` | -14.29 | 3 | 6 | 0.5078 |
| `acm_zero_llm_vs_mem0_v2` | +9.52 | 4 | 2 | 0.6875 |
| `acm_zero_llm_vs_langmem` | +23.81 | 6 | 1 | 0.125 |
| `acm_zero_llm_vs_zep_graphiti` | +9.52 | 4 | 2 | 0.6875 |
| `acm_zero_llm_vs_microsoft_memora` | -19.05 | 2 | 6 | 0.2891 |

### Per-Category Accuracy Breakdown

| Category | n | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `acm_zero_llm` | `acm_grpo_dual` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention` | 3 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| `knowledge-update` | 3 | 100.00% | 33.33% | 33.33% | 33.33% | 100.00% | 0.00% | 33.33% |
| `multi-session` | 3 | 0.00% | 0.00% | 0.00% | 0.00% | 33.33% | 33.33% | 0.00% |
| `single-session-assistant` | 3 | 66.67% | 33.33% | 0.00% | 100.00% | 100.00% | 100.00% | 66.67% |
| `single-session-preference` | 3 | 66.67% | 66.67% | 66.67% | 33.33% | 66.67% | 66.67% | 66.67% |
| `single-session-user` | 3 | 100.00% | 100.00% | 33.33% | 66.67% | 66.67% | 66.67% | 33.33% |
| `temporal-reasoning` | 3 | 66.67% | 0.00% | 0.00% | 0.00% | 66.67% | 33.33% | 0.00% |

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

