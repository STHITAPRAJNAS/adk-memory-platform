# Unmodified Public `MemoryAgentBench` Conflict-Resolution & Forgetting-Aware (`FAMA`) Results

- Dataset: `ai-hyz/MemoryAgentBench` (`Conflict_Resolution_0.parquet`, SHA-256 `24d5c3f09ce0ce15...`)
- Stream: `455` sequential counterfactual facts across `19` dated sessions (`n = 38` questions: `17` overwritten SH + `21` retention/multi-hop)
- Versions: `agentic-composite-memory==1.0.0` | `mem0ai==2.2.1` | `langmem==0.0.30` | `graphiti-core==1.0.1` | `microsoft/Memora@dec3f8f2444e`

## 1. Overall Conflict-Resolution & Forgetting-Aware (`FAMA`) Leaderboard

| System | All-38 Judge Acc. | Wilson 95% CI | Substring EM | Token F1 | Overwritten FAMA (`n=17`) | Stale Leakage (`↓`) | Query LLM Calls | Retrieval ms | Ingest LLM Calls | Ingest Time (s) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Flat Vector RAG | 78.95% | [63.65%, 88.93%] | 81.58% | 0.7900 | **94.12%** | 5.88% | 0.00 | 70.58 | 0 | 0.1 |
| Mem0 v2 (`mem0ai` + PG `pgvector`) | 78.95% | [63.65%, 88.93%] | 81.58% | 0.7816 | **100.00%** | 0.00% | 0.00 | 279.84 | 19 | 1585.2 |
| LangMem (`langmem` + LangGraph `BaseStore`) | 7.89% | [2.72%, 20.80%] | 5.26% | 0.0702 | **0.00%** | 52.94% | 0.00 | 41.75 | 19 | 1101.6 |
| Zep Graphiti (`graphiti-core` + Neo4j 5) | 78.95% | [63.65%, 88.93%] | 78.95% | 0.7895 | **94.12%** | 5.88% | 0.00 | 122.60 | 489 | 10383.4 |
| Microsoft Memora (`microsoft/Memora` Prompted Policy) | 42.11% | [27.85%, 57.81%] | 42.11% | 0.3954 | **35.29%** | 41.18% | 1.66 | 47748.91 | 135 | 2741.2 |
| `agentic-composite-memory` (Zero-LLM Iterative) | 89.47% | [75.87%, 95.83%] | 89.47% | 0.8947 | **100.00%** | 0.00% | 0.00 | 389.11 | 0 | 3.5 |
| `agentic-composite-memory` (Dual-Layer + PyTorch GRPO) | 89.47% | [75.87%, 95.83%] | 89.47% | 0.8947 | **100.00%** | 0.00% | 0.00 | 827.15 | 210 | 2105.1 |

## 2. Breakdown by Conflict Competency Bucket (`gemma3:27b` Judge Accuracy)

| Bucket | n | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `acm_zero_llm` | `acm_grpo_dual` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mh_compositional_conflict` | 13 | 46.15% | 38.46% | 0.00% | 46.15% | 23.08% | 69.23% | 69.23% |
| `sh_conflict_update` | 17 | 94.12% | 100.00% | 0.00% | 94.12% | 41.18% | 100.00% | 100.00% |
| `sh_retention_control` | 8 | 100.00% | 100.00% | 37.50% | 100.00% | 75.00% | 100.00% | 100.00% |

## 3. Paired Exact Two-Sided McNemar Comparisons — All Questions (`n = 38`, Wins & Losses Symmetric)

| Comparison | Δ Judge Acc. (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_zero_llm_vs_flat_rag` | +10.52 | 6 | 2 | 0.2891 |
| `acm_zero_llm_vs_mem0_v2` | +10.52 | 5 | 1 | 0.2188 |
| `acm_zero_llm_vs_langmem` | +81.58 | 31 | 0 | 0 |
| `acm_zero_llm_vs_zep_graphiti` | +10.52 | 6 | 2 | 0.2891 |
| `acm_zero_llm_vs_microsoft_memora` | +47.36 | 18 | 0 | 8e-06 |
| `acm_zero_llm_vs_acm_grpo_dual` | +0.00 | 2 | 2 | 1 |
| `acm_grpo_dual_vs_flat_rag` | +10.52 | 4 | 0 | 0.125 |
| `acm_grpo_dual_vs_mem0_v2` | +10.52 | 4 | 0 | 0.125 |
| `acm_grpo_dual_vs_langmem` | +81.58 | 31 | 0 | 0 |
| `acm_grpo_dual_vs_zep_graphiti` | +10.52 | 5 | 1 | 0.2188 |
| `acm_grpo_dual_vs_microsoft_memora` | +47.36 | 18 | 0 | 8e-06 |
| `acm_grpo_dual_vs_acm_zero_llm` | +0.00 | 2 | 2 | 1 |

## 4. Paired Exact Two-Sided McNemar Comparisons — FAMA on Overwritten Facts (`n = 17`)

| Comparison | Δ FAMA (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_zero_llm_vs_flat_rag` | +5.88 | 1 | 0 | 1 |
| `acm_zero_llm_vs_mem0_v2` | +0.00 | 0 | 0 | 1 |
| `acm_zero_llm_vs_langmem` | +100.00 | 17 | 0 | 1.5e-05 |
| `acm_zero_llm_vs_zep_graphiti` | +5.88 | 1 | 0 | 1 |
| `acm_zero_llm_vs_microsoft_memora` | +64.71 | 11 | 0 | 0.000977 |
| `acm_zero_llm_vs_acm_grpo_dual` | +0.00 | 0 | 0 | 1 |
| `acm_grpo_dual_vs_flat_rag` | +5.88 | 1 | 0 | 1 |
| `acm_grpo_dual_vs_mem0_v2` | +0.00 | 0 | 0 | 1 |
| `acm_grpo_dual_vs_langmem` | +100.00 | 17 | 0 | 1.5e-05 |
| `acm_grpo_dual_vs_zep_graphiti` | +5.88 | 1 | 0 | 1 |
| `acm_grpo_dual_vs_microsoft_memora` | +64.71 | 11 | 0 | 0.000977 |
| `acm_grpo_dual_vs_acm_zero_llm` | +0.00 | 0 | 0 | 1 |

