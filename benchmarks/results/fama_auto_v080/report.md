# Unmodified Public `MemoryAgentBench` Conflict-Resolution & Forgetting-Aware (`FAMA`) Results

- Dataset: `ai-hyz/MemoryAgentBench` (`Conflict_Resolution_0.parquet`, SHA-256 `24d5c3f09ce0ce15...`)
- Stream: `455` sequential counterfactual facts across `19` dated sessions (`n = 100` questions: `55` overwritten SH + `45` retention/multi-hop)
- Versions: `agentic-composite-memory==0.8.0` | `mem0ai==2.2.1` | `langmem==0.0.30` | `graphiti-core==1.0.1` | `microsoft/Memora@dec3f8f2444e`

## 1. Overall Conflict-Resolution & Forgetting-Aware (`FAMA`) Leaderboard

| System | All-100 Judge Acc. | Wilson 95% CI | Substring EM | Token F1 | Overwritten FAMA (`n=55`) | Stale Leakage (`↓`) | Query LLM Calls | Retrieval ms | Ingest LLM Calls | Ingest Time (s) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Flat Vector RAG | 78.00% | [68.93%, 85.00%] | 78.00% | 0.7800 | **90.91%** | 7.27% | 0.00 | 62.90 | 0 | 0.1 |
| Mem0 v2 (`mem0ai` + PG `pgvector`) | 76.00% | [66.77%, 83.31%] | 76.00% | 0.7600 | **89.09%** | 9.09% | 0.00 | 179.35 | 19 | 157.9 |
| LangMem (`langmem` + LangGraph `BaseStore`) | 1.00% | [0.18%, 5.45%] | 1.00% | 0.0150 | **1.82%** | 21.82% | 0.00 | 49.01 | 42 | 245.3 |
| Zep Graphiti (`graphiti-core` + Neo4j 5) | 72.00% | [62.51%, 79.86%] | 72.00% | 0.7200 | **87.27%** | 10.91% | 0.00 | 136.00 | 743 | 1581.6 |
| Microsoft Memora (`microsoft/Memora` Prompted Policy) | 78.00% | [68.93%, 85.00%] | 80.00% | 0.7855 | **85.45%** | 12.73% | 1.06 | 7546.76 | 310 | 727.3 |
| `agentic-composite-memory` (Zero-LLM Iterative) | 81.00% | [72.22%, 87.49%] | 82.00% | 0.8159 | **85.45%** | 14.55% | 0.00 | 929.00 | 0 | 4.4 |
| `agentic-composite-memory` (Dual-Layer + PyTorch GRPO) | 87.00% | [79.02%, 92.24%] | 86.00% | 0.8583 | **92.73%** | 7.27% | 0.00 | 447.21 | 210 | 314.9 |

## 2. Breakdown by Conflict Competency Bucket (`qwen2.5:14b` Judge Accuracy)

| Bucket | n | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `acm_zero_llm` | `acm_grpo_dual` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mh_compositional_conflict` | 30 | 43.33% | 43.33% | 0.00% | 30.00% | 53.33% | 63.33% | 70.00% |
| `sh_conflict_update` | 55 | 90.91% | 89.09% | 1.82% | 87.27% | 85.45% | 85.45% | 92.73% |
| `sh_retention_control` | 15 | 100.00% | 93.33% | 0.00% | 100.00% | 100.00% | 100.00% | 100.00% |

## 3. Paired Exact Two-Sided McNemar Comparisons — All Questions (`n = 100`, Wins & Losses Symmetric)

| Comparison | Δ Judge Acc. (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_zero_llm_vs_flat_rag` | +3.00 | 10 | 7 | 0.6291 |
| `acm_zero_llm_vs_mem0_v2` | +5.00 | 13 | 8 | 0.3833 |
| `acm_zero_llm_vs_langmem` | +80.00 | 80 | 0 | 0 |
| `acm_zero_llm_vs_zep_graphiti` | +9.00 | 16 | 7 | 0.09314 |
| `acm_zero_llm_vs_microsoft_memora` | +3.00 | 12 | 9 | 0.6636 |
| `acm_zero_llm_vs_acm_grpo_dual` | -6.00 | 4 | 10 | 0.1796 |
| `acm_grpo_dual_vs_flat_rag` | +9.00 | 12 | 3 | 0.03516 |
| `acm_grpo_dual_vs_mem0_v2` | +11.00 | 14 | 3 | 0.01273 |
| `acm_grpo_dual_vs_langmem` | +86.00 | 86 | 0 | 0 |
| `acm_grpo_dual_vs_zep_graphiti` | +15.00 | 18 | 3 | 0.00149 |
| `acm_grpo_dual_vs_microsoft_memora` | +9.00 | 12 | 3 | 0.03516 |
| `acm_grpo_dual_vs_acm_zero_llm` | +6.00 | 10 | 4 | 0.1796 |

## 4. Paired Exact Two-Sided McNemar Comparisons — FAMA on Overwritten Facts (`n = 55`)

| Comparison | Δ FAMA (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_zero_llm_vs_flat_rag` | -5.46 | 3 | 6 | 0.5078 |
| `acm_zero_llm_vs_mem0_v2` | -3.64 | 5 | 7 | 0.7744 |
| `acm_zero_llm_vs_langmem` | +83.63 | 46 | 0 | 0 |
| `acm_zero_llm_vs_zep_graphiti` | -1.82 | 5 | 6 | 1 |
| `acm_zero_llm_vs_microsoft_memora` | +0.00 | 7 | 7 | 1 |
| `acm_zero_llm_vs_acm_grpo_dual` | -7.28 | 1 | 5 | 0.2188 |
| `acm_grpo_dual_vs_flat_rag` | +1.82 | 3 | 2 | 1 |
| `acm_grpo_dual_vs_mem0_v2` | +3.64 | 4 | 2 | 0.6875 |
| `acm_grpo_dual_vs_langmem` | +90.91 | 50 | 0 | 0 |
| `acm_grpo_dual_vs_zep_graphiti` | +5.46 | 6 | 3 | 0.5078 |
| `acm_grpo_dual_vs_microsoft_memora` | +7.28 | 6 | 2 | 0.2891 |
| `acm_grpo_dual_vs_acm_zero_llm` | +7.28 | 5 | 1 | 0.2188 |

