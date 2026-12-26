# Unmodified Public `MemoryAgentBench` Conflict-Resolution & Forgetting-Aware (`FAMA`) Results

- Dataset: `ai-hyz/MemoryAgentBench` (`Conflict_Resolution_0.parquet`, SHA-256 `24d5c3f09ce0ce15...`)
- Stream: `455` sequential counterfactual facts across `19` dated sessions (`n = 100` questions: `55` overwritten SH + `45` retention/multi-hop)
- Versions: `agentic-composite-memory==0.7.0` | `mem0ai==2.2.1` | `langmem==0.0.30` | `graphiti-core==1.0.1` | `microsoft/Memora@dec3f8f2444e`

## 1. Overall Conflict-Resolution & Forgetting-Aware (`FAMA`) Leaderboard

| System | All-100 Judge Acc. | Wilson 95% CI | Substring EM | Token F1 | Overwritten FAMA (`n=55`) | Stale Leakage (`↓`) | Query LLM Calls | Retrieval ms | Ingest LLM Calls | Ingest Time (s) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Flat Vector RAG | 78.00% | [68.93%, 85.00%] | 78.00% | 0.7800 | **94.55%** | 3.64% | 0.00 | 63.09 | 0 | 11.9 |
| Mem0 v2 (`mem0ai` + PG `pgvector`) | 75.00% | [65.70%, 82.45%] | 76.00% | 0.7550 | **85.45%** | 12.73% | 0.00 | 59.57 | 19 | 157.9 |
| LangMem (`langmem` + LangGraph `BaseStore`) | 5.00% | [2.15%, 11.18%] | 5.00% | 0.0587 | **3.64%** | 14.55% | 0.00 | 48.20 | 34 | 205.8 |
| Zep Graphiti (`graphiti-core` + Neo4j 5) | 74.00% | [64.63%, 81.60%] | 75.00% | 0.7405 | **90.91%** | 9.09% | 0.00 | 113.40 | 743 | 1581.6 |
| Microsoft Memora (`microsoft/Memora` Prompted Policy) | 74.00% | [64.63%, 81.60%] | 75.00% | 0.7404 | **81.82%** | 10.91% | 1.05 | 821.18 | 329 | 733.3 |
| `agentic-composite-memory` (Zero-LLM Iterative) | 78.00% | [68.93%, 85.00%] | 78.00% | 0.7800 | **94.55%** | 5.45% | 0.00 | 199.79 | 0 | 3.8 |
| `agentic-composite-memory` (Dual-Layer + PyTorch GRPO) | 77.00% | [67.85%, 84.16%] | 76.00% | 0.7600 | **94.55%** | 5.45% | 0.00 | 757.76 | 210 | 354.6 |

## 2. Breakdown by Conflict Competency Bucket (`qwen2.5:14b` Judge Accuracy)

| Bucket | n | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `acm_zero_llm` | `acm_grpo_dual` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mh_compositional_conflict` | 30 | 36.67% | 46.67% | 3.33% | 33.33% | 50.00% | 36.67% | 33.33% |
| `sh_conflict_update` | 55 | 94.55% | 85.45% | 3.64% | 90.91% | 81.82% | 94.55% | 94.55% |
| `sh_retention_control` | 15 | 100.00% | 93.33% | 13.33% | 93.33% | 93.33% | 100.00% | 100.00% |

## 3. Paired Exact Two-Sided McNemar Comparisons — All Questions (`n = 100`, Wins & Losses Symmetric)

| Comparison | Δ Judge Acc. (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_zero_llm_vs_flat_rag` | +0.00 | 4 | 4 | 1 |
| `acm_zero_llm_vs_mem0_v2` | +3.00 | 8 | 5 | 0.5811 |
| `acm_zero_llm_vs_langmem` | +73.00 | 73 | 0 | 0 |
| `acm_zero_llm_vs_zep_graphiti` | +4.00 | 7 | 3 | 0.3438 |
| `acm_zero_llm_vs_microsoft_memora` | +4.00 | 12 | 8 | 0.5034 |
| `acm_zero_llm_vs_acm_grpo_dual` | +1.00 | 5 | 4 | 1 |
| `acm_grpo_dual_vs_flat_rag` | -1.00 | 3 | 4 | 1 |
| `acm_grpo_dual_vs_mem0_v2` | +2.00 | 8 | 6 | 0.7905 |
| `acm_grpo_dual_vs_langmem` | +72.00 | 72 | 0 | 0 |
| `acm_grpo_dual_vs_zep_graphiti` | +3.00 | 7 | 4 | 0.5488 |
| `acm_grpo_dual_vs_microsoft_memora` | +3.00 | 10 | 7 | 0.6291 |
| `acm_grpo_dual_vs_acm_zero_llm` | -1.00 | 4 | 5 | 1 |

## 4. Paired Exact Two-Sided McNemar Comparisons — FAMA on Overwritten Facts (`n = 55`)

| Comparison | Δ FAMA (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar `p` |
| :--- | ---: | ---: | ---: | ---: |
| `acm_zero_llm_vs_flat_rag` | +0.00 | 2 | 2 | 1 |
| `acm_zero_llm_vs_mem0_v2` | +9.10 | 6 | 1 | 0.125 |
| `acm_zero_llm_vs_langmem` | +90.91 | 50 | 0 | 0 |
| `acm_zero_llm_vs_zep_graphiti` | +3.64 | 4 | 2 | 0.6875 |
| `acm_zero_llm_vs_microsoft_memora` | +12.73 | 9 | 2 | 0.06543 |
| `acm_zero_llm_vs_acm_grpo_dual` | +0.00 | 2 | 2 | 1 |
| `acm_grpo_dual_vs_flat_rag` | +0.00 | 1 | 1 | 1 |
| `acm_grpo_dual_vs_mem0_v2` | +9.10 | 6 | 1 | 0.125 |
| `acm_grpo_dual_vs_langmem` | +90.91 | 50 | 0 | 0 |
| `acm_grpo_dual_vs_zep_graphiti` | +3.64 | 3 | 1 | 0.625 |
| `acm_grpo_dual_vs_microsoft_memora` | +12.73 | 9 | 2 | 0.06543 |
| `acm_grpo_dual_vs_acm_zero_llm` | +0.00 | 2 | 2 | 1 |

