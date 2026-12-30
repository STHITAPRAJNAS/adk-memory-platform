# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **64** (excluding category 5 adversarial)
- Embeddings: `nomic-embed-text` | Backend: `postgres` | Answerer: `qwen3.8:27b` | Judge: `gemma3:27b` | top-K = 12

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 68.75% | [56.61, 78.77] | 0.4103 | 0.5141 | 12.0 | 856.2 | 96.24 |
| `harmonic_rrf` | 68.75% | [56.61, 78.77] | 0.4087 | 0.5271 | 12.0 | 867.5 | 101.76 |
| `iterative_policy` | 78.12% | [66.57, 86.50] | 0.4684 | 0.5844 | 27.23 | 1804.0 | 365.85 |
| `grpo_policy` | 75.00% | [63.18, 83.99] | 0.4542 | 0.5753 | 19.31 | 1258.2 | 225.76 |

## Paired Comparisons (exact McNemar)

| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +0.00 | 2 | 2 | 1 | +1.30 | 2 | 1 | 1 |
| `iterative_policy_vs_flat_rag` | +9.38 | 8 | 2 | 0.1094 | +7.03 | 6 | 1 | 0.125 |
| `iterative_policy_vs_harmonic_rrf` | +9.38 | 8 | 2 | 0.1094 | +5.73 | 4 | 0 | 0.125 |
| `grpo_policy_vs_flat_rag` | +6.25 | 5 | 1 | 0.2188 | +6.12 | 5 | 1 | 0.2188 |
| `grpo_policy_vs_harmonic_rrf` | +6.25 | 6 | 2 | 0.2891 | +4.82 | 3 | 0 | 0.25 |
| `grpo_policy_vs_iterative_policy` | -3.12 | 1 | 3 | 0.625 | -0.91 | 0 | 1 | 1 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `iterative_policy` | `grpo_policy` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1_multi_hop | 16 | 62.50% | 56.25% | 81.25% | 81.25% |
| 2_temporal | 16 | 68.75% | 62.50% | 75.00% | 68.75% |
| 3_open_domain | 16 | 56.25% | 62.50% | 56.25% | 56.25% |
| 4_single_hop | 16 | 87.50% | 93.75% | 100.00% | 93.75% |

Iterative-policy action counts: `{'DECOMPOSE_QUERY': 64, 'INIT_RETRIEVE': 64, 'EXPAND': 175, 'HYDRATE_NEIGHBORS': 64, 'RE_QUERY': 14, 'STOP': 2}`
GRPO-policy action counts: `{'DECOMPOSE_QUERY': 64, 'INIT_RETRIEVE': 64, 'STOP': 59, 'HYDRATE_NEIGHBORS': 64, 'EXPAND': 33, 'RE_QUERY': 9}`

Ingestion totals: `{'sessions_ingested': 234, 'reconciliation_db_fetches': 234, 'reconciliation_ms_total': 11033.88, 'atomic_commit_ms_total': 40121.89, 'ingest_ms': 57493.6, 'turns_in_dataset': 5094, 'episodes_stored': 5090, 'raw_turns_stored': 5090, 'parent_segments_stored': 0, 'atomic_facts_stored': 0, 'turns_dropped_by_reconciliation_noop': 4, 'episodes_superseded_by_reconciliation': 7, 'episodes_marked_ephemeral': 1, 'cue_anchors_indexed': 11543}`
