# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **652** (excluding category 5 adversarial)
- Embeddings: `nomic-embed-text` | Backend: `postgres` | Answerer: `qwen3:8b` | Judge: `qwen2.5:14b` | top-K = 15

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 66.56% | [62.86, 70.08] | 0.4371 | 0.7106 | 15.0 | 1043.4 | 73.59 |
| `harmonic_rrf` | 70.40% | [66.78, 73.78] | 0.4488 | 0.4014 | 15.0 | 1010.1 | 241.89 |
| `iterative_policy` | 72.55% | [69.00, 75.83] | 0.4478 | 0.8436 | 25.76 | 3758.6 | 749.09 |

## Paired Comparisons (exact McNemar)

| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +3.83 | 95 | 70 | 0.06138 | -30.91 | 1 | 191 | 0 |
| `iterative_policy_vs_flat_rag` | +5.98 | 100 | 61 | 0.002635 | +13.30 | 94 | 22 | 0 |
| `iterative_policy_vs_harmonic_rrf` | +2.15 | 59 | 45 | 0.2022 | +44.21 | 263 | 1 | 0 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `iterative_policy` |
| :--- | ---: | ---: | ---: | ---: |
| 1_multi_hop | 129 | 51.94% | 56.59% | 62.79% |
| 2_temporal | 117 | 64.96% | 70.94% | 71.79% |
| 3_open_domain | 40 | 25.00% | 30.00% | 35.00% |
| 4_single_hop | 366 | 76.78% | 79.51% | 80.33% |

Iterative-policy action counts: `{'DECOMPOSE_QUERY': 652, 'INIT_RETRIEVE': 652, 'EXPAND': 1935, 'HYDRATE_PARENTS': 620, 'RE_QUERY': 16, 'HYDRATE_NEIGHBORS': 250, 'STOP': 3}`

Ingestion totals: `{'sessions_ingested': 118, 'reconciliation_db_fetches': 118, 'reconciliation_ms_total': 3804.12, 'atomic_commit_ms_total': 107409.0, 'ingest_ms': 2550058.5, 'turns_in_dataset': 2647, 'episodes_stored': 5824, 'raw_turns_stored': 2647, 'parent_segments_stored': 584, 'atomic_facts_stored': 2593, 'turns_dropped_by_reconciliation_noop': 0, 'episodes_superseded_by_reconciliation': 1, 'episodes_marked_ephemeral': 1, 'cue_anchors_indexed': 13503}`
