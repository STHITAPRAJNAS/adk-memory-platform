# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **1307** (excluding category 5 adversarial)
- Embeddings: `nomic-embed-text` | Backend: `postgres` | Answerer: `qwen3:8b` | Judge: `qwen2.5:14b` | top-K = 10

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 58.68% | [55.99, 61.32] | 0.4252 | 0.6384 | 10.0 | 726.3 | 77.88 |
| `harmonic_rrf` | 60.67% | [58.00, 63.29] | 0.4299 | 0.654 | 10.0 | 739.0 | 115.89 |
| `iterative_policy` | 63.96% | [61.32, 66.52] | 0.4582 | 0.7224 | 23.18 | 1557.2 | 445.4 |

## Paired Comparisons (exact McNemar)

| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +1.99 | 99 | 73 | 0.0563 | +1.55 | 59 | 40 | 0.0699 |
| `iterative_policy_vs_flat_rag` | +5.28 | 146 | 77 | 4e-06 | +8.40 | 133 | 27 | 0 |
| `iterative_policy_vs_harmonic_rrf` | +3.29 | 116 | 73 | 0.002166 | +6.84 | 93 | 6 | 0 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `iterative_policy` |
| :--- | ---: | ---: | ---: | ---: |
| 1_multi_hop | 239 | 46.03% | 49.37% | 51.46% |
| 2_temporal | 258 | 44.19% | 43.80% | 44.96% |
| 3_open_domain | 83 | 30.12% | 38.55% | 38.55% |
| 4_single_hop | 727 | 71.25% | 72.90% | 77.72% |

Iterative-policy action counts: `{'DECOMPOSE_QUERY': 1307, 'INIT_RETRIEVE': 1307, 'EXPAND': 3729, 'HYDRATE_NEIGHBORS': 1304, 'STOP': 85, 'RE_QUERY': 47}`

Ingestion totals: `{'sessions_ingested': 234, 'reconciliation_db_fetches': 234, 'reconciliation_ms_total': 6415.61, 'atomic_commit_ms_total': 58329.95, 'ingest_ms': 68340.5, 'turns_in_dataset': 5094, 'episodes_stored': 5092, 'turns_dropped_by_reconciliation_noop': 2, 'episodes_superseded_by_reconciliation': 5, 'episodes_marked_ephemeral': 1, 'cue_anchors_indexed': 11544}`
