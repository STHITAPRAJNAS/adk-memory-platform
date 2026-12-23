# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **1307** (excluding category 5 adversarial)
- Embeddings: `nomic-embed-text` | Backend: `postgres` | Answerer: `None` | Judge: `None` | top-K = 10

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 0.00% | [0.00, 0.29] | 0.0000 | 0.6384 | 10.0 | 0.0 | 79.29 |
| `harmonic_rrf` | 0.00% | [0.00, 0.29] | 0.0000 | 0.6537 | 10.0 | 0.0 | 119.43 |
| `iterative_policy` | 0.00% | [0.00, 0.29] | 0.0000 | 0.7239 | 23.17 | 0.0 | 425.7 |

## Paired Comparisons (exact McNemar)

| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +0.00 | 0 | 0 | 1 | +1.53 | 60 | 42 | 0.09184 |
| `iterative_policy_vs_flat_rag` | +0.00 | 0 | 0 | 1 | +8.55 | 135 | 28 | 0 |
| `iterative_policy_vs_harmonic_rrf` | +0.00 | 0 | 0 | 1 | +7.02 | 96 | 7 | 0 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `iterative_policy` |
| :--- | ---: | ---: | ---: | ---: |
| 1_multi_hop | 239 | 0.00% | 0.00% | 0.00% |
| 2_temporal | 258 | 0.00% | 0.00% | 0.00% |
| 3_open_domain | 83 | 0.00% | 0.00% | 0.00% |
| 4_single_hop | 727 | 0.00% | 0.00% | 0.00% |

Iterative-policy action counts: `{'DECOMPOSE_QUERY': 1307, 'INIT_RETRIEVE': 1307, 'EXPAND': 3727, 'HYDRATE_NEIGHBORS': 1304, 'STOP': 86, 'RE_QUERY': 47}`

Ingestion totals: `{'sessions_ingested': 234, 'reconciliation_db_fetches': 234, 'reconciliation_ms_total': 6415.61, 'atomic_commit_ms_total': 58329.95, 'ingest_ms': 68340.5, 'turns_in_dataset': 5094, 'episodes_stored': 5092, 'turns_dropped_by_reconciliation_noop': 2, 'episodes_superseded_by_reconciliation': 5, 'episodes_marked_ephemeral': 1, 'cue_anchors_indexed': 11544}`
