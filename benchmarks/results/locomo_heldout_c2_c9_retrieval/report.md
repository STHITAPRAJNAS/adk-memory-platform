# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **1307** (excluding category 5 adversarial)
- Embeddings: `nomic-embed-text` | Answerer: `None` | Judge: `None` | top-K = 10

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 0.00% | [0.00, 0.29] | 0.0000 | 0.6384 | 10.0 | 0.0 | 31.66 |
| `harmonic_rrf` | 0.00% | [0.00, 0.29] | 0.0000 | 0.6376 | 10.0 | 0.0 | 83.85 |
| `memora_policy` | 0.00% | [0.00, 0.29] | 0.0000 | 0.6601 | 17.71 | 0.0 | 774.75 |

## Paired Comparisons (exact McNemar)

| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +0.00 | 0 | 0 | 1 | -0.08 | 0 | 1 | 1 |
| `memora_policy_vs_flat_rag` | +0.00 | 0 | 0 | 1 | +2.17 | 25 | 1 | 1e-06 |
| `memora_policy_vs_harmonic_rrf` | +0.00 | 0 | 0 | 1 | +2.25 | 25 | 0 | 0 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `memora_policy` |
| :--- | ---: | ---: | ---: | ---: |
| 1_multi_hop | 239 | 0.00% | 0.00% | 0.00% |
| 2_temporal | 258 | 0.00% | 0.00% | 0.00% |
| 3_open_domain | 83 | 0.00% | 0.00% | 0.00% |
| 4_single_hop | 727 | 0.00% | 0.00% | 0.00% |

Memora-policy action counts: `{'INIT_RETRIEVE': 1307, 'EXPAND': 2542, 'RE_QUERY': 478, 'STOP': 452}`

Ingestion totals: `{'turns_in_dataset': 5094, 'episodes_stored': 5092, 'turns_dropped_by_reconciliation_noop': 2, 'episodes_superseded_by_reconciliation': 6, 'episodes_marked_ephemeral': 1, 'cue_anchors_indexed': 11544}`
