# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **351** (excluding category 5 adversarial)
- Embeddings: `nomic-embed-text` | Answerer: `qwen3:8b` | Judge: `qwen3:8b` | top-K = 10

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 71.51% | [66.57, 75.98] | 0.4160 | 0.6464 | 10.0 | 731.6 | 32.47 |
| `harmonic_rrf` | 76.07% | [71.34, 80.23] | 0.4386 | 0.6795 | 10.0 | 737.2 | 84.14 |
| `iterative_policy` | 78.63% | [74.05, 82.60] | 0.4577 | 0.7307 | 23.68 | 1579.9 | 918.13 |

## Paired Comparisons (exact McNemar)

| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +4.56 | 34 | 18 | 0.03648 | +3.31 | 20 | 10 | 0.09874 |
| `iterative_policy_vs_flat_rag` | +7.12 | 43 | 18 | 0.001868 | +8.43 | 33 | 8 | 0.000112 |
| `iterative_policy_vs_harmonic_rrf` | +2.56 | 25 | 16 | 0.211 | +5.12 | 17 | 2 | 0.000729 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `iterative_policy` |
| :--- | ---: | ---: | ---: | ---: |
| 1_multi_hop | 68 | 64.71% | 67.65% | 69.12% |
| 2_temporal | 67 | 56.72% | 67.16% | 70.15% |
| 3_open_domain | 19 | 47.37% | 57.89% | 57.89% |
| 4_single_hop | 197 | 81.22% | 83.76% | 86.80% |

Iterative-policy action counts: `{'DECOMPOSE_QUERY': 351, 'INIT_RETRIEVE': 351, 'EXPAND': 1046, 'HYDRATE_NEIGHBORS': 351, 'STOP': 2, 'RE_QUERY': 2}`

Ingestion totals: `{'turns_in_dataset': 1292, 'episodes_stored': 1292, 'turns_dropped_by_reconciliation_noop': 0, 'episodes_superseded_by_reconciliation': 1, 'episodes_marked_ephemeral': 1, 'cue_anchors_indexed': 2892}`
