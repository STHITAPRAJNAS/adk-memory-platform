# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **1540** (excluding category 5 adversarial)
- Embeddings: `nomic-embed-text` | Answerer: `qwen2.5:7b` | Judge: `qwen2.5:7b` | top-K = 10

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 59.61% | [57.14, 62.03] | 0.4119 | 0.6439 | 10.0 | 740.9 | 65.05 |
| `harmonic_rrf` | 29.68% | [27.45, 32.01] | 0.2085 | 0.1955 | 10.0 | 806.3 | 238.35 |
| `memora_policy` | 34.87% | [32.53, 37.29] | 0.2404 | 0.2508 | 18.38 | 1341.1 | 2658.37 |

## Paired Comparisons (exact McNemar)

| Comparison | Delta (pp) | X-only correct | Y-only correct | p-value |
| :--- | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | -29.94 | 86 | 547 | 0 |
| `memora_policy_vs_flat_rag` | -24.74 | 110 | 491 | 0 |
| `memora_policy_vs_harmonic_rrf` | +5.19 | 138 | 58 | 0 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `memora_policy` |
| :--- | ---: | ---: | ---: | ---: |
| 1_multi_hop | 282 | 49.29% | 23.76% | 29.08% |
| 2_temporal | 321 | 47.66% | 24.30% | 26.79% |
| 3_open_domain | 96 | 39.58% | 18.75% | 31.25% |
| 4_single_hop | 841 | 69.92% | 34.96% | 40.31% |

Memora-policy action counts: `{'INIT_RETRIEVE': 1540, 'EXPAND': 4024, 'RE_QUERY': 230, 'STOP': 213}`

Ingestion totals: `{'turns_in_dataset': 5882, 'episodes_stored': 5880, 'turns_dropped_by_reconciliation_noop': 2, 'episodes_superseded_by_reconciliation': 5, 'episodes_marked_ephemeral': 3, 'cue_anchors_indexed': 15182}`
