# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **351** (excluding category 5 adversarial)
- Embeddings: `nomic-embed-text` | Answerer: `qwen3:8b` | Judge: `qwen3:8b` | top-K = 10

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 72.36% | [67.46, 76.78] | 0.4142 | 0.6464 | 10.0 | 731.6 | 32.33 |
| `harmonic_rrf` | 70.09% | [65.10, 74.64] | 0.4163 | 0.6464 | 10.0 | 732.4 | 81.3 |
| `memora_policy` | 71.51% | [66.57, 75.98] | 0.4302 | 0.6708 | 17.61 | 1175.0 | 719.53 |

## Paired Comparisons (exact McNemar)

| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | -2.28 | 9 | 17 | 0.1686 | +0.00 | 0 | 0 | 1 |
| `memora_policy_vs_flat_rag` | -0.85 | 17 | 20 | 0.7428 | +2.44 | 7 | 0 | 0.01562 |
| `memora_policy_vs_harmonic_rrf` | +1.42 | 17 | 12 | 0.4583 | +2.44 | 7 | 0 | 0.01562 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `memora_policy` |
| :--- | ---: | ---: | ---: | ---: |
| 1_multi_hop | 68 | 66.18% | 64.71% | 61.76% |
| 2_temporal | 67 | 61.19% | 50.75% | 49.25% |
| 3_open_domain | 19 | 47.37% | 52.63% | 52.63% |
| 4_single_hop | 197 | 80.71% | 80.20% | 84.26% |

Memora-policy action counts: `{'INIT_RETRIEVE': 351, 'EXPAND': 703, 'RE_QUERY': 119, 'STOP': 108}`

Ingestion totals: `{'turns_in_dataset': 1292, 'episodes_stored': 1292, 'turns_dropped_by_reconciliation_noop': 0, 'episodes_superseded_by_reconciliation': 1, 'episodes_marked_ephemeral': 1, 'cue_anchors_indexed': 2892}`
