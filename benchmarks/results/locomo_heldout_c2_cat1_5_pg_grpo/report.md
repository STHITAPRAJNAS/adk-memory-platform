# LoCoMo Paired Retrieval Ablation Results

- Dataset: LoCoMo `locomo10.json` (SHA-256 `79fa87e90f040813...`)
- Paired questions: **193** (including category 5 adversarial)
- Embeddings: `nomic-embed-text` | Backend: `postgres` | Answerer: `qwen3:8b` | Judge: `qwen2.5:14b` | top-K = 10

## Overall

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 65.80% | [58.86, 72.13] | 0.4095 | 0.7153 | 10.0 | 871.7 | 114.65 |
| `harmonic_rrf` | 70.47% | [63.68, 76.45] | 0.3787 | 0.3365 | 10.0 | 877.5 | 303.44 |
| `iterative_policy` | 70.47% | [63.68, 76.45] | 0.4199 | 0.7243 | 14.39 | 1679.4 | 873.69 |
| `grpo_policy` | 72.54% | [65.85, 78.35] | 0.4126 | 0.7396 | 12.84 | 1573.4 | 939.93 |

## Paired Comparisons (exact McNemar)

| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +4.66 | 29 | 20 | 0.2529 | -37.88 | 0 | 71 | 0 |
| `iterative_policy_vs_flat_rag` | +4.66 | 31 | 22 | 0.2717 | +0.90 | 27 | 27 | 1 |
| `iterative_policy_vs_harmonic_rrf` | +0.00 | 12 | 12 | 1 | +38.77 | 71 | 0 | 0 |
| `grpo_policy_vs_flat_rag` | +6.74 | 31 | 18 | 0.08543 | +2.43 | 26 | 23 | 0.7754 |
| `grpo_policy_vs_harmonic_rrf` | +2.07 | 16 | 12 | 0.5716 | +40.30 | 74 | 0 | 0 |
| `grpo_policy_vs_iterative_policy` | +2.07 | 9 | 5 | 0.4239 | +1.53 | 8 | 5 | 0.5811 |

## By Category (LLM-Judge Accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `iterative_policy` | `grpo_policy` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1_multi_hop | 31 | 54.84% | 58.06% | 58.06% | 58.06% |
| 2_temporal | 27 | 55.56% | 70.37% | 70.37% | 70.37% |
| 3_open_domain | 8 | 12.50% | 25.00% | 25.00% | 25.00% |
| 4_single_hop | 86 | 74.42% | 72.09% | 76.74% | 79.07% |
| 5_adversarial | 41 | 73.17% | 85.37% | 75.61% | 80.49% |

Iterative-policy action counts: `{'DECOMPOSE_QUERY': 193, 'INIT_RETRIEVE': 193, 'EXPAND': 564, 'HYDRATE_PARENTS': 109, 'RE_QUERY': 13, 'HYDRATE_NEIGHBORS': 88, 'STOP': 1}`
GRPO-policy action counts: `{'DECOMPOSE_QUERY': 193, 'INIT_RETRIEVE': 193, 'EXPAND': 255, 'HYDRATE_PARENTS': 184, 'STOP': 128, 'HYDRATE_NEIGHBORS': 90, 'RE_QUERY': 1}`

Ingestion totals: `{'sessions_ingested': 32, 'reconciliation_db_fetches': 32, 'reconciliation_ms_total': 471.62, 'atomic_commit_ms_total': 27044.94, 'ingest_ms': 32147.7, 'turns_in_dataset': 663, 'episodes_stored': 1423, 'raw_turns_stored': 663, 'parent_segments_stored': 129, 'atomic_facts_stored': 631, 'turns_dropped_by_reconciliation_noop': 0, 'episodes_superseded_by_reconciliation': 8, 'episodes_marked_ephemeral': 0, 'cue_anchors_indexed': 3480}`
