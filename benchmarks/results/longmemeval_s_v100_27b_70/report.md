# LongMemEval Unmodified Public Benchmark Results

- Dataset: `longmemeval_s_cleaned.json` (SHA-256 `d6f21ea9d60a0d56...`)
- Paired Histories Evaluated: **70** (Mean Full-Context Haystack: **~122,042 tokens** per question)
- Backend: `postgres` | Embeddings: `nomic-embed-text` | Answerer: `qwen3.8:27b` | Independent Judge: `gemma3:27b` | top-K = 10

## Overall Performance

| Arm | LLM-Judge Acc. | Wilson 95% CI | Session Recall@K | Token F1 | Prompt Tokens | Compression vs Full | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 81.43% | [70.77%, 88.81%] | 95.53% | 0.4744 | 2184.5 | 98.21% | 63.95 |
| `harmonic_rrf` | 88.57% | [79.04%, 94.09%] | 94.97% | 0.4968 | 2374.0 | 98.05% | 164.32 |
| `iterative_policy` | 84.29% | [74.01%, 90.99%] | 96.47% | 0.4642 | 4565.8 | 96.26% | 531.99 |
| `grpo_policy` | 84.29% | [74.01%, 90.99%] | 94.97% | 0.5163 | 3292.1 | 97.30% | 415.63 |

## Paired Statistical Comparisons (Exact Two-Sided McNemar — Wins AND Losses Reported)

| Comparison (`X vs Y`) | Acc Delta (pp) | `X`-only Wins | `Y`-only Losses | Exact McNemar `p` | Session Recall Delta (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +7.14 | 5 | 0 | 0.0625 | -0.56 |
| `iterative_policy_vs_flat_rag` | +2.86 | 4 | 2 | 0.6875 | +0.94 |
| `iterative_policy_vs_harmonic_rrf` | -4.28 | 1 | 4 | 0.375 | +1.50 |
| `grpo_policy_vs_flat_rag` | +2.86 | 3 | 1 | 0.625 | -0.56 |
| `grpo_policy_vs_harmonic_rrf` | -4.28 | 0 | 3 | 0.25 | +0.00 |
| `grpo_policy_vs_iterative_policy` | +0.00 | 2 | 2 | 1 | -1.50 |

## Breakdown by Official LongMemEval Capability (`question_type` + `abstention`)

| Capability | n | `flat_rag` | `harmonic_rrf` | `iterative_policy` | `grpo_policy` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `abstention` | 10 | 90.00% | 100.00% | 90.00% | 90.00% |
| `knowledge-update` | 10 | 90.00% | 90.00% | 90.00% | 90.00% |
| `multi-session` | 10 | 60.00% | 70.00% | 60.00% | 70.00% |
| `single-session-assistant` | 10 | 100.00% | 100.00% | 100.00% | 100.00% |
| `single-session-preference` | 10 | 80.00% | 90.00% | 70.00% | 80.00% |
| `single-session-user` | 10 | 100.00% | 100.00% | 100.00% | 100.00% |
| `temporal-reasoning` | 10 | 50.00% | 70.00% | 80.00% | 60.00% |
