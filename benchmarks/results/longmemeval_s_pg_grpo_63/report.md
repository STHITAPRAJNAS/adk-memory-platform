# LongMemEval Unmodified Public Benchmark Results

- Dataset: `longmemeval_s_cleaned.json` (SHA-256 `d6f21ea9d60a0d56...`)
- Paired Histories Evaluated: **63** (Mean Full-Context Haystack: **~121,838 tokens** per question)
- Backend: `postgres` | Embeddings: `nomic-embed-text` | Answerer: `qwen3:8b` | Independent Judge: `qwen2.5:14b` | top-K = 10

## Overall Performance

| Arm | LLM-Judge Acc. | Wilson 95% CI | Session Recall@K | Token F1 | Prompt Tokens | Compression vs Full | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 71.43% | [59.30%, 81.10%] | 95.40% | 0.3015 | 2118.5 | 98.26% | 58.84 |
| `harmonic_rrf` | 71.43% | [59.30%, 81.10%] | 94.78% | 0.2875 | 2322.2 | 98.09% | 187.39 |
| `iterative_policy` | 52.38% | [40.27%, 64.22%] | 96.45% | 0.1876 | 2704.3 | 97.78% | 542.79 |
| `grpo_policy` | 66.67% | [54.37%, 77.05%] | 94.78% | 0.2588 | 2967.7 | 97.56% | 1218.67 |

## Paired Statistical Comparisons (Exact Two-Sided McNemar — Wins AND Losses Reported)

| Comparison (`X vs Y`) | Acc Delta (pp) | `X`-only Wins | `Y`-only Losses | Exact McNemar `p` | Session Recall Delta (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf_vs_flat_rag` | +0.00 | 3 | 3 | 1 | -0.62 |
| `iterative_policy_vs_flat_rag` | -19.05 | 3 | 15 | 0.007538 | +1.05 |
| `iterative_policy_vs_harmonic_rrf` | -19.05 | 4 | 16 | 0.01182 | +1.67 |
| `grpo_policy_vs_flat_rag` | -4.76 | 4 | 7 | 0.5488 | -0.62 |
| `grpo_policy_vs_harmonic_rrf` | -4.76 | 3 | 6 | 0.5078 | +0.00 |
| `grpo_policy_vs_iterative_policy` | +14.29 | 13 | 4 | 0.04904 | -1.67 |

## Breakdown by Official LongMemEval Capability (`question_type` + `abstention`)

| Capability | n | `flat_rag` | `harmonic_rrf` | `iterative_policy` | `grpo_policy` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `abstention` | 9 | 100.00% | 100.00% | 100.00% | 100.00% |
| `knowledge-update` | 9 | 77.78% | 66.67% | 88.89% | 55.56% |
| `multi-session` | 9 | 33.33% | 11.11% | 22.22% | 22.22% |
| `single-session-assistant` | 9 | 88.89% | 88.89% | 33.33% | 88.89% |
| `single-session-preference` | 9 | 55.56% | 66.67% | 44.44% | 66.67% |
| `single-session-user` | 9 | 88.89% | 88.89% | 44.44% | 77.78% |
| `temporal-reasoning` | 9 | 55.56% | 77.78% | 33.33% | 55.56% |
