# LongMemEval-S Unmodified Public Benchmark (~122K-Token Multi-Session Haystacks)

This page reports paired retrieval ablations on the **unmodified public `LongMemEval-S` dataset** ([`xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) `longmemeval_s_cleaned.json`, SHA-256 verified) executed against the production **PostgreSQL 16 (`pgvector` HNSW + FTS + fail-closed `platform_app_user` RLS)** storage backend across **two local open-weights model tiers**:
1. **`v1.0.0` Flagship 27B Evaluation (`n = 70` histories = `10` per official capability bucket, ~`8.54M` haystack tokens)**: `qwen3.8:27b` (`think=false`) answerer graded by an **independent cross-family 27B judge (`gemma3:27b`, Google Gemma 3 27B)** ([`benchmarks/results/longmemeval_s_v100_27b_70/`](../benchmarks/results/longmemeval_s_v100_27b_70/report.md)).
2. **8B Edge-GPU Baseline (`n = 63` histories = `9` per bucket)**: `qwen3:8b` (`think=false`) answerer graded by `qwen2.5:14b` ([`benchmarks/results/longmemeval_s_pg_grpo_63_ctx8k/`](../benchmarks/results/longmemeval_s_pg_grpo_63_ctx8k/report.md)), plus **zero-shot cross-dataset transfer** of our PyTorch `GRPORetrievalController` checkpoint (`grpo_locomo_c0_c1.pt`, trained strictly on LoCoMo Conversations 0 & 1 with zero LongMemEval training examples).

Per project engineering guidelines, **every win, loss, and statistical p-value is reported symmetrically**.

> [!TIP]
> **Headline `v1.0.0` 27B Result (`n = 70`, Mean Haystack `122,042` Tokens, Cross-Family `gemma3:27b` Judge):**
> - **Single-pass `harmonic_rrf` (Primary + Cue Anchors + Okapi BM25 on PostgreSQL 16 `NOBYPASSRLS`) reaches `88.57%` (`62 / 70`, Wilson 95% CI `[79.04%, 94.09%]`)**, outperforming `flat_rag` (`81.43%`, `57 / 70`) by **`+7.14 pp` (`5` wins vs. `0` losses, exact two-sided McNemar $p = 0.0625$)** while compressing **`122,042`-token** 50-session haystacks by **`98.05%`** (`2,374.0` prompt tokens) in **`164.32 ms`** with **`0` LLM calls at ingestion or query time**—achieving **`100.00%`** on `abstention`, `single-session-user`, and `single-session-assistant`, **`90.00%`** on `knowledge-update` and `single-session-preference`, and **`70.00%`** (`+20.00 pp` over `flat_rag`) on `temporal-reasoning`.
> - **Zero-shot `grpo_policy` and `iterative_policy` both reach `84.29%` (`+2.86 pp` over `flat_rag`)**, with **`grpo_policy` achieving the `#1` Token F1 (`0.5163`)** while cutting prompt tokens by **`-27.9%`** (`3,292.1` vs. `4,565.8`) and retrieval latency by **`-21.9%`** (`415.63 ms` vs. `531.99 ms`) vs. heuristic `iterative_policy`.

---

## 1. `v1.0.0` Flagship 27B Results (`qwen3.8:27b` Answerer + Cross-Family `gemma3:27b` Judge, `n = 70`, Mean Haystack `122,042` Tokens)

Evaluated on a deterministic (`--stratified-sample 70 --seed 42`, `10` histories × all `7` official capability buckets) slice of unmodified `longmemeval_s_cleaned.json` (`SHA-256: d6f21ea9d60a0d56...`) on live Docker PostgreSQL 16 (`platform_app_user` `NOBYPASSRLS`) with `--num-ctx 32768`. Zero answer errors and zero judge errors occurred across all `280` paired evaluations ([`benchmarks/results/longmemeval_s_v100_27b_70/report.md`](../benchmarks/results/longmemeval_s_v100_27b_70/report.md)).

### Overall Performance (`top-K = 10`, PostgreSQL `platform_app_user` RLS, `gemma3:27b` Cross-Family Judge)

| Arm | `gemma3:27b` Judge Acc. | Wilson 95% CI | Session Recall@10 | Token F1 | Prompt Tokens | Compression vs. `122.0K` Haystack | Postgres Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 81.43% | [70.77%, 88.81%] | 95.53% | 0.4744 | **2,184.5** | **98.21%** | **63.95** |
| **`harmonic_rrf`** | **88.57%** | **[79.04%, 94.09%]** | 94.97% | 0.4968 | 2,374.0 | 98.05% | 164.32 |
| `iterative_policy` | 84.29% | [74.01%, 90.99%] | **96.47%** | 0.4642 | 4,565.8 | 96.26% | 531.99 |
| **`grpo_policy` *(zero-shot)* ** | **84.29%** | [74.01%, 90.99%] | 94.97% | **0.5163** | 3,292.1 | 97.30% | 415.63 |

### Paired Statistical Comparisons (`n = 70`, Exact Two-Sided McNemar — Wins AND Losses Reported)

| Comparison (`X vs. Y`) | Δ Judge Acc. (pp) | `X`-only Wins | `Y`-only Losses | Exact McNemar $p$ | Δ Session Recall@10 (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`harmonic_rrf` vs. `flat_rag`** | **+7.14** | **5** | **0** | **`0.0625`** | -0.56 |
| `iterative_policy` vs. `flat_rag` | **+2.86** | **4** | 2 | `0.6875` | **+0.94** |
| `iterative_policy` vs. `harmonic_rrf` | -4.28 | 1 | 4 | `0.3750` | **+1.50** |
| **`grpo_policy` vs. `flat_rag`** | **+2.86** | **3** | 1 | `0.6250` | -0.56 |
| `grpo_policy` vs. `harmonic_rrf` | -4.28 | 0 | 3 | `0.2500` | +0.00 |
| `grpo_policy` vs. `iterative_policy` | +0.00 | 2 | 2 | `1.0000` | -1.50 |

### Per-Capability Breakdown (`gemma3:27b` Cross-Family Judge Accuracy, `n = 10` per Bucket)

| Official Capability | $n$ | `flat_rag` | `harmonic_rrf` | `iterative_policy` | `grpo_policy` *(zero-shot)* | Key Observation |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `abstention` (`_abs`) | 10 | 90.00% | **100.00%** | 90.00% | 90.00% | **`10/10` false-premise abstention** on `harmonic_rrf` (`+10.00 pp` over `flat_rag`) |
| `single-session-assistant` | 10 | **100.00%** | **100.00%** | **100.00%** | **100.00%** | Perfect `10/10` recall of assistant-authored turns |
| `single-session-user` | 10 | **100.00%** | **100.00%** | **100.00%** | **100.00%** | Perfect `10/10` recall (`27B` reader eliminates 8B neighbor distraction!) |
| `knowledge-update` | 10 | **90.00%** | **90.00%** | **90.00%** | **90.00%** | Consistent `9/10` latest-state resolution |
| `single-session-preference` | 10 | 80.00% | **90.00%** | 70.00% | 80.00% | **`+10.00 pp` `harmonic_rrf` lift** over `flat_rag` |
| `multi-session` | 10 | 60.00% | **70.00%** | 60.00% | **70.00%** | **`+10.00 pp` lift** on both `harmonic_rrf` and `grpo_policy` (`+36.7 pp` jump vs. 8B reader!) |
| `temporal-reasoning` | 10 | 50.00% | 70.00% | **80.00%** | 60.00% | **`+30.00 pp` `iterative_policy` lift** (`+20.00 pp` on `harmonic_rrf`) via Cue + BM25 + chronological hydration |

---

## 2. 8B Edge-GPU Baseline Setup & Integrity Protocol (`qwen3:8b` + `qwen2.5:14b`, `n = 63`)

| Item | Value |
| :--- | :--- |
| Dataset | Unmodified `longmemeval_s_cleaned.json` (`500` multi-session histories, SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`, verified at runtime; `longmemeval_oracle.json` SHA-256 `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c` also supported). |
| Stratified Sample (`n = 63`) | Deterministic stratified sample of **9 histories per official capability bucket** (`7 × 9 = 63` histories, `--stratified-per-type 9 --seed 42`) spanning all 6 official `question_type` categories (`single-session-user`, `single-session-assistant`, `single-session-preference`, `multi-session`, `temporal-reasoning`, `knowledge-update`) plus `_abs` unanswerable `abstention` items. |
| Haystack Scale | Mean full-context haystack = **`121,838` tokens** (~50 timestamped chat sessions / ~500 long ShareGPT & personal turns) per question. |
| Storage Backend | **Live Docker PostgreSQL 16 (`pgvector/pgvector:pg16`)** via `PostgresPgVectorAdapter` connected strictly as non-superuser **`platform_app_user` (`NOBYPASSRLS`, `FORCE ROW LEVEL SECURITY`)**, isolated per history by `user_id` and cleaned via `purge_user_lineage`. |
| Embeddings | `nomic-embed-text` via local Ollama (768-d zero-padded to 1536-d for PostgreSQL `vector(1536)` HNSW partitions), identical across all 4 arms. |
| Answerer & Independent Judge | **Answerer:** `qwen3:8b` (`think=false`, `temperature=0.0`, `seed=42`, `num_ctx=8192`, `num_predict=384` providing a `7,808`-token untruncated prompt window) with identical `LONGMEMEVAL_ANSWER_PROMPT` across all 4 arms. **Independent Judge:** `qwen2.5:14b` (`temperature=0.0`, `seed=42`) using official LongMemEval task-specific rubrics (`temporal-reasoning` off-by-1 day/week/month tolerance, `knowledge-update` updated-state rubric, `single-session-preference` rubric, and `_abs` abstention rubric). Empty or failed answers are scored `0`. |
| GRPO Policy Checkpoint | `benchmarks/models/grpo_locomo_c0_c1.pt` (`SHA-256: 43081d98d0859581...`), trained strictly on **LoCoMo Conversations 0 & 1 (`233` queries)** via `benchmarks/train_grpo_policy.py` — **100% zero-shot cross-dataset transfer** to LongMemEval-S. |
| Frozen Artifacts | Untruncated 8K window (`num_ctx=8192`, `num_predict=384`): [`benchmarks/results/longmemeval_s_pg_grpo_63_ctx8k/`](../benchmarks/results/longmemeval_s_pg_grpo_63_ctx8k/report.md) · Tight 4K prompt-budget stress test (`num_ctx=4096` default reservation): [`benchmarks/results/longmemeval_s_pg_grpo_63/`](../benchmarks/results/longmemeval_s_pg_grpo_63/report.md). |

---

## 2. Primary Results: Untruncated 8K Reader Window (`n = 63`, Mean Haystack `121,838` Tokens, Zero-LLM Ingestion)

### Overall Performance (`top-K = 10`, PostgreSQL `platform_app_user` RLS)

| Arm | `qwen2.5:14b` Judge Acc. | Wilson 95% CI | Session Recall@10 | Token F1 | Prompt Tokens | Compression vs. `121.8K` Haystack | Postgres Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | **73.02%** | [60.97%, 82.42%] | 95.40% | 0.3020 | **2,118.5** | **98.26%** | **58.84** |
| `harmonic_rrf` | 71.43% | [59.30%, 81.10%] | 94.78% | 0.2962 | 2,322.2 | 98.09% | 187.39 |
| `iterative_policy` | 66.67% | [54.37%, 77.05%] | **96.45%** | **0.3246** | 4,315.4 | 96.46% | 542.79 |
| `grpo_policy` *(zero-shot)* | 68.25% | [56.00%, 78.41%] | 94.78% | 0.2826 | 3,079.9 | 97.47% | 1,218.67 |

### Paired Statistical Comparisons (Exact Two-Sided McNemar — Wins AND Losses Reported)

| Comparison (`X vs. Y`) | Δ Judge Acc. (pp) | `X`-only Wins | `Y`-only Losses | Exact McNemar $p$ | Δ Session Recall@10 (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf` vs. `flat_rag` | -1.59 | 2 | 3 | `1.0000` | -0.62 |
| `iterative_policy` vs. `flat_rag` | -6.35 | 2 | 6 | `0.2891` | **+1.05** |
| `iterative_policy` vs. `harmonic_rrf` | -4.76 | 3 | 6 | `0.5078` | **+1.67** |
| `grpo_policy` vs. `flat_rag` | -4.77 | 2 | 5 | `0.4531` | -0.62 |
| `grpo_policy` vs. `harmonic_rrf` | -3.18 | 2 | 4 | `0.6875` | +0.00 |
| **`grpo_policy` vs. `iterative_policy`** | **+1.58** | **4** | 3 | `1.0000` | -1.67 |

### Per-Capability Breakdown (`qwen2.5:14b` Judge Accuracy)

| Official Capability | $n$ | `flat_rag` | `harmonic_rrf` | `iterative_policy` | `grpo_policy` *(zero-shot)* | Key Observation |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `abstention` (`_abs`) | 9 | **100.00%** | **100.00%** | **100.00%** | **100.00%** | Perfect `9/9` unanswerable premise abstention across all arms |
| `temporal-reasoning` | 9 | 55.56% | **77.78%** | 44.44% | 55.56% | **`+22.22 pp` `harmonic_rrf` lift** via Cue Anchor + BM25 date/event matching |
| `single-session-assistant` | 9 | **88.89%** | **88.89%** | **88.89%** | **88.89%** | Identical `8/9` recall of assistant-authored turns |
| `single-session-preference` | 9 | **66.67%** | **66.67%** | **66.67%** | **66.67%** | Identical `6/9` personalized preference adherence |
| `single-session-user` | 9 | **88.89%** | **88.89%** | 66.67% | 77.78% | Extra ~350-token neighbor essays distract 8B reader (`grpo_policy` recovers `+11.11 pp` over heuristic expansion) |
| `knowledge-update` | 9 | **77.78%** | 66.67% | 66.67% | 66.67% | `1`-question difference (`7/9` vs. `6/9`) |
| `multi-session` | 9 | **33.33%** | 11.11% | **33.33%** | 22.22% | Multi-session count aggregation over 8B non-thinking reader remains hardest bucket |

---

## 3. Tight-Context Stress Finding (`2,050`-Token Effective Prompt Window)

We also evaluated the exact same `63` ingested PostgreSQL RLS histories under a tight effective reader prompt window ([`benchmarks/results/longmemeval_s_pg_grpo_63/`](../benchmarks/results/longmemeval_s_pg_grpo_63/report.md), `num_ctx=4096` with Ollama's default generation token reservation, leaving ~`2,050` prompt tokens before left-truncation):

| Arm (`2,050`-Token Tight Budget) | `qwen2.5:14b` Judge Acc. | Wilson 95% CI | Session Recall@10 | Token F1 | Prompt Tokens |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `flat_rag` | **71.43%** | [59.30%, 81.10%] | 95.40% | **0.3015** | 2,118.5 |
| `harmonic_rrf` | **71.43%** | [59.30%, 81.10%] | 94.78% | 0.2875 | 2,322.2 |
| `iterative_policy` *(unconditional 3-step heuristic)* | 52.38% | [40.27%, 64.22%] | **96.45%** | 0.1876 | 2,704.3 *(truncated)* |
| **`grpo_policy` *(zero-shot learned `STOP`)* ** | **66.67%** | [54.37%, 77.05%] | 94.78% | 0.2588 | 2,967.7 |

- **Statistically Significant GRPO Resilience Under Tight Token Budgets:** When reader context budget is constrained, unconditional 3-step heuristic expansion (`iterative_policy`) overflows the prompt window (`52.38%`, `-19.05 pp`, $p = 0.0075$), whereas **zero-shot `grpo_policy` outperforms `iterative_policy` by `+14.29 pp` (`66.67%` vs. `52.38%`, 13 wins vs. 4 losses, exact two-sided McNemar $p = 0.04904$)** by firing learned early `STOP` actions (`-28.6%` fewer prompt tokens on average in full context) whenever Step-0 evidence coverage is already high.

---

## 4. Candid Analysis: Why LongMemEval-S Behaves Differently from LoCoMo

1. **96.5%–98.3% Context Compression Across All Arms:** All 4 retrieval modes compress **`121,838`-token** multi-session haystacks down to **`2,118–4,315` tokens** (`40×–57×` compression) while retrieving **`94.78%–96.45%`** of gold `answer_session_ids` in sub-second SQL latency (`58.8 ms`–`1.22 s`).
2. **Why Raw-Turn Multi-Step Expansion Trails `flat_rag` by `4.77–6.35 pp` (Non-Significant, $p = 0.29–0.45$) on Single-Session ShareGPT Haystacks:**
   - In **LoCoMo** ([`docs/benchmarks_locomo.md`](./benchmarks_locomo.md)), turns average ~25 tokens across 32 tightly coupled personal sessions about the same two speakers, so top-10 `flat_rag` misses ~29% of gold evidence (`0.715` recall) and multi-step cue/adjacency expansion + parent hydration yields **`+5.28 pp` to `+6.74 pp` accuracy gains**.
   - In **`LongMemEval-S`**, `43 / 63` questions are single-session facts embedded inside ~50 unrelated, self-contained ~350-token ShareGPT/UltraChat essays. Because top-10 vector search already achieves **`95.40%` Session Recall@10**, expanding into additional ~350-token neighbor turns in Zero-LLM raw-turn mode (`iterative_policy` raises Session Recall@10 to **`96.45%` [#1]** and Token F1 to **`0.3246` [#1]**, but doubles prompt tokens from `2,118` to `4,315`) introduces extra distractors for a local `qwen3:8b` (`think=false`) reader.
   - **Actionable Production Recommendation:** For long essay-style chat logs (>250 tokens/turn), prefer **`harmonic_rrf`** (`+22.22 pp` lift on `temporal-reasoning` at `2,322` tokens and `187 ms`) or **`grpo_policy`** (`-28.6%` fewer tokens than `iterative_policy`), or enable `enable_relevance_filter=True` / `extract_atomic_facts=True` when using multi-step expansion so retrieved essays are distilled before reader injection.

---

## 5. Reproduce

```bash
docker compose up -d --wait
ollama pull nomic-embed-text
ollama pull qwen3:8b
ollama pull qwen2.5:14b

# Run stratified n=63 unmodified LongMemEval-S evaluation on live PostgreSQL RLS + zero-shot GRPO checkpoint
python benchmarks/longmemeval_ablation.py \
  --run-name longmemeval_s_pg_grpo_63_ctx8k \
  --backend postgres \
  --stratified-per-type 9 \
  --top-k 10 \
  --max-hydration-tokens 900 \
  --grpo-checkpoint benchmarks/models/grpo_locomo_c0_c1.pt \
  --answer-model qwen3:8b \
  --judge-model qwen2.5:14b
```
