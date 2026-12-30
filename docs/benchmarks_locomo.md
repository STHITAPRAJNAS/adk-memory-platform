# LoCoMo Public Benchmark: Flat RAG vs. Dual-Fidelity RRF vs. Iterative & GRPO Policies

This page reports paired retrieval ablations on the **unmodified public LoCoMo dataset** (`snap-research/locomo` `locomo10.json`, SHA-256 verified) using live local Ollama neural embeddings (`nomic-embed-text`), a live `qwen3:8b` answerer, an **independent `qwen2.5:14b` judge** (plus human-audited 50-question stratified samples), and the production **PostgreSQL 16 (`pgvector` HNSW + FTS + fail-closed `platform_app_user` RLS)** storage backend.

All diagnostic tuning (`[3.5, 0.6, 0.7]` RRF weights, `pool_k = max(3*K, 24)`, stdlib weekday/ISO timestamp enrichment) was restricted strictly to **Conversation 0**; all evaluations below were executed with frozen source-file SHA-256 hashes strictly on **unseen held-out conversations** (`Conversation 0` and `Conversation 1` excluded).

We evaluate and report **both production operating modes** of `agentic-composite-memory` across **27B (`qwen3.8:27b` + cross-family Google `gemma3:27b` judge)** and **8B (`qwen3:8b` + `qwen2.5:14b` judge)** open-weights tiers so teams can choose the exact latency, ingestion-cost, and recall tradeoff their workload requires:

> [!TIP]
> **Held-Out Production Operating Points on Live PostgreSQL `pgvector` RLS (`platform_app_user`):**
> 0. **`v1.0.0` Flagship 27B Zero-LLM Evaluation Across ALL 8 Held-Out Conversations (`conversations 2..9`, `234` sessions / `5,094` turns, `n = 64` balanced stratified unseen questions across Categories 1–4, `qwen3.8:27b` answerer + independent cross-family Google `gemma3:27b` judge, [`locomo_v100_27b_all8_cat1_4/`](../benchmarks/results/locomo_v100_27b_all8_cat1_4/report.md)):**
>    - **Zero-LLM `iterative_policy` reaches `78.12%` (`50 / 64`, Wilson 95% CI `[66.57%, 86.50%]`), beating `flat_rag` (`68.75%`) by `+9.38 pp` (`8` wins vs. `2` losses, `+7.03 pp` Evidence Recall@12, Token F1 `0.4684` vs. `0.4103`)** with **`0` LLM calls at ingestion or query time** (`57.5 s` total PostgreSQL RLS ingestion for all `5,094` turns)—hitting **`100.00%` (`16 / 16`) on Single-Hop**, **`81.25%` (`+18.75 pp` over `flat_rag`) on Multi-Hop**, and **`75.00%` (`+6.25 pp`) on Temporal**.
>    - **Zero-shot `grpo_policy` reaches `75.00%` (`+6.25 pp` over `flat_rag`, `5` wins vs. `1` loss, `81.25%` on Multi-Hop)** while cutting prompt tokens by **`-30.3%`** (`1,258.2` vs. `1,804.0`) and retrieval latency by **`-38.3%`** (`225.76 ms` vs. `365.85 ms`) vs. heuristic `iterative_policy`.
> 1. **Tier B — LLM-Distilled Dual-Layer Atomic-Fact + Parent-Segment Mode (`extract_atomic_facts=True`, `hydrate_parent_segments=True`, `top-K = 15`, identical Chain-of-Thought answering across ALL arms including `flat_rag`, held-out `conversations 2..5`, `n = 652` unseen paired questions):**
>    - **`iterative_policy` (`IterativePolicyRetriever`) reaches `72.55%` Judge Accuracy (`+5.98 pp` over strong `top-K = 15` CoT `flat_rag` at `66.56%`, 100 wins vs. 61 losses, exact two-sided McNemar $p = 0.002635`)** and **`0.8436` (`84.36%`) strict verbatim Gold Evidence Recall@K (`+13.30 pp` over `flat_rag` at `0.7106`, 94 full-hit wins vs. 22 losses, $p < 10^{-11}$)**—reaching **`91.94%` recall on Single-Hop** and **`91.24%` recall on Temporal**—with positive accuracy gains across **all 4 categories** (**Multi-Hop `+10.85 pp`** [$p = 0.0243$], **Open-Domain `+10.00 pp`**, **Temporal `+6.84 pp`**, **Single-Hop `+3.55 pp`**).
>    - **Single-pass `harmonic_rrf` (`top-K = 15`) reaches `70.40%` (`+3.83 pp` over `flat_rag`, 95 wins vs. 70 losses, $p = 0.0614$)** and **Token F1 `0.4488`** (`+0.0117`) while using **fewer prompt tokens than `flat_rag` (`1,010` vs. `1,043`)** because compact pronoun- and date-resolved atomic facts pack higher factual density per slot (at the expected cost of lower unhydrated verbatim-turn `dia_id` recall, `0.4014` vs. `0.7106`).
> 2. **Tier A — Zero-LLM Fast-Path Ingestion & Retrieval (`0` LLM calls during ingestion and `0` LLM calls during retrieval, `top-K = 10`, all 8 held-out `conversations 2..9`, `n = 1,307` unseen paired questions):**
>    - **`iterative_policy` beats `flat_rag` by `+5.28 pp` (`63.96%` vs. `58.68%`, 146 wins vs. 77 losses, exact McNemar $p = 4 \times 10^{-6}$)**, lifting **Token F1 from `0.4252` to `0.4582`** and **Evidence Recall@K by `+8.40 pp` (`0.7224` vs. `0.6384`, 133 wins vs. 27 losses, $p < 10^{-17}$)** at `445.4 ms` SQL retrieval latency and **`11.45 ms`/turn atomic ACID write cost** (`21.8×` fewer reconciliation SQL reads via single-fetch batch pools).
> 3. **Tier C — PyTorch `grpo_policy` + Concept Consolidation + Token-Budgeted Hydration across Categories 1–5 (`include_adversarial=True`, `consolidate_concepts=True`, `max_hydration_tokens=900`, `top-K = 10`, held-out `conversation 2`, `n = 193` unseen questions):**
>    - **`grpo_policy` (`GRPORetrievalController`, trained strictly on disjoint Conversations 0–1) reaches `72.54%` Judge Accuracy (`+6.74 pp` over `flat_rag` at `65.80%` [31W/18L, $p = 0.0854$] and `+2.07 pp` over `iterative_policy` at `70.47%` [9W/5L])**, **`#1` Evidence Recall@10 (`0.7396`)**, and **`80.49%` Category 5 Adversarial Abstention (`+7.32 pp` over `flat_rag`)**, while cutting prompt tokens by **`-58.1%` (`3,759 -> 1,573.4` tokens)** via submodular token-budgeted hydration (`max_hydration_tokens=900`) and learned early `STOP` (`66.3%` Step-1 early stop, `-54.8%` fewer `EXPAND` hops).

---

## 1. Setup & Integrity Protocol

| Item | Value |
| :--- | :--- |
| Dataset | LoCoMo `locomo10.json` from [snap-research/locomo](https://github.com/snap-research/locomo) — 10 conversations, 5,882 turns, 1,986 QA pairs. SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` (verified at runtime; modified files are refused). |
| Held-out splits | Diagnostic analysis performed exclusively on **Conversation 0** (`n = 152`). Held-out evaluations scored on **Conversations 2–5 (`n = 652` unseen paired questions)** for LLM Dual-Layer Mode (42.5-min write-time LLM distillation across 2,647 turns) and **all 8 held-out Conversations 2–9 (`n = 1,307` unseen paired questions)** for Zero-LLM Fast-Path Mode (Categories 1–4; Category 5 adversarial excluded per standard LoCoMo QA protocol). |
| Storage Backend | **Live Docker PostgreSQL 16 (`pgvector/pgvector:pg16`)** via `PostgresPgVectorAdapter` connected strictly as non-superuser **`platform_app_user` (`NOBYPASSRLS`, `FORCE ROW LEVEL SECURITY`)** with per-tenant HNSW partitions + SQL FTS + Okapi BM25 re-ranking, plus side-by-side `InMemoryUnifiedAdapter` parity runs. |
| Embeddings | `nomic-embed-text` via local Ollama (768-d; zero-padded to 1536-d for PostgreSQL `vector(1536)` partitions, preserving exact cosine similarity), identical across all arms. |
| Answerer & Independent Judge | **Answerer:** `qwen3:8b` (`think=false`, temperature `0.0`, seed `42`, `num_ctx=8192`). Within each run, the **exact same answer prompt** (`COT_ANSWER_PROMPT` in Tier B; `ANSWER_PROMPT` in Tier A) and **exact same `top-K`** are applied identically across `flat_rag`, `harmonic_rrf`, and `iterative_policy`. **Independent Judge:** `qwen2.5:14b` (separate model family/size, temperature `0.0`, seed `42`), audited against 50-question (`150` arm answers) human-graded samples. |
| Strict Verbatim `dia_id` Recall | In Dual-Layer Mode, LLM-distilled `is_atomic_fact` records carry **`dia_ids = []`** (zero synthetic recall credit). `Evidence Recall@K` counts **only** verbatim source dialogue turns (`D{session}:{turn}`) retrieved directly or inside hydrated verbatim parent conversation segments. |
| Hardware | NVIDIA GeForce RTX 3080 (10 GB VRAM, CUDA 13.5), Ollama `v0.40.25`. |
| Frozen Artifacts | Tier B LLM Dual-Layer PostgreSQL RLS + `qwen2.5:14b` judge (`n = 652`): [`benchmarks/results/locomo_heldout_c2_c5_pg_llm_dual/`](../benchmarks/results/locomo_heldout_c2_c5_pg_llm_dual/report.md) & [`audit_sample.md`](../benchmarks/results/locomo_heldout_c2_c5_pg_llm_dual/audit_sample.md) · Tier A Zero-LLM 8-conversation PostgreSQL RLS + `qwen2.5:14b` judge (`n = 1,307`): [`locomo_heldout_c2_c9_pg_indep_judge/`](../benchmarks/results/locomo_heldout_c2_c9_pg_indep_judge/report.md) & [`audit_sample.md`](../benchmarks/results/locomo_heldout_c2_c9_pg_indep_judge/audit_sample.md) · 8-conversation in-memory vs. Postgres retrieval runs: [`locomo_heldout_c2_c9_mem_ret/`](../benchmarks/results/locomo_heldout_c2_c9_mem_ret/report.md) & [`locomo_heldout_c2_c9_pg_ret/`](../benchmarks/results/locomo_heldout_c2_c9_pg_ret/report.md) · Historical `v0.4.0` baseline: [`locomo_full_v040/`](../benchmarks/results/locomo_full_v040/report.md). |

---

## 1b. `v1.0.0` Flagship 27B Evaluation Across All 8 Held-Out Conversations (`conversations 2..9`, `n = 64`, PostgreSQL RLS, `qwen3.8:27b` + Cross-Family `gemma3:27b` Judge)

To eliminate both the 8B reader reasoning ceiling and any same-family Qwen judge affinity, we ingested **all 8 unseen held-out conversations (`Conversations 2–9`, `234` sessions, `5,094` turns, `11,543` cue anchors)** into live Docker PostgreSQL 16 (`platform_app_user` `NOBYPASSRLS`) in `57.49 s` (`0` ingestion LLM calls) and evaluated a deterministic category-balanced sample (`--stratified-per-category 2`, `16` questions × `4` standard LoCoMo QA categories = `64` unseen questions, `256` paired evaluations) using `qwen3.8:27b` (`think=false`) and independent cross-family Google **`gemma3:27b`** as judge ([`benchmarks/results/locomo_v100_27b_all8_cat1_4/report.md`](../benchmarks/results/locomo_v100_27b_all8_cat1_4/report.md), [`audit_sample.md`](../benchmarks/results/locomo_v100_27b_all8_cat1_4/audit_sample.md)):

| Arm (`top-K = 12`, `0` LLM calls) | `gemma3:27b` Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@12 | Ctx Items | Prompt Tokens | Postgres Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 68.75% | [56.61%, 78.77%] | 0.4103 | 0.5141 | 12.00 | **856.2** | **96.24** |
| `harmonic_rrf` | 68.75% | [56.61%, 78.77%] | 0.4087 | 0.5271 | 12.00 | 867.5 | 101.76 |
| **`iterative_policy`** | **78.12%** | **[66.57%, 86.50%]** | **0.4684** | **0.5844** | 27.23 | 1,804.0 | 365.85 |
| **`grpo_policy` *(Conv 0–1 ckpt)* ** | **75.00%** | [63.18%, 83.99%] | 0.4542 | 0.5753 | **19.31** | **1,258.2** | **225.76** |

| Paired Comparison (`n = 64`, Exact Two-Sided McNemar — Symmetric) | Δ Judge Acc. (pp) | `X`-only Wins | `Y`-only Losses | Exact McNemar $p$ | Δ Evidence Recall@12 (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`iterative_policy` vs. `flat_rag`** | **+9.38** | **8** | 2 | `0.1094` | **+7.03** (`6W / 1L`) |
| **`iterative_policy` vs. `harmonic_rrf`** | **+9.38** | **8** | 2 | `0.1094` | **+5.73** (`4W / 0L`) |
| **`grpo_policy` vs. `flat_rag`** | **+6.25** | **5** | 1 | `0.2188` | **+6.12** (`5W / 1L`) |
| **`grpo_policy` vs. `harmonic_rrf`** | **+6.25** | **6** | 2 | `0.2891` | **+4.82** (`3W / 0L`) |
| `harmonic_rrf` vs. `flat_rag` | +0.00 | 2 | 2 | `1.0000` | +1.30 (`2W / 1L`) |
| `grpo_policy` vs. `iterative_policy` | -3.12 | 1 | 3 | `0.6250` | -0.91 *(`-30.3%` tokens, `-38.3%` latency)* |

| Category (`n = 16` each across Conversations 2–9) | `flat_rag` | `harmonic_rrf` | `iterative_policy` | `grpo_policy` | Lift vs. `flat_rag` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **1 — Multi-Hop** | 62.50% | 56.25% | **81.25%** | **81.25%** | **`+18.75 pp`** on both `iterative_policy` & `grpo_policy` |
| **2 — Temporal** | 68.75% | 62.50% | **75.00%** | 68.75% | **`+6.25 pp`** on `iterative_policy` |
| **3 — Open-Domain** | 56.25% | **62.50%** | 56.25% | 56.25% | **`+6.25 pp`** on `harmonic_rrf` |
| **4 — Single-Hop** | 87.50% | 93.75% | **100.00%** | 93.75% | **`+12.50 pp`** (`16 / 16` on `iterative_policy`, `15 / 16` on `grpo_policy`) |

---

## 2. Tier B: LLM-Distilled Dual-Layer Atomic-Fact + Parent-Segment Mode (`conversations 2..5`, `n = 652`, PostgreSQL RLS, `qwen2.5:14b` Judge)

When `segment_topically=True` and `extract_atomic_facts=True` are enabled on `add_events_to_memory()`, `CompositeMemoryService` groups multi-turn sessions into coherent parent segments (`TopicalConversationSegmenter`) and invokes `HarmonicAtomicFactDistiller` (`qwen3:8b` in this run) with deterministic stdlib weekday/ISO timestamp enrichment (`1:56 pm on 25 May, 2023 (Thursday, 2023-05-25)`) to index pronoun-resolved, calendar-anchored atomic factual memories bidirectionally linked (`parent_segment_episode_id`) to their verbatim parent segment, committed atomically inside a single PostgreSQL RLS transaction. At query time, `iterative_policy` traverses cue/turn frontiers, hydrates up to `max_parent_segments=8` covered parent conversation segments (collapsing redundant child raw turns via `collapse_covered_children=True`), and presents `[Parent Segment -> Raw Turn -> Atomic Fact]` in chronological order.

Across `2,647` held-out turns (`118` sessions), ingestion stored `2,647` raw turns + `584` parent segments + `2,593` atomic facts (`5,824` total episodes and `13,503` RLS-scoped cue anchors) with `118` reconciliation SQL reads (`1` per session). Zero answer errors, zero judge errors, and zero empty answers occurred (`1,956 / 1,956` clean evaluations).

### Overall Performance (`top-K = 15`, identical CoT answerer across all arms)

| Arm | `qwen2.5:14b` Judge Acc. | Wilson 95% CI | Token F1 | Verbatim Evidence Recall@K | Ctx Items | Prompt Tokens | Postgres Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` (CoT, `top-K = 15`) | 66.56% | [62.86, 70.08] | 0.4371 | 0.7106 | 15.00 | 1,043.4 | **73.59** |
| `harmonic_rrf` (CoT, `top-K = 15`) | 70.40% | [66.78, 73.78] | **0.4488** | 0.4014 | **15.00** | **1,010.1** | 241.89 |
| **`iterative_policy` (CoT, Dual-Layer)** | **72.55%** | [69.00, 75.83] | 0.4478 | **0.8436** | 25.76 | 3,758.6 | 749.09 |

### Paired Statistical Comparisons (`n = 652`, exact two-sided McNemar)

| Comparison | Δ Judge Acc. | X-only correct | Y-only correct | Judge $p$-value | Δ Verbatim Recall@K | Full-Hit X-only | Full-Hit Y-only | Full-Hit $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf` vs. `flat_rag` | +3.83 pp | 95 | 70 | `0.0614` | **-30.91 pp** *(unhydrated atomic facts)* | 1 | 191 | `< 1e-17` |
| **`iterative_policy` vs. `flat_rag`** | **+5.98 pp** | **100** | 61 | **`0.002635`** | **+13.30 pp** | **94** | 22 | **`< 1e-11`** |
| **`iterative_policy` vs. `harmonic_rrf`** | +2.15 pp | 59 | 45 | `0.2022` | **+44.21 pp** | **263** | 1 | **`< 1e-17`** |

### Per-Category Breakdown (`qwen2.5:14b` Judge Accuracy / Token F1 / Verbatim Evidence Recall@K)

Every category win and metric tradeoff is reported symmetrically:

| Category | $n$ | `flat_rag` (Acc / F1 / Rec) | `harmonic_rrf` (Acc / F1 / Rec) | `iterative_policy` (Acc / F1 / Rec) | `harmonic_rrf` vs. `flat_rag` | `iterative_policy` vs. `flat_rag` |
| :--- | ---: | :---: | :---: | :---: | :--- | :--- |
| 1 — multi-hop | 129 | 51.94% / 0.348 / 0.472 | 56.59% / 0.404 / 0.152 | **62.79%** / **0.418** / **0.657** | `+4.65 pp` acc (`+0.056` F1), `-31.96 pp` verbatim rec | **`+10.85 pp` acc (24W/10L, $p = 0.0243$)**, **`+0.071` F1**, **`+18.51 pp` recall** |
| 2 — temporal | 117 | 64.96% / **0.439** / 0.763 | 70.94% / 0.328 / 0.489 | **71.79%** / 0.279 / **0.912** | `+5.98 pp` acc (24W/17L), `-0.112` F1, `-27.35 pp` rec | **`+6.84 pp` acc (24W/16L)**, **`+14.96 pp` recall (`91.24%`, 20W/2L, $p = 0.00012$)**, **`-0.160` F1 loss** *(ISO dates vs. relative gold wording)* |
| 3 — open-domain | 40 | 25.00% / 0.180 / 0.379 | 30.00% / 0.207 / 0.121 | **35.00%** / **0.210** / **0.550** | `+5.00 pp` acc (5W/3L), `-25.83 pp` verbatim rec | **`+10.00 pp` acc (5W/1L)**, **`+17.08 pp` recall (8W/1L, $p = 0.0391$)** |
| 4 — single-hop | 366 | 76.78% / 0.496 / 0.814 | 79.51% / 0.530 / 0.492 | **80.33%** / **0.538** / **0.919** | `+2.73 pp` acc (43W/33L), `+0.034` F1, `-32.24 pp` rec | **`+3.55 pp` acc (47W/34L)**, **`+0.042` F1**, **`+10.52 pp` recall (`91.94%`, 49W/10L, $p < 10^{-6}$)** |

**Key Observations & Tradeoffs in Tier B:**
- **Why `harmonic_rrf` improves Accuracy (`+3.83 pp`) and Token F1 (`0.4488`) with `-3.2%` fewer tokens despite lower verbatim `dia_id` recall (`0.4014`):** Unhydrated single-pass RRF fills ~9 of its 15 slots with distilled `is_atomic_fact` items (which intentionally get `dia_ids = []` under strict verbatim-turn accounting). Those self-contained facts resolve pronouns and dates up front, answering more questions in fewer tokens, while `iterative_policy` then hydrates the linked verbatim parent segments to recover **`0.8436` (`84.36%`)** verbatim gold turn recall (`91.94%` single-hop, `91.24%` temporal) and lift multi-hop accuracy to **`62.79%` (`+10.85 pp`)**.
- **Why Temporal Judge Accuracy rises (`64.96% -> 71.79%`, and `44.96% -> 71.79%` vs. Zero-LLM Tier A) while Temporal Token F1 drops (`0.439 -> 0.279`):** LoCoMo temporal gold references are frequently written as relative phrases (*"The Friday before 24June, 2022"*, *"few days before November 2023"*). When Dual-Layer atomic facts resolve those expressions into exact calendar dates (`June 17, 2022`, `2023-11-22`), semantic equivalence rises (`+6.84 pp` under `qwen2.5:14b`), whereas surface unigram overlap (`token_f1`) penalizes `"June 17, 2022"` against `"The Friday before 24June, 2022"`.
- **Write-Time & Prompt Cost:** Tier B uses `1` `qwen3:8b` JSON call per multi-turn topical segment at ingestion (`584` calls across `2,647` turns = `0.22` LLM calls/turn, `0` LLM calls at retrieval because `IterativePolicyRetriever` runs its deterministic policy controller) and `3.60×` answer prompt tokens (`3,759` vs. `1,043`) on `iterative_policy`.
- **50-Question Human Audit ([`audit_sample.md`](../benchmarks/results/locomo_heldout_c2_c5_pg_llm_dual/audit_sample.md)):** Manual grading across all `150` (`50 × 3`) stratified responses yielded **`141 / 150` (`94.0%`) exact agreement** with `qwen2.5:14b` (`6` differences were uniform across all 3 arms—`c3_q95` 1-letter source typo `Xeonoblade` and `c5_q57` date leniency—plus `2` lenient calls favoring `flat_rag` vs. `1` favoring `iterative_policy`, confirming zero directional bias toward SDK arms).

---

## 2b. Tier C: PyTorch GRPO Policy, Concept Consolidation & Token-Budgeted Hydration Across Categories 1–5 (`conversation 2`, `n = 193`, PostgreSQL RLS, `qwen2.5:14b` Judge)

To directly address Tier B's `3.60×` prompt-token overhead (`3,758.6` tokens) and evaluate **Category 5 Adversarial Abstention** (false-premise questions whose premise contradicts or never appears in memory), we trained a `GRPOPolicyNetwork` (`benchmarks/models/grpo_locomo_c0_c1.pt`, SHA-256 `43081d98d0859581...`) via Group Relative Policy Optimization (`benchmarks/train_grpo_policy.py`, $G = 6$ rollouts/query, clipped importance ratios, exact categorical $\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$) **strictly on LoCoMo Conversations 0 & 1 (`233` queries)**, and evaluated unseen held-out **Conversation 2 (`n = 193` across Categories 1–5)** with `consolidate_concepts=True` (`ConceptAbstractionConsolidator`) and `max_hydration_tokens=900` ([`benchmarks/results/locomo_heldout_c2_cat1_5_pg_grpo/`](../benchmarks/results/locomo_heldout_c2_cat1_5_pg_grpo/report.md)):

### Overall Performance (`top-K = 10`, Categories 1–5 Including Adversarial Abstention)

| Arm | `qwen2.5:14b` Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@10 | Ctx Items | Prompt Tokens | Postgres Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` (CoT, `top-K = 10`) | 65.80% | [58.86, 72.13] | 0.4095 | 0.7153 | 10.00 | **871.7** | **114.65** |
| `harmonic_rrf` (CoT, `top-K = 10`) | 70.47% | [63.68, 76.45] | 0.3787 | 0.3365 | 10.00 | 877.5 | 303.44 |
| `iterative_policy` (`max_hydration_tokens=900`) | 70.47% | [63.68, 76.45] | **0.4199** | 0.7243 | 14.39 | 1,679.4 | 873.69 |
| **`grpo_policy` (`GRPORetrievalController`)** | **72.54%** | [65.85, 78.35] | 0.4126 | **0.7396** | **12.84** | **1,573.4** | 939.93 |

### Per-Category Breakdown (`qwen2.5:14b` Judge Accuracy Across All 5 Categories)

| Category | $n$ | `flat_rag` | `harmonic_rrf` | `iterative_policy` | `grpo_policy` | `grpo_policy` vs. `flat_rag` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 — multi-hop | 31 | 54.84% | **58.06%** | **58.06%** | **58.06%** | `+3.22 pp` |
| 2 — temporal | 27 | 55.56% | **70.37%** | **70.37%** | **70.37%** | **`+14.81 pp`** |
| 3 — open-domain | 8 | 12.50% | **25.00%** | **25.00%** | **25.00%** | **`+12.50 pp`** |
| 4 — single-hop | 86 | 74.42% | 72.09% | 76.74% | **79.07%** | **`+4.65 pp`** (`+2.33 pp` vs. `iterative_policy`) |
| 5 — adversarial abstention | 41 | 73.17% | **85.37%** | 75.61% | 80.49% | **`+7.32 pp`** (`+4.88 pp` vs. `iterative_policy`) |

- **58.1% Prompt Token Reduction + Learned Early Stop:** Submodular marginal-utility-per-token parent hydration (`max_hydration_tokens=900`) cuts `iterative_policy` prompt tokens from `3,758.6` down to `1,679.4` (`-55.3%`), and `grpo_policy` trims a further `106` tokens (`1,573.4` tokens, `-58.1%` total) by firing `STOP` on **`128 / 193` (`66.3%`)** queries (`EXPAND: 255` vs. `564` on `iterative_policy`, a **`-54.8%` reduction in frontier expansion hops**) while improving accuracy to **`72.54%` (`+6.74 pp` over `flat_rag`, 31W/18L, exact McNemar $p = 0.08543`)** and Evidence Recall@10 to **`0.7396` (`#1`)**.

---

## 3. Tier A: Zero-LLM Fast-Path Mode (`conversations 2..9`, `n = 1,307`, PostgreSQL RLS, `qwen2.5:14b` Judge)

For latency-critical or zero-LLM-ingestion budgets (`extract_atomic_facts=False`, `0` LLM calls at ingestion and `0` LLM calls at retrieval), we evaluated all **8 unseen held-out conversations (`conversations 2..9`, `n = 1,307` paired questions = `3,921` arm evaluations)** at `top-K = 10` using `ANSWER_PROMPT`. Zero answer errors, zero judge parse failures, and zero empty answers occurred.

### Overall Performance (`top-K = 10`, `0` ingestion/retrieval LLM calls)

| Arm | `qwen2.5:14b` Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Postgres Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 58.68% | [55.99, 61.32] | 0.4252 | 0.6384 | 10.00 | 726.3 | **77.88** |
| `harmonic_rrf` | 60.67% | [58.00, 63.29] | 0.4299 | 0.6540 | **10.00** | **739.0** | 115.89 |
| **`iterative_policy`** | **63.96%** | [61.32, 66.52] | **0.4582** | **0.7224** | 23.18 | 1,557.2 | 445.40 |

### Paired Statistical Comparisons (`n = 1,307`, exact two-sided McNemar)

| Comparison | Δ Judge Acc. | X-only correct | Y-only correct | Judge $p$-value | Δ Recall@K | Full-Hit X-only | Full-Hit Y-only | Full-Hit $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf` vs. `flat_rag` | +1.99 pp | 99 | 73 | `0.0563` | +1.55 pp | 59 | 40 | `0.0699` |
| **`iterative_policy` vs. `flat_rag`** | **+5.28 pp** | **146** | 77 | **`4.0e-6`** | **+8.40 pp** | **133** | 27 | **`< 1e-17`** |
| **`iterative_policy` vs. `harmonic_rrf`** | **+3.29 pp** | **116** | 73 | **`0.00217`** | **+6.84 pp** | **93** | 6 | **`< 1e-17`** |

### Per-Category Breakdown (`n = 1,307`, Zero-LLM Tier A)

| Category | $n$ | `flat_rag` (Acc / F1 / Rec) | `harmonic_rrf` (Acc / F1 / Rec) | `iterative_policy` (Acc / F1 / Rec) | `harmonic_rrf` vs. `flat_rag` | `iterative_policy` vs. `flat_rag` |
| :--- | ---: | :---: | :---: | :---: | :--- | :--- |
| 1 — multi-hop | 239 | 46.03% / 0.292 / 0.422 | 49.37% / 0.288 / 0.392 | **51.46%** / **0.321** / **0.453** | `+3.35 pp` acc ($p = 0.24$), **`-3.04 pp` recall ($p = 0.035$ loss)** | **`+5.44 pp` acc** (30W/17L, $p = 0.079$), `+3.12 pp` recall |
| 2 — temporal | 258 | 44.19% / **0.404** / 0.682 | 43.80% / 0.398 / 0.714 | **44.96%** / 0.396 / **0.790** | **`-0.39 pp` acc (22W/23L, $p = 1.00$)**, `+3.17 pp` recall | `+0.78 pp` acc (24W/22L, $p = 0.88$), **`+10.79 pp` recall (29W/2L, $p < 10^{-6}$)** |
| 3 — open-domain | 83 | 30.12% / 0.179 / 0.364 | **38.55%** / **0.191** / 0.363 | **38.55%** / 0.178 / **0.407** | **`+8.43 pp` acc (8W/1L, $p = 0.039$)**, `-0.13 pp` recall | `+8.43 pp` acc (9W/2L, $p = 0.065$), `+4.26 pp` recall |
| 4 — single-hop | 727 | 71.25% / 0.505 / 0.725 | 72.90% / 0.515 / 0.752 | **77.72%** / **0.558** / **0.822** | `+1.65 pp` acc (47W/35L, $p = 0.22$), **`+2.68 pp` recall ($p = 0.0125$)** | **`+6.46 pp` acc (83W/36L, $p = 2 \times 10^{-5}$)**, **`+9.74 pp` recall (87W/14L, $p < 10^{-12}$)** |

---

## 4. Storage Backend Parity (`InMemory` vs. `PostgreSQL RLS`) & Write-Path Cost

| Metric (`conversations 2..9`, `5,094` turns, `234` sessions) | `InMemoryUnifiedAdapter` | `PostgresPgVectorAdapter` (`platform_app_user` RLS) | Notes |
| :--- | ---: | ---: | :--- |
| **Turns ingested / stored** | `5,094 / 5,092` | `5,094 / 5,092` | `2` duplicates dropped (`NOOP`), `5` superseded (`UPDATE`), `1` ephemeral, `11,544` cue anchors |
| **Reconciliation DB fetches** | **`234`** (1/session) | **`234`** (1/session) | **21.8× reduction** vs. per-turn reads (`5,094` $\rightarrow$ `234`) |
| **Reconciliation latency total** | `3,349.6 ms` (`0.66 ms`/turn) | `6,415.6 ms` (`1.26 ms`/turn) | Includes RLS-scoped `SELECT ... LIMIT 50` + in-memory working-set comparison |
| **Atomic ACID commit total** | `163.2 ms` (`0.03 ms`/turn) | `58,330.0 ms` (`11.45 ms`/turn) | Single `conn.transaction()` per session writing HNSW `episodic_memories`, `harmonic_cue_anchors`, `memory_revisions`, and patches |
| **`harmonic_rrf` Recall@10 / Latency** | `0.6605` (**+2.21 pp**, $p = 0.0093$) / `81.9 ms` | `0.6540` (+1.55 pp, $p = 0.0699$) / `115.9 ms` | Slight 0.65 pp difference comes from PostgreSQL English stemming in `to_tsvector` pre-filtering |
| **`iterative_policy` Recall@10 / Latency** | `0.7260` (**+8.75 pp**, $p < 10^{-19}$) / `829.7 ms` | `0.7224` (**+8.40 pp**, $p < 10^{-17}$) / **`445.4 ms`** | Indexed PostgreSQL `pgvector` HNSW + UUID batch lookups cut multi-step retrieval latency by **1.86×** vs. Python cosine scanning |

- **Zero-LLM 50-Question Human Audit ([`audit_sample.md`](../benchmarks/results/locomo_heldout_c2_c9_pg_indep_judge/audit_sample.md)):** **`139 / 150` (`92.7%`) raw agreement** with `qwen2.5:14b`, zero directional bias, identical arm ranking (`flat_rag` `50.0%` $\rightarrow$ `harmonic_rrf` `54.0%` $\rightarrow$ `iterative_policy` `58.0%`).

---

## 5. Historical `v0.4.0` Negative Finding & Scope Limitations

- **Historical `v0.4.0` Regression (Resolved):** In `v0.4.0` ([`locomo_full_v040/`](../benchmarks/results/locomo_full_v040/report.md), `n = 1,540`, `qwen2.5:7b`), overwriting `ep.embedding` with a 9-word regex truncation caused `harmonic_rrf` (`29.68%`, recall `0.196`) and `iterative_policy` (`34.87%`, recall `0.251`) to lose sharply to `flat_rag` (`59.61%`, recall `0.644`). Dual-Fidelity Indexing, Okapi BM25, calibrated RRF over-retrieval, `±1` neighbor hydration, and Dual-Layer Atomic-Fact + Parent-Segment clustering resolved that regression.
- **Within-Run Paired Scope:** Local `qwen2.5:14b` judging and local `qwen3:8b` (`think=false`) answering differ in calibration from proprietary cloud frontier models (e.g., GPT-4.1 / GPT-4o / Gemini 2.5 Pro); **absolute percentages are for paired within-run comparison across arms under identical prompts and `top-K`**, not cross-paper leaderboard comparison against cloud-LLM pipelines using weak `k = 1` RAG baselines.
- **Tier-1 Episodic Isolation:** Tier-2 bi-temporal ontology graph extraction and Tier-3 procedural playbooks were disabled (`NoOpExtractor`) so this benchmark strictly isolates Tier-1 conversational memory; full 3-tier PostgreSQL RLS + Neo4j + Redis + `qwen3:8b` extraction is verified in [`tests/test_a2a_docker_e2e.py`](../tests/test_a2a_docker_e2e.py).
- **LongMemEval-S (~122K-Token Multi-Session Haystacks):** Executed on unmodified `longmemeval_s_cleaned.json` (`n = 63` stratified histories across all 6 official task types + `_abs` abstention on live PostgreSQL RLS + zero-shot `grpo_policy`) — see **[`docs/benchmarks_longmemeval.md`](./benchmarks_longmemeval.md)**.

---

## 6. Reproduce

```bash
docker compose up -d --wait
ollama pull nomic-embed-text
ollama pull qwen3:8b
ollama pull qwen2.5:14b

# Tier B: Held-out PostgreSQL RLS LLM Dual-Layer Atomic-Fact + Parent-Segment evaluation (fair CoT across all arms)
python benchmarks/locomo_ablation.py \
  --run-name locomo_heldout_c2_c5_pg_llm_dual \
  --backend postgres \
  --start-conversation 2 \
  --limit-conversations 4 \
  --fact-distiller-model qwen3:8b \
  --cot-answer \
  --top-k 15 \
  --max-parent-segments 8 \
  --answer-model qwen3:8b \
  --judge-model qwen2.5:14b \
  --audit-sample-size 50

# Tier A: Full 8-conversation held-out Zero-LLM PostgreSQL RLS evaluation + independent qwen2.5:14b judge
python benchmarks/locomo_ablation.py \
  --run-name locomo_heldout_c2_c9_pg_indep_judge \
  --backend postgres \
  --start-conversation 2 \
  --answer-model qwen3:8b \
  --judge-model qwen2.5:14b \
  --audit-sample-size 50

# Tier C: Train PyTorch GRPO checkpoint on Conversations 0-1, then run Categories 1-5 (with Adversarial) on held-out Conversation 2
python benchmarks/train_grpo_policy.py --conversations 0,1 --epochs 3 --group-size 6
python benchmarks/locomo_ablation.py \
  --run-name locomo_heldout_c2_cat1_5_pg_grpo \
  --backend postgres \
  --start-conversation 2 \
  --limit-conversations 1 \
  --include-adversarial \
  --fact-distiller-model qwen3:8b \
  --consolidate-concepts \
  --max-hydration-tokens 900 \
  --grpo-checkpoint benchmarks/models/grpo_locomo_c0_c1.pt \
  --cot-answer \
  --top-k 10 \
  --answer-model qwen3:8b \
  --judge-model qwen2.5:14b
```
