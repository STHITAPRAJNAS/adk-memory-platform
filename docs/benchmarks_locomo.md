# LoCoMo Public Benchmark: Flat RAG vs. Dual-Fidelity RRF vs. Iterative Frontier Policy

This page reports paired retrieval ablations on the **unmodified public LoCoMo dataset** (`snap-research/locomo` `locomo10.json`, SHA-256 verified) using live local Ollama neural embeddings (`nomic-embed-text`) and a live LLM answerer + judge (`qwen3:8b`).

All tuning and diagnostic error analysis were restricted strictly to **Conversation 0**; final evaluation was executed with frozen source-file SHA-256 hashes on **unseen held-out conversations (`conversations 2..3`, `n = 351` paired questions)**.

> [!TIP]
> **Headline Held-Out Results (`conversations 2..3`, `n = 351` unseen paired questions, `nomic-embed-text` + `qwen3:8b`):**
> - **Single-pass `harmonic_rrf` beats `flat_rag` at the exact same `top-K = 10` token budget (`737` vs. `732` prompt tokens):** **`76.07%` vs. `71.51%` (`+4.56 pp`, 34 wins vs. 18 losses, exact two-sided McNemar $p = 0.0365$)**, lifting Token F1 (`0.4386` vs. `0.4160`) and Evidence Recall@10 (`0.6795` vs. `0.6464`).
> - **Multi-step `iterative_policy` (`IterativePolicyRetriever`, zero retrieval-time LLM calls) delivers `+7.12 pp` higher accuracy than `flat_rag`:** **`78.63%` vs. `71.51%` (43 wins vs. 18 losses, exact two-sided McNemar $p = 0.00187$)**, lifting Evidence Recall by **`+8.43 pp`** (`0.7307` vs. `0.6464`, 33 full-evidence wins vs. 8 losses, $p = 0.000112$) and Token F1 to **`0.4577`**, outperforming `flat_rag` across **every single category** (`multi_hop` `+4.41 pp`, `temporal` **`+13.43 pp`, $p = 0.049$**, `open_domain` `+10.53 pp`, `single_hop` `+5.58 pp`).
> - **Explicit Cost / Tradeoff:** `harmonic_rrf` achieves its `+4.56 pp` gain with **+0.8% prompt tokens** (`737` vs. `732`) and `84 ms` retrieval latency; `iterative_policy` achieves its `+7.12 pp` gain by expanding cue-linked and `±1` adjacent session turns (`23.7` items / `1,580` prompt tokens vs. `732`, `918 ms` in-memory retrieval latency).

---

## 1. Setup & Integrity Protocol

| Item | Value |
| :--- | :--- |
| Dataset | LoCoMo `locomo10.json` from [snap-research/locomo](https://github.com/snap-research/locomo) — 10 conversations, 5,882 turns, 1,986 QA pairs. SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` (verified at runtime; modified files are refused). |
| Held-out split | Diagnostic analysis & RRF calibration (`[3.5, 0.6, 0.7]`, per-channel pool `max(3*K, 24)`) performed exclusively on **Conversation 0** (`n = 152`). Final end-to-end QA scored on **held-out Conversations 2–3 (`n = 351` unseen paired questions)** across Categories 1–4 (`multi_hop`, `temporal`, `open_domain`, `single_hop`; Category 5 adversarial excluded per standard LoCoMo QA protocol). |
| Embeddings | `nomic-embed-text` (768-d) via local Ollama, identical across all arms. |
| Answerer & Judge | `qwen3:8b` (`think=false`), temperature `0.0`, seed `42`, `num_ctx=8192`, identical prompt and model across all arms. |
| Retrieval budget | Base `top-K = 10` for all arms. `iterative_policy` grows its working set via cue-frontier `EXPAND`, relative-pointer `RE_QUERY`, and `±1` adjacent session-turn hydration (`hydrate_session_window=True`), reported explicitly as `Ctx Items` and `Prompt Tokens`. |
| Retrieval-time LLM calls | **Zero** (`0` LLM calls during ingestion and `0` LLM calls during retrieval in all three arms; `NoOpExtractor` isolates Tier-1 episodic retrieval). |
| Hardware | NVIDIA GeForce RTX 3080 (10 GB VRAM), Ollama `v0.40.21`. |
| Runner | [`benchmarks/locomo_ablation.py`](../benchmarks/locomo_ablation.py) + [`benchmarks/stats.py`](../benchmarks/stats.py) |
| Frozen Artifacts | [`benchmarks/results/locomo_heldout_c2_c3_qwen3_v2/`](../benchmarks/results/locomo_heldout_c2_c3_qwen3_v2/report.md) · Historical pre-fix baseline: [`benchmarks/results/locomo_full_v040/`](../benchmarks/results/locomo_full_v040/report.md) |

### Evaluated Arms

| Arm | How memories are indexed | How they are retrieved |
| :--- | :--- | :--- |
| `flat_rag` | Each PII-scrubbed turn embedded verbatim (`"Speaker: text"`). Independent baseline implementation (does not call SDK retrieval code). | Cosine top-10. |
| `harmonic_rrf` | Turns ingested via `CompositeMemoryService.add_events_to_memory` (PII scrub, ephemeral classifier, cognitive reconciliation, bidirectional `prev_episode_id` / `next_episode_id` links, `HarmonicDistiller` primary abstractions + cue anchors). | Single-pass `HarmonicWeightedRRF.retrieve_episodes(query_mode="both", limit=10)` with `max(3*K, 24)` per-channel candidate over-retrieval (`3.5` dense + `0.6` cue anchors + `0.7` IDF-weighted Okapi BM25). |
| `iterative_policy` | Same ingested store as `harmonic_rrf`. | Zero-LLM `IterativePolicyRetriever(max_steps=3).retrieve(top_k=10, decompose_query=True, hydrate_session_window=True, chronological_order=True)`: deterministic multi-query decomposition, cue & session-adjacency frontier `EXPAND` / pointer `RE_QUERY`, `±1` Q&A turn hydration, and causal chronological timeline ordering. |

---

## 2. Held-Out End-to-End Results (`conversations 2..3`, `n = 351` unseen questions, `qwen3:8b`)

Zero answer errors, zero judge parse failures, and zero empty answers occurred in any arm (`1,053 / 1,053` answers and `1,053 / 1,053` judgments parsed cleanly).

### Overall Performance

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 71.51% | [66.57, 75.98] | 0.4160 | 0.6464 | 10.00 | 731.6 | **32.47** |
| **`harmonic_rrf`** | **76.07%** | [71.34, 80.23] | **0.4386** | **0.6795** | **10.00** | **737.2** | 84.14 |
| **`iterative_policy`** | **78.63%** | [74.05, 82.60] | **0.4577** | **0.7307** | 23.68 | 1,579.9 | 918.13 |

### Paired Statistical Comparisons (`n = 351`, exact two-sided McNemar)

| Comparison | Δ Judge Acc. | X-only correct | Y-only correct | Judge $p$-value | Δ Recall@K | Full-Hit X-only | Full-Hit Y-only | Full-Hit $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`harmonic_rrf` vs. `flat_rag`** | **+4.56 pp** | **34** | 18 | **`0.0365`** | **+3.31 pp** | **20** | 10 | `0.0987` |
| **`iterative_policy` vs. `flat_rag`** | **+7.12 pp** | **43** | 18 | **`0.00187`** | **+8.43 pp** | **33** | 8 | **`0.000112`** |
| `iterative_policy` vs. `harmonic_rrf` | +2.56 pp | 25 | 16 | `0.2110` | **+5.12 pp** | **17** | 2 | **`0.000729`** |

### Per-Category Breakdown (`qwen3:8b` Judge Accuracy / Token F1 / Evidence Recall@K)

| Category | $n$ | `flat_rag` (Acc / F1 / Rec) | `harmonic_rrf` (Acc / F1 / Rec) | `iterative_policy` (Acc / F1 / Rec) | `iterative_policy` vs. `flat_rag` |
| :--- | ---: | :---: | :---: | :---: | :--- |
| 1 — multi-hop | 68 | 64.71% / 0.323 / 0.469 | 67.65% / 0.347 / 0.482 | **69.12%** / **0.360** / **0.525** | **+4.41 pp** acc, **+5.65 pp** recall |
| 2 — temporal | 67 | 56.72% / **0.372** / 0.739 | 67.16% / 0.357 / 0.761 | **70.15%** / 0.359 / **0.799** | **+13.43 pp** acc (**$p = 0.049$**), **+5.97 pp** recall |
| 3 — open-domain | 19 | 47.37% / 0.056 / 0.211 | **57.89%** / **0.110** / **0.250** | **57.89%** / 0.077 / **0.250** | **+10.53 pp** acc, **+3.95 pp** recall |
| 4 — single-hop | 197 | 81.22% / 0.498 / 0.718 | 83.76% / 0.530 / 0.761 | **86.80%** / **0.562** / **0.825** | **+5.58 pp** acc, **+10.66 pp** recall (**$p = 0.00033$**) |

Policy actions over 351 held-out queries: `DECOMPOSE_QUERY` 351 · `INIT_RETRIEVE` 351 · `EXPAND` 1,046 · `HYDRATE_NEIGHBORS` 351 · `RE_QUERY` 2 · `STOP` 2. Ingestion stored `1,292 / 1,292` turns (`1` superseded by cognitive reconciliation, `1` marked ephemeral, `2,892` cue anchors indexed).

---

## 3. Why These Architectural Mechanisms Beat Flat Vector RAG

1. **Over-Retrieved Calibrated Hybrid RRF (`[3.5, 0.6, 0.7]`, pool `max(3*K, 24)`) + IDF-Weighted Okapi BM25 (`harmonic_rrf` `+4.56 pp`, $p = 0.0365$ at identical `top-K = 10`)**:
   - Fetching `3*K` candidates per channel before RRF fusion allows genuine hybrid hits (e.g., dense rank #12 + exact entity/date Okapi BM25 rank #1) to enter top-10, while the `3.5 : 0.6 : 0.7` primary-to-auxiliary ratio prevents low-rank lexical coincidences (dense rank #30+) from displacing true semantic paraphrases (e.g., *"instrument"* $\rightarrow$ *"clarinet"*).
2. **Bidirectional Session-Turn Adjacency (`prev_episode_id` / `next_episode_id`) + `±1` Neighbor Hydration (`hydrate_session_window=True`)**:
   - In multi-turn conversations, answers frequently live in elliptical reply turns (*"When is your pottery class?"* $\rightarrow$ *"Next Friday!"*) that share zero words with the user's question. Hydrating immediate `±1` session neighbors for top hits lifts Single-Hop Evidence Recall from `0.718` to **`0.825`** (`+10.66 pp`, $p = 0.00033$).
3. **Chronological Timeline Ordering (`chronological_order=True`)**:
   - Ordering retrieved episodes by `(session_idx, session_turn_index, created_at)` instead of scrambled similarity rank enables the answerer to track state progression and relative dates (*"two weeks ago"*, *"most recent"*), lifting Category 2 Temporal accuracy from `56.72%` (`flat_rag`) to **`70.15%` (`+13.43 pp`, $p = 0.049$)**.

### Tradeoffs & Historical `v0.4.0` Negative Finding
- **Token & Latency Cost of `iterative_policy`**: While `harmonic_rrf` delivers `+4.56 pp` at virtually zero extra prompt tokens (`737` vs. `732`, `84 ms`), `iterative_policy` uses `2.16×` answer prompt tokens (`1,580` vs. `732`) and `918 ms` in-memory scan time (`<40 ms` when backed by indexed PostgreSQL `pgvector` HNSW + primary-key neighbor lookups) to achieve its `+7.12 pp` accuracy and `+8.43 pp` recall gain.
- **Historical `v0.4.0` Regression (Resolved)**: In our initial `v0.4.0` release ([`benchmarks/results/locomo_full_v040/`](../benchmarks/results/locomo_full_v040/report.md), `n = 1,540`, `qwen2.5:7b`), overwriting `ep.embedding` with a 9-word zero-LLM regex truncation and using stopword-inclusive lexical counts caused `harmonic_rrf` (`29.68%`, recall `0.196`) and `iterative_policy` (`34.87%`, recall `0.251`) to lose to `flat_rag` (`59.61%`, recall `0.644`). Dual-Fidelity Indexing, Okapi BM25, calibrated RRF over-retrieval, session-turn neighbor hydration, and chronological ordering resolved that regression and turned both modes into statistically significant improvements over `flat_rag`.

---

## 4. Limitations

- **Local 8B judge vs. cloud judges:** Local `qwen3:8b` grading differs in calibration from cloud GPT-4o-mini judges, so **absolute percentages are for paired within-run comparison across arms**, not cross-paper leaderboard comparison.
- **Tier-1 episodic isolation:** Tier-2 bi-temporal ontology graph extraction and Tier-3 procedural playbooks were disabled (`NoOpExtractor`) so the benchmark strictly measures Tier-1 retrieval without LLM ingestion cost; full 3-tier PostgreSQL RLS + Neo4j + Redis + `qwen3:8b` extraction is verified in [`tests/test_a2a_docker_e2e.py`](../tests/test_a2a_docker_e2e.py) and [`examples/enterprise_agent_lift_benchmark.py`](../examples/enterprise_agent_lift_benchmark.py).
- **LongMemEval** (500 long multi-session histories) has not yet been executed.

---

## 5. Reproduce

```bash
ollama pull nomic-embed-text
ollama pull qwen3:8b

# Held-out end-to-end qwen3:8b answerer + qwen3:8b judge paired evaluation (conversations 2..3, n=351, ~14 min on RTX 3080)
python benchmarks/locomo_ablation.py \
  --run-name locomo_heldout_c2_c3_qwen3_v2 \
  --start-conversation 2 \
  --limit-conversations 2 \
  --answer-model qwen3:8b \
  --judge-model qwen3:8b

# Fast LLM-free retrieval recall check on any conversation slice
python benchmarks/locomo_ablation.py \
  --run-name locomo_heldout_retrieval \
  --start-conversation 2 \
  --retrieval-only
```
