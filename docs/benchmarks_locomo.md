# LoCoMo Public Benchmark: Flat RAG vs. Harmonic RRF vs. Memora-Control Policy

This page reports paired retrieval ablations on the **unmodified public LoCoMo dataset** (`snap-research/locomo` `locomo10.json`, SHA-256 verified) using live local Ollama neural embeddings (`nomic-embed-text`) and live LLM answerers/judges (`qwen2.5:7b` and `qwen3:8b`).

It documents **both**:
1. **The initial `v0.4.0` baseline failure** (`n = 1,540` questions across all 10 conversations, `qwen2.5:7b`), which exposed a `-29.94 pp` (`harmonic_rrf`) and `-24.74 pp` (`memora_policy`) regression caused by zero-LLM primary-abstraction truncation and un-weighted lexical stopword overlap.
2. **The `v0.4.1` Dual-Fidelity Harmonic + True Okapi BM25 fix**, verified on **strictly held-out unseen conversations** (`conversations 2..9`, `n = 1,307` for full retrieval recall; `conversations 2..3`, `n = 351` for end-to-end `qwen3:8b` answering and judging; `conversation 0` was inspected during root-cause diagnosis and excluded from post-fix validation).

> [!NOTE]
> **Summary of Held-Out `v0.4.1` Results (vs. `v0.4.0`):**
> - **Eliminated the `v0.4.0` recall collapse:** On all **1,307 unseen held-out questions (`conversations 2..9`)**, `harmonic_rrf` Evidence Recall@10 rises from **`0.196` (`v0.4.0`) to `0.638`**, matching `flat_rag` (`0.638`, exact McNemar $p = 1.00$), while **`memora_policy` reaches `0.660` (`+2.17 pp` over `flat_rag`, 25 full-evidence wins vs. 1 loss, exact McNemar $p = 1.0 \times 10^{-6}$)** and beats `flat_rag` on evidence recall in every category.
> - **End-to-end `qwen3:8b` answerer + judge (`conversations 2..3`, `n = 351`):** `flat_rag` **72.36%**, `harmonic_rrf` **70.09%** ($\Delta = -2.28$ pp, $p = 0.169$, not statistically significant; Token F1 `0.4163` vs. `0.4142`; identical `0.6464` Evidence Recall@10), `memora_policy` **71.51%** ($\Delta = -0.85$ pp vs. `flat_rag`, $p = 0.743$, not significant; **highest Token F1 `0.4302`**, **highest Evidence Recall@10 `0.6708`**, $p = 0.0156$, and **84.26% vs. 80.71%** on single-hop).
> - **Remaining tradeoff / cost:** `memora_policy` uses **+61% answer prompt tokens** (`1,175` vs. `732`), **~9× higher retrieval latency** than `harmonic_rrf` (`720 ms` vs. `81 ms` in-memory), and scores lower on Category 2 temporal questions (`49.25%` vs. `61.19%` on `n = 67`) because extra expanded dated turns add date distractors for an 8B answerer when `enable_relevance_filter` and Tier-2 bi-temporal graph extraction are disabled.

---

## 1. Setup & Integrity Protocol

| Item | Value |
| :--- | :--- |
| Dataset | LoCoMo `locomo10.json` from [snap-research/locomo](https://github.com/snap-research/locomo) — 10 conversations, 5,882 turns, 1,986 QA pairs. SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` (verified at runtime; modified files are refused). |
| Category protocol | Categories 1–4 scored (`1_multi_hop`, `2_temporal`, `3_open_domain`, `4_single_hop`); Category 5 (adversarial) excluded from primary accuracy, matching Mem0 / Memora protocol. |
| Embeddings | `nomic-embed-text` (768-d) via local Ollama, identical across all arms. |
| Answerer / Judge | `qwen3:8b` (`think=false`, post-fix held-out run) and `qwen2.5:7b` (`v0.4.0` full baseline), temperature `0.0`, seed `42`, `num_ctx=8192`, identical across all arms within each run. |
| Prompts | Answer prompt and LLM-judge prompt adapted from `microsoft/Memora` `app/locomo` (MIT), originally from Mem0. Identical for all arms. |
| Retrieval budget | `top-K = 10` for every arm. `memora_policy` may grow its working set beyond `K` via `EXPAND` / `RE_QUERY`; extra context is measured and reported as `Ctx Items` and `Prompt Tokens`. |
| Graph extraction | Disabled (`NoOpExtractor`) so the ablation isolates **Tier-1 episodic retrieval** only. |
| Hardware | NVIDIA GeForce RTX 3080 (10 GB VRAM), Ollama `v0.40.21`. |
| Runner | [`benchmarks/locomo_ablation.py`](../benchmarks/locomo_ablation.py) + [`benchmarks/stats.py`](../benchmarks/stats.py) |
| Frozen Artifacts | [`benchmarks/results/locomo_full_v040/`](../benchmarks/results/locomo_full_v040/report.md) · [`benchmarks/results/locomo_heldout_c2_c9_retrieval/`](../benchmarks/results/locomo_heldout_c2_c9_retrieval/report.md) · [`benchmarks/results/locomo_heldout_c2_c3_qwen3/`](../benchmarks/results/locomo_heldout_c2_c3_qwen3/report.md) (each with `manifest.json` freezing source-file SHA-256 hashes) |

### Arms Evaluated

| Arm | How memories are indexed | How they are retrieved |
| :--- | :--- | :--- |
| `flat_rag` | Each PII-scrubbed turn embedded verbatim (`"Speaker: text"`). Independent baseline implementation (does not call SDK retrieval code). | Cosine top-10. |
| `harmonic_rrf` | Turns ingested through production `CompositeMemoryService.add_events_to_memory` (PII scrub, ephemeral classifier, cognitive reconciliation, `HarmonicDistiller` primary abstractions + cue anchors). | `HarmonicWeightedRRF.retrieve_episodes(query_mode="both", limit=10)` (Dual-Fidelity primary `2.5` + cue anchor `1.0` + Okapi BM25 `0.8`). |
| `memora_policy` | Same ingested store as `harmonic_rrf`. | `MemoraControlPolicyRetriever(max_steps=3).retrieve(top_k=10)` (`INIT_RETRIEVE -> EXPAND | RE_QUERY | STOP`). |

---

## 2. Held-Out `v0.4.1` Results

Because `conversation 0` was inspected to diagnose the `v0.4.0` failure, all post-fix validation was executed strictly on **unseen held-out conversations** (`--start-conversation 2`) with zero dataset-specific rules or vocabulary added to library code.

### 2A. Full Held-Out Retrieval Recall (`conversations 2..9`, `n = 1,307` unseen questions, LLM-free)

| Arm | Overall Evidence Recall@10 | Multi-Hop (`n=239`) | Temporal (`n=258`) | Open-Domain (`n=81`) | Single-Hop (`n=727`) | Ctx Items | Retrieval ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat_rag` | 0.6384 | 0.4222 | 0.6818 | 0.3639 | 0.7247 | 10.00 | **31.66** |
| `harmonic_rrf` | 0.6376 | 0.4222 | 0.6780 | 0.3639 | 0.7247 | 10.00 | 83.85 |
| **`memora_policy`** | **0.6601** | **0.4492** | **0.6993** | **0.4119** | **0.7432** | 17.71 | 774.75 |

**Paired Full-Evidence Hit Comparisons (`evidence_recall == 1.0`, exact two-sided McNemar, `n = 1,307`):**
- `harmonic_rrf` vs. `flat_rag`: **−0.08 pp** mean recall delta (`0` harmonic-only full hits vs. `1` flat-only full hit, **$p = 1.00$** — statistically identical, while executing PII scrubbing, reconciliation, and cue indexing; `5,092 / 5,094` turns stored, `11,544` cue anchors indexed).
- **`memora_policy` vs. `flat_rag`**: **+2.17 pp** mean recall delta (**`25` policy-only full-evidence wins vs. `1` loss, exact McNemar $p = 1.0 \times 10^{-6}$**).
- **`memora_policy` vs. `harmonic_rrf`**: **+2.25 pp** mean recall delta (**`25` policy-only full-evidence wins vs. `0` losses, exact McNemar $p < 10^{-6}$**).
- Policy actions over 1,307 unseen queries: `INIT_RETRIEVE` 1,307 · `EXPAND` 2,542 · `RE_QUERY` 478 · `STOP` 452.

### 2B. End-to-End Held-Out `qwen3:8b` Answerer + `qwen3:8b` Judge (`conversations 2..3`, `n = 351` unseen questions)

Zero answer errors, zero judge parse failures, and zero empty answers occurred in any arm (`1,053 / 1,053` answers and `1,053 / 1,053` judgments parsed cleanly).

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@10 | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`flat_rag`** | **72.36%** | [67.46, 76.78] | 0.4142 | 0.6464 | 10.00 | **731.6** | **32.33** |
| `harmonic_rrf` | 70.09% | [65.10, 74.64] | 0.4163 | 0.6464 | 10.00 | 732.4 | 81.30 |
| `memora_policy` | 71.51% | [66.57, 75.98] | **0.4302** | **0.6708** | 17.61 | 1,175.0 | 719.53 |

**Paired Comparisons (`n = 351`, exact two-sided McNemar):**

| Comparison | Δ Judge Acc. | X-only correct | Y-only correct | Judge $p$-value | Δ Recall@10 | Full-Hit X-only | Full-Hit Y-only | Full-Hit $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `harmonic_rrf` vs. `flat_rag` | −2.28 pp | 9 | 17 | `0.1686` (n.s.) | **+0.00 pp** | 0 | 0 | `1.0000` |
| `memora_policy` vs. `flat_rag` | −0.85 pp | 17 | 20 | `0.7428` (n.s.) | **+2.44 pp** | **7** | **0** | **`0.0156`** |
| `memora_policy` vs. `harmonic_rrf` | +1.42 pp | 17 | 12 | `0.4583` (n.s.) | **+2.44 pp** | **7** | **0** | **`0.0156`** |

**By Category (`qwen3:8b` LLM-Judge Accuracy / Token F1 / Evidence Recall@10, `n = 351`):**

| Category | $n$ | `flat_rag` (Acc / F1 / Rec) | `harmonic_rrf` (Acc / F1 / Rec) | `memora_policy` (Acc / F1 / Rec) |
| :--- | ---: | :---: | :---: | :---: |
| 1 — multi-hop | 68 | **66.18%** / 0.323 / 0.469 | 64.71% / 0.339 / 0.469 | 61.76% / **0.370** / **0.499** |
| 2 — temporal | 67 | **61.19%** / **0.372** / 0.739 | 50.75% / 0.349 / 0.739 | 49.25% / 0.346 / **0.746** |
| 3 — open-domain | 19 | 47.37% / 0.056 / 0.211 | **52.63%** / **0.079** / 0.211 | **52.63%** / 0.055 / **0.316** |
| 4 — single-hop | 197 | 80.71% / 0.495 / 0.718 | 80.20% / 0.499 / 0.718 | **84.26%** / **0.516** / **0.739** |

### What Wins and What Loses Post-Fix
- **Wins:**
  - `memora_policy` achieves a **statistically significant Evidence Recall@10 gain** on both the 351-question slice (`+2.44 pp`, 7 vs. 0, $p = 0.0156$) and the full 1,307-question unseen corpus (`+2.17 pp`, 25 vs. 1, $p = 10^{-6}$), plus the **highest overall Token F1 (`0.4302`)**, **highest single-hop accuracy (`84.26%` vs. `80.71%`)**, and **highest open-domain accuracy (`52.63%` vs. `47.37%`)**.
  - `harmonic_rrf` restores **exact evidence-recall parity** with `flat_rag` (`0.6464` vs. `0.6464` on `n = 351`; `0.6376` vs. `0.6384` on `n = 1,307`, $p = 1.00$) and slightly higher Token F1 (`0.4163` vs. `0.4142`).
- **Losses / Tradeoffs:**
  - On **Category 2 temporal questions** (`n = 67`), even though `harmonic_rrf` retrieves the exact same gold evidence as `flat_rag` (`0.7388` vs. `0.7388`) and `memora_policy` retrieves *more* gold evidence (`0.7463`), RRF rank-order shifts and `EXPAND`'s extra dated turns (`16.7` vs. `10.0` items) lower `qwen3:8b` temporal judge accuracy (`50.75%` / `49.25%` vs. `61.19%`). Pair `iterative_policy` with `enable_relevance_filter=True` or Tier-2 bi-temporal graph extraction when answering date-sensitive queries.
  - `memora_policy` increases prompt tokens by **+61%** (`1,175` vs. `732`) and retrieval latency (`720 ms` vs. `81 ms` for `harmonic_rrf` and `32 ms` for `flat_rag`).

---

## 3. Historical `v0.4.0` Baseline Failure & Root-Cause Diagnosis (`n = 1,540`, `qwen2.5:7b`)

On the published `v0.4.0` release (before Dual-Fidelity indexing and Okapi BM25), running all 10 conversations (`n = 1,540` paired questions) with `nomic-embed-text` + `qwen2.5:7b` produced a large, statistically significant regression:

| Arm (`v0.4.0`) | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@10 | Ctx Items | Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`flat_rag`** | **59.61%** | [57.14, 62.03] | **0.412** | **0.644** | 10.0 | **741** | **65** |
| `harmonic_rrf` (`v0.4.0`) | 29.68% | [27.45, 32.01] | 0.209 | 0.196 | 10.0 | 806 | 238 |
| `memora_policy` (`v0.4.0`) | 34.87% | [32.53, 37.29] | 0.240 | 0.251 | 18.4 | 1,341 | 2,658 |

- `harmonic_rrf` vs. `flat_rag`: **−29.94 pp** (`86` vs. `547`, $p < 10^{-6}$).
- `memora_policy` vs. `flat_rag`: **−24.74 pp** (`110` vs. `491`, $p < 10^{-6}$).
- `memora_policy` vs. `harmonic_rrf`: **+5.19 pp** (`138` vs. `58`, $p < 10^{-6}$).

### Three Compounding Root Causes Fixed in `v0.4.1`
1. **Lossy zero-LLM primary vector overwrite (`service.py`)**: When no LLM extractor supplied `primary_abstraction`, `v0.4.0` embedded a 9-word regex truncation instead of the full speaker-attributed turn, dropping speaker names and trailing nouns. **Fix:** Dual-Fidelity Harmonic Indexing embeds the LLM's explicit `primary_abstraction` when an LLM extractor provides one, and preserves the full speaker-attributed turn embedding (`f"{author}: {clean_text}"`) in zero-LLM mode while still indexing entity-anchored `cue_anchors`.
2. **Conversational interjection cue noise (`harmonic.py`)**: Casual greetings produced noisy cue anchors (`"Hey Mel you you"`, `"Good to see"`, `"so powerful"`). **Fix:** Expanded pronoun/interjection stopword filtering and required entity anchors for zero-LLM cue generation.
3. **Un-weighted stopword overlap in lexical RRF (`in_memory.py`, `redis_unified.py`, `postgres_pgvector.py`)**: Raw `len(q_terms & doc_terms)` weighted `"when"`, `"did"`, `"to"` equally with rare entities like `"lgbtq"`. **Fix:** Replaced raw token-count overlap with IDF-weighted, length-normalized **Okapi BM25 ($k_1 = 1.5, b = 0.75$)** with stopword removal.

---

## 4. Limitations

- **Local 7B/8B judge vs. GPT-4o-mini:** Local `qwen3:8b` / `qwen2.5:7b` judges differ in strictness from the GPT-4o-mini judge used in Mem0/Memora papers, so **absolute accuracies are not directly comparable to external paper leaderboards**. Within each table, all arms are paired on the exact same questions, embedder, answerer, and judge.
- **Tier-1 episodic isolation:** Tier-2 bi-temporal ontology graph extraction (`OllamaOntologyExtractorAdapter`) and Tier-3 procedural playbooks are disabled in this benchmark so it strictly isolates episodic retrieval; those tiers are tested against live Docker + `qwen3:8b` in [`tests/test_a2a_docker_e2e.py`](../tests/test_a2a_docker_e2e.py) and [`examples/enterprise_agent_lift_benchmark.py`](../examples/enterprise_agent_lift_benchmark.py).
- **LongMemEval** (500 long multi-session histories) has not yet been executed.

---

## 5. Reproduce

```bash
# Requires local Ollama with models pulled
ollama pull nomic-embed-text
ollama pull qwen3:8b

# 1. Held-out full 1,307-question retrieval recall ablation (conversations 2..9, LLM-free)
python benchmarks/locomo_ablation.py \
  --run-name locomo_heldout_c2_c9_retrieval \
  --start-conversation 2 \
  --retrieval-only

# 2. Held-out end-to-end qwen3:8b answerer + qwen3:8b judge paired run (conversations 2..3, n=351, ~12 min on RTX 3080)
python benchmarks/locomo_ablation.py \
  --run-name locomo_heldout_c2_c3_qwen3 \
  --start-conversation 2 \
  --limit-conversations 2 \
  --answer-model qwen3:8b \
  --judge-model qwen3:8b

# 3. Optional: enable live qwen3:8b Memora-Control policy controller (--policy-model qwen3:8b)
python benchmarks/locomo_ablation.py \
  --run-name smoke_qwen3_policy \
  --start-conversation 2 \
  --limit-conversations 1 \
  --limit-questions 20 \
  --answer-model qwen3:8b \
  --judge-model qwen3:8b \
  --policy-model qwen3:8b
```
