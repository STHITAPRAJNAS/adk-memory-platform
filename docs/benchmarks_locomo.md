# LoCoMo Benchmark: Flat RAG vs. Harmonic RRF vs. Memora-Control Policy

This page reports a paired retrieval ablation on the **unmodified public LoCoMo dataset** using live neural embeddings and a live LLM answerer + judge. It measures the `v0.4.0` Harmonic retrieval modes against a plain vector-search baseline.

> [!WARNING]
> **Result: on LoCoMo, both Harmonic retrieval modes in `v0.4.0` perform significantly worse than plain flat vector search.** `harmonic_rrf` loses **-29.9 pp** and `memora_policy` loses **-24.7 pp** LLM-judge accuracy versus `flat_rag` (exact McNemar `p < 1e-6`, n = 1,540 paired questions). Because `v0.4.0` ingestion embeds the distilled `primary_abstraction` instead of the full turn text (as `v0.3.0` did) and `search_memory()` defaults to `retrieval_strategy="harmonic_rrf"`, **`v0.4.0` default retrieval is likely a regression versus `v0.3.0` for conversational memory.** See [Analysis](#3-analysis-why-harmonic-loses-here).

---

## 1. Setup

| Item | Value |
| :--- | :--- |
| Dataset | LoCoMo `locomo10.json` from [snap-research/locomo](https://github.com/snap-research/locomo) — 10 conversations, 5,882 turns, 1,986 QA pairs. SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` (verified at runtime; the runner refuses a modified file). |
| Questions scored | **1,540** (categories 1–4). Category 5 (adversarial, 446 questions) excluded, matching the Mem0 / Memora LoCoMo protocol. |
| Embeddings | `nomic-embed-text` (768-d) via local Ollama, identical for all arms. |
| Answerer / Judge | `qwen2.5:7b` (Q4_K_M) via local Ollama, temperature 0, seed 42, `num_ctx=8192`. Same model for all arms. |
| Prompts | Answer prompt and LLM-judge prompt adapted from `microsoft/Memora` `app/locomo` (MIT), originally from Mem0. Identical for all arms. |
| Retrieval budget | top-K = 10 for every arm. `memora_policy` may grow its working set beyond K via `EXPAND` / `RE_QUERY`; that extra context is reported as prompt tokens. |
| Graph extraction | Disabled (no-op extractor) so the ablation isolates **episodic retrieval** only. |
| Hardware | NVIDIA RTX 3080 (10 GB). Full run: 1 h 48 min. |
| Runner | [`benchmarks/locomo_ablation.py`](../benchmarks/locomo_ablation.py) |
| Raw report | [`benchmarks/results/locomo_full_v040/report.json`](../benchmarks/results/locomo_full_v040/report.json), [`report.md`](../benchmarks/results/locomo_full_v040/report.md), [`manifest.json`](../benchmarks/results/locomo_full_v040/manifest.json) (frozen SHA-256 of every evaluated source file) |

### Arms

| Arm | How memories are indexed | How they are retrieved |
| :--- | :--- | :--- |
| `flat_rag` | Each PII-scrubbed turn embedded verbatim (`"Speaker: text"`). Independent baseline code — does not use SDK retrieval. | Cosine top-10. |
| `harmonic_rrf` | Turns ingested through the **production path** `CompositeMemoryService.add_events_to_memory` (PII scrub, ephemeral classifier, reconciliation, zero-LLM `HarmonicDistiller` primary abstractions + cue anchors). | `HarmonicWeightedRRF.retrieve_episodes(query_mode="both", limit=10)` (primary `2.0` + cue `1.0` + lexical `1.0`). |
| `memora_policy` | Same ingested store as `harmonic_rrf`. | `MemoraControlPolicyRetriever(max_steps=3).retrieve(top_k=10)` using the SDK's **deterministic (zero-LLM) policy**. |

### Metrics & integrity rules
- **LLM-judge accuracy** with **Wilson 95% CI**; **exact two-sided McNemar** p-values on paired per-question correctness.
- **Token F1** (official LoCoMo `simple_tokenize` set-F1) and **evidence recall@K** (fraction of the dataset's gold `evidence` turns present in retrieved context — LLM-free).
- Failed or empty answers are scored **0** (never dropped). Result: 0 answer errors, 0 judge parse failures, 0 empty answers in all three arms.
- Ingestion fidelity: 5,880 / 5,882 turns stored (2 dropped as reconciliation `NOOP` duplicates, 5 superseded, 3 marked ephemeral).

---

## 2. Results

### Overall (n = 1,540 paired questions)

| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@10 | Ctx Items | Answer Prompt Tokens | Retrieval ms |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`flat_rag`** | **59.61%** | [57.14, 62.03] | **0.412** | **0.644** | 10.0 | **741** | **65** |
| `harmonic_rrf` | 29.68% | [27.45, 32.01] | 0.209 | 0.196 | 10.0 | 806 | 238 |
| `memora_policy` | 34.87% | [32.53, 37.29] | 0.240 | 0.251 | 18.4 | 1,341 | 2,658 |

### Paired comparisons (exact McNemar)

| Comparison | Δ Accuracy | X-only correct | Y-only correct | p-value |
| :--- | ---: | ---: | ---: | ---: |
| `harmonic_rrf` vs `flat_rag` | **−29.94 pp** | 86 | 547 | < 1e-6 |
| `memora_policy` vs `flat_rag` | **−24.74 pp** | 110 | 491 | < 1e-6 |
| `memora_policy` vs `harmonic_rrf` | **+5.19 pp** | 138 | 58 | < 1e-6 |

### By category (LLM-judge accuracy)

| Category | n | `flat_rag` | `harmonic_rrf` | `memora_policy` | `memora_policy` vs `flat_rag` (p) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 1 — multi-hop | 282 | **49.29%** | 23.76% | 29.08% | −20.2 pp (p < 1e-6) |
| 2 — temporal | 321 | **47.66%** | 24.30% | 26.79% | −20.9 pp (p < 1e-6) |
| 3 — open-domain | 96 | **39.58%** | 18.75% | 31.25% | −8.3 pp (p = 0.152, not significant) |
| 4 — single-hop | 841 | **69.92%** | 34.96% | 40.31% | −29.6 pp (p < 1e-6) |

Memora-policy actions over 1,540 queries: `INIT_RETRIEVE` 1,540 · `EXPAND` 4,024 · `RE_QUERY` 230 · `STOP` 213.

### What wins and what loses

- **Loss (large, significant):** both Harmonic arms versus plain flat embedding retrieval, in every category except open-domain for `memora_policy` (not significant).
- **Win (small, significant):** the iterative `memora_policy` beats single-pass `harmonic_rrf` by +5.2 pp (p < 1e-6), so cue-frontier `EXPAND` does recover some missed evidence — at **+66% answer prompt tokens** and **~11× retrieval latency** versus `harmonic_rrf`.
- **Cost:** the Harmonic arms are slower and use more tokens than `flat_rag` while answering fewer questions correctly.

---

## 3. Analysis: why Harmonic loses here

Evidence recall@10 drops from **0.64** (`flat_rag`) to **0.20** (`harmonic_rrf`), so the loss is in retrieval, not in answer generation. A sanity check confirmed every retrieved item maps back to a real LoCoMo turn (0 unmapped `dia_id`s), so this is not a measurement bug.

The root cause is the **zero-LLM `HarmonicDistiller`** used by default ingestion on casual conversational turns:

| LoCoMo turn | Distilled `primary_abstraction` (what gets embedded) | Distilled `cue_anchors` |
| :--- | :--- | :--- |
| "Hey Mel! Good to see you! How have you been?" | `Hey Mel! Good to see you! How have you been?` | `Hey Mel you you`, `Good to see` |
| "I went to a LGBTQ support group yesterday and it was so powerful." | `went to LGBTQ support group yesterday it so powerful` | `so powerful` |
| "Wow, love that painting! So cool you found such a helpful group…" | `Wow love painting So cool you found helpful` | `Wow group`, `Wow it done you` |

1. **The embedded primary key loses information.** `v0.4.0` embeds the truncated abstraction instead of the full turn; speaker names and trailing details are dropped (`v0.3.0` embedded the full `clean_text`, equivalent to `flat_rag`).
2. **Cue anchors are mostly noise on chit-chat.** Rule-based cues such as `"Good to see"` or `"so powerful"` match many unrelated turns, and the cue channel injects them into the RRF fusion with weight 1.0.
3. **Memora generates abstractions and cues with an LLM.** Our deterministic distiller was designed for entity-dense enterprise text (order IDs, service names), which is what the synthetic lift benchmark tests; it does not transfer to open conversational data.

### Relationship to the synthetic benchmarks
The [12-scenario enterprise lift benchmark](./local_setup_and_testing.md#5-head-to-head-ab-enterprise-agent-lift-benchmark-examplesenterprise_agent_lift_benchmarkpy) verifies that specific mechanisms work (e.g. a relative pointer is resolved via `RE_QUERY`). It does **not** measure retrieval accuracy on realistic data. This LoCoMo run is the first unmodified public-dataset measurement, and it contradicts the assumption that Harmonic retrieval improves recall by default.

---

## 4. Limitations

- **Judge strength:** a local 7B judge is weaker and more lenient/noisy than the GPT-4o-mini judge used by Mem0/Memora, so **absolute accuracies are not comparable to published LoCoMo numbers**. The comparison between arms is still paired and uses the identical judge.
- **Single embedding model** (`nomic-embed-text`) and single answerer; results may shift with stronger models, but a 0.64 → 0.20 evidence-recall gap is retrieval-level and model-independent in direction.
- **Deterministic policy only:** `memora_policy` used the zero-LLM heuristic policy. An LLM `policy_llm_fn` and LLM-generated abstractions/cues (as in Memora) were **not** evaluated.
- **Graph tier disabled:** Tier-2 bi-temporal graph and Tier-3 playbooks were not part of this ablation.
- **LongMemEval not yet run.**

---

## 5. Reproduce

```bash
# Requires a running local Ollama with the models pulled
ollama pull nomic-embed-text
ollama pull qwen2.5:7b

# Smoke test (1 conversation, 20 questions, ~3 min)
python benchmarks/locomo_ablation.py --run-name smoke --limit-conversations 1 --limit-questions 20

# Full run (1,540 questions x 3 arms, ~2 h on an RTX 3080)
python benchmarks/locomo_ablation.py --run-name locomo_full

# Options: --embed-model, --answer-model, --judge-model, --top-k, --policy-max-steps,
#          --include-adversarial, --concurrency, --ollama-url
```

The dataset is downloaded on first run and verified against its SHA-256. A run directory records a manifest of source-file hashes; resuming a run after code, data, or config changes is refused.
