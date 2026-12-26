# Open-Source Competitor Benchmark: `agentic-composite-memory` vs. Mem0 vs. LangMem vs. Zep Graphiti

This report documents a **frozen-hash, apples-to-apples head-to-head evaluation** comparing **`agentic-composite-memory v0.7.0`** against unmodified upstream PyPI releases of three widely adopted open-source agent memory libraries—**Mem0 (`mem0ai==2.2.1`)**, **LangMem (`langmem==0.0.30`)**, and **Zep Graphiti (`graphiti-core==1.0.1`)**—plus an independent **`flat_rag`** cosine baseline.

Every system was executed on the **exact same local Docker database stack, neural embedding model (`nomic-embed-text`), reader LLM (`qwen3:8b`, `think=false`, `temperature=0.0`), answer prompt template, and independent judge model (`qwen2.5:14b`)**. Per our empirical engineering standards, **every win, loss, ingestion cost, and statistical $p$-value is reported symmetrically**.

---

## 1. Executive Summary

> [!TIP]
> **Key Head-to-Head Findings Across Three Suites ([`benchmarks/results/competitor_shootout_v070/`](../benchmarks/results/competitor_shootout_v070/report.md)):**
> 1. **Unmodified Held-Out Public `LoCoMo` (`Conversation 2`, `32` sessions, `663` turns, `n = 193` unseen questions across ALL 5 Categories 1–5 including Adversarial Abstention):**
>    - **`agentic-composite-memory` Dual-Layer + PyTorch GRPO (`acm_grpo_dual`) achieves `74.09%` Judge Accuracy (`[67.48%, 79.76%]`), statistically significantly outperforming every competing system ($p < 0.05$ across all four):**
>      - **`+10.88 pp` over Zep Graphiti v1.0.1 (`63.21%`)** (`44` wins vs. `23` losses, **exact two-sided McNemar $p = 0.01393$**) while using **`3.47×` fewer ingestion LLM calls (`143` vs. `496`)**, **`3.06×` faster ingestion (`606.7s` vs. `1,856.0s`)**, and fewer prompt tokens (`1,473.6` vs. `1,605.7`).
>      - **`+8.29 pp` over Naive Flat Vector RAG (`65.80%`)** (`35` wins vs. `19` losses, **exact McNemar $p = 0.04022$**).
>      - **`+25.90 pp` over Mem0 v2.2.1 (`48.19%`)** (`64` wins vs. `14` losses, **exact McNemar $p < 10^{-8}$**).
>      - **`+49.22 pp` over LangMem v0.0.30 (`24.87%`)** (`104` wins vs. `9` losses, **exact McNemar $p < 10^{-16}$**).
>    - **`agentic-composite-memory` Zero-LLM Fast-Path (`acm_zero_llm`) reaches `69.95%` Judge Accuracy and `#1` Token F1 (`0.5443`) with `0` ingestion LLM calls and `0` retrieval LLM calls (`6.6s` total ingestion = `10.0 ms/turn`)**—beating Zep Graphiti (`63.21%`) by **`+6.74 pp`** at **`281×` faster ingestion**, Mem0 v2 (`48.19%`) by **`+21.76 pp`** ($p = 10^{-6}$), and LangMem (`24.87%`) by **`+45.08 pp`**.
> 2. **Unmodified Public `LongMemEval-Oracle` (`n = 21` stratified `3 × 7` across all 7 official ICLR 2025 capabilities, ~350-token ShareGPT essay turns):**
>    - Among all 4 agent memory platforms, **`acm_zero_llm` ranks `#1` on both Judge Accuracy (`57.14%`) and Token F1 (`0.3138`)** while ingesting in **`5.1s` (`0` LLM calls)** vs. **Zep Graphiti (`47.62%`, F1 `0.2525`, `643` LLM calls, `2,520.1s`)**, **Mem0 v2 (`47.62%`, F1 `0.2059`, `75` LLM calls, `360.8s`)**, and **LangMem (`33.33%`, F1 `0.1348`, `86` LLM calls, `548.1s`)**.
>    - **Candid Negative Finding (Reported Symmetrically):** Because `LongMemEval-Oracle` contains *only* the `1–2` ground-truth evidence sessions (`0` distractor sessions), raw `top-10` `flat_rag` (`2,260.9` prompt tokens) hands almost the entire verbatim oracle transcript directly to the reader and scores `71.43%`, whereas all four 8B-LLM-distilled systems (`Mem0` `47.62%`, `Graphiti` `47.62%`, `acm_grpo_dual` `42.86%`, `LangMem` `33.33%`) lose fine-grained ShareGPT essay detail during fact compression. (On full **122K-token / 50-session `LongMemEval-S` haystacks**, see [`docs/benchmarks_longmemeval.md`](./benchmarks_longmemeval.md), where `harmonic_rrf` reaches `71.43%` overall and lifts `temporal-reasoning` by `+22.22 pp`.)
> 3. **Objective 6-Axis Enterprise Production & Adversarial Scorecard:**
>    - **`agentic-composite-memory v0.7.0` passes `6 / 6`** deterministic production checks (Point-in-Time `as_of` historical queries, Sibling-ID disambiguation, DB-kernel fail-closed `NOBYPASSRLS` Postgres RLS, 20-pod parallel session CAS linearizability, `13.0 ms` Zero-LLM hot-path write option, and complete GDPR purge), compared to **`3 / 6` for Zep Graphiti**, **`2 / 6` for Mem0 v2**, and **`2 / 6` for LangMem**.

---

## 2. Experimental Protocol & Fairness Controls

| Control | Exact Configuration |
| :--- | :--- |
| **Upstream PyPI Versions** | `agentic-composite-memory==0.7.0` · `mem0ai==2.2.1` · `langmem==0.0.30` · `graphiti-core==1.0.1` (recorded in [`manifest.json`](../benchmarks/results/competitor_shootout_v070/manifest.json)). |
| **Backing Storage** | **Mem0 v2**: Live Docker PostgreSQL 16 `pgvector` (`:5433`) · **LangMem**: LangGraph `InMemoryStore(index={"dims": 768})` + `create_memory_store_manager` (`trustcall`) · **Zep Graphiti**: Live Docker Neo4j 5 (`:7687`) · **`agentic-composite-memory`**: Live Docker PostgreSQL 16 `pgvector` connected strictly as non-superuser **`platform_app_user` (`NOBYPASSRLS`, `FORCE ROW LEVEL SECURITY`)** (+ Neo4j 5 for Tier-2 bi-temporal graph in Suite 3). |
| **Embeddings & LLMs** | **Embeddings:** `nomic-embed-text` (`768`-d; zero-padded to `1536`-d on ACM Postgres partitions, preserving exact cosine similarity). **Extractor / Answerer:** `qwen3:8b` (`think=false`, `temperature=0.0`, `seed=42`, `num_ctx=8192`) via local Ollama `v0.40.26` on NVIDIA RTX 3080 (`10 GB` VRAM). **Independent Judge:** `qwen2.5:14b` (`temperature=0.0`, `seed=42`, separate model family/size). |
| **Competitor Parity Safeguards** | Explicit `think=false` / `reasoning=False` wired into Mem0's Ollama client, LangMem's `ChatOllama`, and Graphiti's native Ollama `/api/chat` `LLMClient` (with native Pydantic `model_json_schema()` grammar enforcement so Graphiti never suffers Qwen3 `<think>` truncation or schema parse crashes). Session timestamps (`[session_date]`) and speaker names are supplied identically to all 6 arms. |
| **Identical Reader & Judge Prompts** | All 6 arms retrieve at `top-K = 10` (capped at `6,400` context chars), inject their retrieved context into the **exact same** `COT_ANSWER_PROMPT` (LoCoMo) or `LONGMEMEVAL_ANSWER_PROMPT` (LongMemEval), and are graded blindly by `qwen2.5:14b`. Empty or failed answers are scored `0`. |
| **Frozen Artifacts** | Harness: [`benchmarks/competitor_shootout.py`](../benchmarks/competitor_shootout.py) · Manifest & SHA-256 hashes: [`manifest.json`](../benchmarks/results/competitor_shootout_v070/manifest.json) · Full JSON/Markdown metrics: [`report.json`](../benchmarks/results/competitor_shootout_v070/report.json), [`report.md`](../benchmarks/results/competitor_shootout_v070/report.md). |

---

## 3. Suite 1: Unmodified Held-Out Public `LoCoMo` (`n = 193`, Categories 1–5)

Evaluated on unseen held-out **Conversation 2** (`32` multi-month sessions, `663` dialogue turns, `193` QA pairs = `1,158` paired responses across all 5 categories, including Category 5 false-premise adversarial abstention). Our PyTorch GRPO checkpoint (`grpo_locomo_c0_c1.pt`) was trained strictly on Conversations 0 & 1 (`0` overlap).

### Overall Quality, Latency & Ingestion Cost (`top-K = 10`)

| System | `qwen2.5:14b` Judge Acc. | Wilson 95% CI | Token F1 *(Cat 1–4)* | Mean Prompt Tokens | Retrieval ms | Ingest LLM Calls | Total Ingest Time |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `Naive Flat Vector RAG` | 65.80% | [58.86%, 72.13%] | 0.4928 | 811.6 | 83.53 | 0 | **0.1 s** |
| `Mem0 v2` (`mem0ai==2.2.1` + PG `pgvector`) | 48.19% | [41.24%, 55.20%] | 0.2827 | **743.5** | 48.90 | 38 | 150.2 s |
| `LangMem` (`langmem==0.0.30` + `BaseStore`) | 24.87% | [19.30%, 31.42%] | 0.0725 | 1,289.0 | **39.91** | 39 | 347.5 s |
| `Zep Graphiti` (`graphiti-core==1.0.1` + Neo4j 5) | 63.21% | [56.21%, 69.70%] | 0.4833 | 1,605.7 | 95.74 | 496 | 1,856.0 s |
| **`agentic-composite-memory` (Zero-LLM Iterative)** | **69.95%** | [63.14%, 75.98%] | **0.5443** | 1,502.4 | 372.81 | **0** | **6.6 s** |
| **`agentic-composite-memory` (Dual-Layer + PyTorch GRPO)** | **74.09%** | **[67.48%, 79.76%]** | 0.4912 | 1,473.6 | 588.92 | 143 | 606.7 s |

### Paired Statistical Comparisons (`n = 193`, Exact Two-Sided McNemar — Wins & Losses Symmetric)

| Comparison (`ACM vs. Competitor`) | Δ Judge Acc. (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar $p$ |
| :--- | ---: | ---: | ---: | ---: |
| **`acm_grpo_dual` vs. `zep_graphiti`** | **+10.88 pp** | **44** | 23 | **`0.01393`** *(significant)* |
| **`acm_grpo_dual` vs. `flat_rag`** | **+8.29 pp** | **35** | 19 | **`0.04022`** *(significant)* |
| **`acm_grpo_dual` vs. `mem0_v2`** | **+25.90 pp** | **64** | 14 | **`< 1e-8`** *(significant)* |
| **`acm_grpo_dual` vs. `langmem`** | **+49.22 pp** | **104** | 9 | **`< 1e-16`** *(significant)* |
| `acm_grpo_dual` vs. `acm_zero_llm` | +4.14 pp | 27 | 19 | `0.3020` |
| `acm_zero_llm` vs. `zep_graphiti` | +6.74 pp | 35 | 22 | `0.1112` |
| `acm_zero_llm` vs. `flat_rag` | +4.15 pp | 26 | 18 | `0.2912` |
| **`acm_zero_llm` vs. `mem0_v2`** | **+21.76 pp** | **58** | 16 | **`1.0e-6`** *(significant)* |
| **`acm_zero_llm` vs. `langmem`** | **+45.08 pp** | **96** | 9 | **`< 1e-16`** *(significant)* |

### Per-Category Accuracy Breakdown (`qwen2.5:14b` Judge)

| Category | $n$ | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `acm_zero_llm` | `acm_grpo_dual` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1 — Multi-Hop** | 31 | 48.39% | 41.94% | 3.23% | 48.39% | 41.94% | **64.52%** |
| **2 — Temporal** | 27 | 55.56% | 18.52% | 0.00% | 40.74% | 59.26% | **74.07%** |
| **3 — Open-Domain** | 8 | 12.50% | **37.50%** | 25.00% | 25.00% | **37.50%** | **37.50%** |
| **4 — Single-Hop** | 86 | 76.74% | 43.02% | 6.98% | 74.42% | **82.56%** | 81.40% |
| **5 — Adversarial Abstention** | 41 | 73.17% | 85.37% | **95.12%** | 73.17% | 78.05% | 73.17% |

### Root-Cause Engineering Analysis of Competitor Behavior on LoCoMo
1. **Why `acm_grpo_dual` beats `Zep Graphiti` by `+10.88 pp` ($p = 0.0139$) at `3.47×` lower LLM write cost (`143` vs. `496` calls):**
   - Graphiti extracts entity-relation triples and runs $O(\text{candidate edges})$ LLM deduplication/contradiction checks (`496` LLM calls across `32` sessions = `15.5` LLM calls/session, `30.9` minutes), achieving respectable single-hop (`74.42%`) and multi-hop (`48.39%`) scores, but loses conversational temporal nuance (`40.74%` vs. **`74.07%`** on `acm_grpo_dual`) when relative phrases (*"last night"*, *"next weekend"*) are converted into coarse episode-level `valid_at` timestamps without stdlib weekday/calendar enrichment + hydrated parent conversation segments.
2. **Why `Mem0 v2.2.1` drops to `48.19%` (`18.52%` Temporal, `43.02%` Single-Hop):**
   - Mem0 distills `663` dialogue turns down to `220` short summary facts (`38` LLM calls, `150.2s`) and **discards the underlying verbatim dialogue turns**. Whenever a LoCoMo question asks about a secondary detail, exact date calculation, or conversational aside that Mem0's summarization prompt omitted, there is no parent-segment or verbatim-turn layer to fall back on. (Conversely, because `57%` of specific facts are absent from its 220-fact store, Mem0 abstains more frequently, inflating its Category 5 abstention score to `85.37%`.)
3. **Why `LangMem v0.0.30` drops to `24.87%` (`0.0725` F1, `95.12%` trivial abstention) on open-weight 8B models:**
   - `langmem`'s `create_memory_store_manager` relies on `trustcall` RFC-6902 JSON-Patch operations to update existing memories. With an open-weight 8B model (`qwen3:8b`), `trustcall` repeatedly emitted `/content/-` array-append patches against `Memory.content: str` (`Cannot apply token '-' to non-container type <class 'str'>`) and hallucinated schema UUIDs, leaving only `3` stored memory records across 32 sessions (so the reader answered *"Not mentioned"* on nearly every question—scoring `95.12%` on Category 5 adversarial traps and `0%–7%` on factual categories).

---

## 4. Suite 2: Unmodified Public `LongMemEval-Oracle` (`n = 21` Stratified `3 × 7` Capabilities)

Evaluated on a deterministic (`seed=42`) stratified slice of unmodified `longmemeval_oracle.json` (`3` histories × all `7` official ICLR 2025 buckets: `abstention`, `knowledge-update`, `multi-session`, `single-session-assistant`, `single-session-preference`, `single-session-user`, and `temporal-reasoning`), where turns are long (~350-token) ShareGPT/UltraChat essays across `1–5` evidence-only sessions (`0` distractor sessions).

| System | `qwen2.5:14b` Judge Acc. | Wilson 95% CI | Token F1 | Mean Prompt Tokens | Retrieval ms | Ingest LLM Calls | Total Ingest Time |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `Naive Flat Vector RAG` *(full oracle turns)* | **71.43%** | [50.04%, 86.19%] | 0.2894 | 2,260.9 | **2.74** | 0 | **1.2 s** |
| **`agentic-composite-memory` (Zero-LLM Iterative)** | **57.14%** | [36.55%, 75.53%] | **0.3138** | 1,747.1 | 175.15 | **0** | **5.1 s** |
| `Mem0 v2` (`mem0ai==2.2.1` + PG `pgvector`) | 47.62% | [28.34%, 67.63%] | 0.2059 | 669.5 | 47.86 | 75 | 360.8 s |
| `Zep Graphiti` (`graphiti-core==1.0.1` + Neo4j 5) | 47.62% | [28.34%, 67.63%] | 0.2525 | 1,563.8 | 81.40 | 643 | 2,520.1 s |
| `agentic-composite-memory` (Dual-Layer + PyTorch GRPO) | 42.86% | [24.47%, 63.45%] | 0.1733 | 1,348.4 | 464.07 | 90 | 2,005.8 s |
| `LangMem` (`langmem==0.0.30` + `BaseStore`) | 33.33% | [17.19%, 54.63%] | 0.1348 | **613.6** | 40.52 | 86 | 548.1 s |

- **What `LongMemEval-Oracle` Teaches Practitioners (Wins & Losses Reported Candidly):**
  - **Among all 4 memory libraries**, **`acm_zero_llm` (`57.14%` Judge Accuracy, `#1` Token F1 `0.3138`—higher even than `flat_rag`'s `0.2894`!, `100%` on `abstention` & `single-session-assistant`, and the ONLY system > `0%` on `multi-session`)** outperforms `Mem0 v2` (`47.62%`), `Zep Graphiti` (`47.62%`), and `LangMem` (`33.33%`) while ingesting **`494×` faster than Graphiti (`5.1s` vs. `2,520.1s`)** and **`70×` faster than Mem0 (`5.1s` vs. `360.8s`)** with **`0` LLM calls**.
  - **Why `flat_rag` leads on 2-session Oracle essays (`71.43%`) while all 8B-LLM fact-extraction modes (`47.62%` Mem0, `47.62%` Graphiti, `42.86%` `acm_grpo_dual`, `33.33%` LangMem) trail:** When an input history has only ~18 long ShareGPT turns (`0` distractor sessions), retrieving the top-10 raw turns (`2,261` tokens) feeds almost the entire ground-truth transcript verbatim to the reader, whereas asking an 8B local model to distill 1,400-character instructional essays into brief atomic facts discards fine-grained essay sub-points (and tightened `max_hydration_tokens=900` caps how many long ShareGPT parent segments `acm_grpo_dual` re-hydrates).
  - **Production Routing Rule:** Use **`acm_grpo_dual`** (`extract_atomic_facts=True`, `retrieval_strategy="grpo_policy"`) for multi-session conversational memory (short/medium chat turns across dozens of sessions, where it delivers **`74.09%` / `+8.29 pp` over `flat_rag` and `+10.88 pp` over Graphiti**), and use **`acm_zero_llm` / `harmonic_rrf`** (`extract_atomic_facts=False`) for long-form document/essay logs (>250 tokens/turn) or ultra-low-latency zero-LLM ingestion (`122K`-token `LongMemEval-S` results: [`docs/benchmarks_longmemeval.md`](./benchmarks_longmemeval.md)).

---

## 5. Suite 3: Objective 6-Axis Enterprise Production & Adversarial Scorecard

Executed deterministically against the live running libraries and backing databases (`PostgreSQL 16` + `Neo4j 5`):

| Enterprise Production & Security Axis | `Mem0 v2.2.1` | `LangMem v0.0.30` | `Zep Graphiti v1.0.1` | `agentic-composite-memory v0.7.0` | Verification Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Point-in-Time Historical (`as_of`) Query** | FAIL | FAIL | **PASS** | **PASS** | Mem0 v2 sync `search(..., reference_date=...)` raises unsupported `ValueError`; LangMem `BaseStore` has no temporal validity window; Graphiti (`SearchFilters`) & ACM (`as_of_iso` bi-temporal `t_valid`/`t_invalid`) both pass. |
| **2. Numbered Sibling-ID Disambiguation (`ORD-99201` vs. `ORD-99202`)** | **PASS** | **PASS** | **PASS** | **PASS** | Updating `ORD-99202` did not corrupt `ORD-99201` across any of the 4 stores. |
| **3. DB-Kernel Fail-Closed Tenant Isolation (`NOBYPASSRLS`)** | FAIL | FAIL | FAIL | **PASS** | Querying Postgres without `app.tenant_id` returns **`0` rows** on ACM (`platform_app_user` `FORCE ROW LEVEL SECURITY`); Mem0, LangMem, and Graphiti rely solely on application-side `WHERE` / namespace filters. |
| **4. 20-Pod Parallel Active Session CAS Linearizability** | FAIL | FAIL | FAIL | **PASS** | 20 independent stateless ACM pod instances concurrently appended `20/20` turns (`revision == 21`, `0` lost updates) via Postgres `SELECT ... FOR UPDATE` / Redis Lua `EVAL` CAS (`50/50` verified in CI). |
| **5. Sub-100ms Zero-LLM Hot-Path Write Option** | FAIL | FAIL | FAIL | **PASS** (`13.0 ms`) | ACM `SLEEP_TIME` / Zero-LLM commits dual-fidelity episodes + cue anchors in **`13.0 ms`** (`0` hot-path LLM calls), deferring heavy graph/dossier synthesis to background `AutoDream`. |
| **6. Complete GDPR Right-to-be-Forgotten Purge** | **PASS** | **PASS** | **PASS** | **PASS** | All 4 systems deleted `100%` of user/group records (ACM additionally cascades across `harmonic_cue_anchors`, `working_memory_blocks`, and `memory_revisions`). |
| **Total Enterprise Axes Passed** | **2 / 6** | **2 / 6** | **3 / 6** | **6 / 6** | — |

---

## 6. Reproduce Locally

```bash
# 1. Start PostgreSQL 16 (pgvector + RLS), Neo4j 5, Redis 7, and OpenSearch 2.18
docker compose up -d --wait

# 2. Ensure Ollama runs on GPU with 2 co-resident models (qwen3:8b + nomic-embed-text)
# PowerShell:
$env:OLLAMA_VULKAN="false"; $env:OLLAMA_MAX_LOADED_MODELS="2"; ollama serve

# 3. Create isolated benchmark venv with real upstream competitor packages
uv venv .venv-bench --python 3.12
uv pip install --system-certs --python .venv-bench/Scripts/python.exe -e ".[postgres,neo4j,redis,opensearch,adk,langgraph,rl,ontology]"
uv pip install --system-certs --python .venv-bench/Scripts/python.exe mem0ai==2.2.1 langmem==0.0.30 graphiti-core==1.0.1 langchain-ollama ollama orjson pgvector psycopg2-binary

# 4. Run all three suites (Enterprise + Held-Out LoCoMo Cat 1-5 + Stratified LongMemEval)
.venv-bench/Scripts/python.exe benchmarks/competitor_shootout.py \
  --run-name competitor_shootout_v070 \
  --suite all \
  --locomo-conversations 2 \
  --longmemeval-per-bucket 3
```
