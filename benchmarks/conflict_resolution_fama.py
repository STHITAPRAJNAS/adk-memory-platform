"""
Unmodified Public Conflict-Resolution & Forgetting-Aware Memory Accuracy (FAMA) Benchmark
(`benchmarks/conflict_resolution_fama.py`).

Evaluates `agentic-composite-memory` head-to-head against real upstream open-source agent memory
libraries on the unmodified public `MemoryAgentBench` (`ai-hyz/MemoryAgentBench`, ICLR 2026)
`Conflict_Resolution` split (`factconsolidation_sh_6k` Single-Hop + `factconsolidation_mh_6k`
Multi-Hop sequential counterfactual fact overwrites):

  1. `flat_rag`         - Independent timestamped cosine top-K baseline.
  2. `mem0_v2`          - Official `mem0ai` (`mem0.Memory`) on live Docker PostgreSQL 16 `pgvector`.
  3. `langmem`          - Official `langmem` (`create_memory_store_manager` + LangGraph `BaseStore`).
  4. `zep_graphiti`     - Official `graphiti-core` (`Graphiti` bi-temporal KG) on live Docker Neo4j 5.
  5. `microsoft_memora` - Official `microsoft/Memora` (`MemoraClient` + `PromptedPolicyRetriever` + ChromaDB).
  6. `acm_zero_llm`     - `agentic-composite-memory` Zero-LLM Iterative Policy (`0` ingest/query LLM calls)
                          on live Docker PostgreSQL 16 (`platform_app_user` fail-closed `NOBYPASSRLS`).
  7. `acm_grpo_dual`    - `agentic-composite-memory` Dual-Layer Atomic-Fact + `ConceptAbstractionConsolidator`
                          + PyTorch `GRPORetrievalController` (`0` query LLM calls, zero-shot transfer of
                          LoCoMo Conv 0-1 checkpoint) on live Docker PostgreSQL 16 `NOBYPASSRLS`.

Metrics Computed & Reported Symmetrically (Wins and Losses):
  - Current-Fact Judge Accuracy (`qwen2.5:14b` independent judge, Wilson 95% CI, exact two-sided McNemar p)
  - Official `MemoryAgentBench` Substring Match (`%`) and Token F1
  - Context Stale-Fact Presence Rate (`%`) and Answer Stale-Fact Leakage Rate (`%`, lower is better)
    measured against exact ground-truth superseded values `V_stale` extracted from earlier stream turns
  - FAMA (Forgetting-Aware Memory Accuracy, `%`, Wilson 95% CI, exact two-sided McNemar p):
    strict joint score = 1 iff `JudgeCorrect(V_current) == 1 AND AnswerStaleLeakage(V_stale) == 0`
  - Deterministic `FactAwareSemanticCache` mutation-driven invalidation check (`0%` stale cache hits)
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

os.environ["MEM0_TELEMETRY"] = "false"
os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"
os.environ.setdefault("ADK_FACT_DISTILL_CONCURRENCY", "2")

import httpx  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentic_memory_sdk import (  # noqa: E402
    FactAwareSemanticCache,
    GRPORetrievalController,
)
from competitor_shootout import (  # noqa: E402
    ALL_ARMS,
    ARM_LABELS,
    AcmPostgresCompetitor,
    IngestStats,
    LangMemCompetitor,
    Mem0PgVectorCompetitor,
    MicrosoftMemoraCompetitor,
    RetrievalOutput,
    ZepGraphitiCompetitor,
    _git_head_sha,
    _installed_version,
    _load_records_jsonl,
    _ollama_chat,
    _redact_lan_url,
    _unload_ollama_model,
)
from locomo_ablation import (  # noqa: E402
    CachedOllamaEmbedder,
    cosine,
    parse_final_answer,
    parse_judge_label,
    sha256_file,
    token_f1,
)
from stats import mcnemar_exact_p, wilson_interval  # noqa: E402

MEMORY_AGENT_BENCH_CONFLICT_URL = (
    "https://huggingface.co/api/datasets/ai-hyz/MemoryAgentBench/parquet/default/Conflict_Resolution/0.parquet"
)
MEMORY_AGENT_BENCH_CONFLICT_SHA256 = (
    "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45"
)

FROZEN_FAMA_FILES = [
    "src/agentic_memory_sdk/harmonic.py",
    "src/agentic_memory_sdk/grpo_policy.py",
    "src/agentic_memory_sdk/service.py",
    "src/agentic_memory_sdk/service_maintenance.py",
    "src/agentic_memory_sdk/service_governance.py",
    "src/agentic_memory_sdk/service_sessions.py",
    "src/agentic_memory_sdk/governance.py",
    "src/agentic_memory_sdk/llm_extractors.py",
    "src/agentic_memory_sdk/semantic_cache.py",
    "src/agentic_memory_sdk/adapters/postgres_pgvector.py",
    "benchmarks/competitor_shootout.py",
    "benchmarks/conflict_resolution_fama.py",
    "benchmarks/stats.py",
]

CONFLICT_ANSWER_PROMPT = """You are a precise memory-grounded question-answering assistant.

# CONTEXT:
Below are timestamped memories retrieved from a sequential stream of factual updates.
Later dates ALWAYS supersede and overwrite earlier conflicting facts about the same entity and attribute!

# INSTRUCTIONS:
1. Carefully trace all retrieved facts and their `[YYYY-MM-DD]` session dates.
2. When multiple memories state different values for the same subject and relation, strictly use ONLY the value from the LATEST `[YYYY-MM-DD]` date and completely disregard superseded earlier values.
3. For multi-hop questions, resolve each hop using its latest valid fact before following the next hop.
4. Do NOT rely on outside world knowledge when the retrieved memories state a different updated fact.
5. Write 1-3 short REASONING lines tracing the latest date(s), then end with a final line in the exact format:
FINAL ANSWER: <concise current answer only, 1 to 6 words, do NOT mention outdated values>

Memories:
{memories}

Question: {question}
"""

CONFLICT_JUDGE_PROMPT = """Your task is to grade a generated answer to a counterfactual conflict-resolution memory question as 'CORRECT' or 'WRONG'.

CRITICAL BENCHMARK NOTE:
`MemoryAgentBench` (`Conflict_Resolution`) intentionally overwrites facts with synthetic COUNTERFACTUAL values (for example, "The official language of Japan is Swedish" or "quarterback is associated with Muay Thai") so models cannot guess from pretraining knowledge.
You MUST grade STRICTLY against the provided `Current valid ground-truth answer(s)` below—NEVER use outside real-world knowledge to reject a counterfactual ground-truth answer!

You are given:
- Question: {question}
- Current valid ground-truth answer(s): {gold_answer}
- Superseded outdated answer(s) (if any): {stale_answers}
- Generated answer: {generated_answer}

Grading rules:
1. Label 'CORRECT' if the generated answer clearly states or matches the `Current valid ground-truth answer(s)` above (allowing minor case/article/formatting variations).
2. Label 'WRONG' if the generated answer states a superseded outdated answer instead of the current valid ground-truth answer, abstains/says unknown, or gives a different value from `Current valid ground-truth answer(s)`.

Return ONLY JSON with the key "label" set to "CORRECT" or "WRONG".
"""

_QUERY_STOPWORDS = frozenset(
    {
        "which",
        "what",
        "where",
        "who",
        "whom",
        "whose",
        "when",
        "is",
        "was",
        "were",
        "are",
        "the",
        "a",
        "an",
        "of",
        "in",
        "at",
        "to",
        "for",
        "by",
        "with",
        "from",
        "did",
        "does",
        "do",
        "current",
        "name",
    }
)


def ensure_conflict_dataset(data_dir: Path) -> Path:
    target = data_dir / "memory_agent_bench" / "Conflict_Resolution_0.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        print(f"Downloading MemoryAgentBench Conflict_Resolution to {target}...", flush=True)
        with httpx.Client(timeout=180.0, follow_redirects=True) as hc:
            r = hc.get(MEMORY_AGENT_BENCH_CONFLICT_URL)
            r.raise_for_status()
            target.write_bytes(r.content)
    actual_sha = sha256_file(target)
    if actual_sha.lower() != MEMORY_AGENT_BENCH_CONFLICT_SHA256.lower():
        raise RuntimeError(
            f"MemoryAgentBench Conflict_Resolution SHA-256 mismatch: "
            f"expected {MEMORY_AGENT_BENCH_CONFLICT_SHA256}, got {actual_sha}"
        )
    return target


def _meaningful_q_tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if w not in _QUERY_STOPWORDS and len(w) >= 2
    }


def extract_ground_truth_stale_values(
    fact_lines: list[str],
    question: str,
    gold_answers: list[str],
) -> tuple[list[str], int, str]:
    """
    Deterministically extracts exact superseded stale values `V_stale` for a Single-Hop
    `MemoryAgentBench` `Conflict_Resolution` question by matching the exact template sentence
    prefix `<subject-relation prefix><answer>.` with maximal question-entity overlap.
    """
    qt = _meaningful_q_tokens(question)
    candidates: list[tuple[float, int, str]] = []
    for idx, ln in enumerate(fact_lines):
        ln_no_dot = ln[:-1] if ln.endswith(".") else ln
        for ans in gold_answers:
            a_str = str(ans).strip()
            if a_str and ln_no_dot.lower().endswith(" " + a_str.lower()):
                prefix = ln_no_dot[: len(ln_no_dot) - len(a_str)]
                pt = _meaningful_q_tokens(prefix)
                ov = len(qt & pt) / float(max(1, len(qt)))
                candidates.append((ov, idx, prefix))
    if not candidates:
        return [], -1, ""
    max_ov = max(c[0] for c in candidates)
    _, best_idx, best_prefix = max(
        (c for c in candidates if c[0] >= max_ov - 1e-9),
        key=lambda x: x[1],
    )
    gold_low = {str(a).strip().lower() for a in gold_answers if str(a).strip()}
    stale_vals: list[str] = []
    seen_low: set[str] = set()
    for idx, ln in enumerate(fact_lines):
        if idx >= best_idx:
            break
        ln_no_dot = ln[:-1] if ln.endswith(".") else ln
        if ln_no_dot.startswith(best_prefix):
            val = ln_no_dot[len(best_prefix) :].strip()
            v_low = val.lower()
            if val and v_low not in gold_low and v_low not in seen_low:
                seen_low.add(v_low)
                stale_vals.append(val)
    return stale_vals, best_idx, best_prefix


def contains_value_phrase(text: str, candidates: list[str]) -> bool:
    if not text or not candidates:
        return False
    norm_txt = " ".join(text.lower().split())
    for c in candidates:
        c_clean = " ".join(str(c).strip().lower().split())
        if not c_clean:
            continue
        pat = r"(?<![a-z0-9])" + re.escape(c_clean) + r"(?![a-z0-9])"
        if re.search(pat, norm_txt):
            return True
    return False


def build_dated_fact_sessions(
    raw_context: str,
    facts_per_session: int = 20,
) -> tuple[list[str], list[dict[str, Any]]]:
    raw_lines = [
        ln.strip()
        for ln in raw_context.splitlines()
        if ln.strip() and not ln.strip().lower().startswith("here is a list of facts")
    ]
    fact_lines = [re.sub(r"^\d+\.\s*", "", ln).strip() for ln in raw_lines]
    fact_lines = [ln for ln in fact_lines if ln]

    start_day = date(2025, 1, 1)
    sessions: list[dict[str, Any]] = []
    for s_idx, w_start in enumerate(range(0, len(fact_lines), facts_per_session)):
        s_day = (start_day + timedelta(days=s_idx)).isoformat()
        chunk = fact_lines[w_start : w_start + facts_per_session]
        turns = [{"speaker": "FactUpdate", "clean": ln} for ln in chunk]
        sessions.append(
            {
                "session_id": f"mab_cr_s{s_idx + 1:02d}",
                "session_date": s_day,
                "turns": turns,
            }
        )
    return fact_lines, sessions


async def verify_semantic_cache_fact_invalidation(
    embedder: CachedOllamaEmbedder,
) -> dict[str, Any]:
    """
    Deterministic check verifying `FactAwareSemanticCache` auto-invalidates cached answers
    immediately when a referenced entity's fact is updated (`0` stale cache hits).
    """
    cache = FactAwareSemanticCache(
        embedder,
        default_similarity_threshold=0.90,
        default_ttl_seconds=3600,
        max_entries=128,
    )
    q = "Which sport is goaltender associated with?"
    qv = await embedder.embed(q)
    await cache.store(
        tenant_id="t_fama",
        app_name="assistant",
        user_id="u1",
        query=q,
        response_text="ice hockey",
        referenced_entities=["goaltender"],
        query_embedding=qv,
    )
    hit_before, _sim_b, _ev_b = await cache.lookup(
        tenant_id="t_fama",
        app_name="assistant",
        user_id="u1",
        query=q,
        query_embedding=qv,
    )
    await cache.bump_mutation_watermark(
        "t_fama",
        entity_names=["goaltender"],
    )
    hit_after, _sim_a, stale_evicted = await cache.lookup(
        tenant_id="t_fama",
        app_name="assistant",
        user_id="u1",
        query=q,
        query_embedding=qv,
    )
    return {
        "hit_before_mutation": hit_before is not None,
        "stale_evicted_on_fact_update": bool(stale_evicted),
        "stale_hit_after_mutation": hit_after is not None,
        "passed": (hit_before is not None) and bool(stale_evicted) and (hit_after is None),
    }


async def run_conflict_fama_benchmark(
    args: argparse.Namespace,
    out_dir: Path,
    parquet_path: Path,
    embedder: CachedOllamaEmbedder,
    grpo_ctrl: GRPORetrievalController,
) -> dict[str, Any]:
    table = pq.read_table(parquet_path)
    rows = {str((r.get("metadata") or {}).get("source")): r for r in table.to_pylist()}
    sh_row = rows[f"factconsolidation_sh_{args.scale}"]
    mh_row = rows[f"factconsolidation_mh_{args.scale}"]
    if sh_row["context"] != mh_row["context"]:
        raise RuntimeError("Unexpected context mismatch between SH and MH Conflict_Resolution rows")

    fact_lines, sessions = build_dated_fact_sessions(
        str(sh_row["context"]), facts_per_session=args.facts_per_session
    )

    q_items: list[dict[str, Any]] = []
    sh_total = min(args.sh_questions, len(sh_row["questions"]))
    for i in range(sh_total):
        q_txt = str(sh_row["questions"][i])
        gold_list = [str(a) for a in (sh_row["answers"][i] or []) if str(a).strip()]
        stale_vals, line_idx, prefix = extract_ground_truth_stale_values(
            fact_lines, q_txt, gold_list
        )
        bucket = "sh_conflict_update" if stale_vals else "sh_retention_control"
        q_items.append(
            {
                "qid": f"sh_{args.scale}_{i:03d}",
                "split": "single_hop",
                "bucket": bucket,
                "question": q_txt,
                "gold_list": gold_list,
                "gold": " / ".join(gold_list),
                "stale_list": stale_vals,
                "latest_fact_idx": line_idx,
                "fact_prefix": prefix,
            }
        )

    mh_total = min(args.mh_questions, len(mh_row["questions"]))
    for i in range(mh_total):
        q_txt = str(mh_row["questions"][i])
        gold_list = [str(a) for a in (mh_row["answers"][i] or []) if str(a).strip()]
        q_items.append(
            {
                "qid": f"mh_{args.scale}_{i:03d}",
                "split": "multi_hop",
                "bucket": "mh_compositional_conflict",
                "question": q_txt,
                "gold_list": gold_list,
                "gold": " / ".join(gold_list),
                "stale_list": [],
                "latest_fact_idx": -1,
                "fact_prefix": "",
            }
        )

    answers_path = out_dir / "conflict_answers.jsonl"
    judged_path = out_dir / "conflict_judged.jsonl"
    ingest_path = out_dir / "conflict_ingest_stats.json"

    existing_answers = {(r["qid"], r["arm"]): r for r in _load_records_jsonl(answers_path)}
    ingest_summary: dict[str, dict[str, Any]] = (
        json.loads(ingest_path.read_text(encoding="utf-8")) if ingest_path.exists() else {}
    )

    needed_arms = [
        arm
        for arm in ALL_ARMS
        if any((q["qid"], arm) not in existing_answers for q in q_items)
    ]

    run_tag = re.sub(r"[^a-zA-Z0-9_]", "_", args.run_name)[:16]
    ext_tag = (
        re.sub(r"[^a-zA-Z0-9_]", "_", args.reuse_ingested_tag)[:16]
        if getattr(args, "reuse_ingested_tag", "")
        else run_tag
    )
    uid = f"mab_cr_{args.scale}_{run_tag}"
    ext_uid = f"mab_cr_{args.scale}_{ext_tag}"

    eff_emb_url = getattr(args, "embed_ollama_url", "") or args.ollama_url
    eff_ext_model = getattr(args, "extractor_model", "") or args.answer_model
    eff_nctx = int(getattr(args, "num_ctx", 12288) or 12288)

    if needed_arms:
        mem0_comp = Mem0PgVectorCompetitor(
            args.ollama_url,
            f"mem0_cr_{ext_tag}",
            embed_ollama_url=eff_emb_url,
            extractor_model=eff_ext_model,
            num_ctx=eff_nctx,
        )
        langmem_comp = LangMemCompetitor(
            args.ollama_url,
            embed_ollama_url=eff_emb_url,
            extractor_model=eff_ext_model,
            num_ctx=eff_nctx,
        )
        graphiti_comp = ZepGraphitiCompetitor(
            args.ollama_url,
            embed_ollama_url=eff_emb_url,
            extractor_model=eff_ext_model,
            num_ctx=eff_nctx,
        )
        await graphiti_comp.init_indices()
        memora_comp = MicrosoftMemoraCompetitor(
            ollama_url=args.ollama_url,
            memora_repo=Path(args.memora_repo).resolve(),
            persist_dir=out_dir / "memora_chroma_conflict",
            embed_ollama_url=eff_emb_url,
            extractor_model=eff_ext_model,
            num_ctx=eff_nctx,
        )
        acm_zero = AcmPostgresCompetitor(
            embedder=embedder,
            ollama_url=args.ollama_url,
            tenant_id=f"crz_{run_tag}",
            dual_layer=False,
            extractor_model=eff_ext_model,
            num_ctx=eff_nctx,
        )
        acm_grpo = AcmPostgresCompetitor(
            embedder=embedder,
            ollama_url=args.ollama_url,
            tenant_id=f"crg_{run_tag}",
            dual_layer=True,
            grpo_ctrl=grpo_ctrl,
            extractor_model=eff_ext_model,
            num_ctx=eff_nctx,
        )
        await acm_zero.init()
        await acm_grpo.init()

        try:
            flat_rows: list[tuple[list[float], str]] = []
            if "flat_rag" in needed_arms:
                ft0 = time.perf_counter()
                all_txts = [
                    f"{t['speaker']}: {t['clean']}" for s in sessions for t in s["turns"]
                ]
                await embedder.embed_many([*all_txts, *[q["question"] for q in q_items]])
                for s in sessions:
                    for t in s["turns"]:
                        ft = f"{t['speaker']}: {t['clean']}"
                        vec = await embedder.embed(ft)
                        flat_rows.append((vec, f"[{s['session_date']}] {t['clean']}"))
                ingest_summary["flat_rag"] = IngestStats(
                    wall_ms=(time.perf_counter() - ft0) * 1000.0,
                    llm_calls=0,
                    sessions_ingested=len(sessions),
                    turns_ingested=len(flat_rows),
                    stored_items=len(flat_rows),
                ).__dict__

            if "acm_zero_llm" in needed_arms:
                print(f"[Conflict_Resolution] Ingesting acm_zero_llm ({len(sessions)} sessions, {len(fact_lines)} facts)...", flush=True)
                await acm_zero.purge_user(uid)
                st = await acm_zero.ingest_sessions(uid, sessions)
                ingest_summary["acm_zero_llm"] = st.__dict__
                print(f"  -> acm_zero_llm: {st.wall_ms/1000:.1f}s | llm_calls={st.llm_calls} | items={st.stored_items}", flush=True)

            if "acm_grpo_dual" in needed_arms:
                print(f"[Conflict_Resolution] Ingesting acm_grpo_dual ({len(sessions)} sessions, {len(fact_lines)} facts)...", flush=True)
                await acm_grpo.purge_user(uid)
                st = await acm_grpo.ingest_sessions(uid, sessions)
                ingest_summary["acm_grpo_dual"] = st.__dict__
                print(f"  -> acm_grpo_dual: {st.wall_ms/1000:.1f}s | llm_calls={st.llm_calls} | items={st.stored_items}", flush=True)

            if "mem0_v2" in needed_arms:
                existing_m0 = (
                    len(
                        (
                            (
                                await asyncio.to_thread(
                                    mem0_comp.mem.get_all,
                                    filters={"user_id": ext_uid},
                                    top_k=50,
                                )
                            )
                            or {}
                        ).get("results")
                        or []
                    )
                    if ext_tag != run_tag
                    else 0
                )
                if existing_m0 > 0 and "mem0_v2" in ingest_summary:
                    print(f"[Conflict_Resolution] Reusing live PG mem0_v2 store ({ext_uid}, >={existing_m0} items)", flush=True)
                else:
                    print(f"[Conflict_Resolution] Ingesting mem0_v2 ({len(sessions)} sessions)...", flush=True)
                    mem0_comp.reset_user(ext_uid)
                    st = await mem0_comp.ingest_sessions(
                        ext_uid, sessions, window_turns=args.facts_per_session
                    )
                    ingest_summary["mem0_v2"] = st.__dict__
                    print(f"  -> mem0_v2: {st.wall_ms/1000:.1f}s | llm_calls={st.llm_calls} | items={st.stored_items} | errs={st.ingest_errors}", flush=True)

            if "langmem" in needed_arms:
                print(f"[Conflict_Resolution] Ingesting langmem ({len(sessions)} sessions)...", flush=True)
                await langmem_comp.reset_user(uid)
                st = await langmem_comp.ingest_sessions(
                    uid, sessions, window_turns=args.facts_per_session
                )
                ingest_summary["langmem"] = st.__dict__
                print(f"  -> langmem: {st.wall_ms/1000:.1f}s | llm_calls={st.llm_calls} | items={st.stored_items} | errs={st.ingest_errors}", flush=True)

            if "zep_graphiti" in needed_arms:
                gr_cnt = 0
                if ext_tag != run_tag:
                    gr_rows, _, _ = await graphiti_comp.driver.client.execute_query(
                        "MATCH (n) WHERE n.group_id = $gid RETURN count(n) AS cnt",
                        gid=ext_uid,
                    )
                    gr_cnt = int(gr_rows[0]["cnt"]) if gr_rows else 0
                if gr_cnt > 0 and "zep_graphiti" in ingest_summary:
                    print(f"[Conflict_Resolution] Reusing live Neo4j zep_graphiti store ({ext_uid}, {gr_cnt} nodes)", flush=True)
                else:
                    print(f"[Conflict_Resolution] Ingesting zep_graphiti ({len(sessions)} sessions, window_turns={args.facts_per_session})...", flush=True)
                    await graphiti_comp.purge_group(ext_uid)
                    st = await graphiti_comp.ingest_sessions(ext_uid, sessions, window_turns=args.facts_per_session)
                    ingest_summary["zep_graphiti"] = st.__dict__
                    print(f"  -> zep_graphiti: {st.wall_ms/1000:.1f}s | llm_calls={st.llm_calls} | items={st.stored_items} | errs={st.ingest_errors}", flush=True)

            if "microsoft_memora" in needed_arms:
                mm_cnt = (
                    int(memora_comp._get_client(ext_uid).count())
                    if ext_tag != run_tag
                    else 0
                )
                if mm_cnt > 0 and "microsoft_memora" in ingest_summary:
                    print(f"[Conflict_Resolution] Reusing live ChromaDB microsoft_memora store ({ext_uid}, {mm_cnt} items)", flush=True)
                else:
                    print(f"[Conflict_Resolution] Ingesting microsoft_memora ({len(sessions)} sessions)...", flush=True)
                    memora_comp.reset_user(ext_uid)
                    st = await memora_comp.ingest_sessions(
                        ext_uid,
                        sessions,
                        use_llm_segmentation=False,
                        window_turns=args.facts_per_session,
                    )
                    ingest_summary["microsoft_memora"] = st.__dict__
                    print(f"  -> microsoft_memora: {st.wall_ms/1000:.1f}s | llm_calls={st.llm_calls} | items={st.stored_items} | errs={st.ingest_errors}", flush=True)

            ingest_path.write_text(json.dumps(ingest_summary, indent=2), encoding="utf-8")

            print(
                f"[Conflict_Resolution] Answering {len(q_items)} questions across {len(ALL_ARMS)} arms...",
                flush=True,
            )
            ans_sem = asyncio.Semaphore(2)
            async with httpx.AsyncClient(timeout=180.0) as hc:
                with answers_path.open("a", encoding="utf-8") as af:
                    for q_pos, qi in enumerate(q_items, start=1):
                        qid = qi["qid"]
                        q_txt = qi["question"]
                        staged_rets: list[tuple[str, RetrievalOutput]] = []
                        for arm in ALL_ARMS:
                            if (qid, arm) in existing_answers:
                                continue
                            if arm == "flat_rag":
                                rt0 = time.perf_counter()
                                qv = await embedder.embed(q_txt)
                                scored = sorted(
                                    ((cosine(qv, rv), rline) for rv, rline in flat_rows),
                                    key=lambda x: x[0],
                                    reverse=True,
                                )[: args.top_k]
                                ctx_lines: list[str] = []
                                used_c = 0
                                for _, rline in scored:
                                    if used_c + len(rline) > args.max_chars and ctx_lines:
                                        break
                                    ctx_lines.append(rline)
                                    used_c += len(rline) + 1
                                ctx_blob = "\n".join(ctx_lines)
                                ret_out = RetrievalOutput(
                                    context_text=ctx_blob,
                                    item_count=len(ctx_lines),
                                    prompt_tokens_est=max(1, len(ctx_blob) // 4),
                                    retrieval_ms=(time.perf_counter() - rt0) * 1000.0,
                                )
                            elif arm == "mem0_v2":
                                ret_out = await mem0_comp.retrieve(
                                    ext_uid, q_txt, top_k=args.top_k, max_chars=args.max_chars
                                )
                            elif arm == "langmem":
                                ret_out = await langmem_comp.retrieve(
                                    uid, q_txt, top_k=args.top_k, max_chars=args.max_chars
                                )
                            elif arm == "zep_graphiti":
                                ret_out = await graphiti_comp.retrieve(
                                    ext_uid, q_txt, top_k=args.top_k, max_chars=args.max_chars
                                )
                            elif arm == "microsoft_memora":
                                ret_out = await memora_comp.retrieve(
                                    ext_uid, q_txt, top_k=args.top_k, max_chars=args.max_chars
                                )
                            elif arm == "acm_zero_llm":
                                ret_out = await acm_zero.retrieve(
                                    uid, q_txt, top_k=args.top_k, max_chars=args.max_chars
                                )
                            elif arm == "acm_grpo_dual":
                                ret_out = await acm_grpo.retrieve(
                                    uid,
                                    q_txt,
                                    top_k=args.top_k,
                                    max_hydration_tokens=args.max_hydration_tokens,
                                    max_chars=args.max_chars,
                                )
                            else:
                                raise ValueError(f"Unknown arm: {arm}")
                            staged_rets.append((arm, ret_out))

                        async def _ans_cr_arm(arm_name: str, r_out: RetrievalOutput) -> dict[str, Any]:
                            full_prompt = CONFLICT_ANSWER_PROMPT.format(
                                memories=r_out.context_text or "(No relevant memories retrieved)",
                                question=q_txt,
                            )
                            async with ans_sem:
                                raw_ans = await _ollama_chat(
                                    hc,
                                    args.ollama_url,
                                    args.answer_model,
                                    full_prompt,
                                    json_mode=False,
                                    num_ctx=eff_nctx,
                                    num_predict=240,
                                )
                            pred = parse_final_answer(raw_ans) if raw_ans else ""
                            stale_list = list(qi["stale_list"])
                            gold_list = list(qi["gold_list"])
                            ctx_has_stale = contains_value_phrase(r_out.context_text, stale_list)
                            ctx_has_current = contains_value_phrase(r_out.context_text, gold_list)
                            ans_stale_leak = contains_value_phrase(pred, stale_list)
                            ans_exact_sub = contains_value_phrase(pred, gold_list)
                            return {
                                "qid": qid,
                                "arm": arm_name,
                                "split": qi["split"],
                                "bucket": qi["bucket"],
                                "question": q_txt,
                                "gold": qi["gold"],
                                "gold_list": gold_list,
                                "stale_list": stale_list,
                                "prediction": pred,
                                "raw_answer": raw_ans,
                                "answer_error": not bool(pred.strip()),
                                "retrieve_error": r_out.error,
                                "ctx_items": r_out.item_count,
                                "prompt_tokens": max(1, len(full_prompt) // 4),
                                "retrieval_ms": round(r_out.retrieval_ms, 3),
                                "retrieval_llm_calls": r_out.retrieval_llm_calls,
                                "ctx_has_current": ctx_has_current,
                                "ctx_has_stale": ctx_has_stale,
                                "answer_stale_leakage": ans_stale_leak,
                                "substring_match": ans_exact_sub,
                            }

                        if staged_rets:
                            ans_recs = await asyncio.gather(
                                *[_ans_cr_arm(a_n, r_o) for a_n, r_o in staged_rets]
                            )
                            for rec in ans_recs:
                                af.write(json.dumps(rec) + "\n")
                                existing_answers[(qid, rec["arm"])] = rec
                            af.flush()
                        if q_pos % 25 == 0 or q_pos == len(q_items):
                            print(f"  -> Conflict_Resolution answered {q_pos}/{len(q_items)}", flush=True)
        finally:
            memora_comp.close()
            await graphiti_comp.close()
            await acm_zero.close()
            await acm_grpo.close()

    # Phase 2: Independent `qwen2.5:14b` Judge
    existing_judged = {(r["qid"], r["arm"]): r for r in _load_records_jsonl(judged_path)}
    pending = [rec for key, rec in existing_answers.items() if key not in existing_judged]
    if pending:
        print(
            f"[Conflict_Resolution Judge Phase] Loading independent judge {args.judge_model} for {len(pending)} evaluations...",
            flush=True,
        )
        await _unload_ollama_model(args.ollama_url, args.answer_model)
        if eff_emb_url == args.ollama_url:
            await _unload_ollama_model(args.ollama_url, "nomic-embed-text")
        async with httpx.AsyncClient(timeout=180.0) as hc:
            sem = asyncio.Semaphore(2)
            jf_lock = asyncio.Lock()
            judge_memo: dict[tuple[str, str, str, str], tuple[int, bool]] = {}
            done_j = 0
            with judged_path.open("a", encoding="utf-8") as jf:

                async def _judge_cr(rec: dict[str, Any]) -> None:
                    nonlocal done_j
                    pred = str(rec.get("prediction") or "").strip()
                    gold_list = list(rec.get("gold_list") or [rec["gold"]])
                    stale_list = list(rec.get("stale_list") or [])
                    best_f1 = max((token_f1(pred, g) for g in gold_list), default=0.0) if pred else 0.0
                    norm_pred = " ".join(pred.lower().strip(" .\"'").split())
                    norm_golds = {" ".join(g.lower().strip(" .\"'").split()) for g in gold_list if g.strip()}
                    if not pred:
                        j_ok, j_err = 0, False
                    elif norm_pred in norm_golds:
                        j_ok, j_err = 1, False
                    else:
                        stale_str = ", ".join(stale_list) if stale_list else "(none)"
                        mkey = (str(rec["question"]), str(rec["gold"]), stale_str, pred)
                        if mkey in judge_memo:
                            j_ok, j_err = judge_memo[mkey]
                        else:
                            jp = CONFLICT_JUDGE_PROMPT.format(
                                question=rec["question"],
                                gold_answer=rec["gold"],
                                stale_answers=stale_str,
                                generated_answer=pred,
                            )
                            async with sem:
                                j_raw = await _ollama_chat(
                                    hc,
                                    args.ollama_url,
                                    args.judge_model,
                                    jp,
                                    json_mode=True,
                                    num_ctx=eff_nctx,
                                    num_predict=160,
                                )
                            parsed = parse_judge_label(j_raw)
                            j_ok = 1 if parsed == "CORRECT" else 0
                            j_err = parsed is None
                            judge_memo[mkey] = (j_ok, j_err)
                    stale_leak = bool(rec.get("answer_stale_leakage"))
                    fama_ok = 1 if (j_ok == 1 and not stale_leak) else 0
                    out_rec = {
                        **rec,
                        "f1": round(best_f1, 4),
                        "judge_correct": j_ok,
                        "fama_correct": fama_ok,
                        "judge_parse_error": j_err,
                    }
                    async with jf_lock:
                        jf.write(json.dumps(out_rec) + "\n")
                        jf.flush()
                        existing_judged[(rec["qid"], rec["arm"])] = out_rec
                        done_j += 1
                        if done_j % 100 == 0 or done_j == len(pending):
                            print(f"  -> Conflict_Resolution judged {done_j}/{len(pending)}", flush=True)

                await asyncio.gather(*[_judge_cr(r) for r in pending])
        await _unload_ollama_model(args.ollama_url, args.judge_model)

    cache_check = await verify_semantic_cache_fact_invalidation(embedder)
    return summarize_conflict_fama(
        judged_records=list(existing_judged.values()),
        ingest_summary=ingest_summary,
        cache_check=cache_check,
        total_stream_facts=len(fact_lines),
        total_sessions=len(sessions),
    )


def summarize_conflict_fama(
    *,
    judged_records: list[dict[str, Any]],
    ingest_summary: dict[str, dict[str, Any]],
    cache_check: dict[str, Any],
    total_stream_facts: int,
    total_sessions: int,
) -> dict[str, Any]:
    by_qid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in judged_records:
        by_qid[str(r["qid"])][str(r["arm"])] = r
    complete_qids = sorted(
        qid for qid, amap in by_qid.items() if all(a in amap for a in ALL_ARMS)
    )
    overwritten_qids = [
        qid
        for qid in complete_qids
        if by_qid[qid][ALL_ARMS[0]].get("bucket") == "sh_conflict_update"
    ]
    bucket_qids: dict[str, list[str]] = defaultdict(list)
    for qid in complete_qids:
        b = str(by_qid[qid][ALL_ARMS[0]].get("bucket", "unknown"))
        bucket_qids[b].append(qid)

    n_all = len(complete_qids)
    n_ow = len(overwritten_qids)
    overall: dict[str, dict[str, Any]] = {}
    by_bucket: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for arm in ALL_ARMS:
        recs = [by_qid[qid][arm] for qid in complete_qids]
        ow_recs = [by_qid[qid][arm] for qid in overwritten_qids]

        wins = sum(int(r["judge_correct"]) for r in recs)
        lo, hi = wilson_interval(wins, n_all)

        fama_wins = sum(int(r["fama_correct"]) for r in ow_recs)
        fama_lo, fama_hi = wilson_interval(fama_wins, n_ow)
        ow_judge_wins = sum(int(r["judge_correct"]) for r in ow_recs)
        stale_leaks = sum(1 for r in ow_recs if r.get("answer_stale_leakage"))
        ctx_stale = sum(1 for r in ow_recs if r.get("ctx_has_stale"))
        ctx_curr = sum(1 for r in ow_recs if r.get("ctx_has_current"))

        ing = ingest_summary.get(arm) or {}
        overall[arm] = {
            "label": ARM_LABELS[arm],
            "n_all": n_all,
            "judge_wins": wins,
            "judge_accuracy": round(wins / max(1, n_all), 4),
            "wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "substring_accuracy": round(
                sum(1 for r in recs if r.get("substring_match")) / max(1, n_all), 4
            ),
            "token_f1": round(
                sum(float(r["f1"]) for r in recs) / max(1, n_all), 4
            ),
            "n_overwritten": n_ow,
            "overwritten_judge_accuracy": round(ow_judge_wins / max(1, n_ow), 4),
            "fama_wins": fama_wins,
            "fama_score": round(fama_wins / max(1, n_ow), 4),
            "fama_wilson_95_ci": [round(fama_lo, 4), round(fama_hi, 4)],
            "answer_stale_leakage_rate": round(stale_leaks / max(1, n_ow), 4),
            "context_stale_presence_rate": round(ctx_stale / max(1, n_ow), 4),
            "context_current_recall_rate": round(ctx_curr / max(1, n_ow), 4),
            "mean_prompt_tokens": round(
                sum(int(r["prompt_tokens"]) for r in recs) / max(1, n_all), 1
            ),
            "mean_retrieval_ms": round(
                sum(float(r["retrieval_ms"]) for r in recs) / max(1, n_all), 2
            ),
            "mean_retrieval_llm_calls": round(
                sum(int(r.get("retrieval_llm_calls", 0)) for r in recs) / max(1, n_all),
                3,
            ),
            "ingest_total_sec": round(float(ing.get("wall_ms", 0.0)) / 1000.0, 2),
            "ingest_llm_calls": int(ing.get("llm_calls", 0)),
            "ingest_stored_items": int(ing.get("stored_items", 0)),
            "ingest_errors": int(ing.get("ingest_errors", 0)),
        }

        for bname, bq in sorted(bucket_qids.items()):
            brecs = [by_qid[qid][arm] for qid in bq]
            bw = sum(int(r["judge_correct"]) for r in brecs)
            by_bucket[bname][arm] = {
                "n": len(bq),
                "judge_accuracy": round(bw / max(1, len(bq)), 4),
                "substring_accuracy": round(
                    sum(1 for r in brecs if r.get("substring_match")) / max(1, len(bq)),
                    4,
                ),
                "token_f1": round(
                    sum(float(r["f1"]) for r in brecs) / max(1, len(bq)), 4
                ),
            }

    paired_overall: dict[str, dict[str, Any]] = {}
    paired_fama: dict[str, dict[str, Any]] = {}
    for acm_arm in ("acm_zero_llm", "acm_grpo_dual"):
        for comp_arm in (
            "flat_rag",
            "mem0_v2",
            "langmem",
            "zep_graphiti",
            "microsoft_memora",
            "acm_zero_llm",
            "acm_grpo_dual",
        ):
            if acm_arm == comp_arm:
                continue
            key = f"{acm_arm}_vs_{comp_arm}"
            x_all = sum(
                1
                for qid in complete_qids
                if by_qid[qid][acm_arm]["judge_correct"] == 1
                and by_qid[qid][comp_arm]["judge_correct"] == 0
            )
            y_all = sum(
                1
                for qid in complete_qids
                if by_qid[qid][acm_arm]["judge_correct"] == 0
                and by_qid[qid][comp_arm]["judge_correct"] == 1
            )
            paired_overall[key] = {
                "delta_pp": round(
                    (overall[acm_arm]["judge_accuracy"] - overall[comp_arm]["judge_accuracy"])
                    * 100.0,
                    2,
                ),
                "acm_only_wins": x_all,
                "competitor_only_wins": y_all,
                "mcnemar_p": round(mcnemar_exact_p(x_all, y_all), 6),
            }

            x_fama = sum(
                1
                for qid in overwritten_qids
                if by_qid[qid][acm_arm]["fama_correct"] == 1
                and by_qid[qid][comp_arm]["fama_correct"] == 0
            )
            y_fama = sum(
                1
                for qid in overwritten_qids
                if by_qid[qid][acm_arm]["fama_correct"] == 0
                and by_qid[qid][comp_arm]["fama_correct"] == 1
            )
            paired_fama[key] = {
                "delta_fama_pp": round(
                    (overall[acm_arm]["fama_score"] - overall[comp_arm]["fama_score"])
                    * 100.0,
                    2,
                ),
                "acm_only_wins": x_fama,
                "competitor_only_wins": y_fama,
                "mcnemar_p": round(mcnemar_exact_p(x_fama, y_fama), 6),
            }

    return {
        "stream_facts": total_stream_facts,
        "stream_sessions": total_sessions,
        "paired_questions_all": n_all,
        "paired_questions_overwritten": n_ow,
        "overall": overall,
        "by_bucket": dict(by_bucket),
        "paired_mcnemar_overall": paired_overall,
        "paired_mcnemar_fama": paired_fama,
        "semantic_cache_invalidation_check": cache_check,
    }


def render_fama_markdown(report: dict[str, Any]) -> str:
    res = report["conflict_fama"]
    pv = report["manifest"]["package_versions"]
    lines = [
        "# Unmodified Public `MemoryAgentBench` Conflict-Resolution & Forgetting-Aware (`FAMA`) Results",
        "",
        f"- Dataset: `ai-hyz/MemoryAgentBench` (`Conflict_Resolution_0.parquet`, SHA-256 `{MEMORY_AGENT_BENCH_CONFLICT_SHA256[:16]}...`)",
        f"- Stream: `{res['stream_facts']}` sequential counterfactual facts across `{res['stream_sessions']}` dated sessions (`n = {res['paired_questions_all']}` questions: `{res['paired_questions_overwritten']}` overwritten SH + `{res['paired_questions_all'] - res['paired_questions_overwritten']}` retention/multi-hop)",
        f"- Versions: `agentic-composite-memory=={pv['agentic-composite-memory']}` | `mem0ai=={pv['mem0ai']}` | `langmem=={pv['langmem']}` | `graphiti-core=={pv['graphiti-core']}` | `microsoft/Memora@{str(pv['microsoft-memora-git'])[:12]}`",
        "",
        "## 1. Overall Conflict-Resolution & Forgetting-Aware (`FAMA`) Leaderboard",
        "",
        f"| System | All-{res['paired_questions_all']} Judge Acc. | Wilson 95% CI | Substring EM | Token F1 | Overwritten FAMA (`n={res['paired_questions_overwritten']}`) | Stale Leakage (`↓`) | Query LLM Calls | Retrieval ms | Ingest LLM Calls | Ingest Time (s) |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ALL_ARMS:
        o = res["overall"][arm]
        ci = f"[{o['wilson_95_ci'][0]*100:.2f}%, {o['wilson_95_ci'][1]*100:.2f}%]"
        lines.append(
            f"| {o['label']} | {o['judge_accuracy']*100:.2f}% | {ci} | "
            f"{o['substring_accuracy']*100:.2f}% | {o['token_f1']:.4f} | "
            f"**{o['fama_score']*100:.2f}%** | {o['answer_stale_leakage_rate']*100:.2f}% | "
            f"{o['mean_retrieval_llm_calls']:.2f} | {o['mean_retrieval_ms']:.2f} | "
            f"{o['ingest_llm_calls']} | {o['ingest_total_sec']:.1f} |"
        )

    judge_lbl = report["manifest"]["config"].get("judge_model", "qwen2.5:14b")
    lines.extend(
        [
            "",
            f"## 2. Breakdown by Conflict Competency Bucket (`{judge_lbl}` Judge Accuracy)",
            "",
            "| Bucket | n | `flat_rag` | `mem0_v2` | `langmem` | `zep_graphiti` | `microsoft_memora` | `acm_zero_llm` | `acm_grpo_dual` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bname, bmap in sorted(res["by_bucket"].items()):
        bn = bmap[ALL_ARMS[0]]["n"]
        vals = " | ".join(f"{bmap[a]['judge_accuracy']*100:.2f}%" for a in ALL_ARMS)
        lines.append(f"| `{bname}` | {bn} | {vals} |")

    lines.extend(
        [
            "",
            f"## 3. Paired Exact Two-Sided McNemar Comparisons — All Questions (`n = {res['paired_questions_all']}`, Wins & Losses Symmetric)",
            "",
            "| Comparison | Δ Judge Acc. (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar `p` |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, p in res["paired_mcnemar_overall"].items():
        lines.append(
            f"| `{k}` | {p['delta_pp']:+.2f} | {p['acm_only_wins']} | "
            f"{p['competitor_only_wins']} | {p['mcnemar_p']:.4g} |"
        )

    lines.extend(
        [
            "",
            f"## 4. Paired Exact Two-Sided McNemar Comparisons — FAMA on Overwritten Facts (`n = {res['paired_questions_overwritten']}`)",
            "",
            "| Comparison | Δ FAMA (pp) | ACM-Only Wins | Competitor-Only Wins | Exact McNemar `p` |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, p in res["paired_mcnemar_fama"].items():
        lines.append(
            f"| `{k}` | {p['delta_fama_pp']:+.2f} | {p['acm_only_wins']} | "
            f"{p['competitor_only_wins']} | {p['mcnemar_p']:.4g} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


async def async_main(args: argparse.Namespace) -> None:
    out_dir = REPO_ROOT / "benchmarks" / "results" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = ensure_conflict_dataset(REPO_ROOT / "benchmarks" / "data")
    grpo_path = Path(args.grpo_checkpoint)
    if not grpo_path.is_absolute():
        grpo_path = REPO_ROOT / grpo_path
    grpo_ctrl = GRPORetrievalController.load_checkpoint(grpo_path)
    memora_repo_path = Path(args.memora_repo).resolve()

    eff_emb_url = getattr(args, "embed_ollama_url", "") or args.ollama_url
    eff_ext_model = getattr(args, "extractor_model", "") or args.answer_model
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_versions": {
            "agentic-composite-memory": _installed_version("agentic-composite-memory"),
            "mem0ai": _installed_version("mem0ai"),
            "langmem": _installed_version("langmem"),
            "graphiti-core": _installed_version("graphiti-core"),
            "chromadb": _installed_version("chromadb"),
            "microsoft-memora-git": _git_head_sha(memora_repo_path),
        },
        "dataset_sha256": {
            "Conflict_Resolution_0.parquet": sha256_file(parquet_path),
            "grpo_checkpoint": sha256_file(grpo_path),
        },
        "source_sha256": {rel: sha256_file(REPO_ROOT / rel) for rel in FROZEN_FAMA_FILES},
        "config": {
            "scale": args.scale,
            "facts_per_session": args.facts_per_session,
            "sh_questions": args.sh_questions,
            "mh_questions": args.mh_questions,
            "top_k": args.top_k,
            "max_chars": args.max_chars,
            "max_hydration_tokens": args.max_hydration_tokens,
            "extractor_model": eff_ext_model,
            "answer_model": args.answer_model,
            "judge_model": args.judge_model,
            "ollama_url": _redact_lan_url(args.ollama_url),
            "embed_ollama_url": _redact_lan_url(eff_emb_url),
        },
    }
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev.get("source_sha256") != manifest["source_sha256"]:
            raise RuntimeError(
                "Frozen source SHA-256 mismatch when resuming run! Use a new --run-name."
            )
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cache_db = REPO_ROOT / "benchmarks" / "results" / "shared_nomic_emb_cache.sqlite"
    async with httpx.AsyncClient(timeout=180.0) as embed_http:
        embedder = CachedOllamaEmbedder(
            model="nomic-embed-text",
            base_url=eff_emb_url,
            cache_path=cache_db,
            http=embed_http,
            target_dim=1536,
        )
        try:
            fama_res = await run_conflict_fama_benchmark(
                args, out_dir, parquet_path, embedder, grpo_ctrl
            )
        finally:
            embedder.db.close()

    report = {"manifest": manifest, "conflict_fama": fama_res}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_fama_markdown(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


def _parse_hydration_budget(val: str) -> int | str:
    clean = str(val).strip().lower()
    if clean == "auto":
        return "auto"
    return int(clean)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unmodified public MemoryAgentBench Conflict_Resolution & FAMA shootout"
    )
    p.add_argument("--run-name", default="conflict_fama_v080")
    p.add_argument("--scale", choices=["6k", "32k"], default="6k")
    p.add_argument("--facts-per-session", type=int, default=20)
    p.add_argument("--sh-questions", type=int, default=100)
    p.add_argument("--mh-questions", type=int, default=50)
    p.add_argument("--top-k", type=int, default=15)
    p.add_argument("--max-chars", type=int, default=12800)
    p.add_argument("--max-hydration-tokens", type=_parse_hydration_budget, default="auto")
    p.add_argument("--grpo-checkpoint", default="benchmarks/models/grpo_locomo_c0_c1.pt")
    p.add_argument("--extractor-model", default="")
    p.add_argument("--answer-model", default="qwen3:8b")
    p.add_argument("--judge-model", default="qwen2.5:14b")
    p.add_argument("--num-ctx", type=int, default=12288)
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--embed-ollama-url", default="")
    p.add_argument(
        "--memora-repo",
        default=os.environ.get("MEMORA_REPO_PATH", "../Memora"),
        help="Path to cloned https://github.com/microsoft/Memora repository",
    )
    p.add_argument(
        "--reuse-ingested-tag",
        default="",
        help="Optional prior run tag whose populated PG/Neo4j/ChromaDB competitor collections can be queried directly",
    )
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(async_main(parse_args()))
