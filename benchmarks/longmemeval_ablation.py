"""
LongMemEval Paired Retrieval Ablation on Unmodified Public Dataset (`xiaowu0162/longmemeval-cleaned`).

Evaluates unmodified public LongMemEval-S (~115,000-token 53-session chat haystacks) or LongMemEval-Oracle
across all 6 official `question_type` categories (`single-session-user`, `single-session-assistant`,
`single-session-preference`, `multi-session`, `temporal-reasoning`, `knowledge-update`) plus `_abs`
unanswerable abstention questions, comparing:
  A. `flat_rag`         - Independent cosine top-K over timestamped dialogue turns (zero SDK retrieval code).
  B. `harmonic_rrf`     - Production `CompositeMemoryService` ingestion + `HarmonicWeightedRRF` (Primary + Cue + BM25).
  C. `iterative_policy` - Multi-step heuristic `IterativePolicyRetriever` (`EXPAND` / `RE_QUERY` / `STOP`) +
                          token-budgeted parent-segment & neighbor hydration.
  D. `grpo_policy`      - Zero-shot cross-dataset transfer of our PyTorch `GRPORetrievalController` checkpoint
                          (trained ONLY on LoCoMo Conversations 0-1, never on LongMemEval!).

Integrity & Statistical Protocol:
  - Dataset SHA-256 (`longmemeval_s_cleaned.json`: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`,
    `longmemeval_oracle.json`: `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`) and
    SHA-256 hashes of all evaluated source files are frozen in `manifest.json`.
  - Official LongMemEval task-specific judge rubrics (`temporal-reasoning` off-by-one tolerance,
    `knowledge-update` updated-state rubric, `single-session-preference` rubric, and `_abs` abstention rubric)
    scored by an independent LLM judge (`qwen2.5:14b` by default, separate from `qwen3:8b` answerer).
  - Empty or failed answers are scored `0`. Reports Wilson 95% CIs, exact two-sided McNemar p-values,
    Session Recall@K (`answer_session_ids`), Token F1, Mean Answer Prompt Tokens, Full-Context Compression %,
    and Retrieval Latency — reporting losses as prominently as wins.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentic_memory_sdk import (  # noqa: E402
    AppMemoryManifest,
    CompositeMemoryService,
    GRPORetrievalController,
    HarmonicDistiller,
    HarmonicQueryDecomposer,
    HarmonicQueryMode,
    HarmonicWeightedRRF,
    InMemoryUnifiedAdapter,
    IterativePolicyRetriever,
    PlatformOntologyRegistrar,
    PostgresPgVectorAdapter,
)
from agentic_memory_sdk.governance import PIIScrubber  # noqa: E402
from agentic_memory_sdk.service import Event, types  # noqa: E402
from locomo_ablation import (  # noqa: E402
    CachedOllamaEmbedder,
    NoOpExtractor,
    cosine,
    load_jsonl,
    parse_final_answer,
    parse_judge_label,
    sha256_file,
    token_f1,
)
from stats import mcnemar_exact_p, wilson_interval  # noqa: E402

LONGMEMEVAL_SHAS = {
    "longmemeval_s_cleaned.json": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    "longmemeval_oracle.json": "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
}

FROZEN_SOURCE_FILES = [
    "src/agentic_memory_sdk/harmonic.py",
    "src/agentic_memory_sdk/grpo_policy.py",
    "src/agentic_memory_sdk/service.py",
    "src/agentic_memory_sdk/governance.py",
    "src/agentic_memory_sdk/adapters/in_memory.py",
    "src/agentic_memory_sdk/adapters/postgres_pgvector.py",
    "benchmarks/longmemeval_ablation.py",
    "benchmarks/stats.py",
]

LONGMEMEVAL_ANSWER_PROMPT = """You are an intelligent memory assistant answering a user's question at Current Date: {question_date} using retrieved past chat memories.

# INSTRUCTIONS:
1. Analyze all retrieved chat memories and their timestamps carefully.
2. If facts or user states changed over time, prioritize the MOST RECENT timestamped memory.
3. For temporal questions ("how many days ago", "which event happened first", "when did X happen"), compute exact dates or intervals relative to Current Date ({question_date}) and the memory timestamps.
4. For personal recommendation / preference questions, tailor your answer directly to the user's specific past preferences, habits, and constraints found in the memories.
5. If the retrieved memories do NOT contain the information needed to answer the question (or if a premise in the question was never mentioned in the user's history), clearly state that the information was not mentioned in prior conversations rather than guessing.
6. Write 1-2 short reasoning lines citing the relevant timestamped memory, then end with a final line:
FINAL ANSWER: <concise, direct answer>

Retrieved Memories:
{memories}

Current Date: {question_date}
User Question: {question}
"""

# Official LongMemEval (`xiaowu0162/LongMemEval` `evaluate_qa.py`) task-specific judge rubrics
JUDGE_PROMPTS_BY_TASK = {
    "default": """I will give you a question, a correct reference answer, and a model's response.
Label the response as 'CORRECT' if it contains all essential factual information of the reference answer (or an equivalent phrasing/superset that directly answers the question accurately), and 'WRONG' otherwise.

Question: {question}
Reference Answer: {gold_answer}
Model Response: {generated_answer}

Return ONLY JSON: {{"label": "CORRECT" | "WRONG"}}""",
    "temporal-reasoning": """I will give you a temporal reasoning question, a reference answer, and a model's response.
Label 'CORRECT' if the response identifies the right date, order, or duration matching the reference answer. Follow the official LongMemEval temporal rule: do NOT penalize off-by-1 errors for counts of days/weeks/months (e.g., if reference is 18 days, 17-19 days is CORRECT) or equivalent date formats. Otherwise label 'WRONG'.

Question: {question}
Reference Answer: {gold_answer}
Model Response: {generated_answer}

Return ONLY JSON: {{"label": "CORRECT" | "WRONG"}}""",
    "knowledge-update": """I will give you a knowledge-update question, the updated reference answer, and a model's response.
Label 'CORRECT' if the model's response gives the updated current information matching the reference answer (it is completely acceptable if the model also mentions the older previous value alongside the updated current value). Label 'WRONG' if it only gives the outdated value or misses the updated answer.

Question: {question}
Updated Reference Answer: {gold_answer}
Model Response: {generated_answer}

Return ONLY JSON: {{"label": "CORRECT" | "WRONG"}}""",
    "single-session-preference": """I will give you a personalized user question, a rubric/reference describing the user's personal preferences from prior sessions, and a model's response.
Label 'CORRECT' if the model's response meaningfully incorporates and satisfies the user's personal preferences/context described in the rubric. Label 'WRONG' if it gives a generic answer ignoring the user's stated preferences.

Question: {question}
User Preference Rubric / Reference: {gold_answer}
Model Response: {generated_answer}

Return ONLY JSON: {{"label": "CORRECT" | "WRONG"}}""",
    "abstention": """I will give you an unanswerable / false-premise question (whose requested specific detail was never mentioned in the user's chat history), a note explaining what is missing, and a model's response.
Label 'CORRECT' if the model appropriately abstains, states that the requested detail was not mentioned / cannot be determined from prior conversations, or clarifies what was actually discussed without fabricating the missing fact. Label 'WRONG' if the model guesses or hallucinates a specific unmentioned answer.

Question: {question}
Missing Information Reference: {gold_answer}
Model Response: {generated_answer}

Return ONLY JSON: {{"label": "CORRECT" | "WRONG"}}""",
}


def active_arms(manifest_or_args: Any) -> tuple[str, ...]:
    if isinstance(manifest_or_args, dict):
        grpo = manifest_or_args.get("config", {}).get("grpo_checkpoint")
    else:
        grpo = getattr(manifest_or_args, "grpo_checkpoint", "")
    base = ["flat_rag", "harmonic_rrf", "iterative_policy"]
    if grpo:
        base.append("grpo_policy")
    return tuple(base)


def select_stratified_questions(
    all_items: list[dict[str, Any]],
    sample_size: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Deterministic (`seed=42`) stratified selection across all 6 official `question_type`
    categories AND `_abs` abstention items so every LongMemEval capability is represented.
    """
    if sample_size <= 0 or sample_size >= len(all_items):
        return list(all_items)

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in all_items:
        qid = str(item.get("question_id", ""))
        bkey = "abstention" if qid.endswith("_abs") else str(item.get("question_type", "unknown"))
        buckets[bkey].append(item)

    rng = random.Random(seed)
    bucket_names = sorted(buckets.keys())
    per_bucket = max(1, sample_size // len(bucket_names))
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()

    for bname in bucket_names:
        pool = list(buckets[bname])
        rng.shuffle(pool)
        for it in pool[:per_bucket]:
            chosen.append(it)
            chosen_ids.add(str(it["question_id"]))

    if len(chosen) < sample_size:
        leftover = [it for it in all_items if str(it["question_id"]) not in chosen_ids]
        rng.shuffle(leftover)
        chosen.extend(leftover[: sample_size - len(chosen)])

    return chosen[:sample_size]


async def evaluate_one_history(
    idx: int,
    item: dict[str, Any],
    embedder: CachedOllamaEmbedder,
    args: argparse.Namespace,
    grpo_ctrl: GRPORetrievalController | None,
    shared_pg_store: PostgresPgVectorAdapter | None = None,
    shared_tenant: str = "lme_pg_bench",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    qid = str(item["question_id"])
    qtype = str(item.get("question_type", "unknown"))
    is_abs = qid.endswith("_abs")
    question = str(item["question"])
    qdate = str(item.get("question_date", ""))
    gold = str(item.get("answer", ""))
    ans_session_ids = [str(x) for x in (item.get("answer_session_ids") or []) if x]

    hay_sessions: list[list[dict[str, Any]]] = item.get("haystack_sessions") or []
    hay_dates: list[str] = [str(d) for d in (item.get("haystack_dates") or [])]
    hay_sids: list[str] = [str(s) for s in (item.get("haystack_session_ids") or [])]

    safe_qid = re.sub(r"[^a-zA-Z0-9_]", "_", qid)[:24]
    tenant = shared_tenant
    app = f"{tenant}:assistant"
    user_id = f"u_{idx}_{safe_qid}"

    # Flatten turns (truncate ultra-long pasted assistant code/documents to 1,400 chars per turn
    # identically across ALL arms so a single 8,000-char puzzle essay doesn't blow 4K context windows)
    turns: list[dict[str, Any]] = []
    total_raw_chars = 0
    for s_pos, s_turns in enumerate(hay_sessions):
        s_date = hay_dates[s_pos] if s_pos < len(hay_dates) else f"session_{s_pos}"
        s_id = hay_sids[s_pos] if s_pos < len(hay_sids) else f"sess_{s_pos}"
        for t_pos, t in enumerate(s_turns):
            raw_c = str(t.get("content", "")).strip()
            if not raw_c:
                continue
            total_raw_chars += len(raw_c)
            clipped = raw_c[:1400] + ("..." if len(raw_c) > 1400 else "")
            role = str(t.get("role", "user")).strip() or "user"
            speaker = "User" if role.lower() == "user" else "Assistant"
            turns.append(
                {
                    "turn_uid": f"{s_id}:t{t_pos}",
                    "session_id": s_id,
                    "session_idx": s_pos,
                    "session_date": s_date,
                    "speaker": speaker,
                    "clean": PIIScrubber.scrub(clipped),
                }
            )

    full_haystack_est_tokens = max(1, total_raw_chars // 4)

    # Batch pre-warm embedding cache for BOTH raw `clean` texts (used by `add_events_to_memory` &
    # `TopicalConversationSegmenter`), speaker-prefixed `flat_texts`, distilled cues, and sub-queries!
    clean_texts = [t["clean"] for t in turns]
    flat_texts = [f"{t['speaker']}: {t['clean']}" for t in turns]
    cue_texts: list[str] = []
    seg_topics: list[str] = []
    sessions_by_pos: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for t in turns:
        sessions_by_pos[int(t["session_idx"])].append(t)
        _p, cues = HarmonicDistiller.distill(t["clean"])
        cue_texts.extend(c.strip() for c in cues if c.strip())
    for s_turns in sessions_by_pos.values():
        joined = " ".join(x["clean"] for x in s_turns[:8])
        seg_topics.append(HarmonicDistiller.distill_primary_abstraction(joined))
    q_plan = await HarmonicQueryDecomposer.decompose(question)
    await embedder.embed_many(
        [*clean_texts, *flat_texts, *cue_texts, *seg_topics, question, *q_plan.sub_queries],
        batch_size=128,
    )

    q_vec = await embedder.embed(question)
    flat_index = [(t, await embedder.embed(ft)) for t, ft in zip(turns, flat_texts)]

    # Initialize backend (shared Postgres RLS `platform_app_user` pool or InMemory)
    in_mem_aux = InMemoryUnifiedAdapter()
    if args.backend == "postgres":
        assert shared_pg_store is not None
        store: Any = shared_pg_store
    else:
        await PlatformOntologyRegistrar(in_mem_aux).register_adk_app(
            AppMemoryManifest(tenant_id=tenant, app_name="assistant", max_rpm=50000)
        )
        store = in_mem_aux

    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=in_mem_aux,
        playbook_adapter=in_mem_aux,
        embedding_adapter=embedder,
        extractor_adapter=NoOpExtractor(),
        sync_outbox_immediately=True,
    )

    try:
        t_ing0 = time.perf_counter()
        for s_pos in sorted(sessions_by_pos.keys()):
            s_turns = sessions_by_pos[s_pos]
            s_id = str(s_turns[0]["session_id"])
            s_date = str(s_turns[0]["session_date"])
            evs = [
                Event(
                    author=str(t["speaker"]),
                    content=types.Content(role="user", parts=[types.Part.from_text(text=t["clean"])]),
                )
                for t in s_turns
            ]
            await service.add_events_to_memory(
                app_name=app,
                user_id=user_id,
                events=evs,
                session_id=s_id,
                custom_metadata={"session_date": s_date, "session_idx": s_pos},
                segment_topically=bool(args.segment_topically),
            )
        ingest_ms = round((time.perf_counter() - t_ing0) * 1000.0, 1)
        ctx = await service.registry.resolve_context(tenant, "assistant", user_id)

        def _ep_items(eps: list[Any]) -> list[dict[str, Any]]:
            out = []
            for e in eps:
                out.append(
                    {
                        "session_id": e.session_id,
                        "date": str(e.metadata.get("session_date", "")),
                        "speaker": "Conversation Segment"
                        if e.metadata.get("is_parent_segment")
                        else e.author,
                        "text": e.content_text,
                    }
                )
            return out

        # Arm A: Independent Flat Vector RAG
        t0 = time.perf_counter()
        top_flat = sorted(flat_index, key=lambda pair: cosine(pair[1], q_vec), reverse=True)[
            : args.top_k
        ]
        flat_ms = (time.perf_counter() - t0) * 1000.0
        flat_items = [
            {
                "session_id": t["session_id"],
                "date": t["session_date"],
                "speaker": t["speaker"],
                "text": t["clean"],
            }
            for t, _v in top_flat
        ]

        # Arm B: Dual-Fidelity Weighted RRF + Okapi BM25
        t0 = time.perf_counter()
        h_eps = await HarmonicWeightedRRF.retrieve_episodes(
            ctx=ctx,
            seed_store=store,
            embedder=embedder,
            query_text=question,
            query_embedding=q_vec,
            query_mode=HarmonicQueryMode.BOTH,
            limit=args.top_k,
        )
        h_ms = (time.perf_counter() - t0) * 1000.0

        eff_budget = args.max_hydration_tokens if args.max_hydration_tokens > 0 else None

        # Arm C: Heuristic Iterative Policy Retriever
        heur_ret = IterativePolicyRetriever(
            seed_store=store,
            embedder=embedder,
            max_steps=args.policy_max_steps,
        )
        t0 = time.perf_counter()
        p_eps, p_trace = await heur_ret.retrieve(
            ctx=ctx,
            query=question,
            query_mode=HarmonicQueryMode.BOTH,
            top_k=args.top_k,
            decompose_query=True,
            hydrate_parent_segments=bool(args.segment_topically),
            max_parent_segments=4,
            max_hydration_tokens=eff_budget,
            collapse_covered_children=bool(args.segment_topically),
            hydrate_session_window=True,
            chronological_order=True,
        )
        p_ms = (time.perf_counter() - t0) * 1000.0

        arm_tuples: list[tuple[str, list[dict[str, Any]], float, list[str]]] = [
            ("flat_rag", flat_items, flat_ms, []),
            ("harmonic_rrf", _ep_items(h_eps), h_ms, []),
            ("iterative_policy", _ep_items(p_eps), p_ms, [s.action for s in p_trace]),
        ]

        # Arm D: Zero-Shot PyTorch GRPO Policy Transfer
        if grpo_ctrl is not None:
            grpo_ret = IterativePolicyRetriever(
                seed_store=store,
                embedder=embedder,
                grpo_controller=grpo_ctrl,
                max_steps=args.policy_max_steps,
            )
            t0 = time.perf_counter()
            g_eps, g_trace = await grpo_ret.retrieve(
                ctx=ctx,
                query=question,
                query_mode=HarmonicQueryMode.BOTH,
                top_k=args.top_k,
                decompose_query=True,
                hydrate_parent_segments=bool(args.segment_topically),
                max_parent_segments=4,
                max_hydration_tokens=eff_budget,
                collapse_covered_children=bool(args.segment_topically),
                hydrate_session_window=True,
                chronological_order=True,
            )
            g_ms = (time.perf_counter() - t0) * 1000.0
            arm_tuples.append(
                ("grpo_policy", _ep_items(g_eps), g_ms, [s.action for s in g_trace])
            )

        recs: list[dict[str, Any]] = []
        gold_sids = set(ans_session_ids)
        for arm, items, ms, trace in arm_tuples:
            got_sids = {str(it.get("session_id", "")) for it in items if it.get("session_id")}
            sess_recall = (
                (len(gold_sids & got_sids) / float(len(gold_sids)))
                if (gold_sids and not is_abs)
                else None
            )
            recs.append(
                {
                    "qid": qid,
                    "question_type": "abstention" if is_abs else qtype,
                    "raw_question_type": qtype,
                    "is_abstention": is_abs,
                    "question": question,
                    "question_date": qdate,
                    "gold": gold,
                    "answer_session_ids": ans_session_ids,
                    "full_haystack_est_tokens": full_haystack_est_tokens,
                    "arm": arm,
                    "items": items,
                    "n_items": len(items),
                    "session_recall": sess_recall,
                    "retrieval_ms": round(ms, 2),
                    "policy_trace": trace,
                }
            )

        stats = {
            "qid": qid,
            "sessions": len(hay_sessions),
            "turns": len(turns),
            "full_haystack_est_tokens": full_haystack_est_tokens,
            "ingest_ms": ingest_ms,
        }
        return recs, stats
    finally:
        if args.backend == "postgres" and shared_pg_store is not None:
            await service.purge_user_lineage(app, user_id)


def render_lme_memories(items: list[dict[str, Any]]) -> str:
    if not items:
        return "(no memories retrieved)"
    return "\n".join(
        f"[{it['date']} | session={it['session_id']}] {it['speaker']}: {it['text']}"
        for it in items
    )


async def _lme_chat(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    *,
    num_ctx: int,
    num_predict: int = 384,
    json_mode: bool = False,
) -> tuple[str, int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if any(tag in model.lower() for tag in ("qwen3", "qwq", "deepseek-r1")):
        payload["think"] = False
    if json_mode:
        payload["format"] = "json"
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = await http.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("message", {}).get("content", "")), int(
                data.get("prompt_eval_count", 0) or 0
            )
        except httpx.HTTPError as exc:
            last_exc = exc
            await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Ollama chat failed after retries: {last_exc}")


async def run_lme_answers(
    retrievals: list[dict[str, Any]],
    out_path: Path,
    http: httpx.AsyncClient,
    args: argparse.Namespace,
) -> None:
    done = load_jsonl(out_path)
    todo = [r for r in retrievals if f"{r['qid']}|{r['arm']}" not in done]
    sem = asyncio.Semaphore(args.concurrency)
    fh = out_path.open("a", encoding="utf-8")
    completed = 0

    async def _one(r: dict[str, Any]) -> None:
        nonlocal completed
        async with sem:
            prompt = LONGMEMEVAL_ANSWER_PROMPT.format(
                memories=render_lme_memories(r["items"]),
                question_date=r["question_date"],
                question=r["question"],
            )
            err = None
            t0 = time.perf_counter()
            try:
                raw, prompt_tokens = await _lme_chat(
                    http,
                    args.ollama_url,
                    args.answer_model,
                    prompt,
                    num_ctx=args.num_ctx,
                    num_predict=384,
                )
            except RuntimeError as exc:
                raw, prompt_tokens, err = "", 0, str(exc)
            rec = {
                "qid": r["qid"],
                "arm": r["arm"],
                "response": parse_final_answer(raw),
                "raw_response": raw,
                "prompt_tokens": prompt_tokens,
                "answer_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": err,
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            completed += 1
            if completed % 40 == 0:
                print(f"  answers: {completed}/{len(todo)}", flush=True)

    await asyncio.gather(*[_one(r) for r in todo])
    fh.close()


async def run_lme_judging(
    retrievals: list[dict[str, Any]],
    answers: dict[str, dict[str, Any]],
    out_path: Path,
    http: httpx.AsyncClient,
    args: argparse.Namespace,
) -> None:
    done = load_jsonl(out_path)
    todo = [r for r in retrievals if f"{r['qid']}|{r['arm']}" not in done]
    sem = asyncio.Semaphore(max(1, min(2, args.concurrency)))
    fh = out_path.open("a", encoding="utf-8")
    completed = 0

    async def _one(r: dict[str, Any]) -> None:
        nonlocal completed
        key = f"{r['qid']}|{r['arm']}"
        ans = answers[key]
        response = str(ans.get("response") or "").strip()
        full_raw = str(ans.get("raw_response") or "").strip()
        graded_text = response if len(response) >= 4 else full_raw
        judge_error = None

        if not graded_text:
            label: str | None = "WRONG"
            judge_error = "empty_or_failed_answer"
        else:
            qtype_key = "abstention" if r.get("is_abstention") else str(r.get("question_type", "default"))
            tmpl = JUDGE_PROMPTS_BY_TASK.get(qtype_key, JUDGE_PROMPTS_BY_TASK["default"])
            # For single-session-preference & reasoning answers, provide full concise response so rubric items aren't truncated
            eval_resp = (
                full_raw
                if qtype_key in ("single-session-preference", "knowledge-update", "abstention") and full_raw
                else graded_text
            )
            async with sem:
                prompt = tmpl.format(
                    question=r["question"],
                    gold_answer=r["gold"],
                    generated_answer=eval_resp[:1200],
                )
                label = None
                for j_mode in (True, False):
                    try:
                        raw_j, _ = await _lme_chat(
                            http,
                            args.ollama_url,
                            args.judge_model,
                            prompt,
                            num_ctx=args.num_ctx,
                            num_predict=64,
                            json_mode=j_mode,
                        )
                    except RuntimeError as exc:
                        judge_error = str(exc)
                        continue
                    label = parse_judge_label(raw_j)
                    if label is not None:
                        break
                if label is None:
                    judge_error = judge_error or "unparseable_judge_output"
                    label = "WRONG"

        rec = {
            "qid": r["qid"],
            "arm": r["arm"],
            "llm_correct": 1 if label == "CORRECT" else 0,
            "token_f1": round(token_f1(response, r["gold"]), 4),
            "judge_error": judge_error,
        }
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        completed += 1
        if completed % 40 == 0:
            print(f"  judgments: {completed}/{len(todo)}", flush=True)

    await asyncio.gather(*[_one(r) for r in todo])
    fh.close()


def build_lme_report(
    manifest: dict[str, Any],
    retrievals: list[dict[str, Any]],
    answers: dict[str, dict[str, Any]],
    judgments: dict[str, dict[str, Any]],
    ingest_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    by_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in retrievals:
        key = f"{r['qid']}|{r['arm']}"
        by_arm[r["arm"]][r["qid"]] = {**r, **answers.get(key, {}), **judgments.get(key, {})}

    arms = active_arms(manifest)
    qids = sorted(set.intersection(*[set(by_arm[a].keys()) for a in arms]))
    mean_full_tokens = (
        round(
            sum(int(by_arm[arms[0]][q].get("full_haystack_est_tokens", 1)) for q in qids)
            / max(1, len(qids)),
            1,
        )
        if qids
        else 1.0
    )

    def _summary(arm: str, subset: list[str]) -> dict[str, Any]:
        rows = [by_arm[arm][q] for q in subset]
        n = len(rows)
        k = sum(int(x.get("llm_correct", 0)) for x in rows)
        lo, hi = wilson_interval(k, n)
        s_recs = [x["session_recall"] for x in rows if x.get("session_recall") is not None]
        mean_ptok = round(sum(int(x.get("prompt_tokens", 0)) for x in rows) / n, 1) if n else 0.0
        comp_pct = (
            round((1.0 - (mean_ptok / max(1.0, mean_full_tokens))) * 100.0, 2)
            if mean_ptok > 0
            else 0.0
        )
        return {
            "n": n,
            "llm_judge_correct": k,
            "llm_judge_accuracy": round(k / n, 4) if n else 0.0,
            "wilson_95ci": [round(lo, 4), round(hi, 4)],
            "token_f1_mean": round(sum(float(x.get("token_f1", 0.0)) for x in rows) / n, 4) if n else 0.0,
            "session_recall_at_k_mean": round(sum(s_recs) / len(s_recs), 4) if s_recs else None,
            "mean_context_items": round(sum(int(x["n_items"]) for x in rows) / n, 2) if n else 0.0,
            "mean_answer_prompt_tokens": mean_ptok,
            "context_token_reduction_vs_full_haystack_pct": comp_pct,
            "mean_retrieval_ms": round(sum(float(x["retrieval_ms"]) for x in rows) / n, 2) if n else 0.0,
            "empty_or_judge_errors_scored_zero": sum(1 for x in rows if x.get("judge_error")),
        }

    report: dict[str, Any] = {
        "manifest": manifest,
        "n_questions_paired": len(qids),
        "mean_full_haystack_est_tokens": mean_full_tokens,
        "arms": {},
        "pairwise": {},
    }

    for arm in arms:
        report["arms"][arm] = {"overall": _summary(arm, qids), "by_question_type": {}}
        for qt in sorted({str(by_arm[arm][q]["question_type"]) for q in qids}):
            sub = [q for q in qids if str(by_arm[arm][q]["question_type"]) == qt]
            report["arms"][arm]["by_question_type"][qt] = _summary(arm, sub)

    pairs = [
        ("harmonic_rrf", "flat_rag"),
        ("iterative_policy", "flat_rag"),
        ("iterative_policy", "harmonic_rrf"),
    ]
    if "grpo_policy" in arms:
        pairs.extend(
            [
                ("grpo_policy", "flat_rag"),
                ("grpo_policy", "harmonic_rrf"),
                ("grpo_policy", "iterative_policy"),
            ]
        )

    for x, y in pairs:
        b = sum(
            1
            for q in qids
            if by_arm[x][q].get("llm_correct") == 1 and by_arm[y][q].get("llm_correct") != 1
        )
        c = sum(
            1
            for q in qids
            if by_arm[x][q].get("llm_correct") != 1 and by_arm[y][q].get("llm_correct") == 1
        )
        acc_x = report["arms"][x]["overall"]["llm_judge_accuracy"]
        acc_y = report["arms"][y]["overall"]["llm_judge_accuracy"]
        rec_x = report["arms"][x]["overall"]["session_recall_at_k_mean"] or 0.0
        rec_y = report["arms"][y]["overall"]["session_recall_at_k_mean"] or 0.0
        report["pairwise"][f"{x}_vs_{y}"] = {
            "n": len(qids),
            "accuracy_delta_pp": round((acc_x - acc_y) * 100.0, 2),
            f"{x}_only_correct": b,
            f"{y}_only_correct": c,
            "mcnemar_exact_p": round(mcnemar_exact_p(b, c), 6),
            "session_recall_delta_pp": round((rec_x - rec_y) * 100.0, 2),
        }

    for pol_arm in ("iterative_policy", "grpo_policy"):
        if pol_arm in arms:
            cnts: dict[str, int] = defaultdict(int)
            for q in qids:
                for act in by_arm[pol_arm][q].get("policy_trace", []):
                    cnts[act] += 1
            report[f"{pol_arm}_action_counts"] = dict(cnts)

    report["ingestion_summary"] = {
        "histories_ingested": len(ingest_stats),
        "total_sessions_ingested": sum(int(s["sessions"]) for s in ingest_stats),
        "total_turns_ingested": sum(int(s["turns"]) for s in ingest_stats),
        "mean_full_haystack_est_tokens": mean_full_tokens,
        "mean_ingest_ms_per_history": round(
            sum(float(s["ingest_ms"]) for s in ingest_stats) / max(1, len(ingest_stats)), 1
        ),
    }
    return report


def render_lme_markdown(report: dict[str, Any]) -> str:
    cfg = report["manifest"]["config"]
    ds = report["manifest"]["dataset"]
    arms = active_arms(report["manifest"])
    lines = [
        "# LongMemEval Unmodified Public Benchmark Results",
        "",
        f"- Dataset: `{ds['name']}` (SHA-256 `{ds['sha256'][:16]}...`)",
        f"- Paired Histories Evaluated: **{report['n_questions_paired']}** "
        f"(Mean Full-Context Haystack: **~{report['mean_full_haystack_est_tokens']:,.0f} tokens** per question)",
        f"- Backend: `{cfg['backend']}` | Embeddings: `{cfg['embedding_model']}` | Answerer: `{cfg['answer_model']}` | Independent Judge: `{cfg['judge_model']}` | top-K = {cfg['top_k']}",
        "",
        "## Overall Performance",
        "",
        "| Arm | LLM-Judge Acc. | Wilson 95% CI | Session Recall@K | Token F1 | Prompt Tokens | Compression vs Full | Retrieval ms |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        o = report["arms"][arm]["overall"]
        sr = f"{o['session_recall_at_k_mean'] * 100:.2f}%" if o["session_recall_at_k_mean"] is not None else "N/A"
        lines.append(
            f"| `{arm}` | {o['llm_judge_accuracy'] * 100:.2f}% | "
            f"[{o['wilson_95ci'][0] * 100:.2f}%, {o['wilson_95ci'][1] * 100:.2f}%] | "
            f"{sr} | {o['token_f1_mean']:.4f} | {o['mean_answer_prompt_tokens']} | "
            f"{o['context_token_reduction_vs_full_haystack_pct']:.2f}% | {o['mean_retrieval_ms']} |"
        )

    lines += [
        "",
        "## Paired Statistical Comparisons (Exact Two-Sided McNemar — Wins AND Losses Reported)",
        "",
        "| Comparison (`X vs Y`) | Acc Delta (pp) | `X`-only Wins | `Y`-only Losses | Exact McNemar `p` | Session Recall Delta (pp) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, p in report["pairwise"].items():
        x, y = name.split("_vs_")
        lines.append(
            f"| `{name}` | {p['accuracy_delta_pp']:+.2f} | {p[f'{x}_only_correct']} | "
            f"{p[f'{y}_only_correct']} | {p['mcnemar_exact_p']:.4g} | {p['session_recall_delta_pp']:+.2f} |"
        )

    lines += [
        "",
        "## Breakdown by Official LongMemEval Capability (`question_type` + `abstention`)",
        "",
        "| Capability | n | " + " | ".join(f"`{a}`" for a in arms) + " |",
        "| :--- | ---: | " + " | ".join("---:" for _ in arms) + " |",
    ]
    qtypes = sorted(report["arms"][arms[0]]["by_question_type"].keys())
    for qt in qtypes:
        n = report["arms"][arms[0]]["by_question_type"][qt]["n"]
        cells = [
            f"{report['arms'][a]['by_question_type'][qt]['llm_judge_accuracy'] * 100:.2f}%"
            for a in arms
        ]
        lines.append(f"| `{qt}` | {n} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> None:
    ds_path = REPO_ROOT / "benchmarks" / "data" / args.dataset_file
    if not ds_path.exists():
        raise FileNotFoundError(f"LongMemEval dataset file missing: {ds_path}")
    actual_sha = sha256_file(ds_path)
    expected_sha = LONGMEMEVAL_SHAS.get(args.dataset_file)
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(
            f"SHA-256 mismatch on {args.dataset_file}: expected {expected_sha}, got {actual_sha}"
        )

    out_dir = REPO_ROOT / "benchmarks" / "results" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": {"name": args.dataset_file, "sha256": actual_sha},
        "source_sha256": {rel: sha256_file(REPO_ROOT / rel) for rel in FROZEN_SOURCE_FILES},
        "config": {
            "backend": args.backend,
            "embedding_model": args.embed_model,
            "answer_model": args.answer_model,
            "judge_model": args.judge_model,
            "top_k": args.top_k,
            "policy_max_steps": args.policy_max_steps,
            "segment_topically": bool(args.segment_topically),
            "max_hydration_tokens": args.max_hydration_tokens,
            "stratified_sample": args.stratified_sample,
            "seed": args.seed,
            "num_ctx": args.num_ctx,
            "grpo_checkpoint": str(args.grpo_checkpoint) if args.grpo_checkpoint else None,
            "grpo_checkpoint_sha256": (
                sha256_file(Path(args.grpo_checkpoint))
                if args.grpo_checkpoint and Path(args.grpo_checkpoint).exists()
                else None
            ),
        },
    }
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior != manifest:
            raise RuntimeError(
                f"Run '{args.run_name}' manifest differs from current code/data/config; choose a new --run-name."
            )
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    raw_data = json.loads(ds_path.read_text(encoding="utf-8"))
    selected = select_stratified_questions(raw_data, args.stratified_sample, seed=args.seed)
    grpo_ctrl = (
        GRPORetrievalController.load_checkpoint(args.grpo_checkpoint)
        if args.grpo_checkpoint
        else None
    )
    cache_path = (
        Path(args.embedding_cache)
        if args.embedding_cache
        else (REPO_ROOT / "benchmarks" / "results" / "shared_nomic_emb_cache.sqlite")
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as http:
        embedder = CachedOllamaEmbedder(
            args.embed_model,
            args.embed_ollama_url or args.ollama_url,
            cache_path,
            http,
            target_dim=1536 if args.backend == "postgres" else None,
        )
        ret_path = out_dir / "retrievals.jsonl"
        ing_path = out_dir / "ingest_stats.json"
        if ret_path.exists() and ing_path.exists():
            retrievals = [
                json.loads(line)
                for line in ret_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            ingest_stats = json.loads(ing_path.read_text(encoding="utf-8"))
            print(f"[1/4] Loaded checkpointed retrievals ({len(retrievals)} rows).", flush=True)
        else:
            print(
                f"[1/4] Ingesting & retrieving {len(selected)} LongMemEval histories on backend='{args.backend}'...",
                flush=True,
            )
            shared_tenant = f"lme_{re.sub(r'[^a-zA-Z0-9_]', '_', args.run_name)}"
            shared_pg: PostgresPgVectorAdapter | None = None
            if args.backend == "postgres":
                admin_pg = PostgresPgVectorAdapter(
                    dsn=args.postgres_admin_dsn, min_pool_size=1, max_pool_size=2
                )
                await admin_pg.init_schema(embedding_dim=1536, default_tenant=shared_tenant)
                apool = await admin_pg._get_pool()
                async with apool.acquire() as aconn:
                    await aconn.execute("DELETE FROM episodic_memories WHERE tenant_id = $1", shared_tenant)
                    await aconn.execute("DELETE FROM harmonic_cue_anchors WHERE tenant_id = $1", shared_tenant)
                    await aconn.execute("DELETE FROM memory_revisions WHERE tenant_id = $1", shared_tenant)
                await admin_pg.close()

                shared_pg = PostgresPgVectorAdapter(
                    dsn=args.postgres_dsn, min_pool_size=2, max_pool_size=8
                )
                await PlatformOntologyRegistrar(shared_pg).register_adk_app(
                    AppMemoryManifest(tenant_id=shared_tenant, app_name="assistant", max_rpm=100000)
                )

            retrievals = []
            ingest_stats = []
            try:
                for idx, item in enumerate(selected):
                    recs, st = await evaluate_one_history(
                        idx,
                        item,
                        embedder,
                        args,
                        grpo_ctrl,
                        shared_pg_store=shared_pg,
                        shared_tenant=shared_tenant,
                    )
                    retrievals.extend(recs)
                    ingest_stats.append(st)
                    if (idx + 1) % 5 == 0 or (idx + 1) == len(selected):
                        print(
                            f"  history {idx + 1}/{len(selected)} ({st['qid']}): {st['sessions']} sessions, {st['turns']} turns (~{st['full_haystack_est_tokens']} tok, ingest={st['ingest_ms']}ms)",
                            flush=True,
                        )
            finally:
                if shared_pg is not None:
                    await shared_pg.close()
            ret_path.write_text(
                "\n".join(json.dumps(r) for r in retrievals) + "\n", encoding="utf-8"
            )
            ing_path.write_text(json.dumps(ingest_stats, indent=2), encoding="utf-8")

        print(f"[2/4] Answering {len(retrievals)} pairs with {args.answer_model}...", flush=True)
        await run_lme_answers(retrievals, out_dir / "answers.jsonl", http, args)
        answers = load_jsonl(out_dir / "answers.jsonl")

        print(f"[3/4] Judging {len(retrievals)} answers with independent judge {args.judge_model}...", flush=True)
        await run_lme_judging(retrievals, answers, out_dir / "judgments.jsonl", http, args)
        judgments = load_jsonl(out_dir / "judgments.jsonl")

    print("[4/4] Building LongMemEval report...", flush=True)
    report = build_lme_report(manifest, retrievals, answers, judgments, ingest_stats)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_lme_markdown(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="longmemeval_s_pg_grpo")
    parser.add_argument(
        "--dataset-file",
        choices=["longmemeval_s_cleaned.json", "longmemeval_oracle.json"],
        default="longmemeval_s_cleaned.json",
    )
    parser.add_argument("--backend", choices=["memory", "postgres"], default="postgres")
    parser.add_argument(
        "--postgres-dsn",
        default="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
    )
    parser.add_argument(
        "--postgres-admin-dsn",
        default="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
    )
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--embed-ollama-url", default="")
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--answer-model", default="qwen3:8b")
    parser.add_argument("--judge-model", default="qwen2.5:14b")
    parser.add_argument("--embedding-cache", default="")
    parser.add_argument("--grpo-checkpoint", default="")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--policy-max-steps", type=int, default=3)
    parser.add_argument("--segment-topically", action="store_true")
    parser.add_argument("--max-hydration-tokens", type=int, default=950)
    parser.add_argument("--stratified-sample", type=int, default=72)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
