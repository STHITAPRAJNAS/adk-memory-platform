"""
LoCoMo Paired Retrieval Ablation: Flat RAG vs. Dual-Fidelity RRF vs. Iterative Policy vs. Composite Full.

Runs the unmodified public LoCoMo dataset (snap-research/locomo `locomo10.json`, 10 conversations,
1,986 QA pairs) with live neural embeddings and a live LLM answerer + LLM judge (local Ollama by
default), and reports paired statistics.

Arms (identical embedder, identical answer prompt, identical answer/judge LLM, identical top-K):
  A. `flat_rag`         - embeds each scrubbed turn verbatim, cosine top-K. Independent baseline
                          implementation (does not use the SDK retrieval code).
  B. `harmonic_rrf`     - turns ingested through `CompositeMemoryService.add_events_to_memory`
                          (production path: PII scrub, ephemeral classifier, reconciliation,
                          contextual session-reply embeddings, primary abstractions + cue anchors),
                          retrieved with `HarmonicWeightedRRF.retrieve_episodes(query_mode=BOTH, limit=K)`.
  C. `iterative_policy` - same ingested store, retrieved with zero-LLM
                          `IterativePolicyRetriever(max_steps=3).retrieve(top_k=K, hydrate_session_window=True,
                          chronological_order=True)`.
  D. `composite_full`   - (when `--composite-model` is set, e.g. `qwen3:8b`) same ingested store,
                          retrieved with `IterativePolicyRetriever` enabling LLM Multi-Query Decomposition
                          (`decompose_query=True`), `±1` Conversational Turn Hydration
                          (`hydrate_session_window=True`), LLM 1-3 Relevance Filtering
                          (`enable_relevance_filter=True`, `max_filtered_k=14`), and Chronological
                          Timeline Ordering (`chronological_order=True`).

Metrics:
  - LLM-judge accuracy (standard public LoCoMo judge prompt), Wilson 95% CI per arm.
  - Exact two-sided McNemar p-value on paired per-question correctness for every arm pair.
  - Token F1 (official LoCoMo `simple_tokenize` set-F1), evidence recall@K (gold `evidence`
    dia_ids found in retrieved context; LLM-free), retrieval latency, answer prompt tokens.
  - Failed / empty answers are scored 0 (never dropped). Judge parse failures are counted.
  - Category 5 (adversarial) is excluded from the primary metric, matching standard LoCoMo QA protocol.

Integrity:
  - Dataset SHA-256 and SHA-256 of all evaluated source files are frozen into the run manifest;
    resuming a run with changed code or data is refused.

Usage:
  python benchmarks/locomo_ablation.py --run-name locomo_full
  python benchmarks/locomo_ablation.py --run-name smoke --limit-conversations 1 --limit-questions 20
"""

from __future__ import annotations

import argparse
import array
import asyncio
from collections import defaultdict
import hashlib
import json
import math
import operator
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentic_memory_sdk import (  # noqa: E402
    CompositeMemoryService,
    HarmonicQueryMode,
    HarmonicWeightedRRF,
    InMemoryUnifiedAdapter,
    IterativePolicyRetriever,
    OllamaOntologyExtractorAdapter,
    build_ollama_json_llm_fn,
)
from agentic_memory_sdk.governance import PIIScrubber  # noqa: E402
from agentic_memory_sdk.models import ExtractionPayload  # noqa: E402
from agentic_memory_sdk.ports import EmbeddingAdapter, OntologyExtractorAdapter  # noqa: E402
from agentic_memory_sdk.service import Event, types  # noqa: E402
from stats import mcnemar_exact_p, wilson_interval  # noqa: E402

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LOCOMO_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
CATEGORY_NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop", 5: "adversarial"}
BASE_ARMS = ("flat_rag", "harmonic_rrf", "iterative_policy")


def active_arms(manifest_or_args: Any) -> tuple[str, ...]:
    if isinstance(manifest_or_args, dict):
        comp = manifest_or_args.get("config", {}).get("composite_model")
    else:
        comp = getattr(manifest_or_args, "composite_model", "")
    return (*BASE_ARMS, "composite_full") if comp else BASE_ARMS

FROZEN_SOURCE_FILES = [
    "src/agentic_memory_sdk/harmonic.py",
    "src/agentic_memory_sdk/service.py",
    "src/agentic_memory_sdk/governance.py",
    "src/agentic_memory_sdk/adapters/in_memory.py",
    "src/agentic_memory_sdk/llm_extractors.py",
    "benchmarks/locomo_ablation.py",
    "benchmarks/stats.py",
]

# Standard public LoCoMo QA answer prompt (MIT License; see NOTICE).
ANSWER_PROMPT = """You are an intelligent memory assistant that answers questions based on conversation memories.

# CONTEXT:
You have access to memories from a long-running conversation between two speakers. Each memory is prefixed with the date of the session it came from.

# INSTRUCTIONS:
1. Carefully analyze all provided memories.
2. Pay special attention to the session dates to determine the answer.
3. If the question asks about a specific event or fact, look for direct evidence in the memories.
4. If the memories contain contradictory information, prioritize the most recent memory.
5. Convert relative time references (like "last year", "two months ago") into specific dates, months, or years using the session date of the memory.
6. Do not confuse character names mentioned in memories with the speakers.
7. The answer should be less than 5-6 words.

Memories:
{memories}

Question: {question}

Respond with a single line in the form:
FINAL ANSWER: <answer>
"""

# Standard public LoCoMo LLM-judge prompt (MIT License; see NOTICE).
JUDGE_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
    (1) a question (posed by one user to another user),
    (2) a 'gold' (ground truth) answer,
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""


# ---------------------------------------------------------------------------
# Integrity helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_dataset(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "locomo10.json"
    if not path.exists():
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            resp = client.get(LOCOMO_URL)
            resp.raise_for_status()
            path.write_bytes(resp.content)
    actual = sha256_file(path)
    if actual != LOCOMO_SHA256:
        raise RuntimeError(
            f"LoCoMo dataset SHA-256 mismatch: expected {LOCOMO_SHA256}, got {actual}. "
            "Refusing to run on a modified dataset."
        )
    return path


def build_manifest(args: argparse.Namespace, dataset_path: Path) -> dict[str, Any]:
    return {
        "dataset": {"name": "LoCoMo (locomo10.json)", "url": LOCOMO_URL, "sha256": sha256_file(dataset_path)},
        "source_sha256": {rel: sha256_file(REPO_ROOT / rel) for rel in FROZEN_SOURCE_FILES},
        "config": {
            "embedding_model": args.embed_model,
            "answer_model": None if args.retrieval_only else args.answer_model,
            "judge_model": None if args.retrieval_only else args.judge_model,
            "policy_model": args.policy_model or None,
            "composite_model": args.composite_model or None,
            "composite_max_k": args.composite_max_k,
            "extractor_model": args.extractor_model or None,
            "think": bool(args.think),
            "retrieval_only": bool(args.retrieval_only),
            "top_k": args.top_k,
            "policy_max_steps": args.policy_max_steps,
            "include_adversarial": args.include_adversarial,
            "start_conversation": args.start_conversation,
            "limit_conversations": args.limit_conversations,
            "limit_questions": args.limit_questions,
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": args.num_ctx,
        },
    }


# ---------------------------------------------------------------------------
# Ollama clients (embeddings with persistent cache, chat)
# ---------------------------------------------------------------------------
class CachedOllamaEmbedder(EmbeddingAdapter):
    """Ollama `/api/embed` client with a persistent SQLite cache keyed by (model, sha256(text))."""

    def __init__(self, model: str, base_url: str, cache_path: Path, http: httpx.AsyncClient):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.http = http
        self.mem: dict[str, list[float]] = {}
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
        self.calls = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{text}".encode("utf-8")).hexdigest()

    def _get_cached(self, key: str) -> list[float] | None:
        if key in self.mem:
            return self.mem[key]
        row = self.db.execute("SELECT v FROM emb WHERE k = ?", (key,)).fetchone()
        if row is None:
            return None
        vec = array.array("f")
        vec.frombytes(row[0])
        out = vec.tolist()
        self.mem[key] = out
        return out

    async def _remote(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(5):
            try:
                resp = await self.http.post(
                    f"{self.base_url}/api/embed", json={"model": self.model, "input": texts}
                )
                resp.raise_for_status()
                self.calls += 1
                return [list(v) for v in resp.json()["embeddings"]]
            except (httpx.HTTPError, KeyError):
                if attempt == 4:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError("unreachable")

    async def embed_many(self, texts: list[str], batch_size: int = 64) -> None:
        missing: list[str] = []
        seen: set[str] = set()
        for t in texts:
            k = self._key(t)
            if k not in seen and self._get_cached(k) is None:
                missing.append(t)
                seen.add(k)
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            vecs = await self._remote(chunk)
            rows = []
            for t, v in zip(chunk, vecs):
                k = self._key(t)
                self.mem[k] = v
                rows.append((k, array.array("f", v).tobytes()))
            self.db.executemany("INSERT OR REPLACE INTO emb (k, v) VALUES (?, ?)", rows)
            self.db.commit()

    async def embed(self, text: str) -> list[float]:
        k = self._key(text)
        cached = self._get_cached(k)
        if cached is not None:
            return cached
        await self.embed_many([text])
        return self.mem[k]


class NoOpExtractor(OntologyExtractorAdapter):
    """Disables graph/ontology extraction so the ablation isolates episodic retrieval only."""

    async def extract(self, transcript: str, tbox: Any) -> ExtractionPayload:
        return ExtractionPayload(entities=[], facts=[])


async def ollama_chat(
    http: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    *,
    num_ctx: int,
    json_mode: bool = False,
    think: bool = False,
) -> tuple[str, int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0, "seed": 42, "num_ctx": num_ctx},
    }
    if think or any(tag in model.lower() for tag in ("qwen3", "qwq", "deepseek-r1")):
        payload["think"] = bool(think)
    if json_mode:
        payload["format"] = "json"
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = await http.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("message", {}).get("content", "")), int(data.get("prompt_eval_count", 0) or 0)
        except httpx.HTTPError as exc:
            last_exc = exc
            await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Ollama chat failed after retries: {last_exc}")


# ---------------------------------------------------------------------------
# LoCoMo parsing
# ---------------------------------------------------------------------------
def load_conversations(dataset_path: Path) -> list[dict[str, Any]]:
    return json.loads(dataset_path.read_text(encoding="utf-8"))


def iter_sessions(conversation: dict[str, Any]) -> list[tuple[int, str, list[dict[str, Any]]]]:
    sessions = []
    for key, value in conversation.items():
        m = re.fullmatch(r"session_(\d+)", key)
        if m and isinstance(value, list):
            idx = int(m.group(1))
            date = str(conversation.get(f"session_{idx}_date_time", ""))
            sessions.append((idx, date, value))
    sessions.sort(key=lambda s: s[0])
    return sessions


def turn_text(turn: dict[str, Any]) -> str:
    text = str(turn.get("text", "")).strip()
    caption = turn.get("blip_caption")
    if caption:
        text = f"{text} [shares an image: {caption}]".strip()
    return text


def parse_evidence(raw: Any) -> list[str]:
    out: list[str] = []
    for item in raw or []:
        for part in re.split(r"[;,\s]+", str(item)):
            part = part.strip()
            if re.fullmatch(r"D\d+:\d+", part):
                out.append(part)
    return out


def simple_tokenize(text: str) -> list[str]:
    # Official LoCoMo / A-Mem token F1 tokenizer
    return str(text).lower().replace(".", " ").replace(",", " ").replace("!", " ").replace("?", " ").split()


def token_f1(prediction: str, reference: str) -> float:
    p = set(simple_tokenize(prediction))
    r = set(simple_tokenize(reference))
    if not p or not r:
        return 0.0
    common = p & r
    if not common:
        return 0.0
    prec = len(common) / len(p)
    rec = len(common) / len(r)
    return 2 * prec * rec / (prec + rec)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(map(operator.mul, a, b))
    na = math.sqrt(sum(map(operator.mul, a, a)))
    nb = math.sqrt(sum(map(operator.mul, b, b)))
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------------------
# Phase 1: Ingestion + retrieval for every arm
# ---------------------------------------------------------------------------
async def run_retrieval(
    conv_idx: int,
    sample: dict[str, Any],
    embedder: CachedOllamaEmbedder,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from agentic_memory_sdk.harmonic import HarmonicDistiller

    conversation = sample["conversation"]
    sessions = iter_sessions(conversation)
    tenant = f"locomo{conv_idx}"
    app = f"{tenant}:conversation"
    user_id = "speaker_pair"

    # Flatten turns (scrubbed exactly like the production ingestion path, applied to every arm)
    turns: list[dict[str, Any]] = []
    for s_idx, s_date, s_turns in sessions:
        for t in s_turns:
            txt = turn_text(t)
            if not txt:
                continue
            turns.append(
                {
                    "dia_id": str(t.get("dia_id", "")),
                    "speaker": str(t.get("speaker", "speaker")),
                    "session_idx": s_idx,
                    "session_date": s_date,
                    "raw": txt,
                    "clean": PIIScrubber.scrub(txt),
                }
            )

    # Pre-warm embedding cache in batches with exactly the texts each arm will embed
    flat_texts = [f"{t['speaker']}: {t['clean']}" for t in turns]
    harmonic_texts: list[str] = []
    for t in turns:
        primary, cues = HarmonicDistiller.distill(t["clean"])
        if args.extractor_model:
            harmonic_texts.append(primary or t["clean"])
        harmonic_texts.extend(c.strip() for c in cues if c.strip())
    qa_questions = [
        str(qa["question"])
        for qa in (sample["qa"][: args.limit_questions] if args.limit_questions else sample["qa"])
        if int(qa.get("category", 0)) != 5 or args.include_adversarial
    ]
    await embedder.embed_many(flat_texts + harmonic_texts + qa_questions)

    # Arm A index (independent flat baseline)
    flat_index = [(t, await embedder.embed(ft)) for t, ft in zip(turns, flat_texts)]

    # Arms B/C: production ingestion path, one call per LoCoMo session
    store = InMemoryUnifiedAdapter()
    extractor: OntologyExtractorAdapter = (
        OllamaOntologyExtractorAdapter(
            model=args.extractor_model,
            base_url=args.ollama_url,
            think=args.think,
        )
        if args.extractor_model
        else NoOpExtractor()
    )
    policy_llm_fn = (
        build_ollama_json_llm_fn(
            model=args.policy_model,
            base_url=args.ollama_url,
            think=args.think,
        )
        if args.policy_model
        else None
    )
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        playbook_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        policy_llm_fn=policy_llm_fn,
        sync_outbox_immediately=True,
    )
    t_ing = time.perf_counter()
    for s_idx, s_date, s_turns in sessions:
        events = []
        for t in s_turns:
            txt = turn_text(t)
            if not txt:
                continue
            events.append(
                Event(
                    author=str(t.get("speaker", "speaker")),
                    content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
                )
            )
        if events:
            await service.add_events_to_memory(
                app_name=app,
                user_id=user_id,
                events=events,
                session_id=f"session_{s_idx}",
                custom_metadata={"session_date": s_date, "session_idx": s_idx},
                extraction_mode="hot",
            )
    ingest_ms = (time.perf_counter() - t_ing) * 1000.0

    # Map stored episodes back to LoCoMo dia_ids (by scrubbed text + speaker within this conversation)
    text_to_dia: dict[tuple[str, str], list[str]] = defaultdict(list)
    for t in turns:
        text_to_dia[(t["speaker"], t["clean"])].append(t["dia_id"])
    stored = [e for e in store.episodes if e.tenant_id == tenant]
    ep_dia: dict[str, str] = {}
    used: dict[tuple[str, str], int] = defaultdict(int)
    for e in stored:
        key = (e.author, e.content_text)
        ids = text_to_dia.get(key, [])
        if ids:
            ep_dia[e.episode_id] = ids[min(used[key], len(ids) - 1)]
            used[key] += 1
    superseded = sum(1 for e in stored if e.metadata.get("reconciled_status") == "SUPERSEDED")
    ingest_stats = {
        "conversation": conv_idx,
        "turns_in_dataset": len(turns),
        "episodes_stored": len(stored),
        "turns_dropped_by_reconciliation_noop": len(turns) - len(stored),
        "episodes_superseded_by_reconciliation": superseded,
        "episodes_marked_ephemeral": sum(1 for e in stored if e.metadata.get("ephemeral")),
        "cue_anchors_indexed": sum(1 for k in store.cue_anchors if k[0] == tenant),
        "ingest_ms": round(ingest_ms, 1),
    }

    ctx = await service.registry.resolve_context(tenant, "conversation", user_id)
    composite_llm_fn = (
        build_ollama_json_llm_fn(
            model=args.composite_model,
            base_url=args.ollama_url,
            think=args.think,
        )
        if args.composite_model
        else None
    )

    def _ep_items(eps: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "dia_id": ep_dia.get(e.episode_id, ""),
                "date": str(e.metadata.get("session_date", "")),
                "speaker": e.author,
                "text": e.content_text,
            }
            for e in eps
        ]

    qa_items = sample["qa"]
    if args.limit_questions:
        qa_items = qa_items[: args.limit_questions]

    eval_pairs = [
        (q_idx, qa)
        for q_idx, qa in enumerate(qa_items)
        if int(qa.get("category", 0)) != 5 or args.include_adversarial
    ]
    q_sem = asyncio.Semaphore(max(1, args.concurrency) if composite_llm_fn is not None else 1)

    async def _eval_one_question(q_idx: int, qa: dict[str, Any]) -> list[dict[str, Any]]:
        async with q_sem:
            category = int(qa.get("category", 0))
            question = str(qa["question"])
            gold = str(qa.get("answer", qa.get("adversarial_answer", "")))
            evidence = parse_evidence(qa.get("evidence"))
            qid = f"c{conv_idx}_q{q_idx}"
            q_vec = await embedder.embed(question)

            # Arm A: Independent flat vector baseline
            t0 = time.perf_counter()
            scored = sorted(flat_index, key=lambda pair: cosine(pair[1], q_vec), reverse=True)[: args.top_k]
            flat_ms = (time.perf_counter() - t0) * 1000.0
            flat_items = [
                {"dia_id": t["dia_id"], "date": t["session_date"], "speaker": t["speaker"], "text": t["clean"]}
                for t, _v in scored
            ]

            # Arm B: Single-pass Dual-Fidelity Weighted RRF + Okapi BM25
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

            # Arm C: Iterative Frontier Policy + Session-Window Neighbor Hydration + Chronological Order
            policy = IterativePolicyRetriever(
                seed_store=store,
                embedder=embedder,
                policy_llm_fn=policy_llm_fn,
                max_steps=args.policy_max_steps,
            )
            t0 = time.perf_counter()
            p_eps, p_trace = await policy.retrieve(
                ctx=ctx,
                query=question,
                query_mode=HarmonicQueryMode.BOTH,
                top_k=args.top_k,
                decompose_query=True,
                hydrate_session_window=True,
                chronological_order=True,
            )
            p_ms = (time.perf_counter() - t0) * 1000.0

            arm_tuples: list[tuple[str, list[dict[str, Any]], float, list[str]]] = [
                ("flat_rag", flat_items, flat_ms, []),
                ("harmonic_rrf", _ep_items(h_eps), h_ms, []),
                ("iterative_policy", _ep_items(p_eps), p_ms, [s.action for s in p_trace]),
            ]

            # Arm D: Full Composite Memory Retrieval Pipeline (LLM Multi-Query + Neighbor Hydration + LLM 1-3 Filter + Chronological Order)
            if composite_llm_fn is not None:
                comp_policy = IterativePolicyRetriever(
                    seed_store=store,
                    embedder=embedder,
                    policy_llm_fn=policy_llm_fn,
                    max_steps=args.policy_max_steps,
                )
                t0 = time.perf_counter()
                c_eps, c_trace = await comp_policy.retrieve(
                    ctx=ctx,
                    query=question,
                    query_mode=HarmonicQueryMode.BOTH,
                    top_k=args.top_k,
                    decompose_query=True,
                    hydrate_session_window=True,
                    enable_relevance_filter=True,
                    chronological_order=True,
                    max_filtered_k=args.composite_max_k,
                    query_decomposer_llm_fn=composite_llm_fn,
                    relevance_filter_llm_fn=composite_llm_fn,
                )
                c_ms = (time.perf_counter() - t0) * 1000.0
                arm_tuples.append(
                    ("composite_full", _ep_items(c_eps), c_ms, [s.action for s in c_trace])
                )

            q_records: list[dict[str, Any]] = []
            for arm, items, ms, trace in arm_tuples:
                got = {it["dia_id"] for it in items if it["dia_id"]}
                recall = (len(set(evidence) & got) / len(set(evidence))) if evidence else None
                q_records.append(
                    {
                        "qid": qid,
                        "conversation": conv_idx,
                        "category": category,
                        "question": question,
                        "gold": gold,
                        "evidence": evidence,
                        "arm": arm,
                        "items": items,
                        "n_items": len(items),
                        "evidence_recall": recall,
                        "retrieval_ms": round(ms, 2),
                        "policy_trace": trace,
                    }
                )
            return q_records

    nested = await asyncio.gather(*[_eval_one_question(qi, qa) for qi, qa in eval_pairs])
    records = [rec for sub in nested for rec in sub]
    return records, ingest_stats


def render_memories(items: list[dict[str, Any]]) -> str:
    if not items:
        return "(no memories retrieved)"
    return "\n".join(f"[{it['date']}] {it['speaker']}: {it['text']}" for it in items)


def _strip_think(raw: str) -> str:
    return re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()


def parse_final_answer(raw: str) -> str:
    text = _strip_think(raw)
    m = re.search(r"FINAL ANSWER:\s*(.+)", text, re.I | re.S)
    if m:
        text = m.group(1).strip()
    return text.splitlines()[0].strip() if text else ""


def parse_judge_label(raw: str) -> str | None:
    cleaned_raw = _strip_think(raw)
    try:
        cleaned = cleaned_raw
        m = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.S)
        if m:
            cleaned = m.group(1)
        label = str(json.loads(cleaned).get("label", "")).strip().upper()
        if label in ("CORRECT", "WRONG"):
            return label
    except (json.JSONDecodeError, AttributeError):
        pass
    up = cleaned_raw.upper()
    has_c, has_w = "CORRECT" in up, "WRONG" in up
    if has_c != has_w:
        return "CORRECT" if has_c else "WRONG"
    return None


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[f"{rec['qid']}|{rec['arm']}"] = rec
    return out


# ---------------------------------------------------------------------------
# Phase 2 / 3: answering and judging (resumable)
# ---------------------------------------------------------------------------
async def run_answers(
    retrievals: list[dict[str, Any]], out_path: Path, http: httpx.AsyncClient, args: argparse.Namespace
) -> None:
    done = load_jsonl(out_path)
    todo = [r for r in retrievals if f"{r['qid']}|{r['arm']}" not in done]
    sem = asyncio.Semaphore(args.concurrency)
    fh = out_path.open("a", encoding="utf-8")
    completed = 0

    async def _one(r: dict[str, Any]) -> None:
        nonlocal completed
        async with sem:
            prompt = ANSWER_PROMPT.format(memories=render_memories(r["items"]), question=r["question"])
            error = None
            t0 = time.perf_counter()
            try:
                raw, prompt_tokens = await ollama_chat(
                    http,
                    args.ollama_url,
                    args.answer_model,
                    prompt,
                    num_ctx=args.num_ctx,
                    think=args.think,
                )
            except RuntimeError as exc:
                raw, prompt_tokens, error = "", 0, str(exc)
            rec = {
                "qid": r["qid"],
                "arm": r["arm"],
                "response": parse_final_answer(raw),
                "raw_response": raw,
                "prompt_tokens": prompt_tokens,
                "answer_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": error,
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            completed += 1
            if completed % 100 == 0:
                print(f"  answers: {completed}/{len(todo)}", flush=True)

    await asyncio.gather(*[_one(r) for r in todo])
    fh.close()


async def run_judging(
    retrievals: list[dict[str, Any]],
    answers: dict[str, dict[str, Any]],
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
        key = f"{r['qid']}|{r['arm']}"
        ans = answers[key]
        response = ans.get("response", "") or ""
        label: str | None
        judge_error = None
        if not response.strip():
            label = "WRONG"  # empty / failed outputs are scored 0
            judge_error = "empty_or_failed_answer"
        else:
            async with sem:
                prompt = JUDGE_PROMPT.format(
                    question=r["question"], gold_answer=r["gold"], generated_answer=response
                )
                label = None
                for json_mode in (True, False):
                    try:
                        raw, _ = await ollama_chat(
                            http,
                            args.ollama_url,
                            args.judge_model,
                            prompt,
                            num_ctx=args.num_ctx,
                            json_mode=json_mode,
                            think=args.think,
                        )
                    except RuntimeError as exc:
                        judge_error = str(exc)
                        continue
                    label = parse_judge_label(raw)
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
        if completed % 100 == 0:
            print(f"  judgments: {completed}/{len(todo)}", flush=True)

    await asyncio.gather(*[_one(r) for r in todo])
    fh.close()


# ---------------------------------------------------------------------------
# Phase 4: Report
# ---------------------------------------------------------------------------
def build_report(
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
    report: dict[str, Any] = {"manifest": manifest, "n_questions_paired": len(qids), "arms": {}, "pairwise": {}}

    def _arm_summary(arm: str, subset: list[str]) -> dict[str, Any]:
        rows = [by_arm[arm][q] for q in subset]
        n = len(rows)
        k = sum(int(x.get("llm_correct", 0)) for x in rows)
        lo, hi = wilson_interval(k, n)
        recalls = [x["evidence_recall"] for x in rows if x.get("evidence_recall") is not None]
        return {
            "n": n,
            "llm_judge_correct": k,
            "llm_judge_accuracy": round(k / n, 4) if n else 0.0,
            "wilson_95ci": [round(lo, 4), round(hi, 4)],
            "token_f1_mean": round(sum(float(x.get("token_f1", 0.0)) for x in rows) / n, 4) if n else 0.0,
            "evidence_recall_at_k_mean": round(sum(recalls) / len(recalls), 4) if recalls else None,
            "n_with_evidence": len(recalls),
            "mean_context_items": round(sum(x["n_items"] for x in rows) / n, 2) if n else 0.0,
            "mean_answer_prompt_tokens": round(sum(int(x.get("prompt_tokens", 0)) for x in rows) / n, 1) if n else 0.0,
            "mean_retrieval_ms": round(sum(float(x["retrieval_ms"]) for x in rows) / n, 2) if n else 0.0,
            "answer_errors": sum(1 for x in rows if x.get("error")),
            "judge_errors_scored_zero": sum(
                1 for x in rows if x.get("judge_error") and x.get("judge_error") != "empty_or_failed_answer"
            ),
            "empty_answers_scored_zero": sum(1 for x in rows if x.get("judge_error") == "empty_or_failed_answer"),
        }

    for arm in arms:
        report["arms"][arm] = {"overall": _arm_summary(arm, qids), "by_category": {}}
        for cat in sorted({by_arm[arm][q]["category"] for q in qids}):
            subset = [q for q in qids if by_arm[arm][q]["category"] == cat]
            report["arms"][arm]["by_category"][f"{cat}_{CATEGORY_NAMES.get(cat, 'unknown')}"] = _arm_summary(arm, subset)

    policy_actions: dict[str, int] = defaultdict(int)
    for q in qids:
        for act in by_arm["iterative_policy"][q].get("policy_trace", []):
            policy_actions[act] += 1
    report["iterative_policy_action_counts"] = dict(policy_actions)
    if "composite_full" in arms:
        comp_actions: dict[str, int] = defaultdict(int)
        for q in qids:
            for act in by_arm["composite_full"][q].get("policy_trace", []):
                comp_actions[act] += 1
        report["composite_full_action_counts"] = dict(comp_actions)

    pair_list = [
        ("harmonic_rrf", "flat_rag"),
        ("iterative_policy", "flat_rag"),
        ("iterative_policy", "harmonic_rrf"),
    ]
    if "composite_full" in arms:
        pair_list.extend(
            [
                ("composite_full", "flat_rag"),
                ("composite_full", "harmonic_rrf"),
                ("composite_full", "iterative_policy"),
            ]
        )

    for x, y in pair_list:
        def _pair(subset: list[str]) -> dict[str, Any]:
            b = sum(1 for q in subset if by_arm[x][q].get("llm_correct") == 1 and by_arm[y][q].get("llm_correct") != 1)
            c = sum(1 for q in subset if by_arm[x][q].get("llm_correct") != 1 and by_arm[y][q].get("llm_correct") == 1)
            n = len(subset)
            acc_x = sum(int(by_arm[x][q].get("llm_correct", 0)) for q in subset) / n if n else 0.0
            acc_y = sum(int(by_arm[y][q].get("llm_correct", 0)) for q in subset) / n if n else 0.0
            ev_q = [
                q
                for q in subset
                if by_arm[x][q].get("evidence_recall") is not None
                and by_arm[y][q].get("evidence_recall") is not None
            ]
            ev_x = sum(float(by_arm[x][q]["evidence_recall"]) for q in ev_q) / len(ev_q) if ev_q else 0.0
            ev_y = sum(float(by_arm[y][q]["evidence_recall"]) for q in ev_q) / len(ev_q) if ev_q else 0.0
            ev_b = sum(
                1
                for q in ev_q
                if float(by_arm[x][q]["evidence_recall"]) >= 1.0 > float(by_arm[y][q]["evidence_recall"])
            )
            ev_c = sum(
                1
                for q in ev_q
                if float(by_arm[x][q]["evidence_recall"]) < 1.0 <= float(by_arm[y][q]["evidence_recall"])
            )
            return {
                "n": n,
                "accuracy_delta_pp": round((acc_x - acc_y) * 100.0, 2),
                f"{x}_only_correct": b,
                f"{y}_only_correct": c,
                "mcnemar_exact_p": round(mcnemar_exact_p(b, c), 6),
                "evidence_recall_delta_pp": round((ev_x - ev_y) * 100.0, 2),
                f"{x}_only_full_evidence": ev_b,
                f"{y}_only_full_evidence": ev_c,
                "mcnemar_full_evidence_p": round(mcnemar_exact_p(ev_b, ev_c), 6),
            }

        entry = {"overall": _pair(qids), "by_category": {}}
        for cat in sorted({by_arm[x][q]["category"] for q in qids}):
            subset = [q for q in qids if by_arm[x][q]["category"] == cat]
            entry["by_category"][f"{cat}_{CATEGORY_NAMES.get(cat, 'unknown')}"] = _pair(subset)
        report["pairwise"][f"{x}_vs_{y}"] = entry

    report["ingestion"] = {
        "per_conversation": ingest_stats,
        "totals": {
            k: sum(s[k] for s in ingest_stats)
            for k in (
                "turns_in_dataset",
                "episodes_stored",
                "turns_dropped_by_reconciliation_noop",
                "episodes_superseded_by_reconciliation",
                "episodes_marked_ephemeral",
                "cue_anchors_indexed",
            )
        },
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    m = report["manifest"]["config"]
    lines = [
        "# LoCoMo Paired Retrieval Ablation Results",
        "",
        f"- Dataset: LoCoMo `locomo10.json` (SHA-256 `{report['manifest']['dataset']['sha256'][:16]}...`)",
        f"- Paired questions: **{report['n_questions_paired']}** "
        f"({'including' if m['include_adversarial'] else 'excluding'} category 5 adversarial)",
        f"- Embeddings: `{m['embedding_model']}` | Answerer: `{m['answer_model']}` | Judge: `{m['judge_model']}` | top-K = {m['top_k']}",
        "",
        "## Overall",
        "",
        "| Arm | LLM-Judge Acc. | Wilson 95% CI | Token F1 | Evidence Recall@K | Ctx Items | Prompt Tokens | Retrieval ms |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    arms = active_arms(report["manifest"])
    for arm in arms:
        o = report["arms"][arm]["overall"]
        lines.append(
            f"| `{arm}` | {o['llm_judge_accuracy'] * 100:.2f}% | [{o['wilson_95ci'][0] * 100:.2f}, {o['wilson_95ci'][1] * 100:.2f}] "
            f"| {o['token_f1_mean']:.4f} | {o['evidence_recall_at_k_mean']} | {o['mean_context_items']} "
            f"| {o['mean_answer_prompt_tokens']} | {o['mean_retrieval_ms']} |"
        )
    lines += ["", "## Paired Comparisons (exact McNemar)", "",
              "| Comparison | Acc Delta (pp) | X-only | Y-only | Judge p-value | Recall@K Delta (pp) | Full-Hit X-only | Full-Hit Y-only | Full-Hit p-value |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, entry in report["pairwise"].items():
        o = entry["overall"]
        vals = [v for k, v in o.items() if k.endswith("_only_correct")]
        ev_vals = [v for k, v in o.items() if k.endswith("_only_full_evidence")]
        lines.append(
            f"| `{name}` | {o['accuracy_delta_pp']:+.2f} | {vals[0]} | {vals[1]} | {o['mcnemar_exact_p']:.4g} "
            f"| {o['evidence_recall_delta_pp']:+.2f} | {ev_vals[0]} | {ev_vals[1]} | {o['mcnemar_full_evidence_p']:.4g} |"
        )
    lines += ["", "## By Category (LLM-Judge Accuracy)", "", "| Category | n | " + " | ".join(f"`{a}`" for a in arms) + " |",
              "| :--- | ---: | " + " | ".join("---:" for _ in arms) + " |"]
    cats = report["arms"][arms[0]]["by_category"].keys()
    for cat in cats:
        n = report["arms"][arms[0]]["by_category"][cat]["n"]
        accs = [f"{report['arms'][a]['by_category'][cat]['llm_judge_accuracy'] * 100:.2f}%" for a in arms]
        lines.append(f"| {cat} | {n} | " + " | ".join(accs) + " |")
    lines += ["", f"Iterative-policy action counts: `{report['iterative_policy_action_counts']}`"]
    if "composite_full_action_counts" in report:
        lines.append(f"Composite-full action counts: `{report['composite_full_action_counts']}`")
    lines += ["", f"Ingestion totals: `{report['ingestion']['totals']}`", ""]
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> None:
    dataset_path = ensure_dataset(REPO_ROOT / "benchmarks" / "data")
    out_dir = REPO_ROOT / "benchmarks" / "results" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(args, dataset_path)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior["source_sha256"] != manifest["source_sha256"] or prior["dataset"] != manifest["dataset"] or prior["config"] != manifest["config"]:
            raise RuntimeError(
                f"Run '{args.run_name}' was started with different code, data, or config. "
                "Refusing to resume; choose a new --run-name."
            )
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    all_samples = list(enumerate(load_conversations(dataset_path)))
    indexed_samples = all_samples[args.start_conversation :]
    if args.limit_conversations:
        indexed_samples = indexed_samples[: args.limit_conversations]

    cache_path = Path(args.embedding_cache) if args.embedding_cache else (out_dir / "embedding_cache.sqlite")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as http:
        embedder = CachedOllamaEmbedder(
            args.embed_model, args.ollama_url, cache_path, http
        )

        print(
            f"[1/4] Ingestion + retrieval over {len(indexed_samples)} conversation(s) "
            f"(indices {[idx for idx, _ in indexed_samples]})...",
            flush=True,
        )
        retrievals: list[dict[str, Any]] = []
        ingest_stats: list[dict[str, Any]] = []
        for conv_idx, sample in indexed_samples:
            recs, stats = await run_retrieval(conv_idx, sample, embedder, args)
            retrievals.extend(recs)
            ingest_stats.append(stats)
            print(f"  conversation {conv_idx}: {stats}", flush=True)
        (out_dir / "retrievals.jsonl").write_text(
            "\n".join(json.dumps(r) for r in retrievals) + "\n", encoding="utf-8"
        )

        answers: dict[str, dict[str, Any]] = {}
        judgments: dict[str, dict[str, Any]] = {}
        if not args.retrieval_only:
            print(f"[2/4] Answering {len(retrievals)} (question, arm) pairs with {args.answer_model}...", flush=True)
            await run_answers(retrievals, out_dir / "answers.jsonl", http, args)
            answers = load_jsonl(out_dir / "answers.jsonl")

            print(f"[3/4] Judging with {args.judge_model}...", flush=True)
            await run_judging(retrievals, answers, out_dir / "judgments.jsonl", http, args)
            judgments = load_jsonl(out_dir / "judgments.jsonl")
        else:
            print("[2-3/4] Skipping LLM answering and judging (--retrieval-only).", flush=True)

    print("[4/4] Building report...", flush=True)
    report = build_report(manifest, retrievals, answers, judgments, ingest_stats)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default="locomo_full")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--answer-model", default="qwen3:8b")
    parser.add_argument("--judge-model", default="qwen3:8b")
    parser.add_argument("--policy-model", default="")
    parser.add_argument("--composite-model", default="")
    parser.add_argument("--composite-max-k", type=int, default=16)
    parser.add_argument("--extractor-model", default="")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--embedding-cache", default="")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--policy-max-steps", type=int, default=3)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--include-adversarial", action="store_true")
    parser.add_argument("--start-conversation", type=int, default=0)
    parser.add_argument("--limit-conversations", type=int, default=0)
    parser.add_argument("--limit-questions", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
