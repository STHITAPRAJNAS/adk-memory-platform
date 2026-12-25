"""
Trains a PyTorch GRPO (`Group Relative Policy Optimization`) Retrieval Policy Checkpoint
strictly on held-out training conversations (LoCoMo Conversations 0 & 1 by default),
guaranteeing zero data leakage into held-out LoCoMo Conversations 2..9 or LongMemEval-S.

Usage:
  python benchmarks/train_grpo_policy.py --epochs 5 --group-size 6 \
      --out benchmarks/models/grpo_locomo_c0_c1.pt
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
from pathlib import Path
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
    GRPOPolicyNetwork,
    GRPORetrievalController,
    GRPORewardConfig,
    GRPOTrainer,
    GRPOTrainingExample,
    HarmonicDistiller,
    HarmonicQueryDecomposer,
    InMemoryUnifiedAdapter,
    PlatformOntologyRegistrar,
)
from agentic_memory_sdk.governance import PIIScrubber  # noqa: E402
from agentic_memory_sdk.service import Event, types  # noqa: E402
from locomo_ablation import (  # noqa: E402
    CachedOllamaEmbedder,
    NoOpExtractor,
    ensure_dataset,
    iter_sessions,
    load_conversations,
    parse_evidence,
    turn_text,
)


async def build_training_split_examples(
    conv_indices: list[int],
    embedder: CachedOllamaEmbedder,
    top_k: int,
    max_questions_per_conv: int = 0,
) -> list[GRPOTrainingExample]:
    dataset_path = ensure_dataset(REPO_ROOT / "benchmarks" / "data")
    conversations = load_conversations(dataset_path)
    examples: list[GRPOTrainingExample] = []

    for conv_idx in conv_indices:
        sample = conversations[conv_idx]
        sessions = iter_sessions(sample["conversation"])
        tenant = f"grpo_train_c{conv_idx}"
        app = f"{tenant}:conversation"
        user_id = "speaker_pair"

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

        # Pre-batch embed turns, cues, and training questions
        flat_texts = [f"{t['speaker']}: {t['clean']}" for t in turns]
        cue_texts: list[str] = []
        for t in turns:
            _p, cues = HarmonicDistiller.distill(t["clean"])
            cue_texts.extend(c.strip() for c in cues if c.strip())

        qa_raw = [q for q in sample["qa"] if int(q.get("category", 0)) in (1, 2, 3, 4)]
        if max_questions_per_conv > 0:
            qa_raw = qa_raw[:max_questions_per_conv]
        q_texts = [str(q["question"]) for q in qa_raw]
        plans = await asyncio.gather(*(HarmonicQueryDecomposer.decompose(q) for q in q_texts))
        sub_qs = [sq for pl in plans for sq in pl.sub_queries]
        await embedder.embed_many(flat_texts + cue_texts + q_texts + sub_qs)

        store = InMemoryUnifiedAdapter()
        await PlatformOntologyRegistrar(store).register_adk_app(
            AppMemoryManifest(tenant_id=tenant, app_name="conversation")
        )
        svc = CompositeMemoryService(
            registry_adapter=store,
            seed_store_adapter=store,
            graph_adapter=store,
            playbook_adapter=store,
            embedding_adapter=embedder,
            extractor_adapter=NoOpExtractor(),
        )

        for s_idx, s_date, s_turns in sessions:
            evs = [
                Event(
                    author=str(t.get("speaker", "speaker")),
                    content=types.Content(role="user", parts=[types.Part.from_text(text=turn_text(t))]),
                )
                for t in s_turns
                if turn_text(t)
            ]
            if evs:
                await svc.add_events_to_memory(
                    app_name=app,
                    user_id=user_id,
                    events=evs,
                    session_id=f"session_{s_idx}",
                    custom_metadata={"session_date": s_date, "session_idx": s_idx},
                    segment_topically=True,
                )

        ctx = await svc.registry.resolve_context(tenant, "conversation", user_id)
        text_to_dia: dict[tuple[str, str], list[str]] = defaultdict(list)
        for t in turns:
            text_to_dia[(t["speaker"], t["clean"])].append(t["dia_id"])

        ep_to_dias: dict[str, list[str]] = {}
        used: dict[tuple[str, str], int] = defaultdict(int)
        for e in store.episodes:
            if e.tenant_id != tenant or e.metadata.get("is_parent_segment"):
                continue
            key = (e.author, e.content_text)
            ids = text_to_dia.get(key, [])
            if ids:
                did = ids[min(used[key], len(ids) - 1)]
                used[key] += 1
                ep_to_dias[e.episode_id] = [did]

        for qa in qa_raw:
            ev_ids = parse_evidence(qa.get("evidence"))
            gold_ans = str(qa.get("answer", ""))
            if not ev_ids and not gold_ans:
                continue
            examples.append(
                GRPOTrainingExample(
                    query=str(qa["question"]),
                    ctx=ctx,
                    seed_store=store,
                    gold_evidence_ids=ev_ids,
                    gold_answer=gold_ans,
                    episode_to_evidence_map=ep_to_dias,
                    top_k=top_k,
                )
            )
    return examples


async def evaluate_greedy_policy(
    trainer: GRPOTrainer,
    examples: list[GRPOTrainingExample],
) -> dict[str, float]:
    rewards: list[float] = []
    recalls: list[float] = []
    tokens_used: list[int] = []
    steps_used: list[int] = []

    for ex in examples:
        from agentic_memory_sdk.harmonic import IterativePolicyRetriever

        retriever = IterativePolicyRetriever(
            seed_store=ex.seed_store,
            embedder=trainer.embedder,
            max_steps=trainer.max_steps,
            enable_relaxed_frontier=False,
            grpo_controller=trainer.controller,
        )
        eps, trace = await retriever.retrieve(
            ctx=ex.ctx,
            query=ex.query,
            top_k=ex.top_k,
            decompose_query=True,
        )
        pol_steps = sum(1 for s in trace if s.action in ("STOP", "EXPAND", "RE_QUERY"))
        r, ev_rec, _ans_s, _red, est_toks = trainer.compute_trajectory_reward(
            ex, eps, num_steps=max(1, pol_steps)
        )
        rewards.append(r)
        recalls.append(ev_rec)
        tokens_used.append(est_toks)
        steps_used.append(max(1, pol_steps))

    n = max(1, len(examples))
    return {
        "greedy_mean_reward": round(sum(rewards) / n, 4),
        "greedy_evidence_recall": round(sum(recalls) / n, 4),
        "greedy_mean_tokens": round(sum(tokens_used) / n, 1),
        "greedy_mean_policy_steps": round(sum(steps_used) / n, 2),
    }


async def main_async(args: argparse.Namespace) -> None:
    conv_indices = [int(x.strip()) for x in args.train_conversations.split(",") if x.strip()]
    if any(c >= 2 for c in conv_indices) and not args.allow_eval_conversations:
        raise ValueError(
            f"Refusing to train on held-out evaluation conversations {conv_indices} (>= 2)!"
        )

    out_ckpt = Path(args.out)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    cache_path = (
        Path(args.embedding_cache)
        if args.embedding_cache
        else (REPO_ROOT / "benchmarks" / "results" / "shared_nomic_emb_cache.sqlite")
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=10.0)) as http:
        embedder = CachedOllamaEmbedder(
            args.embed_model,
            args.ollama_url,
            cache_path,
            http,
            target_dim=None,
        )
        print(
            f"[1/4] Building strictly disjoint training split from LoCoMo conversation(s) {conv_indices}...",
            flush=True,
        )
        examples = await build_training_split_examples(
            conv_indices,
            embedder=embedder,
            top_k=args.top_k,
            max_questions_per_conv=args.max_questions_per_conv,
        )
        print(f"  Loaded {len(examples)} training queries (disjoint from Conversations 2..9 & LongMemEval).", flush=True)

        net = GRPOPolicyNetwork(hidden_dim=args.hidden_dim, num_heads=4)
        controller = GRPORetrievalController(
            network=net,
            max_frontier_candidates=6,
            target_token_budget=args.target_token_budget,
            multi_expand_prob_ratio=0.72,
            max_expand_per_step=2,
        )
        reward_cfg = GRPORewardConfig(
            evidence_recall_weight=5.0,
            answer_support_weight=2.0,
            evidence_precision_weight=0.15,
            redundancy_penalty=0.20,
            token_budget_penalty=0.35,
            free_token_allowance=750,
            token_penalty_scale=1000,
            step_cost_penalty=0.08,
        )
        trainer = GRPOTrainer(
            controller,
            embedder=embedder,
            reward_config=reward_cfg,
            group_size=args.group_size,
            max_steps=args.max_steps,
            clip_eps=0.20,
            kl_beta=args.kl_beta,
            lr=args.lr,
            inner_epochs=2,
            rollout_temperature=0.75,
            seed=args.seed,
        )

        untrained_eval = await evaluate_greedy_policy(trainer, examples)
        print(f"  Untrained policy on train split: {untrained_eval}", flush=True)

        print("[2/4] Warm-starting reference policy pi_ref via behavior cloning...", flush=True)
        bc_loss = await trainer.warmstart_from_heuristic(examples, epochs=args.warmstart_epochs)
        warm_eval = await evaluate_greedy_policy(trainer, examples)
        print(f"  Warm-started pi_ref (bc_loss={bc_loss:.4f}): {warm_eval}", flush=True)

        print(
            f"[3/4] Running {args.epochs} GRPO epochs (group_size={args.group_size}, max_steps={args.max_steps})...",
            flush=True,
        )
        epoch_history: list[dict[str, Any]] = []
        best_reward = warm_eval["greedy_mean_reward"]
        best_state = {k: v.cpu().clone() for k, v in controller.network.state_dict().items()}

        for ep in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            rollout_metrics = await trainer.train_epoch(examples, batch_size=args.batch_size)
            greedy_metrics = await evaluate_greedy_policy(trainer, examples)
            ep_sec = round(time.perf_counter() - t_ep, 2)
            row = {"epoch": ep, "duration_sec": ep_sec, **rollout_metrics, **greedy_metrics}
            epoch_history.append(row)
            print(f"  Epoch {ep}/{args.epochs} ({ep_sec}s): {row}", flush=True)
            if greedy_metrics["greedy_mean_reward"] >= best_reward:
                best_reward = greedy_metrics["greedy_mean_reward"]
                best_state = {k: v.cpu().clone() for k, v in controller.network.state_dict().items()}

        controller.network.load_state_dict(best_state)
        final_eval = await evaluate_greedy_policy(trainer, examples)

    meta = {
        "train_conversations": conv_indices,
        "num_train_queries": len(examples),
        "embed_model": args.embed_model,
        "group_size": args.group_size,
        "epochs": args.epochs,
        "kl_beta": args.kl_beta,
        "lr": args.lr,
        "target_token_budget": args.target_token_budget,
        "untrained_eval": untrained_eval,
        "warmstart_ref_eval": warm_eval,
        "final_grpo_eval": final_eval,
        "epoch_history": epoch_history,
        "total_train_sec": round(time.perf_counter() - t0, 2),
    }
    controller.save_checkpoint(out_ckpt, extra_metadata=meta)
    ckpt_sha = hashlib.sha256(out_ckpt.read_bytes()).hexdigest()
    meta["checkpoint_sha256"] = ckpt_sha
    metrics_path = out_ckpt.with_name(f"{out_ckpt.stem}_metrics.json")
    metrics_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[4/4] Saved GRPO checkpoint to {out_ckpt} (SHA-256 {ckpt_sha[:16]}...)", flush=True)
    print(f"      Final greedy policy metrics: {final_eval}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-conversations", default="0,1")
    parser.add_argument("--allow-eval-conversations", action="store_true")
    parser.add_argument("--max-questions-per-conv", type=int, default=0)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--embedding-cache", default="")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--target-token-budget", type=int, default=1100)
    parser.add_argument("--warmstart-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "benchmarks" / "models" / "grpo_locomo_c0_c1.pt"),
    )
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
