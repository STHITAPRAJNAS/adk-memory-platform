"""
Group Relative Policy Optimization (GRPO) Retrieval Policy Network & Trainer.

Implements a PyTorch multi-step iterative memory retrieval controller (`GRPOPolicyNetwork`,
`GRPORetrievalController`, and `GRPOTrainer`) over the discrete frontier action space:
  - Action 0: `STOP` — emit current Working Set (W).
  - Action 1: `RE_QUERY` — execute a targeted follow-up retrieval probe for an unresolved
              relative/pointer entity or uncovered multi-hop question clause.
  - Actions 2..M+1: `EXPAND(f_j)` — expand specific cue-linked or turn-adjacent candidate
              episodes from Frontier (F) into Working Set (W).

Mathematical Formulation (DeepSeekMath / Group Relative Policy Optimization):
  For each training query q, sample a group of G trajectories {tau_1, ..., tau_G} ~ pi_{theta_old}:
    1. Scalar trajectory reward:
         R(tau_i) = w_ev * EvidenceRecall(tau_i)
                  + w_ans * AnswerSupportRecall(tau_i)
                  + w_prec * EvidencePrecision(tau_i)
                  - alpha_red * Redundancy(tau_i)
                  - beta_tok * max(0, (PromptTokens(tau_i) - B_free) / B_scale)
                  - gamma_step * |tau_i|
    2. Group-relative normalized advantage (critic-free):
         A_hat_i = (R(tau_i) - mean(R_{1..G})) / (std(R_{1..G}) + 1e-6)
    3. Clipped surrogate GRPO loss with exact categorical KL penalty against frozen pi_ref:
         r_{i,t}(theta) = exp(log pi_theta(a_{i,t} | s_{i,t}) - log pi_{theta_old}(a_{i,t} | s_{i,t}))
         L_GRPO(theta) = -(1/G) * sum_{i=1}^G (1/|tau_i|) * sum_{t=1}^{|tau_i|} [
             min(r_{i,t}(theta) * A_hat_i, clip(r_{i,t}(theta), 1 - eps, 1 + eps) * A_hat_i)
             - beta_kl * D_KL(pi_theta(. | s_{i,t}) || pi_ref(. | s_{i,t}))
         ]
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .harmonic import (
    HarmonicDistiller,
    HarmonicFrontierExpander,
    HarmonicQueryDecomposer,
    HarmonicWeightedRRF,
    IterativePolicyRetriever,
)
from .models import (
    DecomposedQueryPlan,
    EpisodicRecord,
    HarmonicQueryMode,
    PlatformTenantContext,
    PolicyRetrievalDecision,
)
from .ports import EmbeddingAdapter, EpisodicAndSeedStoreAdapter

PROJ_DIM: int = 64
SCALAR_FEATURE_DIM: int = 17
CANDIDATE_INPUT_DIM: int = (PROJ_DIM * 5) + SCALAR_FEATURE_DIM  # 337


@dataclass
class GRPORewardConfig:
    """Reward weights governing accuracy vs. token-budget efficiency during GRPO training."""

    evidence_recall_weight: float = 5.0
    answer_support_weight: float = 2.0
    evidence_precision_weight: float = 0.15
    redundancy_penalty: float = 0.20
    token_budget_penalty: float = 0.35
    free_token_allowance: int = 750
    token_penalty_scale: int = 1000
    step_cost_penalty: float = 0.08


@dataclass
class GRPOTrainingExample:
    """Single supervised-free RL query specification scored purely by trajectory outcome reward."""

    query: str
    ctx: PlatformTenantContext
    seed_store: EpisodicAndSeedStoreAdapter
    gold_evidence_ids: list[str] = field(default_factory=list)
    gold_answer: str = ""
    episode_to_evidence_map: dict[str, list[str]] = field(default_factory=dict)
    query_mode: HarmonicQueryMode = HarmonicQueryMode.BOTH
    top_k: int = 8
    _cached_init: tuple[list[EpisodicRecord], dict[str, EpisodicRecord]] | None = field(
        default=None, repr=False
    )


@dataclass
class GRPOTrajectoryStepRecord:
    """Recorded state-action transition for exact importance-ratio & KL computation."""

    features: torch.Tensor  # shape: (num_candidates, CANDIDATE_INPUT_DIM)
    valid_mask: torch.Tensor  # shape: (num_candidates,) bool
    action_idx: int
    old_log_prob: float
    action_name: str


@dataclass
class GRPOTrajectory:
    """Complete sampled retrieval trajectory tau_i and its terminal reward breakdown."""

    steps: list[GRPOTrajectoryStepRecord]
    final_working_set: list[EpisodicRecord]
    reward: float
    evidence_recall: float
    answer_support: float
    redundancy: float
    estimated_tokens: int


def _deterministic_orthogonal_projection(vec: Sequence[float], out_dim: int = PROJ_DIM) -> torch.Tensor:
    """
    Dimension-agnostic signed CountSketch / Achlioptas projection mapping any embedding
    dimension D in [16, 4096] onto L2-normalized R^{out_dim} deterministically.
    Allows a single trained GRPO policy to operate across 768-d, 1024-d, or 1536-d embedders.
    """
    out = torch.zeros(out_dim, dtype=torch.float32)
    if not vec:
        return out
    t_vec = torch.tensor(list(vec), dtype=torch.float32)
    d_in = t_vec.numel()
    if d_in == out_dim:
        norm = float(torch.linalg.vector_norm(t_vec).item())
        return t_vec / norm if norm > 1e-8 else out
    idx = torch.arange(d_in, dtype=torch.long)
    buckets = (idx * 2654435761) % out_dim
    signs = torch.where(((idx * 11400714819323198485) & 1) == 0, 1.0, -1.0).to(torch.float32)
    out.scatter_add_(0, buckets, t_vec * signs)
    norm = float(torch.linalg.vector_norm(out).item())
    return out / norm if norm > 1e-8 else out


def _content_tokens(text: str) -> set[str]:
    return {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9_\-]{3,}", text)
        if w.lower() not in HarmonicDistiller._STOPWORDS
    }


def _estimate_episode_tokens(ep: EpisodicRecord) -> int:
    return max(8, len(ep.content_text) // 4)


class GRPOPolicyNetwork(nn.Module):
    """
    Residual MLP + Multi-Head Candidate Self-Attention Policy Network pi_theta(a | s).

    Scores a variable-sized set of candidate actions {STOP, RE_QUERY, EXPAND(f_1), ..., EXPAND(f_M)}
    jointly via cross-candidate self-attention so `STOP` directly weighs marginal frontier gains
    against current working-set coverage and token budget pressure.
    """

    def __init__(
        self,
        input_dim: int = CANDIDATE_INPUT_DIM,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.candidate_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.post_attn_norm = nn.LayerNorm(hidden_dim)
        self.logit_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        candidate_features: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            candidate_features: `(A, input_dim)` or `(B, A, input_dim)` float32 tensor.
            valid_mask: `(A,)` or `(B, A)` boolean tensor (`True` = valid action).
        Returns:
            Masked action logits of shape `(A,)` or `(B, A)`.
        """
        unbatched = candidate_features.dim() == 2
        x = candidate_features.unsqueeze(0) if unbatched else candidate_features
        mask = (
            valid_mask.unsqueeze(0)
            if (valid_mask is not None and valid_mask.dim() == 1)
            else valid_mask
        )

        h = self.in_proj(x)
        h = F.silu(h + self.res_block(h))

        key_padding_mask = (~mask) if mask is not None else None
        attn_out, _ = self.candidate_attn(
            h, h, h, key_padding_mask=key_padding_mask, need_weights=False
        )
        h = self.post_attn_norm(h + attn_out)
        logits = self.logit_head(h).squeeze(-1)

        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits.squeeze(0) if unbatched else logits


class GRPORetrievalController:
    """
    Runtime & Rollout Controller encoding `(query, working_set, frontier, step)` into
    `GRPOPolicyNetwork` tensors and executing deterministic or stochastic policy decisions.
    """

    def __init__(
        self,
        network: GRPOPolicyNetwork | None = None,
        *,
        max_frontier_candidates: int = 12,
        target_token_budget: int = 1200,
        multi_expand_prob_ratio: float = 0.65,
        max_expand_per_step: int = 3,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.network = (network or GRPOPolicyNetwork()).to(self.device)
        self.max_frontier_candidates = max_frontier_candidates
        self.target_token_budget = max(200, target_token_budget)
        self.multi_expand_prob_ratio = multi_expand_prob_ratio
        self.max_expand_per_step = max_expand_per_step

    @classmethod
    def synthesize_requery_candidate(
        cls,
        *,
        user_question: str,
        working_set: Sequence[EpisodicRecord],
        frontier: dict[str, EpisodicRecord],
        queried_history: set[str],
    ) -> tuple[str, str]:
        """
        Determines whether a valid `RE_QUERY` action exists at the current state and returns
        `(candidate_query, pointer_target_entity)`. Returns `("", "")` if no novel query exists.
        """
        # 1. Unresolved relative / pointer reference in Working Set
        for ep in working_set:
            for pat in IterativePolicyRetriever._POINTER_PATTERNS:
                for m in pat.finditer(ep.content_text):
                    gd = m.groupdict()
                    target = (gd.get("target") or "").strip().rstrip(".,;:")
                    if not target:
                        continue
                    aspect = (gd.get("aspect") or "").strip()
                    if not aspect:
                        tgt_low = {w.lower() for w in target.split()}
                        aspect = " ".join(
                            [
                                w
                                for w in HarmonicDistiller._meaningful_words(user_question)
                                if w.lower() not in tgt_low
                            ][:4]
                        )
                    aspect_words = [
                        w.lower()
                        for w in HarmonicDistiller._meaningful_words(aspect)
                        if len(w) >= 3
                    ]
                    answered = any(
                        w_ep.episode_id != ep.episode_id
                        and target.lower() in w_ep.content_text.lower()
                        and (
                            not aspect_words
                            or any(aw in w_ep.content_text.lower() for aw in aspect_words)
                        )
                        for w_ep in working_set
                    )
                    if answered:
                        continue
                    cand_q = f"{target} {aspect}".strip()
                    norm_q = " ".join(cand_q.lower().split())
                    if norm_q and norm_q not in queried_history:
                        return cand_q, target
                    return "", target

        # 2. Uncovered question concepts or decomposed sub-queries not yet queried
        q_tokens = _content_tokens(user_question)
        w_text = " ".join(
            f"{ep.primary_abstraction} {' '.join(ep.cue_anchors)} {ep.content_text}"
            for ep in working_set
        )
        w_tokens = _content_tokens(w_text)
        missing = sorted(q_tokens - w_tokens)
        if len(missing) >= 2:
            # Prefer named entities from user_question paired with missing tokens
            q_ents = HarmonicDistiller._extract_candidate_entities(user_question)
            lead_ent = q_ents[0] if q_ents else ""
            focused = f"{lead_ent} {' '.join(missing[:3])}".strip() if lead_ent else " ".join(missing[:4])
            norm_f = " ".join(focused.lower().split())
            if norm_f and norm_f not in queried_history:
                return focused, ""
        return "", ""

    async def encode_step(
        self,
        *,
        user_question: str,
        working_set: Sequence[EpisodicRecord],
        frontier: dict[str, EpisodicRecord],
        step: int,
        max_steps: int,
        queried_history: set[str],
        embedder: EmbeddingAdapter,
        emb_cache: dict[str, list[float]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        """
        Builds `(candidate_features, valid_mask, action_meta)` for the current state:
          - index 0: `STOP`
          - index 1: `RE_QUERY` (masked out if no novel follow-up query exists)
          - indices 2..M+1: top-M ranked `EXPAND` candidates from `frontier`
        """
        local_cache = emb_cache if emb_cache is not None else {}

        async def _get_vec(text: str, existing: list[float] | None = None) -> list[float]:
            if existing:
                return existing
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
            if key not in local_cache:
                local_cache[key] = await embedder.embed(text)
            return local_cache[key]

        q_vec_raw = await _get_vec(user_question)
        q_proj = _deterministic_orthogonal_projection(q_vec_raw)

        q_tokens = _content_tokens(user_question)
        w_token_sets: list[set[str]] = []
        w_projs: list[torch.Tensor] = []
        w_total_tokens = 0
        for ep in working_set:
            blob = f"{ep.primary_abstraction} {' '.join(ep.cue_anchors)} {ep.content_text}"
            w_token_sets.append(_content_tokens(blob))
            ep_vec = await _get_vec(ep.primary_abstraction or ep.content_text[:240], ep.embedding)
            w_projs.append(_deterministic_orthogonal_projection(ep_vec))
            w_total_tokens += _estimate_episode_tokens(ep)

        w_tokens_union = set().union(*w_token_sets) if w_token_sets else set()
        missing_q_tokens = q_tokens - w_tokens_union

        if w_projs:
            w_stack = torch.stack(w_projs, dim=0)  # (|W|, 64)
            w_mean = F.normalize(w_stack.mean(dim=0), dim=0)
            q_w_sims = torch.mv(w_stack, q_proj)
            max_qw_sim = float(q_w_sims.max().item())
            mean_qw_sim = float(q_w_sims.mean().item())
        else:
            w_stack = torch.zeros((0, PROJ_DIM), dtype=torch.float32)
            w_mean = torch.zeros(PROJ_DIM, dtype=torch.float32)
            max_qw_sim = 0.0
            mean_qw_sim = 0.0

        requery_text, pointer_target = self.synthesize_requery_candidate(
            user_question=user_question,
            working_set=working_set,
            frontier=frontier,
            queried_history=queried_history,
        )
        has_pointer = 1.0 if pointer_target else 0.0

        # Pre-rank frontier candidates by lexical + cue relevance up to `max_frontier_candidates`
        ranked_f_items: list[tuple[float, str, EpisodicRecord, set[str]]] = []
        for fid, f_ep in frontier.items():
            f_blob = f"{f_ep.primary_abstraction} {' '.join(f_ep.cue_anchors)} {f_ep.content_text}"
            f_toks = _content_tokens(f_blob)
            miss_hits = len(missing_q_tokens & f_toks)
            q_hits = len(q_tokens & f_toks)
            ptr_hit = (
                1.0
                if (pointer_target and pointer_target.lower() in f_ep.content_text.lower())
                else 0.0
            )
            pre_score = (ptr_hit * 6.0) + (miss_hits * 3.0) + (q_hits * 1.0) + float(f_ep.score or 0.0)
            ranked_f_items.append((pre_score, fid, f_ep, f_toks))
        ranked_f_items.sort(key=lambda item: item[0], reverse=True)
        selected_frontier = ranked_f_items[: self.max_frontier_candidates]

        step_ratio = float(step) / float(max(1, max_steps))
        w_size_ratio = min(1.0, len(working_set) / 12.0)
        w_budget_ratio = min(1.5, float(w_total_tokens) / float(self.target_token_budget))
        q_cov_ratio = len(q_tokens & w_tokens_union) / float(max(1, len(q_tokens)))
        f_avail_ratio = min(1.0, len(frontier) / 10.0)

        rows: list[torch.Tensor] = []
        valid_flags: list[bool] = []
        action_meta: list[dict[str, Any]] = []

        def _make_row(
            cand_proj: torch.Tensor,
            action_onehot: tuple[float, float, float],
            cand_tokens: set[str],
            ptr_resolves: float,
            cand_tok_cost: float,
        ) -> torch.Tensor:
            cos_qa = float(torch.dot(q_proj, cand_proj).item())
            cos_wa_max = (
                float(torch.mv(w_stack, cand_proj).max().item())
                if w_stack.size(0) > 0
                else 0.0
            )
            miss_gain = len(missing_q_tokens & cand_tokens) / float(max(1, len(q_tokens)))
            novel_ratio = len(cand_tokens - w_tokens_union) / float(max(1, len(cand_tokens)))
            scalars = torch.tensor(
                [
                    action_onehot[0],
                    action_onehot[1],
                    action_onehot[2],
                    step_ratio,
                    w_size_ratio,
                    w_budget_ratio,
                    q_cov_ratio,
                    max_qw_sim,
                    mean_qw_sim,
                    has_pointer,
                    f_avail_ratio,
                    cos_qa,
                    cos_wa_max,
                    miss_gain,
                    novel_ratio,
                    ptr_resolves,
                    min(1.5, cand_tok_cost / 400.0),
                ],
                dtype=torch.float32,
            )
            return torch.cat(
                [q_proj, w_mean, cand_proj, q_proj * cand_proj, w_mean * cand_proj, scalars],
                dim=0,
            )

        # Action 0: STOP
        rows.append(
            _make_row(
                cand_proj=w_mean,
                action_onehot=(1.0, 0.0, 0.0),
                cand_tokens=set(),
                ptr_resolves=0.0,
                cand_tok_cost=0.0,
            )
        )
        valid_flags.append(True)
        action_meta.append({"action": "STOP"})

        # Action 1: RE_QUERY
        if requery_text:
            rq_vec = await _get_vec(requery_text)
            rq_proj = _deterministic_orthogonal_projection(rq_vec)
            rq_toks = _content_tokens(requery_text)
            rows.append(
                _make_row(
                    cand_proj=rq_proj,
                    action_onehot=(0.0, 1.0, 0.0),
                    cand_tokens=rq_toks,
                    ptr_resolves=1.0 if pointer_target else 0.0,
                    cand_tok_cost=float(self.target_token_budget * 0.25),
                )
            )
            valid_flags.append(True)
            action_meta.append({"action": "RE_QUERY", "new_query": requery_text})
        else:
            rows.append(
                _make_row(
                    cand_proj=torch.zeros(PROJ_DIM, dtype=torch.float32),
                    action_onehot=(0.0, 1.0, 0.0),
                    cand_tokens=set(),
                    ptr_resolves=0.0,
                    cand_tok_cost=0.0,
                )
            )
            valid_flags.append(False)
            action_meta.append({"action": "RE_QUERY", "new_query": ""})

        # Actions 2..M+1: EXPAND(f_j)
        for _sc, fid, f_ep, f_toks in selected_frontier:
            f_vec = await _get_vec(f_ep.primary_abstraction or f_ep.content_text[:240], f_ep.embedding)
            f_proj = _deterministic_orthogonal_projection(f_vec)
            ptr_res = (
                1.0
                if (pointer_target and pointer_target.lower() in f_ep.content_text.lower())
                else 0.0
            )
            rows.append(
                _make_row(
                    cand_proj=f_proj,
                    action_onehot=(0.0, 0.0, 1.0),
                    cand_tokens=f_toks,
                    ptr_resolves=ptr_res,
                    cand_tok_cost=float(_estimate_episode_tokens(f_ep)),
                )
            )
            valid_flags.append(True)
            action_meta.append({"action": "EXPAND", "frontier_id": fid})

        feat_tensor = torch.stack(rows, dim=0).to(self.device)
        mask_tensor = torch.tensor(valid_flags, dtype=torch.bool, device=self.device)
        return feat_tensor, mask_tensor, action_meta

    async def decide(
        self,
        *,
        user_question: str,
        working_set: Sequence[EpisodicRecord],
        frontier: dict[str, EpisodicRecord],
        step: int,
        max_steps: int,
        queried_history: set[str],
        embedder: EmbeddingAdapter,
        emb_cache: dict[str, list[float]] | None = None,
    ) -> PolicyRetrievalDecision:
        """Greedy/deterministic inference forward pass returning `PolicyRetrievalDecision`."""
        self.network.eval()
        feats, mask, meta = await self.encode_step(
            user_question=user_question,
            working_set=working_set,
            frontier=frontier,
            step=step,
            max_steps=max_steps,
            queried_history=queried_history,
            embedder=embedder,
            emb_cache=emb_cache,
        )
        with torch.no_grad():
            logits = self.network(feats, mask)
            probs = torch.softmax(logits, dim=-1)
            best_idx = int(torch.argmax(probs).item())
            best_prob = float(probs[best_idx].item())

        chosen = meta[best_idx]
        if chosen["action"] == "STOP":
            return PolicyRetrievalDecision(
                action="STOP",
                confidence=round(best_prob, 4),
                reason=f"GRPO policy selected STOP (p={best_prob:.3f}) under coverage/budget tradeoff",
            )
        if chosen["action"] == "RE_QUERY":
            return PolicyRetrievalDecision(
                action="RE_QUERY",
                new_query=str(chosen["new_query"]),
                confidence=round(best_prob, 4),
                reason=f"GRPO policy selected RE_QUERY '{chosen['new_query']}' (p={best_prob:.3f})",
            )

        # EXPAND: include primary selected frontier candidate + high-probability sibling frontier nodes
        expand_indices = [
            idx
            for idx in range(2, len(meta))
            if bool(mask[idx].item())
            and float(probs[idx].item()) >= (best_prob * self.multi_expand_prob_ratio)
        ]
        expand_indices.sort(key=lambda idx: float(probs[idx].item()), reverse=True)
        chosen_fids = [
            str(meta[idx]["frontier_id"])
            for idx in expand_indices[: self.max_expand_per_step]
        ]
        if not chosen_fids:
            chosen_fids = [str(chosen["frontier_id"])]
        return PolicyRetrievalDecision(
            action="EXPAND",
            frontier_ids=chosen_fids,
            confidence=round(best_prob, 4),
            reason=f"GRPO policy selected EXPAND on {len(chosen_fids)} frontier node(s) (p_top={best_prob:.3f})",
        )

    def save_checkpoint(self, path: str | Path, extra_metadata: dict[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": "grpo_retrieval_policy_v1",
            "input_dim": self.network.input_dim,
            "hidden_dim": self.network.hidden_dim,
            "num_heads": self.network.num_heads,
            "max_frontier_candidates": self.max_frontier_candidates,
            "target_token_budget": self.target_token_budget,
            "multi_expand_prob_ratio": self.multi_expand_prob_ratio,
            "max_expand_per_step": self.max_expand_per_step,
            "state_dict": self.network.state_dict(),
            "metadata": dict(extra_metadata or {}),
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str = "cpu") -> "GRPORetrievalController":
        ckpt_path = Path(path)
        payload = torch.load(ckpt_path, map_location=device, weights_only=True)
        net = GRPOPolicyNetwork(
            input_dim=int(payload.get("input_dim", CANDIDATE_INPUT_DIM)),
            hidden_dim=int(payload.get("hidden_dim", 128)),
            num_heads=int(payload.get("num_heads", 4)),
        )
        net.load_state_dict(payload["state_dict"])
        net.eval()
        return cls(
            network=net,
            max_frontier_candidates=int(payload.get("max_frontier_candidates", 12)),
            target_token_budget=int(payload.get("target_token_budget", 1200)),
            multi_expand_prob_ratio=float(payload.get("multi_expand_prob_ratio", 0.65)),
            max_expand_per_step=int(payload.get("max_expand_per_step", 3)),
            device=device,
        )


class GRPOTrainer:
    """
    Group Relative Policy Optimization (GRPO) Trainer for Multi-Step Memory Retrieval.

    Trains `GRPOPolicyNetwork` directly from sampled retrieval rollouts `{tau_1, ..., tau_G}`
    using group-normalized trajectory rewards, PPO/GRPO ratio clipping, and exact categorical
    KL regularization against a frozen reference policy `pi_ref`.
    """

    def __init__(
        self,
        controller: GRPORetrievalController,
        *,
        embedder: EmbeddingAdapter,
        reward_config: GRPORewardConfig | None = None,
        group_size: int = 6,
        max_steps: int = 3,
        clip_eps: float = 0.20,
        kl_beta: float = 0.04,
        entropy_bonus: float = 0.01,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        inner_epochs: int = 4,
        rollout_temperature: float = 1.0,
        max_grad_norm: float = 1.0,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.controller = controller
        self.embedder = embedder
        self.reward_config = reward_config or GRPORewardConfig()
        self.group_size = max(2, group_size)
        self.max_steps = max(1, max_steps)
        self.clip_eps = clip_eps
        self.kl_beta = kl_beta
        self.entropy_bonus = entropy_bonus
        self.inner_epochs = max(1, inner_epochs)
        self.rollout_temperature = max(0.1, rollout_temperature)
        self.max_grad_norm = max_grad_norm

        self.ref_network = copy.deepcopy(self.controller.network).to(self.controller.device)
        self.ref_network.eval()
        for p in self.ref_network.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            self.controller.network.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self._emb_cache: dict[str, list[float]] = {}

    def freeze_current_as_reference(self) -> None:
        """Snapshots the current `controller.network` weights into the frozen reference policy `pi_ref`."""
        self.ref_network = copy.deepcopy(self.controller.network).to(self.controller.device)
        self.ref_network.eval()
        for p in self.ref_network.parameters():
            p.requires_grad_(False)

    async def _get_initial_state(
        self, ex: GRPOTrainingExample
    ) -> tuple[list[EpisodicRecord], dict[str, EpisodicRecord]]:
        if ex._cached_init is not None:
            init_w, init_f = ex._cached_init
            return [e.model_copy() for e in init_w], {k: v.model_copy() for k, v in init_f.items()}
        expander = HarmonicFrontierExpander(
            seed_store=ex.seed_store,
            embedder=self.embedder,
            enable_relaxed_frontier=False,
        )
        plan: DecomposedQueryPlan = await HarmonicQueryDecomposer.decompose(ex.query)
        if plan.is_compound or len(plan.sub_queries) > 1 or plan.exact_phrases:
            init_w = await HarmonicWeightedRRF.retrieve_multi_query(
                ctx=ex.ctx,
                seed_store=ex.seed_store,
                embedder=self.embedder,
                plan=plan,
                query_mode=ex.query_mode,
                limit=ex.top_k,
            )
        else:
            init_w = await HarmonicWeightedRRF.retrieve_episodes(
                ctx=ex.ctx,
                seed_store=ex.seed_store,
                embedder=self.embedder,
                query_text=ex.query,
                query_mode=ex.query_mode,
                limit=ex.top_k,
            )
        init_f = await expander.build_frontier(ex.ctx, {}, init_w)
        ex._cached_init = (init_w, init_f)
        return [e.model_copy() for e in init_w], {k: v.model_copy() for k, v in init_f.items()}

    async def warmstart_from_heuristic(
        self,
        examples: Sequence[GRPOTrainingExample],
        *,
        epochs: int = 3,
    ) -> float:
        """
        Optional behavior-cloning warm-start so `pi_ref` begins as a competent heuristic policy
        before GRPO reinforcement learning optimizes directly for end-to-end recall/token reward.
        Automatically snapshots the warm-started network as `pi_ref`.
        """
        if not examples or epochs <= 0:
            return 0.0
        demo_pairs: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        for ex in examples:
            expander = HarmonicFrontierExpander(
                seed_store=ex.seed_store,
                embedder=self.embedder,
                enable_relaxed_frontier=False,
            )
            working_set, frontier = await self._get_initial_state(ex)
            for ep in working_set:
                expander.visited_episode_ids.add(ep.episode_id)
            queried = {" ".join(ex.query.strip().lower().split())}

            for st in range(1, self.max_steps + 1):
                feats, mask, meta = await self.controller.encode_step(
                    user_question=ex.query,
                    working_set=working_set,
                    frontier=frontier,
                    step=st,
                    max_steps=self.max_steps,
                    queried_history=queried,
                    embedder=self.embedder,
                    emb_cache=self._emb_cache,
                )
                heur = IterativePolicyRetriever._decide_heuristic(
                    user_question=ex.query,
                    working_set=working_set,
                    frontier=frontier,
                    queried_history=queried,
                )
                target_idx = 0
                if heur.action == "RE_QUERY" and bool(mask[1].item()):
                    target_idx = 1
                elif heur.action == "EXPAND" and heur.frontier_ids:
                    first_fid = heur.frontier_ids[0]
                    for m_i in range(2, len(meta)):
                        if meta[m_i].get("frontier_id") == first_fid and bool(mask[m_i].item()):
                            target_idx = m_i
                            break
                demo_pairs.append((feats.detach(), mask.detach(), target_idx))
                if target_idx == 0:
                    break
                if target_idx == 1:
                    nq = str(meta[1]["new_query"])
                    queried.add(" ".join(nq.lower().split()))
                    new_eps = await HarmonicWeightedRRF.retrieve_episodes(
                        ctx=ex.ctx,
                        seed_store=ex.seed_store,
                        embedder=self.embedder,
                        query_text=nq,
                        query_mode=ex.query_mode,
                        limit=ex.top_k,
                    )
                    have = {e.episode_id for e in working_set}
                    novel = [ne for ne in new_eps if ne.episode_id not in have]
                    working_set.extend(novel)
                    for ne in new_eps:
                        frontier.pop(ne.episode_id, None)
                    if novel:
                        frontier = await expander.build_frontier(ex.ctx, frontier, novel)
                else:
                    fid = str(meta[target_idx]["frontier_id"])
                    mem = frontier.pop(fid, None)
                    if mem is not None:
                        working_set.append(mem)
                        frontier = await expander.build_frontier(ex.ctx, frontier, [mem])

        if not demo_pairs:
            return 0.0

        self.controller.network.train()
        last_loss = 0.0
        warm_opt = torch.optim.AdamW(self.controller.network.parameters(), lr=3e-3, weight_decay=1e-4)
        mb_size = 32
        for _ in range(epochs):
            epoch_losses: list[float] = []
            for start in range(0, len(demo_pairs), mb_size):
                chunk = demo_pairs[start : start + mb_size]
                warm_opt.zero_grad()
                losses = []
                for feats, mask, tgt in chunk:
                    logits = self.controller.network(feats, mask)
                    losses.append(
                        F.cross_entropy(
                            logits.unsqueeze(0),
                            torch.tensor([tgt], dtype=torch.long, device=self.controller.device),
                        )
                    )
                loss = torch.stack(losses).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(self.controller.network.parameters(), self.max_grad_norm)
                warm_opt.step()
                epoch_losses.append(float(loss.item()))
            last_loss = sum(epoch_losses) / max(1, len(epoch_losses))

        self.freeze_current_as_reference()
        return last_loss

    def compute_trajectory_reward(
        self,
        example: GRPOTrainingExample,
        working_set: Sequence[EpisodicRecord],
        num_steps: int,
    ) -> tuple[float, float, float, float, int]:
        """
        Computes `(total_reward, evidence_recall, answer_support, redundancy, estimated_tokens)`
        for a completed trajectory's final `working_set`.
        """
        cfg = self.reward_config
        retrieved_ev_ids: set[str] = set()
        for ep in working_set:
            if ep.episode_id in example.episode_to_evidence_map:
                retrieved_ev_ids.update(example.episode_to_evidence_map[ep.episode_id])
            else:
                retrieved_ev_ids.add(ep.episode_id)
            for cid in ep.metadata.get("child_episode_ids") or []:
                if cid in example.episode_to_evidence_map:
                    retrieved_ev_ids.update(example.episode_to_evidence_map[cid])
                else:
                    retrieved_ev_ids.add(str(cid))
            for sid in ep.metadata.get("source_episode_ids") or []:
                if sid in example.episode_to_evidence_map:
                    retrieved_ev_ids.update(example.episode_to_evidence_map[sid])
                else:
                    retrieved_ev_ids.add(str(sid))

        gold_ev = {e for e in example.gold_evidence_ids if e}
        if gold_ev:
            ev_hits = len(gold_ev & retrieved_ev_ids)
            ev_recall = ev_hits / float(len(gold_ev))
            ev_precision = ev_hits / float(max(1, len(working_set)))
        else:
            ev_recall = 0.0
            ev_precision = 0.0

        combined_text = " ".join(ep.content_text for ep in working_set)
        w_toks = _content_tokens(combined_text)
        ans_toks = _content_tokens(example.gold_answer)
        if ans_toks:
            ans_support = len(ans_toks & w_toks) / float(len(ans_toks))
        elif not gold_ev:
            q_toks = _content_tokens(example.query)
            ans_support = len(q_toks & w_toks) / float(max(1, len(q_toks)))
        else:
            ans_support = ev_recall

        # Pairwise lexical Jaccard redundancy across retrieved episodes
        ep_sets = [_content_tokens(ep.content_text) for ep in working_set if ep.content_text.strip()]
        if len(ep_sets) >= 2:
            pair_overlaps: list[float] = []
            for i in range(len(ep_sets)):
                for j in range(i + 1, len(ep_sets)):
                    union_len = len(ep_sets[i] | ep_sets[j])
                    if union_len > 0:
                        pair_overlaps.append(len(ep_sets[i] & ep_sets[j]) / float(union_len))
            redundancy = sum(pair_overlaps) / float(max(1, len(pair_overlaps)))
        else:
            redundancy = 0.0

        est_tokens = sum(_estimate_episode_tokens(ep) for ep in working_set)
        excess_ratio = max(
            0.0,
            float(est_tokens - cfg.free_token_allowance) / float(max(100, cfg.token_penalty_scale)),
        )

        effective_ev_w = cfg.evidence_recall_weight if gold_ev else 0.0
        effective_ans_w = (
            cfg.answer_support_weight
            if gold_ev
            else (cfg.evidence_recall_weight + cfg.answer_support_weight)
        )

        reward = (
            (effective_ev_w * ev_recall)
            + (effective_ans_w * ans_support)
            + (cfg.evidence_precision_weight * ev_precision)
            - (cfg.redundancy_penalty * redundancy)
            - (cfg.token_budget_penalty * excess_ratio)
            - (cfg.step_cost_penalty * float(num_steps))
        )
        return reward, ev_recall, ans_support, redundancy, est_tokens

    async def sample_trajectory(
        self,
        example: GRPOTrainingExample,
        *,
        initial_working_set: Sequence[EpisodicRecord],
        initial_frontier: dict[str, EpisodicRecord],
    ) -> GRPOTrajectory:
        """Samples a single stochastic rollout tau_i ~ pi_{theta_old}(. | example.query)."""
        self.controller.network.eval()
        expander = HarmonicFrontierExpander(
            seed_store=example.seed_store,
            embedder=self.embedder,
            enable_relaxed_frontier=False,
        )
        working_set = [ep.model_copy() for ep in initial_working_set]
        frontier = {k: v.model_copy() for k, v in initial_frontier.items()}
        for ep in working_set:
            expander.visited_episode_ids.add(ep.episode_id)
        queried = {" ".join(example.query.strip().lower().split())}
        steps_recorded: list[GRPOTrajectoryStepRecord] = []

        for step_idx in range(1, self.max_steps + 1):
            feats, mask, meta = await self.controller.encode_step(
                user_question=example.query,
                working_set=working_set,
                frontier=frontier,
                step=step_idx,
                max_steps=self.max_steps,
                queried_history=queried,
                embedder=self.embedder,
                emb_cache=self._emb_cache,
            )
            with torch.no_grad():
                logits = self.controller.network(feats, mask) / self.rollout_temperature
                logits = logits.masked_fill(~mask, -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                sampled_action = int(dist.sample().item())
                old_lp = float(dist.log_prob(torch.tensor(sampled_action, device=logits.device)).item())

            chosen_meta = meta[sampled_action]
            steps_recorded.append(
                GRPOTrajectoryStepRecord(
                    features=feats.detach(),
                    valid_mask=mask.detach(),
                    action_idx=sampled_action,
                    old_log_prob=old_lp,
                    action_name=str(chosen_meta["action"]),
                )
            )

            if chosen_meta["action"] == "STOP":
                break
            if chosen_meta["action"] == "RE_QUERY":
                nq = str(chosen_meta["new_query"]).strip()
                if not nq:
                    break
                queried.add(" ".join(nq.lower().split()))
                new_entries = await HarmonicWeightedRRF.retrieve_episodes(
                    ctx=example.ctx,
                    seed_store=example.seed_store,
                    embedder=self.embedder,
                    query_text=nq,
                    query_mode=example.query_mode,
                    limit=example.top_k,
                )
                existing_ids = {e.episode_id for e in working_set}
                novel = [ne for ne in new_entries if ne.episode_id not in existing_ids]
                working_set.extend(novel)
                for ne in new_entries:
                    frontier.pop(ne.episode_id, None)
                if novel:
                    frontier = await expander.build_frontier(example.ctx, frontier, novel)
                continue

            # EXPAND(f_j)
            fid = str(chosen_meta["frontier_id"])
            mem = frontier.pop(fid, None)
            if mem is None:
                break
            if mem.episode_id not in {e.episode_id for e in working_set}:
                working_set.append(mem)
                frontier = await expander.build_frontier(example.ctx, frontier, [mem])

        reward, ev_rec, ans_sup, red, est_toks = self.compute_trajectory_reward(
            example, working_set, num_steps=len(steps_recorded)
        )
        return GRPOTrajectory(
            steps=steps_recorded,
            final_working_set=working_set,
            reward=reward,
            evidence_recall=ev_rec,
            answer_support=ans_sup,
            redundancy=red,
            estimated_tokens=est_toks,
        )

    @staticmethod
    def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
        """
        Group-relative normalized advantages:
          A_hat_i = (R_i - mean(R_{1..G})) / (std(R_{1..G}) + eps)
        """
        if not rewards:
            return []
        t = torch.tensor(list(rewards), dtype=torch.float32)
        mean_r = t.mean()
        std_r = t.std(unbiased=False)
        if float(std_r.item()) < eps:
            return [0.0 for _ in rewards]
        adv = (t - mean_r) / (std_r + eps)
        return [float(x) for x in adv.tolist()]

    def update_policy_from_groups(
        self,
        grouped_trajectories: Sequence[Sequence[GRPOTrajectory]],
    ) -> dict[str, float]:
        """
        Executes `inner_epochs` of clipped-surrogate GRPO gradient updates with exact
        categorical KL penalty against `self.ref_network`.
        """
        flat_traj_adv: list[tuple[GRPOTrajectory, float]] = []
        all_rewards: list[float] = []
        all_recalls: list[float] = []
        all_tokens: list[int] = []

        for group in grouped_trajectories:
            if not group:
                continue
            g_rewards = [tr.reward for tr in group]
            all_rewards.extend(g_rewards)
            all_recalls.extend(tr.evidence_recall for tr in group)
            all_tokens.extend(tr.estimated_tokens for tr in group)
            g_advs = self.compute_group_advantages(g_rewards)
            for tr, adv in zip(group, g_advs):
                if tr.steps:
                    flat_traj_adv.append((tr, adv))

        if not flat_traj_adv:
            return {
                "loss": 0.0,
                "surrogate_loss": 0.0,
                "kl_div": 0.0,
                "mean_reward": 0.0,
                "mean_evidence_recall": 0.0,
                "mean_tokens": 0.0,
            }

        self.controller.network.train()
        last_loss = 0.0
        last_surr = 0.0
        last_kl = 0.0

        for _ in range(self.inner_epochs):
            self.optimizer.zero_grad()
            traj_losses: list[torch.Tensor] = []
            surr_terms: list[torch.Tensor] = []
            kl_terms: list[torch.Tensor] = []

            for tr, adv_val in flat_traj_adv:
                adv_t = torch.tensor(adv_val, dtype=torch.float32, device=self.controller.device)
                step_objs: list[torch.Tensor] = []
                for st in tr.steps:
                    logits = self.controller.network(st.features, st.valid_mask) / self.rollout_temperature
                    logits = logits.masked_fill(~st.valid_mask, -1e9)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = torch.softmax(logits, dim=-1)

                    with torch.no_grad():
                        ref_logits = self.ref_network(st.features, st.valid_mask) / self.rollout_temperature
                        ref_logits = ref_logits.masked_fill(~st.valid_mask, -1e9)
                        ref_log_probs = F.log_softmax(ref_logits, dim=-1)

                    new_lp = log_probs[st.action_idx]
                    old_lp = torch.tensor(
                        st.old_log_prob, dtype=torch.float32, device=self.controller.device
                    )
                    ratio = torch.exp(torch.clamp(new_lp - old_lp, -10.0, 10.0))
                    clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                    surr = torch.minimum(ratio * adv_t, clipped_ratio * adv_t)

                    # Exact analytical categorical KL(pi_theta || pi_ref) over valid actions
                    valid_p = probs[st.valid_mask]
                    valid_lp = log_probs[st.valid_mask]
                    valid_ref_lp = ref_log_probs[st.valid_mask]
                    kl_exact = torch.sum(valid_p * (valid_lp - valid_ref_lp))
                    entropy = -torch.sum(valid_p * valid_lp)

                    step_loss = -surr + (self.kl_beta * kl_exact) - (self.entropy_bonus * entropy)
                    step_objs.append(step_loss)
                    surr_terms.append(-surr.detach())
                    kl_terms.append(kl_exact.detach())

                traj_losses.append(torch.stack(step_objs).mean())

            total_loss = torch.stack(traj_losses).mean()
            if not math.isfinite(float(total_loss.item())):
                raise RuntimeError(f"Non-finite GRPO loss encountered: {total_loss.item()}")
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.controller.network.parameters(), self.max_grad_norm)
            self.optimizer.step()

            last_loss = float(total_loss.item())
            last_surr = float(torch.stack(surr_terms).mean().item()) if surr_terms else 0.0
            last_kl = float(torch.stack(kl_terms).mean().item()) if kl_terms else 0.0

        self.controller.network.eval()
        return {
            "loss": round(last_loss, 6),
            "surrogate_loss": round(last_surr, 6),
            "kl_div": round(last_kl, 6),
            "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
            "mean_evidence_recall": round(sum(all_recalls) / max(1, len(all_recalls)), 4),
            "mean_tokens": round(sum(all_tokens) / max(1, len(all_tokens)), 1),
        }

    async def train_epoch(
        self,
        examples: Sequence[GRPOTrainingExample],
        *,
        batch_size: int = 8,
    ) -> dict[str, float]:
        """
        Runs one full GRPO epoch over `examples`, sampling `group_size` rollouts per query
        and updating `controller.network` per mini-batch of query groups.
        """
        if not examples:
            return {
                "loss": 0.0,
                "surrogate_loss": 0.0,
                "kl_div": 0.0,
                "mean_reward": 0.0,
                "mean_evidence_recall": 0.0,
                "mean_tokens": 0.0,
            }

        batch_metrics: list[dict[str, float]] = []
        for start in range(0, len(examples), max(1, batch_size)):
            chunk = examples[start : start + max(1, batch_size)]
            grouped: list[list[GRPOTrajectory]] = []
            for ex in chunk:
                init_w, init_f = await self._get_initial_state(ex)
                trajs = [
                    await self.sample_trajectory(
                        ex, initial_working_set=init_w, initial_frontier=init_f
                    )
                    for _ in range(self.group_size)
                ]
                grouped.append(trajs)

            metrics = self.update_policy_from_groups(grouped)
            batch_metrics.append(metrics)

        n_b = max(1, len(batch_metrics))
        return {
            k: round(sum(m[k] for m in batch_metrics) / n_b, 6)
            for k in (
                "loss",
                "surrogate_loss",
                "kl_div",
                "mean_reward",
                "mean_evidence_recall",
                "mean_tokens",
            )
        }
