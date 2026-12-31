"""
Dual-Fidelity Cue-Anchored Memory Representation & Iterative Policy Retrieval.

Implements multi-granular episodic indexing and multi-step frontier retrieval inside
`agentic-composite-memory` with full multi-tenant RLS, bi-temporal ontology
integration, and GDPR lineage safety:

  1. Dual-Fidelity 3-Part Representation (`HarmonicDistiller`):
     - `primary_abstraction` (6-10 words): Clean canonical topic phrase distilled for
       entity-anchored indexing alongside context-enriched primary embeddings.
     - `content_text` (Memory Value): High-fidelity lossless source detail
       hydrated after primary or cue-anchor retrieval.
     - `cue_anchors` (indexed, many-to-many): Compact 2-5 word `[Main Entity] + [Key Aspect]`
       semantic facets bridging related memories across sessions.

  2. Multi-Channel Weighted RRF (`HarmonicWeightedRRF`):
     - Combines primary vector search (weight=2.5), `cue_anchors` vector search ->
       linked episodes (weight=1.0), and IDF-weighted Okapi BM25 hybrid search (weight=0.8)
       with RRF constant k=60 and [0, 1] score normalization.

  3. Cue & Session-Adjacency Frontier Builder (`HarmonicFrontierExpander`):
     - Expands Working Set (W) -> unvisited Cue Anchors, immediate `±1` session-turn
       neighbors (`prev_episode_id` / `next_episode_id`), parent topical segments, and
       Relaxed Frontier cue-to-cue semantic similarity -> novel Frontier (F) candidates.

  4. Iterative Policy Retriever (`IterativePolicyRetriever`):
     - Multi-step retrieval control loop (`INIT_RETRIEVE` -> `EXPAND` | `RE_QUERY` | `STOP`)
       handling multi-aspect cue bridging (`EXPAND`) and relative/pointer answers
       (e.g. "Mike went to the same college as Sarah" -> `RE_QUERY` "Sarah college"),
       supporting both pluggable LLM policies and a zero-latency deterministic policy.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import math
import re
import time
from typing import Any, Awaitable, Callable, Sequence

from pydantic import ValidationError

from .models import (
    DecomposedQueryPlan,
    EpisodicRecord,
    HarmonicCueAnchorRecord,
    HarmonicQueryMode,
    PlatformTenantContext,
    PolicyRetrievalDecision,
    PolicyRetrievalStep,
)
from .ports import EmbeddingAdapter, EpisodicAndSeedStoreAdapter, EpisodicStoreAdapter
from .harmonic_distiller import HarmonicDistiller
from .harmonic_documents import HarmonicDocumentProcessor, _SimpleHTMLSectionParser
from .harmonic_pipeline import (
    ATOMIC_FACT_DISTILL_PROMPT_TEMPLATE,
    ConceptAbstractionConsolidator,
    DistilledAtomicFact,
    HarmonicAtomicFactDistiller,
    HarmonicQueryDecomposer,
    HarmonicRelevanceFilter,
    MEMORY_RELEVANCE_FILTER_PROMPT,
    QUERY_DECOMPOSE_PROMPT_TEMPLATE,
    SEGMENTATION_PROMPT_TEMPLATE,
    TopicalConversationSegmenter,
)

ITERATIVE_POLICY_PROMPT = """You are an iterative memory retrieval controller.
Initial retrieval has ALREADY been performed, yielding a Working Set (W) of memories and a Frontier (F) of expansion candidates reachable via shared cue anchors and adjacent conversation turns.

Choose ONLY one action:
- EXPAND: grow Working Set (W) by selecting specific `frontier_ids` from Frontier (F) if they add missing facts relevant to the UserQuestion.
- RE_QUERY: issue a concise `new_query` against the memory store if important facts are missing AND W contains a relative/pointer reference (e.g., "Mike went to the same college as Sarah" -> new_query: "Where did Sarah go to college?") or requires a new semantic angle not present in F.
- STOP: Working Set (W) already contains sufficient information to answer UserQuestion, or neither F nor re-querying can add missing facts.

Rules:
1. Choose STOP ONLY when W directly answers every part of UserQuestion with concrete values. An unresolved relative/pointer statement (e.g., "A uses the same X as B" when B's actual X is not yet in W) is NEVER sufficient: EXPAND a candidate in F that mentions B, or RE_QUERY for "B X" if B is not in F.
2. Prefer EXPAND over RE_QUERY whenever Frontier (F) already contains the needed candidate (use the candidate's short ID like "F1" in `frontier_ids`).
3. Never repeat a query already listed in RunningHistory.
4. Output STRICT JSON matching:
{{"action": "EXPAND" | "RE_QUERY" | "STOP", "reason": "one sentence", "confidence": 0.0-1.0, "frontier_ids": ["F1"], "new_query": ""}}

UserQuestion: {user_question}
CurrentQuery: {current_query}
Step: {step}/{max_steps}

WorkingSet (W):
{working_set_summary}

Frontier (F):
{frontier_summary}

RunningHistory:
{trace_summary}
"""


class HarmonicWeightedRRF:
    """
    Multi-Channel Weighted Reciprocal Rank Fusion (RRF):
      RRF(d) = sum_i weight_i * (1 / (k + rank_i(d)))
    Default channel weights:
      - Primary semantic search: 2.5
      - Cue Anchor semantic search -> linked episodes: 1.0
      - Hybrid Okapi BM25 lexical search: 0.8
    """

    RRF_K: int = 60

    @staticmethod
    def merge(
        result_lists: Sequence[Sequence[EpisodicRecord]],
        weights: Sequence[float] | None = None,
        k: int = 60,
    ) -> list[EpisodicRecord]:
        non_empty = [
            (lst, w)
            for lst, w in zip(
                result_lists,
                weights if weights is not None else [2.0] * len(result_lists),
            )
            if lst
        ]
        if not non_empty:
            return []
        if len(non_empty) == 1:
            only_list, _ = non_empty[0]
            dedup: list[EpisodicRecord] = []
            seen: set[str] = set()
            for ep in only_list:
                if ep.episode_id not in seen:
                    seen.add(ep.episode_id)
                    dedup.append(ep)
            return dedup

        rrf_scores: dict[str, float] = {}
        by_id: dict[str, EpisodicRecord] = {}
        for lst, weight in non_empty:
            seen_in_list: set[str] = set()
            rank = 0
            for ep in lst:
                if ep.episode_id in seen_in_list:
                    continue
                seen_in_list.add(ep.episode_id)
                rank += 1
                if ep.episode_id not in by_id:
                    by_id[ep.episode_id] = ep.model_copy()
                rrf_scores[ep.episode_id] = rrf_scores.get(ep.episode_id, 0.0) + weight * (
                    1.0 / (k + rank)
                )

        if rrf_scores:
            max_s = max(rrf_scores.values())
            min_s = min(rrf_scores.values())
            span = max_s - min_s
            for eid, raw_s in rrf_scores.items():
                norm_s = ((raw_s - min_s) / span) if span > 0 else 1.0
                by_id[eid].score = round(norm_s, 4)

        return sorted(
            by_id.values(),
            key=lambda e: rrf_scores.get(e.episode_id, 0.0),
            reverse=True,
        )

    @classmethod
    async def retrieve_episodes(
        cls,
        *,
        ctx: PlatformTenantContext,
        seed_store: EpisodicAndSeedStoreAdapter | EpisodicStoreAdapter,
        embedder: EmbeddingAdapter,
        query_text: str,
        query_embedding: list[float] | None = None,
        query_mode: HarmonicQueryMode = HarmonicQueryMode.BOTH,
        enable_hybrid_lexical: bool = True,
        limit: int = 6,
    ) -> list[EpisodicRecord]:
        """
        Executes Harmonic retrieval across Primary Abstractions, Cue Anchors, and Hybrid Lexical search.
        """
        q_vec = query_embedding if query_embedding is not None else await embedder.embed(query_text)
        primary_eps: list[EpisodicRecord] = []
        cue_eps: list[EpisodicRecord] = []
        hybrid_eps: list[EpisodicRecord] = []

        pool_k = max(limit * 3, 24)
        if query_mode in (HarmonicQueryMode.PRIMARY_ONLY, HarmonicQueryMode.BOTH):
            primary_eps = await seed_store.search_episodes(ctx, q_vec, limit=pool_k)

        if query_mode in (HarmonicQueryMode.CUE_ONLY, HarmonicQueryMode.BOTH) and hasattr(
            seed_store, "search_cue_anchors"
        ) and hasattr(seed_store, "get_episodes_by_ids"):
            cue_hits: list[tuple[HarmonicCueAnchorRecord, float]] = await getattr(
                seed_store, "search_cue_anchors"
            )(ctx, q_vec, limit=pool_k)
            ordered_eids: list[str] = []
            best_cue_sim: dict[str, float] = {}
            for cue_rec, sim in cue_hits:
                for eid in cue_rec.linked_episode_ids:
                    if eid not in best_cue_sim:
                        ordered_eids.append(eid)
                    best_cue_sim[eid] = max(best_cue_sim.get(eid, 0.0), sim)
            if ordered_eids:
                fetched: list[EpisodicRecord] = await getattr(
                    seed_store, "get_episodes_by_ids"
                )(ctx, ordered_eids)
                for ep in fetched:
                    ec = ep.model_copy(update={"score": best_cue_sim.get(ep.episode_id, 0.0)})
                    cue_eps.append(ec)

        if enable_hybrid_lexical and query_mode != HarmonicQueryMode.CUE_ONLY and hasattr(
            seed_store, "hybrid_lexical_episodes"
        ):
            hybrid_eps = await getattr(seed_store, "hybrid_lexical_episodes")(
                ctx, query_text, limit=pool_k
            )

        if query_mode == HarmonicQueryMode.PRIMARY_ONLY:
            channels = [primary_eps, hybrid_eps] if hybrid_eps else [primary_eps]
            weights = [3.5, 0.7] if hybrid_eps else [3.5]
        elif query_mode == HarmonicQueryMode.CUE_ONLY:
            return cls._filter_active(cue_eps)[:limit]
        else:
            channels = [primary_eps, cue_eps, hybrid_eps]
            weights = [3.5, 0.6, 0.7]

        merged = cls.merge(channels, weights=weights)
        return cls._filter_active(merged)[:limit]

    @staticmethod
    def _filter_active(episodes: Sequence[EpisodicRecord]) -> list[EpisodicRecord]:
        now_iso = datetime.now(timezone.utc).isoformat()
        active: list[EpisodicRecord] = []
        for ep in episodes:
            if ep.metadata.get("reconciled_status") in (
                "SUPERSEDED",
                "ARCHIVED_ACT_R",
            ) or ep.metadata.get("archived_at"):
                continue
            exp_ts = ep.expires_at or ep.metadata.get("expires_at")
            is_pinned = bool(
                ep.metadata.get("pinned_cognitive") or ep.metadata.get("act_r_promoted")
            )
            if not is_pinned and exp_ts and str(exp_ts) <= now_iso:
                continue
            active.append(ep)
        return active

    @classmethod
    async def retrieve_multi_query(
        cls,
        *,
        ctx: PlatformTenantContext,
        seed_store: EpisodicAndSeedStoreAdapter | EpisodicStoreAdapter,
        embedder: EmbeddingAdapter,
        plan: DecomposedQueryPlan,
        query_mode: HarmonicQueryMode = HarmonicQueryMode.BOTH,
        limit: int = 6,
    ) -> list[EpisodicRecord]:
        """
        Executes parallel Harmonic Weighted-RRF across decomposed `sub_queries` plus exact-phrase
        lexical boosts, fusing results via Cross-Query Reciprocal Rank Fusion so every clause of
        a multi-part question receives balanced top-K representation.
        """
        queries = list(dict.fromkeys([q.strip() for q in plan.sub_queries if q.strip()]))
        if not queries:
            queries = [plan.original_query]
        if len(queries) == 1 and not plan.exact_phrases:
            return await cls.retrieve_episodes(
                ctx=ctx,
                seed_store=seed_store,
                embedder=embedder,
                query_text=queries[0],
                query_mode=query_mode,
                limit=limit,
            )

        per_query_limit = max(limit, 8)
        sub_lists = await asyncio.gather(
            *[
                cls.retrieve_episodes(
                    ctx=ctx,
                    seed_store=seed_store,
                    embedder=embedder,
                    query_text=sq,
                    query_mode=query_mode,
                    limit=per_query_limit,
                )
                for sq in queries[:4]
            ]
        )

        rrf_scores: dict[str, float] = {}
        ep_by_id: dict[str, EpisodicRecord] = {}
        for q_idx, res_list in enumerate(sub_lists):
            q_weight = 1.5 if q_idx == 0 else 1.0
            for rank_idx, ep in enumerate(res_list):
                rrf_scores[ep.episode_id] = rrf_scores.get(ep.episode_id, 0.0) + (
                    q_weight / (cls.RRF_K + rank_idx + 1)
                )
                if ep.episode_id not in ep_by_id or ep.score > ep_by_id[ep.episode_id].score:
                    ep_by_id[ep.episode_id] = ep

        # Exact-phrase hit bonus so multi-entity queries preserve exact entity matches
        if plan.exact_phrases:
            low_phrases = [p.lower() for p in plan.exact_phrases if len(p) >= 3]
            for eid, ep in ep_by_id.items():
                blob = f"{ep.author} {ep.primary_abstraction} {' '.join(ep.cue_anchors)} {ep.content_text}".lower()
                phrase_hits = sum(1 for ph in low_phrases if ph in blob)
                if phrase_hits:
                    rrf_scores[eid] += phrase_hits * (0.5 / (cls.RRF_K + 1))

        if not rrf_scores:
            return []

        ranked_ids = sorted(rrf_scores.keys(), key=lambda eid: rrf_scores[eid], reverse=True)
        scores = [rrf_scores[eid] for eid in ranked_ids]
        s_min, s_max = min(scores), max(scores)
        out: list[EpisodicRecord] = []
        for eid in ranked_ids[:limit]:
            norm = (rrf_scores[eid] - s_min) / (s_max - s_min) if s_max > s_min else 1.0
            out.append(ep_by_id[eid].model_copy(update={"score": round(norm, 4)}))
        return out


class HarmonicFrontierExpander:
    """
    Cue-Graph & Session-Adjacency Frontier Builder.

    Given the current Working Set (W) of episodes:
      1. Collects all unvisited `cue_anchors` and immediate `prev_episode_id` / `next_episode_id`
         turn neighbors attached to memories in W.
      2. Optional Relaxed Frontier (`enable_relaxed_frontier=True`): embeds top cues and
         searches `CUE_ONLY` (`min_similarity=relaxed_frontier_threshold`) to discover
         semantically adjacent cues across sessions.
      3. Dereferences `cue -> linked_episode_ids` to populate Frontier (F) with novel
         active episodes not yet in W.
    """

    def __init__(
        self,
        *,
        seed_store: EpisodicAndSeedStoreAdapter | EpisodicStoreAdapter,
        embedder: EmbeddingAdapter,
        enable_relaxed_frontier: bool = True,
        max_cues_to_expand: int = 4,
        relaxed_frontier_top_k: int = 3,
        relaxed_frontier_threshold: float = 0.78,
    ):
        self.seed_store = seed_store
        self.embedder = embedder
        self.enable_relaxed_frontier = enable_relaxed_frontier
        self.max_cues_to_expand = max_cues_to_expand
        self.relaxed_frontier_top_k = relaxed_frontier_top_k
        self.relaxed_frontier_threshold = relaxed_frontier_threshold
        self.visited_episode_ids: set[str] = set()
        self.visited_cues: set[str] = set()
        self.last_resolved_hydration_budget: int | None = None
        self.last_median_parent_tokens: int | None = None

    @staticmethod
    def resolve_adaptive_hydration_tokens(
        candidate_parents: Sequence[EpisodicRecord],
        *,
        min_budget: int = 900,
        max_budget: int = 2800,
        target_segments: float = 3.5,
    ) -> tuple[int, int]:
        """
        Computes a corpus-adaptive parent-hydration token budget `(budget_tokens, median_parent_tokens)`
        strictly from the empirical median token length of candidate parent segments:
          - Short conversational dialogue turns (median ~120-250 tokens/segment) -> `900` tokens
            (hydrates ~3-4 top segments while suppressing adjacent distractor dates/false-premise noise).
          - Multi-paragraph essays, documents & runbooks (median ~750-950 tokens/segment) -> `2,800` tokens
            (prevents oversized-parent starvation on long technical/narrative segments).
        """
        if not candidate_parents:
            return min_budget, 0
        costs = sorted(max(25, len(p.content_text) // 4) for p in candidate_parents)
        mid = len(costs) // 2
        median_toks = (
            costs[mid]
            if len(costs) % 2 == 1
            else (costs[mid - 1] + costs[mid]) // 2
        )
        scaled = int(round(target_segments * float(median_toks)))
        budget = max(min_budget, min(max_budget, scaled))
        return budget, median_toks

    def reset(self) -> None:
        self.visited_episode_ids.clear()
        self.visited_cues.clear()

    async def build_frontier(
        self,
        ctx: PlatformTenantContext,
        frontier: dict[str, EpisodicRecord],
        working_set: Sequence[EpisodicRecord],
    ) -> dict[str, EpisodicRecord]:
        if not (
            hasattr(self.seed_store, "get_cue_anchors_by_texts")
            and hasattr(self.seed_store, "get_episodes_by_ids")
        ):
            return frontier

        working_ids = {ep.episode_id for ep in working_set}
        cue_to_score: dict[str, float] = {}
        direct_cues: list[str] = []
        direct_linked_eids: list[str] = []

        for ep in working_set:
            if ep.episode_id in self.visited_episode_ids:
                continue
            self.visited_episode_ids.add(ep.episode_id)
            ep_score = ep.score if ep.score > 0 else 1.0
            cues = ep.cue_anchors or list(ep.metadata.get("cue_anchors") or [])
            for cue_text in cues:
                norm_cue = " ".join(cue_text.strip().lower().split())
                if norm_cue and norm_cue not in self.visited_cues:
                    if cue_text not in cue_to_score:
                        direct_cues.append(cue_text)
                    cue_to_score[cue_text] = max(cue_to_score.get(cue_text, 0.0), ep_score)
            # Parent/child topical segment links + immediate session-turn adjacency links
            for adj_key in ("parent_segment_id", "prev_episode_id", "next_episode_id"):
                adj_id = ep.metadata.get(adj_key)
                if isinstance(adj_id, str) and adj_id:
                    direct_linked_eids.append(adj_id)
            for key in ("child_episode_ids", "linked_episode_ids"):
                for lid in ep.metadata.get(key) or []:
                    if isinstance(lid, str) and lid:
                        direct_linked_eids.append(lid)

        cue_records: list[HarmonicCueAnchorRecord] = []
        if direct_cues:
            fetched_direct = await getattr(self.seed_store, "get_cue_anchors_by_texts")(
                ctx, direct_cues
            )
            cue_records.extend(fetched_direct)

        # Relaxed Frontier: find semantically adjacent cues for top-scoring direct cues
        if (
            self.enable_relaxed_frontier
            and direct_cues
            and hasattr(self.seed_store, "search_cue_anchors")
        ):
            top_cues = [
                c
                for c, _s in sorted(cue_to_score.items(), key=lambda x: x[1], reverse=True)[
                    : self.max_cues_to_expand
                ]
            ]
            seen_cue_ids = {cr.cue_id for cr in cue_records}
            for cue_txt in top_cues:
                c_vec = await self.embedder.embed(cue_txt)
                sim_cues: list[tuple[HarmonicCueAnchorRecord, float]] = await getattr(
                    self.seed_store, "search_cue_anchors"
                )(
                    ctx,
                    c_vec,
                    limit=self.relaxed_frontier_top_k,
                    min_similarity=self.relaxed_frontier_threshold,
                )
                for sim_rec, _sim in sim_cues:
                    norm_sim = " ".join(sim_rec.cue_text.strip().lower().split())
                    if sim_rec.cue_id not in seen_cue_ids and norm_sim not in self.visited_cues:
                        cue_records.append(sim_rec)
                        seen_cue_ids.add(sim_rec.cue_id)

        candidate_eids: list[str] = [
            eid
            for eid in dict.fromkeys(direct_linked_eids)
            if eid not in working_ids and eid not in frontier
        ]
        for cr in cue_records:
            norm_c = " ".join(cr.cue_text.strip().lower().split())
            self.visited_cues.add(norm_c)
            for eid in cr.linked_episode_ids:
                if eid not in working_ids and eid not in frontier and eid not in candidate_eids:
                    candidate_eids.append(eid)

        if candidate_eids:
            linked_eps: list[EpisodicRecord] = await getattr(
                self.seed_store, "get_episodes_by_ids"
            )(ctx, candidate_eids)
            for ep in HarmonicWeightedRRF._filter_active(linked_eps):
                frontier[ep.episode_id] = ep

        return frontier

    async def hydrate_parent_segments(
        self,
        ctx: PlatformTenantContext,
        episodes: Sequence[EpisodicRecord],
        *,
        max_parents: int = 10,
        collapse_covered_children: bool = False,
        query: str = "",
        max_hydration_tokens: int | str | None = None,
    ) -> tuple[list[EpisodicRecord], list[str]]:
        """
        Dereferences `parent_segment_id` / `parent_segment_ids` links on atomic factual or child turn
        episodes so callers with `hydrate_parent_segments=True` receive coherent topical conversation
        episodes, ranked by corroborating child hit count, child score, and submodular marginal
        query/evidence coverage per token when `max_hydration_tokens` is set (`int > 0` or `"auto"`).
        """
        self.last_resolved_hydration_budget = None
        self.last_median_parent_tokens = None
        if not hasattr(self.seed_store, "get_episodes_by_ids") or not episodes:
            return list(episodes), []

        is_auto_budget = (
            isinstance(max_hydration_tokens, str)
            and max_hydration_tokens.strip().lower() == "auto"
        ) or max_hydration_tokens == -1
        has_budget = is_auto_budget or (
            isinstance(max_hydration_tokens, int) and max_hydration_tokens > 0
        )

        non_parent_episodes = [
            ep for ep in episodes if not ep.metadata.get("is_parent_segment")
        ]
        existing_parents = [
            ep for ep in episodes if ep.metadata.get("is_parent_segment")
        ]
        existing_parent_ids = {ep.episode_id for ep in existing_parents}

        parent_rank: dict[str, tuple[int, float]] = {}
        for p_ep in existing_parents:
            parent_rank[p_ep.episode_id] = (1, max(0.6, float(p_ep.score or 0.6)))

        missing_pids: list[str] = []
        for ep in non_parent_episodes:
            raw_pids: list[str] = []
            single_pid = ep.metadata.get("parent_segment_id")
            if isinstance(single_pid, str) and single_pid:
                raw_pids.append(single_pid)
            for m_pid in ep.metadata.get("parent_segment_ids") or []:
                if isinstance(m_pid, str) and m_pid and m_pid not in raw_pids:
                    raw_pids.append(m_pid)
            for pid in raw_pids:
                cnt, best_sc = parent_rank.get(pid, (0, 0.0))
                parent_rank[pid] = (cnt + 1, max(best_sc, float(ep.score or 0.0)))
                if pid not in existing_parent_ids and pid not in missing_pids:
                    missing_pids.append(pid)

        fetched_active: list[EpisodicRecord] = []
        if missing_pids:
            pool_cap = max(1, max_parents * 2 if has_budget else max_parents)
            ranked_missing = sorted(
                missing_pids,
                key=lambda pid: parent_rank.get(pid, (0, 0.0)),
                reverse=True,
            )[:pool_cap]
            parents = await getattr(self.seed_store, "get_episodes_by_ids")(ctx, ranked_missing)
            fetched_active = HarmonicWeightedRRF._filter_active(parents)

        candidate_parents_by_id: dict[str, EpisodicRecord] = {
            p.episode_id: p for p in existing_parents
        }
        for p in fetched_active:
            candidate_parents_by_id.setdefault(p.episode_id, p)

        active_parents: list[EpisodicRecord] = []
        windowed_parent_ids: set[str] = set()
        if candidate_parents_by_id:
            eff_budget: int | None = None
            if is_auto_budget:
                eff_budget, med_toks = self.resolve_adaptive_hydration_tokens(
                    list(candidate_parents_by_id.values())
                )
                self.last_resolved_hydration_budget = eff_budget
                self.last_median_parent_tokens = med_toks
            elif isinstance(max_hydration_tokens, int) and max_hydration_tokens > 0:
                eff_budget = max_hydration_tokens
                self.last_resolved_hydration_budget = eff_budget

            if eff_budget is not None and eff_budget > 0:
                q_tokens = {
                    w.lower()
                    for w in HarmonicDistiller._meaningful_words(query)
                    if len(w) >= 3
                }
                covered_tokens: set[str] = set()
                for ep in non_parent_episodes:
                    if ep.metadata.get("is_atomic_fact") or not collapse_covered_children:
                        covered_tokens.update(
                            w.lower() for w in re.findall(r"[A-Za-z0-9_\-]{3,}", ep.content_text)
                        )
                remaining = list(candidate_parents_by_id.values())
                used_tokens = 0
                while remaining and len(active_parents) < max(1, max_parents):
                    best_idx = -1
                    best_density = -1.0
                    best_cost = 0
                    best_windowed_ep: EpisodicRecord | None = None
                    rem_budget = eff_budget - used_tokens
                    for idx, cand_p in enumerate(remaining):
                        est_cost = max(25, len(cand_p.content_text) // 4)
                        allow_first = (
                            not active_parents
                            and est_cost <= max(int(eff_budget * 1.4), 320)
                        )
                        eval_ep = cand_p
                        is_win = False
                        if used_tokens + est_cost > eff_budget and not allow_first:
                            # Starvation guard: if no full parent fits in `max_hydration_tokens`,
                            # hydrate a query-focused passage window of the best oversized parent.
                            if active_parents or rem_budget < 160:
                                continue
                            win_txt = self._window_oversized_parent_text(
                                cand_p.content_text,
                                q_tokens,
                                max_chars=rem_budget * 4,
                            )
                            if not win_txt:
                                continue
                            eval_ep = cand_p.model_copy(
                                update={
                                    "content_text": win_txt,
                                    "metadata": {
                                        **cand_p.metadata,
                                        "is_windowed_parent": True,
                                    },
                                }
                            )
                            est_cost = max(25, len(win_txt) // 4)
                            is_win = True
                        p_toks = {
                            w.lower()
                            for w in re.findall(r"[A-Za-z0-9_\-]{3,}", eval_ep.content_text)
                        }
                        novel_q = len((q_tokens & p_toks) - covered_tokens)
                        novel_all = len(p_toks - covered_tokens)
                        c_hits, c_score = parent_rank.get(cand_p.episode_id, (1, 0.5))
                        gain = (
                            (2.5 * c_hits)
                            + (2.0 * c_score)
                            + (1.8 * novel_q)
                            + (0.35 * min(8.0, novel_all / 5.0))
                        )
                        density = gain / math.pow(float(max(40, est_cost)), 0.65)
                        if density > best_density:
                            best_density = density
                            best_idx = idx
                            best_cost = est_cost
                            best_windowed_ep = eval_ep if is_win else None
                    if best_idx < 0:
                        break
                    chosen_p = remaining.pop(best_idx)
                    if best_windowed_ep is not None:
                        windowed_parent_ids.add(chosen_p.episode_id)
                        chosen_p = best_windowed_ep
                    active_parents.append(chosen_p)
                    used_tokens += best_cost
                    covered_tokens.update(
                        w.lower()
                        for w in re.findall(r"[A-Za-z0-9_\-]{3,}", chosen_p.content_text)
                    )
            else:
                ranked_all = sorted(
                    candidate_parents_by_id.keys(),
                    key=lambda pid: parent_rank.get(pid, (0, 0.0)),
                    reverse=True,
                )
                active_parents = [
                    candidate_parents_by_id[pid]
                    for pid in ranked_all[: max(1, max_parents)]
                ]

        covered_child_ids: set[str] = set()
        if collapse_covered_children:
            for p_ep in active_parents:
                if p_ep.episode_id in windowed_parent_ids:
                    continue
                for cid in p_ep.metadata.get("child_episode_ids") or []:
                    if isinstance(cid, str) and cid:
                        covered_child_ids.add(cid)

        hydrated: list[EpisodicRecord] = []
        for ep in non_parent_episodes:
            if (
                collapse_covered_children
                and ep.episode_id in covered_child_ids
                and not ep.metadata.get("is_atomic_fact")
            ):
                continue
            hydrated.append(ep)

        kept_ids = {ep.episode_id for ep in hydrated}
        added_ids: list[str] = []
        for p_ep in active_parents:
            if p_ep.episode_id not in kept_ids:
                hydrated.append(p_ep.model_copy(update={"score": max(0.55, p_ep.score)}))
                kept_ids.add(p_ep.episode_id)
                if p_ep.episode_id not in existing_parent_ids:
                    added_ids.append(p_ep.episode_id)
        return hydrated, added_ids

    @staticmethod
    def _window_oversized_parent_text(
        text: str,
        q_tokens: set[str],
        *,
        max_chars: int,
    ) -> str:
        """
        Extracts the highest query-overlap contiguous passage window (`<= max_chars`)
        from an oversized parent segment, preserving any `[TOPICAL_EPISODE: ...]` header.
        """
        clean = text.strip()
        if not clean or max_chars < 160:
            return ""
        if len(clean) <= max_chars:
            return clean
        header = ""
        body = clean
        if clean.startswith("[TOPICAL_EPISODE:") and "\n" in clean:
            first_nl = clean.index("\n")
            cand_hdr = clean[: first_nl + 1]
            if len(cand_hdr) < max_chars // 3:
                header = cand_hdr
                body = clean[first_nl + 1 :]
        avail = max(120, max_chars - len(header) - 4)
        if len(body) <= avail:
            return f"{header}{body}"
        stride = max(120, avail // 3)
        best_slice = body[:avail]
        best_hits = -1
        for start in range(0, max(1, len(body) - avail // 2), stride):
            chunk = body[start : start + avail]
            c_toks = {w.lower() for w in re.findall(r"[A-Za-z0-9_\-]{3,}", chunk)}
            hits = len(q_tokens & c_toks) if q_tokens else 0
            if hits > best_hits:
                best_hits = hits
                best_slice = chunk
        return f"{header}{best_slice.strip()}..."

    async def hydrate_adjacent_turns(
        self,
        ctx: PlatformTenantContext,
        episodes: Sequence[EpisodicRecord],
        *,
        anchor_top_n: int = 6,
        max_neighbors: int = 8,
    ) -> tuple[list[EpisodicRecord], list[str]]:
        """
        Hydrates immediate `±1` conversational neighbor turns (`prev_episode_id`, `next_episode_id`)
        for the top-scoring retrieved episodes so question-answer turn pairs stay intact.
        """
        if not hasattr(self.seed_store, "get_episodes_by_ids") or not episodes:
            return list(episodes), []
        existing_ids = {ep.episode_id for ep in episodes}
        neighbor_ids: list[str] = []
        for ep in list(episodes)[:anchor_top_n]:
            for key in ("prev_episode_id", "next_episode_id"):
                nid = ep.metadata.get(key)
                if (
                    isinstance(nid, str)
                    and nid
                    and nid not in existing_ids
                    and nid not in neighbor_ids
                ):
                    neighbor_ids.append(nid)
                    if len(neighbor_ids) >= max_neighbors:
                        break
            if len(neighbor_ids) >= max_neighbors:
                break
        if not neighbor_ids:
            return list(episodes), []
        fetched = await getattr(self.seed_store, "get_episodes_by_ids")(ctx, neighbor_ids)
        active_neighbors = HarmonicWeightedRRF._filter_active(fetched)
        hydrated = list(episodes)
        added_ids: list[str] = []
        for n_ep in active_neighbors:
            if n_ep.episode_id not in existing_ids:
                hydrated.append(n_ep.model_copy(update={"score": max(0.50, n_ep.score)}))
                existing_ids.add(n_ep.episode_id)
                added_ids.append(n_ep.episode_id)
        return hydrated, added_ids


class IterativePolicyRetriever:
    """
    Iterative Frontier Policy Retriever (`INIT_RETRIEVE` -> `EXPAND` | `RE_QUERY` | `STOP`).

    Supports:
      - Pluggable LLM policy (`policy_llm_fn`: async callable taking formatted policy prompt
        and returning JSON decision string/dict).
      - Deterministic zero-LLM heuristic policy (default) that detects:
          1. Relative / pointer references in Working Set W ("same <X> as <Target>",
             "mirrors <Target>", "refer to <Target>", "delegated to <Target>",
             "inherited from <Target>") -> triggers `RE_QUERY` for `<Target> <aspect>`.
          2. Novel query-concept coverage in Frontier F -> triggers `EXPAND` (`frontier_ids`),
             preferring cheap frontier expansion over full-store re-querying.
          3. Coverage sufficiency -> triggers `STOP`.
    """

    _POINTER_PATTERNS = (
        re.compile(
            r"\bsame\s+(?P<aspect>[a-z0-9_\-\s]{2,30}?)\s+as\s+(?P<target>[A-Z][A-Za-z0-9_\-]*(?:\s+[A-Z][A-Za-z0-9_\-]*)?|[a-z0-9]+(?:-[a-z0-9]+)+)",
            re.I,
        ),
        re.compile(
            r"\b(?:mirrors|inherited\s+from|delegated\s+to|refer\s+to|follows\s+the\s+schedule\s+of|aligned\s+with)\s+(?P<target>[A-Z][A-Za-z0-9_\-]*(?:\s+[A-Z][A-Za-z0-9_\-]*)?|[a-z0-9]+(?:-[a-z0-9]+)+)",
            re.I,
        ),
    )

    def __init__(
        self,
        *,
        seed_store: EpisodicAndSeedStoreAdapter | EpisodicStoreAdapter,
        embedder: EmbeddingAdapter,
        max_steps: int = 3,
        enable_relaxed_frontier: bool = True,
        policy_llm_fn: Callable[[str], Awaitable[str | dict[str, Any]]] | None = None,
        grpo_controller: Any = None,
    ):
        self.seed_store = seed_store
        self.embedder = embedder
        self.max_steps = max_steps
        self.policy_llm_fn = policy_llm_fn
        self.grpo_controller = grpo_controller
        self._grpo_emb_cache: dict[str, list[float]] = {}
        self.expander = HarmonicFrontierExpander(
            seed_store=seed_store,
            embedder=embedder,
            enable_relaxed_frontier=enable_relaxed_frontier,
        )

    @staticmethod
    def _format_working_set(memories: Sequence[EpisodicRecord]) -> str:
        if not memories:
            return "(empty)"
        lines = []
        for idx, ep in enumerate(memories, start=1):
            abs_tag = ep.primary_abstraction or ep.metadata.get("primary_abstraction") or "episode"
            snippet = ep.content_text[:150] + ("..." if len(ep.content_text) > 150 else "")
            lines.append(f"[{idx}] ({ep.episode_id}) {abs_tag}: {snippet}")
        return "\n".join(lines)

    @staticmethod
    def _format_frontier_with_aliases(
        frontier: dict[str, EpisodicRecord],
    ) -> tuple[str, dict[str, str]]:
        if not frontier:
            return "(empty - no expansion candidates)", {}
        lines = []
        alias_to_id: dict[str, str] = {}
        for idx, (eid, ep) in enumerate(frontier.items(), start=1):
            short_id = f"F{idx}"
            alias_to_id[short_id] = eid
            alias_to_id[short_id.lower()] = eid
            alias_to_id[str(idx)] = eid
            alias_to_id[eid] = eid
            abs_tag = ep.primary_abstraction or ep.metadata.get("primary_abstraction") or "candidate"
            snippet = ep.content_text[:130] + ("..." if len(ep.content_text) > 130 else "")
            lines.append(f"- [{short_id}] ({eid}) {abs_tag}: {snippet}")
        return "\n".join(lines), alias_to_id

    @staticmethod
    def _format_frontier(frontier: dict[str, EpisodicRecord]) -> str:
        text, _ = IterativePolicyRetriever._format_frontier_with_aliases(frontier)
        return text

    _COMPLEMENT_TARGET_RE = re.compile(
        r"\b(?:is|was|are|were|of|by|to|in|at|for|with|from|belongs\s+to|married\s+to|"
        r"employed\s+by|educated\s+at|educated\s+is|created\s+in|founded\s+by|founded\s+in|"
        r"performed\s+by|associated\s+with|located\s+in|died\s+in|born\s+in|worked\s+in)\s+"
        r"(?:the\s+(?:city|country|continent|sport|position|language|religion|university|univeristy)\s+of\s+)?"
        r"([A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9'\"\-\s,.]{1,46}?)(?:[.;\n]|$)",
        re.I,
    )
    _MULTIHOP_RELATIONAL_CUES = (
        " of the ",
        " for the ",
        " to which ",
        " in which ",
        " where the ",
        " who founded ",
        " who performed ",
        " who is ",
        " associated with ",
        " played by ",
        " spouse of ",
        " partner of ",
        " author of ",
        " founder of ",
        " citizenship of ",
        " birthplace of ",
        " origin of ",
        " origin for ",
        " religion ",
    )
    _GENERIC_BRIDGE_STOP = frozenset(
        {
            "the",
            "this",
            "that",
            "these",
            "those",
            "city",
            "country",
            "continent",
            "sport",
            "position",
            "language",
            "religion",
            "university",
            "univeristy",
            "location",
            "place",
            "person",
            "name",
            "author",
            "spouse",
            "partner",
            "founder",
            "director",
            "chairperson",
            "head",
            "government",
            "capital",
            "origin",
            "birthplace",
            "citizenship",
            "official",
            "documents",
            "current",
            "team",
            "yes",
            "no",
            "unknown",
            "none",
        }
    )

    _CHAIN_OPERATOR_RE = re.compile(
        r"\b(?:of|whose|which|where|who\s+\w+ed|associated\s+with|played\s+by|performed\s+by|"
        r"founded\s+by|married\s+to|employed\s+by|educated\s+at|educated\s+is|"
        r"created\s+in|located\s+in|belongs\s+to|origin\s+for)\b",
        re.I,
    )

    @classmethod
    def _extract_bridge_requery(
        cls,
        *,
        user_question: str,
        current_query: str,
        working_set: Sequence[EpisodicRecord],
        queried_history: set[str],
        min_chain_operators: int = 1,
    ) -> PolicyRetrievalDecision | None:
        """
        Zero-LLM multi-hop bridge-entity resolver:
        When `user_question` expresses a multi-hop relational chain (`A -> B -> C`) and the
        latest chronological anchor episode in `working_set` resolves the inner hop to a
        concrete entity/value `B` while outer question attributes remain unanswered for `B`,
        synthesizes a targeted `RE_QUERY` combining `B` with the unanswered question attributes.
        """
        if not working_set:
            return None
        chain_ops = len(cls._CHAIN_OPERATOR_RE.findall(user_question))
        if chain_ops < min_chain_operators:
            return None
        low_q = f" {user_question.lower()} "
        rel_cue_hits = sum(1 for c in cls._MULTIHOP_RELATIONAL_CUES if c in low_q)
        of_count = len(re.findall(r"\b(?:of|from|where|which|whose)\b", low_q))
        if rel_cue_hits == 0 and of_count < 2:
            return None

        q_tokens = {
            w.lower()
            for w in HarmonicDistiller._meaningful_words(user_question)
            if len(w) >= 3
        }
        cq_tokens = {
            w.lower()
            for w in HarmonicDistiller._meaningful_words(current_query)
            if len(w) >= 3
        }
        if len(q_tokens) < 3:
            return None

        cq_specific = cq_tokens - cls._GENERIC_BRIDGE_STOP
        anchor_query_toks = cq_specific if cq_specific else cq_tokens

        def _ep_sort_key(
            item: tuple[int, int, EpisodicRecord],
        ) -> tuple[int, str, int, int, float]:
            ov_spec, pos_idx, ep = item
            s_date = str(ep.metadata.get("session_date") or "")
            s_idx = int(ep.metadata.get("session_idx") or 0)
            t_idx = int(ep.metadata.get("session_turn_index") or 0)
            # Prefer episodes matching specific entity tokens, breaking ties by LATEST chronological update
            return (ov_spec, s_date, s_idx, t_idx, -float(pos_idx))

        candidates: list[tuple[int, int, EpisodicRecord]] = []
        for pos_idx, ep in enumerate(working_set):
            if ep.metadata.get("is_parent_segment"):
                continue
            ep_toks = {
                w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9_\-]{3,}", ep.content_text)
            }
            ov_spec = len(anchor_query_toks & ep_toks)
            if ov_spec >= 1:
                candidates.append((ov_spec, pos_idx, ep))

        if not candidates:
            return None

        max_spec = max(c[0] for c in candidates)
        top_anchors = sorted(
            [c for c in candidates if c[0] >= max(1, max_spec - 1)],
            key=_ep_sort_key,
            reverse=True,
        )

        all_w_lower = [ep.content_text.lower() for ep in working_set]
        for _ov, _pos, anchor_ep in top_anchors[:4]:
            ep_toks = {
                w.lower()
                for w in re.findall(r"[A-Za-zÀ-ÿ0-9_\-]{3,}", anchor_ep.content_text)
            }
            unanswered = q_tokens - ep_toks
            if not unanswered:
                continue

            raw_targets: list[str] = []
            for m in cls._COMPLEMENT_TARGET_RE.finditer(anchor_ep.content_text):
                val = m.group(1).strip().strip(".,;:\"'")
                if val:
                    raw_targets.append(val)
            for ent in HarmonicDistiller._extract_candidate_entities(anchor_ep.content_text):
                if ent and ent not in raw_targets:
                    raw_targets.append(ent)

            for tgt in raw_targets:
                tgt_clean = " ".join(tgt.split())
                if len(tgt_clean) < 3 or len(tgt_clean.split()) > 6:
                    continue
                tgt_toks = {
                    w.lower()
                    for w in re.findall(r"[A-Za-zÀ-ÿ0-9_\-]{2,}", tgt_clean)
                } - cls._GENERIC_BRIDGE_STOP
                if not tgt_toks or tgt_toks.issubset(q_tokens) or tgt_toks.issubset(cq_tokens):
                    continue
                # Check if working_set ALREADY links `tgt_clean` to any unanswered outer question attribute
                tgt_low = tgt_clean.lower()
                already_bridged = any(
                    tgt_low in w_txt
                    and w_txt != anchor_ep.content_text.lower()
                    and any(ut in w_txt for ut in unanswered)
                    for w_txt in all_w_lower
                )
                if already_bridged:
                    continue
                unans_ordered = [
                    w
                    for w in HarmonicDistiller._meaningful_words(user_question)
                    if w.lower() in unanswered
                ][:4]
                cand_q = f"{tgt_clean} {' '.join(unans_ordered)}".strip()
                norm_cq = " ".join(cand_q.lower().split())
                if norm_cq not in queried_history and tgt_low not in queried_history:
                    return PolicyRetrievalDecision(
                        action="RE_QUERY",
                        new_query=cand_q,
                        confidence=0.89,
                        reason=f"Multi-hop bridge RE_QUERY via discovered entity '{tgt_clean}'",
                    )
        return None

    @classmethod
    def _decide_heuristic(
        cls,
        *,
        user_question: str,
        working_set: Sequence[EpisodicRecord],
        frontier: dict[str, EpisodicRecord],
        queried_history: set[str],
        current_query: str = "",
        max_expand_per_step: int = 3,
    ) -> PolicyRetrievalDecision:
        q_tokens = {
            w.lower()
            for w in HarmonicDistiller._meaningful_words(user_question)
            if len(w) >= 3
        }
        w_text = " ".join(
            f"{ep.primary_abstraction} {' '.join(ep.cue_anchors)} {ep.content_text}"
            for ep in working_set
        )
        w_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9_\-]{3,}", w_text)}
        missing_q_tokens = q_tokens - w_tokens

        # Rule 1: Relative / Pointer Reference Detection (prefer EXPAND if target is in Frontier, else RE_QUERY)
        for ep in working_set:
            for pat in cls._POINTER_PATTERNS:
                for m in pat.finditer(ep.content_text):
                    gd = m.groupdict()
                    target = (gd.get("target") or "").strip().rstrip(".,;:")
                    if not target:
                        continue
                    aspect = (gd.get("aspect") or "").strip()
                    if not aspect:
                        tgt_low = {w.lower() for w in target.split()}
                        aspect = " ".join(
                            [w for w in HarmonicDistiller._meaningful_words(user_question) if w.lower() not in tgt_low][:4]
                        )
                    aspect_words = [
                        w.lower()
                        for w in HarmonicDistiller._meaningful_words(aspect)
                        if len(w) >= 3
                    ]
                    target_answered_in_w = any(
                        w_ep.episode_id != ep.episode_id
                        and target.lower() in w_ep.content_text.lower()
                        and (
                            not aspect_words
                            or any(aw in w_ep.content_text.lower() for aw in aspect_words)
                        )
                        for w_ep in working_set
                    )
                    if target_answered_in_w:
                        continue
                    # If Frontier F already contains the pointer target, EXPAND it instead of RE_QUERY
                    target_f_ids = [
                        fid
                        for fid, f_ep in frontier.items()
                        if target.lower() in f_ep.content_text.lower()
                    ]
                    if target_f_ids:
                        return PolicyRetrievalDecision(
                            action="EXPAND",
                            frontier_ids=target_f_ids[:max_expand_per_step],
                            confidence=0.92,
                            reason=f"Expanding frontier memories referencing pointer target '{target}'",
                        )
                    cand_query = f"{target} {aspect}".strip()
                    norm_cand = " ".join(cand_query.lower().split())
                    if norm_cand not in queried_history:
                        return PolicyRetrievalDecision(
                            action="RE_QUERY",
                            new_query=cand_query,
                            confidence=0.90,
                            reason=f"Detected relative pointer to '{target}' in working set; re-querying target directly",
                        )

        # Rule 1b: Multi-hop Bridge-Entity Compositional RE_QUERY (`A -> B -> C`)
        bridge_dec = cls._extract_bridge_requery(
            user_question=user_question,
            current_query=current_query or user_question,
            working_set=working_set,
            queried_history=queried_history,
        )
        if bridge_dec is not None:
            return bridge_dec

        # Rule 2: Prefer EXPAND over RE_QUERY when Frontier has relevant candidates
        if frontier:
            scored_f: list[tuple[float, str]] = []
            for fid, f_ep in frontier.items():
                f_blob = f"{f_ep.primary_abstraction} {' '.join(f_ep.cue_anchors)} {f_ep.content_text}"
                f_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9_\-]{3,}", f_blob)}
                missing_hits = len(missing_q_tokens & f_tokens)
                q_hits = len(q_tokens & f_tokens)
                novel_tokens = len(f_tokens - w_tokens)
                score = (missing_hits * 3.0) + (q_hits * 1.0) + min(1.5, novel_tokens * 0.1)
                if missing_hits > 0 or (q_hits > 0 and novel_tokens >= 2):
                    scored_f.append((score, fid))
            if scored_f:
                scored_f.sort(key=lambda item: item[0], reverse=True)
                chosen_ids = [fid for _s, fid in scored_f[:max_expand_per_step]]
                return PolicyRetrievalDecision(
                    action="EXPAND",
                    frontier_ids=chosen_ids,
                    confidence=0.88,
                    reason=f"Expanding {len(chosen_ids)} cue-linked frontier memories covering additional query facets",
                )

        # Rule 3: Focused RE_QUERY on uncovered multi-concept clauses if initial query missed them
        if len(missing_q_tokens) >= 2:
            focused_q = " ".join(sorted(missing_q_tokens)[:4])
            norm_fq = " ".join(focused_q.lower().split())
            if norm_fq and norm_fq not in queried_history:
                return PolicyRetrievalDecision(
                    action="RE_QUERY",
                    new_query=focused_q,
                    confidence=0.76,
                    reason=f"Re-querying uncovered question concepts: {focused_q}",
                )

        return PolicyRetrievalDecision(
            action="STOP",
            confidence=0.95,
            reason="Working set sufficiently covers query concepts and cue frontier is exhausted",
        )

    async def _decide_step(
        self,
        *,
        user_question: str,
        current_query: str,
        working_set: Sequence[EpisodicRecord],
        frontier: dict[str, EpisodicRecord],
        step: int,
        trace: Sequence[PolicyRetrievalStep],
        queried_history: set[str],
    ) -> PolicyRetrievalDecision:
        if self.grpo_controller is not None:
            grpo_dec = await self.grpo_controller.decide(
                user_question=user_question,
                working_set=working_set,
                frontier=frontier,
                step=step,
                max_steps=self.max_steps,
                queried_history=queried_history,
                embedder=self.embedder,
                emb_cache=self._grpo_emb_cache,
            )
            if grpo_dec.action == "STOP" and step <= max(2, self.max_steps - 1):
                bridge_dec = self._extract_bridge_requery(
                    user_question=user_question,
                    current_query=current_query,
                    working_set=working_set,
                    queried_history=queried_history,
                    min_chain_operators=2,
                )
                if bridge_dec is not None:
                    return bridge_dec
            return grpo_dec
        if self.policy_llm_fn is not None:
            frontier_text, alias_map = self._format_frontier_with_aliases(frontier)
            prompt = ITERATIVE_POLICY_PROMPT.format(
                user_question=user_question,
                current_query=current_query,
                step=step,
                max_steps=self.max_steps,
                working_set_summary=self._format_working_set(working_set),
                frontier_summary=frontier_text,
                trace_summary="\n".join(
                    f"Step {t.step}: {t.action} (query='{t.query}', W={t.working_set_count}, F={t.frontier_size}) - {t.reason}"
                    for t in trace
                ),
            )
            raw = await self.policy_llm_fn(prompt)
            parsed = dict(HarmonicAtomicFactDistiller._parse_json_payload(raw))
            raw_act = str(parsed.get("action") or "").strip().upper().replace("-", "_")
            if raw_act == "REQUERY":
                raw_act = "RE_QUERY"
            if raw_act in ("EXPAND", "RE_QUERY", "STOP"):
                parsed["action"] = raw_act
            elif parsed.get("frontier_ids"):
                parsed["action"] = "EXPAND"
            elif str(parsed.get("new_query") or "").strip():
                parsed["action"] = "RE_QUERY"
            elif "answer" in parsed:
                parsed["action"] = "STOP"
                parsed.setdefault("reason", "Working set already answers the question")
            else:
                return self._decide_heuristic(
                    user_question=user_question,
                    working_set=working_set,
                    frontier=frontier,
                    queried_history=queried_history,
                )
            try:
                decision = PolicyRetrievalDecision.model_validate(parsed)
            except ValidationError:
                return self._decide_heuristic(
                    user_question=user_question,
                    working_set=working_set,
                    frontier=frontier,
                    queried_history=queried_history,
                )
            if decision.action == "EXPAND":
                valid_ids: list[str] = []
                for fid in decision.frontier_ids:
                    key = str(fid).strip().strip("[]()")
                    mapped = alias_map.get(key) or alias_map.get(key.lower())
                    if mapped and mapped in frontier and mapped not in valid_ids:
                        valid_ids.append(mapped)
                if not valid_ids and frontier:
                    heur = self._decide_heuristic(
                        user_question=user_question,
                        working_set=working_set,
                        frontier=frontier,
                        queried_history=queried_history,
                    )
                    if heur.action == "EXPAND" and heur.frontier_ids:
                        valid_ids = [fid for fid in heur.frontier_ids if fid in frontier]
                    else:
                        valid_ids = [next(iter(frontier.keys()))]
                decision.frontier_ids = valid_ids
            elif decision.action == "RE_QUERY":
                norm_nq = " ".join(decision.new_query.strip().lower().split())
                if not norm_nq or norm_nq in queried_history:
                    return PolicyRetrievalDecision(
                        action="STOP",
                        confidence=0.80,
                        reason="Avoided duplicate or empty RE_QUERY",
                    )
            elif decision.action == "STOP":
                heur = self._decide_heuristic(
                    user_question=user_question,
                    working_set=working_set,
                    frontier=frontier,
                    queried_history=queried_history,
                )
                if "pointer" in heur.reason.lower() and not any(
                    t.action == "RE_QUERY" for t in trace
                ):
                    return heur
                if step == 1 and heur.action == "EXPAND" and heur.frontier_ids:
                    return heur
            return decision

        return self._decide_heuristic(
            user_question=user_question,
            current_query=current_query,
            working_set=working_set,
            frontier=frontier,
            queried_history=queried_history,
        )

    async def retrieve(
        self,
        *,
        ctx: PlatformTenantContext,
        query: str,
        query_mode: HarmonicQueryMode = HarmonicQueryMode.BOTH,
        top_k: int = 6,
        decompose_query: bool = False,
        enable_relevance_filter: bool = False,
        hydrate_parent_segments: bool = False,
        max_parent_segments: int = 10,
        max_hydration_tokens: int | str | None = None,
        collapse_covered_children: bool = False,
        hydrate_session_window: bool = False,
        chronological_order: bool = False,
        max_filtered_k: int | None = None,
        query_decomposer_llm_fn: Callable[[str], Awaitable[str | dict[str, Any]]] | None = None,
        relevance_filter_llm_fn: Callable[[str], Awaitable[str | dict[str, Any]]] | None = None,
    ) -> tuple[list[EpisodicRecord], list[PolicyRetrievalStep]]:
        """
        Executes iterative frontier retrieval returning `(working_set, retrieval_trace)`.
        """
        self.expander.reset()
        trace: list[PolicyRetrievalStep] = []
        queried_history: set[str] = {" ".join(query.strip().lower().split())}

        plan: DecomposedQueryPlan | None = None
        if decompose_query:
            td = time.perf_counter()
            plan = await HarmonicQueryDecomposer.decompose(
                query, llm_fn=query_decomposer_llm_fn
            )
            for sq in plan.sub_queries:
                queried_history.add(" ".join(sq.strip().lower().split()))
            trace.append(
                PolicyRetrievalStep(
                    step=0,
                    action="DECOMPOSE_QUERY",
                    query=" | ".join(plan.sub_queries),
                    working_set_count=0,
                    frontier_size=0,
                    reason=(
                        f"Decomposed into {len(plan.sub_queries)} sub-queries and "
                        f"{len(plan.exact_phrases)} exact phrases"
                    ),
                    duration_ms=round((time.perf_counter() - td) * 1000.0, 2),
                )
            )

        # Step 0: Mandatory initial Harmonic Weighted-RRF retrieval + Frontier construction
        t0 = time.perf_counter()
        if plan is not None and (plan.is_compound or len(plan.sub_queries) > 1 or plan.exact_phrases):
            working_set = await HarmonicWeightedRRF.retrieve_multi_query(
                ctx=ctx,
                seed_store=self.seed_store,
                embedder=self.embedder,
                plan=plan,
                query_mode=query_mode,
                limit=top_k,
            )
        else:
            working_set = await HarmonicWeightedRRF.retrieve_episodes(
                ctx=ctx,
                seed_store=self.seed_store,
                embedder=self.embedder,
                query_text=query,
                query_mode=query_mode,
                limit=top_k,
            )
        frontier: dict[str, EpisodicRecord] = {}
        frontier = await self.expander.build_frontier(ctx, frontier, working_set)
        trace.append(
            PolicyRetrievalStep(
                step=0,
                action="INIT_RETRIEVE",
                query=query,
                working_set_count=len(working_set),
                frontier_size=len(frontier),
                added_ids=[ep.episode_id for ep in working_set],
                reason="Initial Harmonic Weighted-RRF retrieval and cue-anchor frontier build",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        )

        current_query = query
        for step_idx in range(1, self.max_steps + 1):
            ts = time.perf_counter()
            decision = await self._decide_step(
                user_question=query,
                current_query=current_query,
                working_set=working_set,
                frontier=frontier,
                step=step_idx,
                trace=trace,
                queried_history=queried_history,
            )

            if decision.action == "STOP":
                trace.append(
                    PolicyRetrievalStep(
                        step=step_idx,
                        action="STOP",
                        query=current_query,
                        working_set_count=len(working_set),
                        frontier_size=len(frontier),
                        reason=decision.reason,
                        confidence=decision.confidence,
                        duration_ms=round((time.perf_counter() - ts) * 1000.0, 2),
                    )
                )
                break

            if decision.action == "EXPAND":
                chosen = [
                    frontier[fid] for fid in decision.frontier_ids if fid in frontier
                ]
                added_ids: list[str] = []
                if chosen:
                    existing_ids = {ep.episode_id for ep in working_set}
                    for mem in chosen:
                        frontier.pop(mem.episode_id, None)
                        if mem.episode_id not in existing_ids:
                            working_set.append(mem)
                            existing_ids.add(mem.episode_id)
                            added_ids.append(mem.episode_id)
                    frontier = await self.expander.build_frontier(ctx, frontier, chosen)
                trace.append(
                    PolicyRetrievalStep(
                        step=step_idx,
                        action="EXPAND",
                        query=current_query,
                        working_set_count=len(working_set),
                        frontier_size=len(frontier),
                        added_ids=added_ids,
                        reason=decision.reason,
                        confidence=decision.confidence,
                        duration_ms=round((time.perf_counter() - ts) * 1000.0, 2),
                    )
                )
                if not added_ids:
                    break
                continue

            if decision.action == "RE_QUERY":
                current_query = decision.new_query.strip() or current_query
                queried_history.add(" ".join(current_query.lower().split()))
                new_entries = await HarmonicWeightedRRF.retrieve_episodes(
                    ctx=ctx,
                    seed_store=self.seed_store,
                    embedder=self.embedder,
                    query_text=current_query,
                    query_mode=query_mode,
                    limit=top_k,
                )
                existing_ids = {ep.episode_id for ep in working_set}
                added_ids = []
                novel_entries: list[EpisodicRecord] = []
                for ne in new_entries:
                    if ne.episode_id not in existing_ids:
                        working_set.append(ne)
                        existing_ids.add(ne.episode_id)
                        added_ids.append(ne.episode_id)
                        novel_entries.append(ne)
                    frontier.pop(ne.episode_id, None)
                if novel_entries:
                    frontier = await self.expander.build_frontier(ctx, frontier, novel_entries)
                trace.append(
                    PolicyRetrievalStep(
                        step=step_idx,
                        action="RE_QUERY",
                        query=current_query,
                        working_set_count=len(working_set),
                        frontier_size=len(frontier),
                        added_ids=added_ids,
                        reason=decision.reason,
                        confidence=decision.confidence,
                        duration_ms=round((time.perf_counter() - ts) * 1000.0, 2),
                    )
                )
                continue

        if hydrate_session_window and working_set:
            tn = time.perf_counter()
            working_set, neighbor_ids = await self.expander.hydrate_adjacent_turns(
                ctx,
                working_set,
                anchor_top_n=min(top_k, 5),
                max_neighbors=min(6, max(4, top_k // 2)),
            )
            if neighbor_ids:
                trace.append(
                    PolicyRetrievalStep(
                        step=len(trace),
                        action="HYDRATE_NEIGHBORS",
                        query=query,
                        working_set_count=len(working_set),
                        frontier_size=len(frontier),
                        added_ids=neighbor_ids,
                        reason=f"Hydrated {len(neighbor_ids)} adjacent session turn(s)",
                        duration_ms=round((time.perf_counter() - tn) * 1000.0, 2),
                    )
                )

        if hydrate_parent_segments:
            th = time.perf_counter()
            working_set, parent_ids = await self.expander.hydrate_parent_segments(
                ctx,
                working_set,
                max_parents=max_parent_segments,
                collapse_covered_children=collapse_covered_children,
                query=query,
                max_hydration_tokens=max_hydration_tokens,
            )
            if parent_ids or self.expander.last_resolved_hydration_budget is not None:
                budget_suffix = ""
                if self.expander.last_median_parent_tokens is not None:
                    budget_suffix = (
                        f" (auto_budget={self.expander.last_resolved_hydration_budget} tokens, "
                        f"median_parent={self.expander.last_median_parent_tokens} tokens)"
                    )
                trace.append(
                    PolicyRetrievalStep(
                        step=len(trace),
                        action="HYDRATE_PARENTS",
                        query=query,
                        working_set_count=len(working_set),
                        frontier_size=len(frontier),
                        added_ids=parent_ids,
                        reason=f"Hydrated {len(parent_ids)} linked parent topical conversation segment(s){budget_suffix}",
                        duration_ms=round((time.perf_counter() - th) * 1000.0, 2),
                    )
                )

        if enable_relevance_filter and working_set:
            tf = time.perf_counter()
            before_cnt = len(working_set)
            floor_k = min(top_k, len(working_set)) if relevance_filter_llm_fn is not None else 0
            working_set, dropped_cnt = await HarmonicRelevanceFilter.filter_and_rerank(
                query=query,
                episodes=working_set,
                decomposed_plan=plan,
                llm_fn=relevance_filter_llm_fn,
                max_keep=max_filtered_k,
                min_keep_count=floor_k,
                chronological_order=chronological_order,
            )
            trace.append(
                PolicyRetrievalStep(
                    step=len(trace),
                    action="RELEVANCE_FILTER",
                    query=query,
                    working_set_count=len(working_set),
                    frontier_size=len(frontier),
                    reason=f"1-3 relevance filter kept {len(working_set)}/{before_cnt} memories (dropped {dropped_cnt} score=1 noise)",
                    duration_ms=round((time.perf_counter() - tf) * 1000.0, 2),
                )
            )
        elif chronological_order and working_set:
            working_set = HarmonicRelevanceFilter.sort_chronologically(working_set)

        return working_set[: max(top_k, len(working_set))], trace

__all__ = [
    "ATOMIC_FACT_DISTILL_PROMPT_TEMPLATE",
    "ConceptAbstractionConsolidator",
    "DistilledAtomicFact",
    "HarmonicAtomicFactDistiller",
    "HarmonicDistiller",
    "HarmonicDocumentProcessor",
    "HarmonicFrontierExpander",
    "HarmonicQueryDecomposer",
    "HarmonicRelevanceFilter",
    "HarmonicWeightedRRF",
    "ITERATIVE_POLICY_PROMPT",
    "IterativePolicyRetriever",
    "MEMORY_RELEVANCE_FILTER_PROMPT",
    "QUERY_DECOMPOSE_PROMPT_TEMPLATE",
    "SEGMENTATION_PROMPT_TEMPLATE",
    "TopicalConversationSegmenter",
    "_SimpleHTMLSectionParser",
]
