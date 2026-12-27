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
import csv
from datetime import date, datetime, timezone
from html.parser import HTMLParser
import io
import json
import math
import re
import time
from typing import Any, Awaitable, Callable, Sequence
import xml.etree.ElementTree as ET
import zipfile
import zlib

from pydantic import ValidationError

from .models import (
    DecomposedQueryPlan,
    DocumentSectionEntry,
    EpisodicRecord,
    ExtractionPayload,
    HarmonicCueAnchorRecord,
    HarmonicQueryMode,
    PlatformTenantContext,
    PolicyRetrievalDecision,
    PolicyRetrievalStep,
    TopicalSegment,
)
from .ports import EmbeddingAdapter, EpisodicAndSeedStoreAdapter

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


class HarmonicDistiller:
    """
    Distills raw episodic turns and ontology `ExtractionPayload`s into:
      - `primary_abstraction` (6-10 word entity-anchored canonical topic phrase)
      - `cue_anchors` (1-4 distinct 2-5 word `[Main Entity] + [Key Aspect]` semantic hooks)
    """

    _LEAD_IN_PATTERNS = (
        re.compile(r"^(?:hi|hello|hey|FYI|fyi|note|please note|just letting you know|update)\s*[,:\-!]\s*", re.I),
        re.compile(r"^(?:user|assistant|agent|system)\s*:\s*", re.I),
    )
    _STOPWORDS = frozenset(
        {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "if",
            "then",
            "than",
            "that",
            "this",
            "these",
            "those",
            "with",
            "from",
            "into",
            "onto",
            "for",
            "about",
            "over",
            "under",
            "after",
            "before",
            "during",
            "while",
            "where",
            "when",
            "what",
            "which",
            "who",
            "whom",
            "whose",
            "why",
            "how",
            "was",
            "were",
            "is",
            "are",
            "am",
            "be",
            "been",
            "being",
            "has",
            "have",
            "had",
            "did",
            "does",
            "do",
            "will",
            "would",
            "should",
            "could",
            "might",
            "must",
            "can",
            "may",
            "very",
            "really",
            "just",
            "also",
            "only",
            "some",
            "more",
            "most",
            "other",
            "such",
            "there",
            "their",
            "they",
            "them",
            "his",
            "her",
            "hers",
            "him",
            "he",
            "she",
            "it",
            "its",
            "our",
            "ours",
            "your",
            "yours",
            "you",
            "me",
            "my",
            "mine",
            "we",
            "us",
            "to",
            "in",
            "on",
            "at",
            "by",
            "of",
            "as",
            "so",
            "up",
            "out",
            "no",
            "not",
            "all",
            "any",
            "hey",
            "hi",
            "hello",
            "wow",
            "yeah",
            "yep",
            "nope",
            "cool",
            "good",
            "great",
            "nice",
            "awesome",
            "thanks",
            "thank",
            "oh",
            "ah",
            "haha",
            "lol",
            "well",
            "sure",
            "okay",
            "ok",
            "anything",
            "something",
            "nothing",
            "everything",
        }
    )
    _NON_ENTITY_WORDS = frozenset(
        {
            "policy",
            "guardrail",
            "lesson",
            "hypothesis",
            "pending",
            "completed",
            "routine",
            "hey",
            "hi",
            "hello",
            "wow",
            "yeah",
            "yep",
            "cool",
            "good",
            "great",
            "nice",
            "awesome",
            "thanks",
            "thank",
            "love",
            "happy",
            "glad",
            "sorry",
            "sure",
            "well",
            "also",
            "just",
            "today",
            "yesterday",
            "tomorrow",
            "yes",
            "no",
        }
    )
    # Explicit identifier tokens like ORD-88410, FC-Dallas-03, payment-router-01, Project Nexus
    _ID_TOKEN_RE = re.compile(
        r"\b(?:[A-Z]{2,}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[a-z]{3,}(?:-[a-z0-9]+){1,3}|[A-Z][a-z]+(?:\s+[A-Z][a-z0-9]+){0,2})\b"
    )
    _CLAUSE_SPLIT_RE = re.compile(
        r"(?:\s*[;|]\s*|\.\s+|\s+(?:because|after|due to|while|and also|and flagged|and requested|but|whereas)\s+)",
        re.I,
    )

    @classmethod
    def _clean_text(cls, text: str) -> str:
        s = " ".join(text.strip().split())
        for pat in cls._LEAD_IN_PATTERNS:
            s = pat.sub("", s).strip()
        return s

    @classmethod
    def _extract_anchor_entities(
        cls, text: str, payload: ExtractionPayload | None
    ) -> list[str]:
        anchors: list[str] = []
        if payload:
            for ent in payload.entities:
                name = ent.canonical_name.strip()
                if name and name not in anchors:
                    anchors.append(name)
            for fact in payload.facts:
                for name in (fact.source_entity.strip(), fact.target_entity.strip()):
                    if name and name not in anchors:
                        anchors.append(name)

        for m in cls._ID_TOKEN_RE.finditer(text):
            cand = m.group(0).strip()
            # Strip leading conversational interjections from multi-word capitalized matches ("Hey Mel" -> "Mel")
            parts = cand.split()
            while parts and (
                parts[0].lower() in cls._STOPWORDS or parts[0].lower() in cls._NON_ENTITY_WORDS
            ):
                parts.pop(0)
            while parts and (
                parts[-1].lower() in cls._STOPWORDS or parts[-1].lower() in cls._NON_ENTITY_WORDS
            ):
                parts.pop()
            cand = " ".join(parts).strip()
            if not cand or cand.lower() in cls._STOPWORDS or cand.lower() in cls._NON_ENTITY_WORDS or len(cand) < 3:
                continue
            if cand not in anchors:
                anchors.append(cand)
        return anchors[:5]

    @classmethod
    def _extract_candidate_entities(cls, text: str) -> list[str]:
        return cls._extract_anchor_entities(text, None)

    @classmethod
    def distill_primary_abstraction(cls, text: str, max_words: int = 10) -> str:
        primary, _cues = cls.distill(text, payload=None, max_cues=1)
        words = primary.split()
        return " ".join(words[:max_words]).rstrip(".,;:")

    @classmethod
    def distill_cue_anchors(
        cls,
        text: str,
        primary_abstraction: str = "",
        max_cues: int = 4,
    ) -> list[str]:
        _primary, cues = cls.distill(text, payload=None, max_cues=max_cues + 1)
        if primary_abstraction:
            p_norm = " ".join(primary_abstraction.strip().lower().split())
            cues = [c for c in cues if " ".join(c.lower().split()) != p_norm]
        return cues[:max_cues]

    @classmethod
    def _meaningful_words(cls, phrase: str, exclude: set[str] | None = None) -> list[str]:
        excl = exclude or set()
        words: list[str] = []
        for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]*", phrase):
            low = tok.lower()
            if low in cls._STOPWORDS or low in excl or len(low) < 2:
                continue
            words.append(tok)
        return words

    @classmethod
    def distill(
        cls,
        content_text: str,
        payload: ExtractionPayload | None = None,
        max_cues: int = 4,
    ) -> tuple[str, list[str]]:
        """
        Returns `(primary_abstraction, cue_anchors)` for an episodic turn.
        """
        cleaned = cls._clean_text(content_text)
        if not cleaned:
            return "", []

        anchors = cls._extract_anchor_entities(cleaned, payload)
        main_entity = anchors[0] if anchors else ""

        # 1. Primary Abstraction (6-10 words, self-contained & entity-anchored)
        primary = ""
        if payload and payload.primary_abstraction.strip():
            words = payload.primary_abstraction.strip().split()
            primary = " ".join(words[:12]).rstrip(".,;:")

        if not primary and payload and payload.facts:
            f0 = payload.facts[0]
            pred_human = f0.predicate.lower().replace("_", " ")
            primary = f"{f0.source_entity} {pred_human} {f0.target_entity}"
            if len(payload.facts) > 1:
                f1 = payload.facts[1]
                extra = f"and {f1.target_entity}"
                if len((primary + " " + extra).split()) <= 11:
                    primary = f"{primary} {extra}"

        if not primary:
            clauses = [c.strip() for c in cls._CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]
            first_clause = clauses[0] if clauses else cleaned
            clause_words = first_clause.split()
            if len(clause_words) <= 10:
                primary = first_clause.rstrip(".,;:")
            else:
                salient = cls._meaningful_words(first_clause)
                if main_entity:
                    ent_tokens = set(main_entity.lower().split())
                    rest = [w for w in salient if w.lower() not in ent_tokens][:7]
                    primary = f"{main_entity} {' '.join(rest)}".strip()
                else:
                    primary = " ".join(salient[:9]).strip()
            if not primary:
                primary = " ".join(cleaned.split()[:9]).rstrip(".,;:")

        primary_norm = " ".join(primary.lower().split())
        primary_token_set = {w.lower() for w in re.findall(r"[A-Za-z0-9_\-]+", primary)}

        # 2. Cue Anchors (1-4 distinct 2-5 word `[Main Entity] + [Key Aspect]` phrases)
        raw_cues: list[str] = []
        if payload and payload.cue_anchors:
            for c in payload.cue_anchors:
                cs = " ".join(c.strip().split()).rstrip(".,;:")
                if cs:
                    raw_cues.append(cs)

        # Ontology fact & entity facet cues
        if payload:
            for fact in payload.facts:
                pred_words = [
                    w for w in fact.predicate.lower().split("_") if w not in cls._STOPWORDS and len(w) > 2
                ]
                aspect = " ".join(pred_words[:2])
                if fact.source_entity and aspect:
                    raw_cues.append(f"{fact.source_entity} {aspect}")
                if fact.target_entity and aspect:
                    raw_cues.append(f"{fact.target_entity} {aspect}")
            for ent in payload.entities:
                cls_tail = ent.entity_class.split(":")[-1]
                cls_words = re.sub(r"([a-z])([A-Z])", r"\1 \2", cls_tail).lower().strip()
                if ent.canonical_name and cls_words and cls_words not in ("object", "concept", "actor", "thing"):
                    raw_cues.append(f"{ent.canonical_name} {cls_words}")

        # Multi-clause secondary facet cues (perspectives beyond the first clause / primary abstraction)
        clauses = [c.strip() for c in cls._CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]
        ent_prefix = main_entity
        ent_low_tokens = {w.lower() for w in ent_prefix.split()} if ent_prefix else set()
        for idx, clause in enumerate(clauses):
            aspect_words = cls._meaningful_words(clause, exclude=ent_low_tokens)
            # For clause 0, prefer tail aspect words not already dominating primary_abstraction
            if idx == 0 and len(aspect_words) > 3:
                novel_tail = [w for w in aspect_words if w.lower() not in primary_token_set]
                chosen = (novel_tail or aspect_words[-2:])[:3]
            else:
                chosen = aspect_words[:3]
            if not chosen:
                continue
            if ent_prefix:
                cue_cand = f"{ent_prefix} {' '.join(chosen)}"
                raw_cues.append(cue_cand)
            elif payload is not None and len(chosen) >= 2:
                raw_cues.append(" ".join(chosen[:4]))

        # Pair secondary entities with key aspect words for cross-entity bridging
        for sec_ent in anchors[1:3]:
            sec_low = {w.lower() for w in sec_ent.split()}
            aspect_words = [
                w for w in cls._meaningful_words(cleaned, exclude=sec_low | ent_low_tokens)
            ][:2]
            if aspect_words:
                raw_cues.append(f"{sec_ent} {' '.join(aspect_words)}")

        # Filter & deduplicate cues:
        # - 2 to 5 words
        # - Not identical to primary_abstraction
        # - Distinct facets (avoid near-duplicate token sets)
        final_cues: list[str] = []
        seen_token_sets: list[set[str]] = []
        for cand in raw_cues:
            words = cand.split()
            if len(words) < 2:
                continue
            if len(words) > 5:
                cand = " ".join(words[:5])
                words = cand.split()
            cand_norm = " ".join(cand.lower().split())
            if cand_norm == primary_norm:
                continue
            tset = {w.lower() for w in words}
            if any(
                len(tset & prev) / max(1, min(len(tset), len(prev))) >= 0.80
                for prev in seen_token_sets
            ):
                continue
            final_cues.append(cand)
            seen_token_sets.append(tset)
            if len(final_cues) >= max_cues:
                break

        return primary, final_cues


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
        seed_store: EpisodicAndSeedStoreAdapter,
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
            if ep.metadata.get("reconciled_status") == "SUPERSEDED":
                continue
            exp_ts = ep.expires_at or ep.metadata.get("expires_at")
            if exp_ts and str(exp_ts) <= now_iso:
                continue
            active.append(ep)
        return active

    @classmethod
    async def retrieve_multi_query(
        cls,
        *,
        ctx: PlatformTenantContext,
        seed_store: EpisodicAndSeedStoreAdapter,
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
        seed_store: EpisodicAndSeedStoreAdapter,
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
        seed_store: EpisodicAndSeedStoreAdapter,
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


SEGMENTATION_PROMPT_TEMPLATE = """You are a conversation segmentation specialist.
Group consecutive messages in the conversation below into coherent topical episodes (typically 2-8 messages each).
Split at topic shifts, explicit transitions ("by the way", "switching gears"), or setting/task changes.
Cover every 1-based message index from 1..{num_messages} exactly once.
Return STRICT JSON:
{{"episodes": [{{"topic": "concise 4-8 word topic", "indices": [1, 2]}}]}}

Messages:
{formatted_messages}
"""

QUERY_DECOMPOSE_PROMPT_TEMPLATE = """You are a Memory Query Decomposer.
Break the user question below into targeted retrieval probes for a conversation/knowledge memory store:
1. `sub_queries`: 1 to 3 concise (5-12 words), self-contained search queries covering each entity, event, relationship hop, or time facet needed to answer the question.
2. `exact_phrases`: 1 to 4 short (1-4 words) named entities, identifiers, or distinctive topic nouns.
Return STRICT JSON:
{{"sub_queries": ["..."], "exact_phrases": ["..."]}}

Question:
{query}
"""

MEMORY_RELEVANCE_FILTER_PROMPT = """You are a Memory Relevance Evaluator.
Rate each retrieved memory (`M1`, `M2`, ...) against the UserQuery on a 1-3 scale:
- 3: Directly contains facts, dates, events, or answers needed for UserQuery (including an answer or question in a two-turn exchange about UserQuery).
- 2: Useful supporting context, bridge fact, or background relevant to UserQuery.
- 1: Unrelated topic or distractor from a different event/date that does NOT help answer UserQuery.
Return STRICT JSON matching:
{{"scores": [{{"id": "M1", "score": 1 | 2 | 3}}]}}

UserQuery: {query}

Memories:
{memories_block}
"""


class TopicalConversationSegmenter:
    """
    Hybrid Topical Conversation Segmenter.

    Capabilities:
      - Hybrid zero-LLM engine combining discourse-transition markers, temporal gaps,
        entity-set shifts, and optional adjacent-turn embedding cosine drops.
      - Pluggable `segmenter_llm_fn` with automatic 100%-coverage index repair (never
        discards segmentation or drops turns if an LLM omits or duplicates an index).
    """

    _TRANSITION_RE = re.compile(
        r"\b(?:by\s+the\s+way|btw|changing\s+the\s+subject|on\s+another\s+note|"
        r"switching\s+gears|moving\s+on(?:\s+to)?|separately\b|unrelated\s+question|"
        r"different\s+topic|next\s+topic|new\s+topic|speaking\s+of\s+something\s+else)\b",
        re.I,
    )

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    @classmethod
    def _repair_indices(
        cls, raw_episodes: list[dict[str, Any]], num_messages: int
    ) -> list[tuple[str, list[int]]]:
        seen: set[int] = set()
        cleaned: list[tuple[str, list[int]]] = []
        for item in raw_episodes:
            topic = str(item.get("topic") or "").strip() or "Conversation segment"
            idxs: list[int] = []
            for raw_i in item.get("indices") or []:
                try:
                    zero_i = int(raw_i) - 1
                except (TypeError, ValueError):
                    continue
                if 0 <= zero_i < num_messages and zero_i not in seen:
                    seen.add(zero_i)
                    idxs.append(zero_i)
            if idxs:
                cleaned.append((topic, sorted(idxs)))

        missing = [i for i in range(num_messages) if i not in seen]
        for m_idx in missing:
            if not cleaned:
                cleaned.append(("Conversation segment", [m_idx]))
                continue
            # Attach missing turn to closest adjacent segment
            best_seg = min(
                range(len(cleaned)),
                key=lambda s_i: min(abs(m_idx - x) for x in cleaned[s_i][1]),
            )
            topic, idxs = cleaned[best_seg]
            cleaned[best_seg] = (topic, sorted([*idxs, m_idx]))

        cleaned.sort(key=lambda pair: pair[1][0])
        return cleaned

    @classmethod
    async def segment_turns(
        cls,
        turns: Sequence[dict[str, Any]],
        *,
        embedder: EmbeddingAdapter | None = None,
        segmenter_llm_fn: Callable[[str], Awaitable[str | dict[str, Any]]] | None = None,
        min_turns_per_segment: int = 2,
        max_turns_per_segment: int = 8,
        max_segment_chars: int = 3200,
        time_gap_minutes: float = 30.0,
        similarity_drop_threshold: float = 0.18,
    ) -> list[TopicalSegment]:
        """
        Segments `turns` (`[{"author": ..., "text": ..., "timestamp": optional}]`) into
        coherent `TopicalSegment` episodes covering every turn `[0 .. len(turns)-1]`.
        """
        n = len(turns)
        if n == 0:
            return []
        if n == 1:
            txt = str(turns[0].get("text") or "").strip()
            return [
                TopicalSegment(
                    segment_index=0,
                    topic=HarmonicDistiller.distill_primary_abstraction(txt),
                    turn_indices=[0],
                    combined_text=f"{turns[0].get('author', 'user')}: {txt}",
                    shift_reason="single_turn",
                )
            ]

        if segmenter_llm_fn is not None:
            formatted = "\n".join(
                f"[{i + 1}] {t.get('author', 'user')}: {t.get('text', '')}"
                for i, t in enumerate(turns)
            )
            prompt = SEGMENTATION_PROMPT_TEMPLATE.format(
                num_messages=n, formatted_messages=formatted
            )
            raw = await segmenter_llm_fn(prompt)
            if isinstance(raw, str):
                cleaned_json = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                parsed = json.loads(cleaned_json)
            else:
                parsed = dict(raw)
            repaired = cls._repair_indices(list(parsed.get("episodes") or []), n)
            out_llm: list[TopicalSegment] = []
            for s_idx, (topic, idxs) in enumerate(repaired):
                comb = "\n".join(
                    f"{turns[i].get('author', 'user')}: {str(turns[i].get('text', '')).strip()}"
                    for i in idxs
                )
                out_llm.append(
                    TopicalSegment(
                        segment_index=s_idx,
                        topic=topic or HarmonicDistiller.distill_primary_abstraction(comb),
                        turn_indices=idxs,
                        combined_text=comb,
                        shift_reason="llm_segmented",
                    )
                )
            return out_llm

        # Optional turn embeddings for semantic-shift detection
        vecs: list[list[float]] = []
        if embedder is not None:
            vecs = list(
                await asyncio.gather(
                    *[embedder.embed(str(t.get("text") or "")) for t in turns]
                )
            )

        token_sets: list[set[str]] = []
        entity_sets: list[set[str]] = []
        timestamps: list[datetime | None] = []
        for t in turns:
            txt = str(t.get("text") or "")
            token_sets.append(
                {w.lower() for w in HarmonicDistiller._meaningful_words(txt) if len(w) >= 3}
            )
            entity_sets.append(
                {e.lower() for e in HarmonicDistiller._extract_candidate_entities(txt)}
            )
            ts_val = t.get("timestamp")
            parsed_dt: datetime | None = None
            if isinstance(ts_val, datetime):
                parsed_dt = ts_val
            elif isinstance(ts_val, (int, float)) and ts_val > 0:
                parsed_dt = datetime.fromtimestamp(float(ts_val), tz=timezone.utc)
            elif isinstance(ts_val, str) and ts_val.strip():
                try:
                    parsed_dt = datetime.fromisoformat(ts_val.replace("Z", "+00:00"))
                except ValueError:
                    parsed_dt = None
            timestamps.append(parsed_dt)

        segments_raw: list[tuple[list[int], str]] = []
        curr_indices: list[int] = [0]
        curr_chars: int = len(str(turns[0].get("text") or ""))
        curr_reason = "initial"

        for idx in range(1, n):
            txt = str(turns[idx].get("text") or "")
            split_reason = ""

            # 1. Explicit transition phrase always breaks topic (even after 1 turn)
            if cls._TRANSITION_RE.search(txt):
                split_reason = "discourse_transition"

            # 2. Hard max segment length or character/token budget cap (once min_turns_per_segment is met)
            elif len(curr_indices) >= max_turns_per_segment:
                split_reason = "max_segment_length"
            elif (
                max_segment_chars > 0
                and len(curr_indices) >= min_turns_per_segment
                and (curr_chars + len(txt)) > max_segment_chars
            ):
                split_reason = "max_segment_chars"

            # 3. Significant time lapse between turns
            elif (
                timestamps[idx] is not None
                and timestamps[idx - 1] is not None
                and (
                    abs((timestamps[idx] - timestamps[idx - 1]).total_seconds()) / 60.0  # type: ignore[operator]
                )
                >= time_gap_minutes
            ):
                split_reason = "time_gap"

            # 4. Semantic & entity topic shift once current segment has `min_turns_per_segment`
            elif len(curr_indices) >= min_turns_per_segment:
                seg_tokens = set().union(*(token_sets[i] for i in curr_indices))
                seg_entities = set().union(*(entity_sets[i] for i in curr_indices))
                curr_toks = token_sets[idx]
                curr_ents = entity_sets[idx]

                tok_overlap = len(seg_tokens & curr_toks) / max(1, len(curr_toks))
                ent_disjoint = bool(seg_entities and curr_ents and not (seg_entities & curr_ents))
                vec_sim = (
                    cls._cosine(vecs[idx - 1], vecs[idx]) if len(vecs) == n else 1.0
                )

                if ent_disjoint and tok_overlap < 0.20:
                    split_reason = "entity_and_lexical_shift"
                elif tok_overlap == 0.0 and len(curr_toks) >= 3 and vec_sim < similarity_drop_threshold:
                    split_reason = "semantic_shift"

            if split_reason:
                segments_raw.append((curr_indices, curr_reason))
                curr_indices = [idx]
                curr_chars = len(txt)
                curr_reason = split_reason
            else:
                curr_indices.append(idx)
                curr_chars += len(txt)

        if curr_indices:
            segments_raw.append((curr_indices, curr_reason))

        out: list[TopicalSegment] = []
        for s_idx, (idxs, reason) in enumerate(segments_raw):
            comb = "\n".join(
                f"{turns[i].get('author', 'user')}: {str(turns[i].get('text', '')).strip()}"
                for i in idxs
            )
            plain_join = " ".join(
                cls._TRANSITION_RE.sub("", str(turns[i].get("text", ""))).strip(" ,.-")
                for i in idxs
            )
            topic = HarmonicDistiller.distill_primary_abstraction(plain_join)
            out.append(
                TopicalSegment(
                    segment_index=s_idx,
                    topic=topic,
                    turn_indices=idxs,
                    combined_text=comb,
                    shift_reason=reason,
                )
            )
        return out


class HarmonicQueryDecomposer:
    """
    Pre-retrieval Multi-Query & Exact-Phrase Decomposer (`QueryGenerator` upgrade).

    Splits compound or multi-intent questions into 1-4 self-contained sub-queries
    plus 2-4 word exact-match entity/aspect phrases without mandatory LLM latency.
    """

    _COMPOUND_SPLIT_RE = re.compile(
        r"(?:\s*;\s*|\?\s+(?=[A-Z])|,\s+and\s+(?=(?:what|who|where|which|when|how|why|is|are|did|does|can|should)\b)|\s+as\s+well\s+as\s+|\s+and\s+also\s+)",
        re.I,
    )
    _QUOTED_RE = re.compile(r"[\"']([^\"']{2,48})[\"']")

    @classmethod
    def extract_exact_phrases(cls, query: str, max_phrases: int = 4) -> list[str]:
        phrases: list[str] = []
        seen: set[str] = set()

        def _add(p: str) -> None:
            cleaned = " ".join(p.strip(" ,.;:?!\"'()").split())
            low = cleaned.lower()
            if len(cleaned) >= 3 and low not in seen:
                seen.add(low)
                phrases.append(cleaned)

        for qm in cls._QUOTED_RE.findall(query):
            _add(qm)
        for ent in HarmonicDistiller._extract_candidate_entities(query):
            _add(ent)
        for cue in HarmonicDistiller.distill_cue_anchors(query, max_cues=max_phrases):
            _add(cue)
        return phrases[:max_phrases]

    @classmethod
    async def decompose(
        cls,
        query: str,
        *,
        llm_fn: Callable[[str], Awaitable[str | dict[str, Any]]] | None = None,
        max_sub_queries: int = 4,
    ) -> DecomposedQueryPlan:
        clean_q = " ".join(query.strip().split())
        if not clean_q:
            return DecomposedQueryPlan(original_query=query)

        if llm_fn is not None:
            raw = await llm_fn(QUERY_DECOMPOSE_PROMPT_TEMPLATE.format(query=clean_q))
            if isinstance(raw, str):
                cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                parsed = json.loads(cleaned)
            else:
                parsed = dict(raw)
            raw_sqs = [str(s).strip() for s in (parsed.get("sub_queries") or []) if str(s).strip()]
            sqs: list[str] = [clean_q]
            for sq in raw_sqs:
                if sq.lower() != clean_q.lower() and sq not in sqs:
                    sqs.append(sq)
                if len(sqs) >= max_sub_queries:
                    break
            eps = [str(p).strip() for p in (parsed.get("exact_phrases") or []) if str(p).strip()][:4]
            return DecomposedQueryPlan(
                original_query=clean_q,
                sub_queries=sqs,
                exact_phrases=eps or cls.extract_exact_phrases(clean_q),
                is_compound=len(sqs) > 1,
            )

        parts = [p.strip(" ,;?") for p in cls._COMPOUND_SPLIT_RE.split(clean_q) if p.strip(" ,;?")]
        # Also detect "What are X and Y for Z?" or "Compare A vs B"
        if len(parts) == 1:
            vs_match = re.search(
                r"\bcompare\s+([A-Za-z0-9_\-\s]{2,30}?)\s+(?:vs\.?|versus|and)\s+([A-Za-z0-9_\-\s]{2,30})",
                clean_q,
                re.I,
            )
            if vs_match:
                a, b = vs_match.group(1).strip(), vs_match.group(2).strip()
                tail = clean_q[vs_match.end() :].strip(" ,.?")
                parts = [f"{a} {tail}".strip(), f"{b} {tail}".strip()]

        # Propagate lead subject entity to pronoun-only second clauses ("her", "his", "its", "their")
        if len(parts) > 1:
            lead_entities = HarmonicDistiller._extract_candidate_entities(parts[0])
            if lead_entities:
                lead_subj = lead_entities[0]
                resolved_parts: list[str] = [parts[0]]
                for p in parts[1:]:
                    if re.search(r"\b(?:his|her|its|their|they|he|she)\b", p, re.I) and not HarmonicDistiller._extract_candidate_entities(p):
                        p = re.sub(
                            r"\b(?:his|her|its|their)\b",
                            f"{lead_subj}'s",
                            p,
                            count=1,
                            flags=re.I,
                        )
                        p = re.sub(
                            r"\b(?:he|she|they)\b",
                            lead_subj,
                            p,
                            count=1,
                            flags=re.I,
                        )
                    resolved_parts.append(p)
                parts = resolved_parts

        sub_queries = [p for p in parts if len(p) >= 3][:max_sub_queries] or [clean_q]
        exact_phrases = cls.extract_exact_phrases(clean_q)
        return DecomposedQueryPlan(
            original_query=clean_q,
            sub_queries=sub_queries,
            exact_phrases=exact_phrases,
            is_compound=len(sub_queries) > 1,
        )


class HarmonicRelevanceFilter:
    """
    Post-Retrieval 1-3 Relevance Filter & Ontology-Aware Reranker (`MemoryFilter` upgrade).

    Scores retrieved memories on a 1-3 scale (`3=direct answer`, `2=useful context`,
    `1=unrelated noise -> dropped`), pins active `p:PolicyGuardrail` safety constraints,
    and tolerates partial/fuzzy LLM JSON outputs without silently aborting filtering.
    """

    @classmethod
    def score_episode_deterministic(
        cls,
        ep: EpisodicRecord,
        *,
        q_tokens: set[str],
        exact_phrases_low: list[str],
        parent_ids_of_direct_hits: set[str],
    ) -> int:
        # Never drop active PolicyGuardrail compliance rules
        cog_classes = set(ep.metadata.get("cognitive_classes") or [])
        if "p:PolicyGuardrail" in cog_classes or ep.metadata.get("is_guardrail"):
            return 3

        blob = f"{ep.author} {ep.primary_abstraction} {' '.join(ep.cue_anchors)} {ep.content_text}".lower()
        doc_tokens = set(re.findall(r"[a-z0-9_\-]{3,}", blob))
        tok_hits = len(q_tokens & doc_tokens)
        phrase_hits = sum(1 for ph in exact_phrases_low if ph in blob)

        if phrase_hits >= 1 and tok_hits >= 2:
            return 3
        if tok_hits >= max(2, min(3, len(q_tokens))):
            return 3
        if ep.episode_id in parent_ids_of_direct_hits:
            return 2
        if tok_hits >= 1 or phrase_hits >= 1 or ep.score >= 0.75:
            return 2
        return 1

    @staticmethod
    def sort_chronologically(episodes: Sequence[EpisodicRecord]) -> list[EpisodicRecord]:
        return sorted(
            episodes,
            key=lambda ep: (
                int(ep.metadata.get("session_idx", 0) or 0),
                int(ep.metadata.get("session_turn_index", 0) or 0),
                0
                if ep.metadata.get("is_parent_segment")
                else (2 if ep.metadata.get("is_atomic_fact") else 1),
                ep.created_at,
            ),
        )

    @classmethod
    async def filter_and_rerank(
        cls,
        *,
        query: str,
        episodes: Sequence[EpisodicRecord],
        decomposed_plan: DecomposedQueryPlan | None = None,
        llm_fn: Callable[[str], Awaitable[str | dict[str, Any]]] | None = None,
        min_keep_score: int = 2,
        max_keep: int | None = None,
        min_keep_count: int = 0,
        chronological_order: bool = False,
    ) -> tuple[list[EpisodicRecord], int]:
        if not episodes:
            return [], 0

        q_tokens = {
            w.lower()
            for w in HarmonicDistiller._meaningful_words(query)
            if len(w) >= 3
        }
        if decomposed_plan:
            for sq in decomposed_plan.sub_queries:
                q_tokens.update(
                    w.lower()
                    for w in HarmonicDistiller._meaningful_words(sq)
                    if len(w) >= 3
                )
            exact_phrases_low = [p.lower() for p in decomposed_plan.exact_phrases if len(p) >= 3]
        else:
            exact_phrases_low = [
                p.lower() for p in HarmonicQueryDecomposer.extract_exact_phrases(query)
            ]

        llm_scores_by_id: dict[str, int] = {}
        if llm_fn is not None:
            alias_to_eid: dict[str, str] = {}
            mem_lines: list[str] = []
            for idx, ep in enumerate(episodes, start=1):
                short_id = f"M{idx}"
                alias_to_eid[short_id] = ep.episode_id
                alias_to_eid[short_id.lower()] = ep.episode_id
                alias_to_eid[str(idx)] = ep.episode_id
                alias_to_eid[ep.episode_id] = ep.episode_id
                date_tag = str(ep.metadata.get("session_date") or "").strip()
                prefix = f"[{date_tag}] " if date_tag else ""
                mem_lines.append(
                    f"- [{short_id}] {prefix}{ep.author}: {ep.content_text}"
                )
            raw = await llm_fn(
                MEMORY_RELEVANCE_FILTER_PROMPT.format(
                    query=query, memories_block="\n".join(mem_lines)
                )
            )
            if isinstance(raw, str):
                cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                parsed = json.loads(cleaned)
            else:
                parsed = dict(raw)
            abs_to_eid = {
                (ep.primary_abstraction or "").strip().lower(): ep.episode_id
                for ep in episodes
                if ep.primary_abstraction
            }
            for item in parsed.get("scores") or []:
                key = str(item.get("id") or item.get("index") or "").strip().strip("[]()")
                val = max(1, min(3, int(item.get("score", 2))))
                mapped = alias_to_eid.get(key) or alias_to_eid.get(key.lower())
                if mapped:
                    llm_scores_by_id[mapped] = val
                elif key.lower() in abs_to_eid:
                    llm_scores_by_id[abs_to_eid[key.lower()]] = val

        # First pass to identify direct hits' parent segment IDs
        parent_ids_of_direct: set[str] = set()
        prelim_scores: dict[str, int] = {}
        for ep in episodes:
            s = llm_scores_by_id.get(ep.episode_id)
            if s is None:
                s = cls.score_episode_deterministic(
                    ep,
                    q_tokens=q_tokens,
                    exact_phrases_low=exact_phrases_low,
                    parent_ids_of_direct_hits=set(),
                )
            prelim_scores[ep.episode_id] = s
            if s >= 3 and isinstance(ep.metadata.get("parent_segment_id"), str):
                parent_ids_of_direct.add(ep.metadata["parent_segment_id"])

        kept: list[tuple[int, float, EpisodicRecord]] = []
        dropped_candidates: list[tuple[int, float, EpisodicRecord]] = []
        dropped = 0
        for ep in episodes:
            rel = prelim_scores[ep.episode_id]
            if rel < 2 and ep.episode_id in parent_ids_of_direct:
                rel = 2
            cog_classes = set(ep.metadata.get("cognitive_classes") or [])
            if "p:PolicyGuardrail" in cog_classes or ep.metadata.get("is_guardrail"):
                rel = 3
            if rel >= min_keep_score:
                kept.append((rel, ep.score, ep))
            else:
                dropped += 1
                dropped_candidates.append((rel, ep.score, ep))

        # Backfill up to `min_keep_count` top RRF-scored episodes if LLM filtering was overly strict
        target_floor = min(min_keep_count, len(episodes))
        if target_floor > 0 and len(kept) < target_floor and dropped_candidates:
            dropped_candidates.sort(key=lambda item: item[1], reverse=True)
            needed = target_floor - len(kept)
            kept.extend(dropped_candidates[:needed])
            dropped = max(0, dropped - needed)

        # Never return completely empty if everything scored 1 on an abstract vector match: keep top-1 fallback unless explicit LLM scored 1
        if not kept and episodes and not llm_scores_by_id:
            best = max(episodes, key=lambda e: e.score)
            return [best], max(0, len(episodes) - 1)

        kept.sort(key=lambda item: (item[0], item[1]), reverse=True)
        out_eps = [ep for _rel, _sc, ep in (kept[:max_keep] if max_keep is not None else kept)]
        if max_keep is not None and len(kept) > max_keep:
            dropped += len(kept) - max_keep
        if chronological_order:
            out_eps = cls.sort_chronologically(out_eps)
        return out_eps, dropped


class _SimpleHTMLSectionParser(HTMLParser):
    """Stdlib HTML parser that preserves `<h1>`–`<h4>` section breadcrumbs."""

    def __init__(self, doc_title: str):
        super().__init__()
        self.doc_title = doc_title
        self._headings: dict[int, str] = {}
        self._active_heading_level: int | None = None
        self._heading_buf: list[str] = []
        self._para_buf: list[str] = []
        self.sections: list[tuple[str, str]] = []
        self._in_ignored = False

    def _current_path(self) -> str:
        parts = [self.doc_title] if self.doc_title else []
        for lvl in sorted(self._headings.keys()):
            if self._headings[lvl]:
                parts.append(self._headings[lvl])
        return " > ".join(parts) or "Document"

    def _flush_para(self) -> None:
        txt = "\n".join(line.strip() for line in "".join(self._para_buf).splitlines() if line.strip())
        self._para_buf.clear()
        if txt:
            self.sections.append((self._current_path(), txt))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._in_ignored = True
            return
        if t in ("h1", "h2", "h3", "h4"):
            self._flush_para()
            self._active_heading_level = int(t[1])
            self._heading_buf.clear()
        elif t in ("li",):
            self._para_buf.append("\n- ")
        elif t in ("p", "div", "tr", "br", "section", "article"):
            self._para_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._in_ignored = False
            return
        if t in ("h1", "h2", "h3", "h4") and self._active_heading_level is not None:
            lvl = self._active_heading_level
            title = " ".join("".join(self._heading_buf).split())
            self._headings[lvl] = title
            for deeper in [k for k in self._headings if k > lvl]:
                del self._headings[deeper]
            self._active_heading_level = None
            self._heading_buf.clear()
        elif t in ("section", "article"):
            self._flush_para()

    def handle_data(self, data: str) -> None:
        if self._in_ignored:
            return
        if self._active_heading_level is not None:
            self._heading_buf.append(data)
        else:
            self._para_buf.append(data)

    def finalize(self) -> list[tuple[str, str]]:
        self._flush_para()
        return self.sections


class HarmonicDocumentProcessor:
    """
    Hierarchical Multi-Format Document & Runbook Builder (`DocumentMemoryBuilder` + `processors/*` upgrade).

    Supported formats (zero mandatory external binary dependencies):
      - Markdown (`.md`), Plain/Structured Text (`.txt`), HTML (`.html`), CSV/TSV (`.csv`, `.tsv`),
        JSON (`.json`), YAML (`.yaml`/`.yml`)
      - Microsoft Word (`.docx`), PowerPoint (`.pptx`), Excel (`.xlsx`) via stdlib OOXML `zipfile` + `ElementTree`
      - PDF (`.pdf`) via `pypdf` if installed, or stdlib FlateDecode PDF `BT...ET` text-stream reader

    Automatically classifies each hierarchical section into:
      - `memory_type="factual"` -> Harmonic Episodic + Tier-2 Ontology Graph fact
      - `memory_type="procedural"` -> Harmonic Episodic + Tier-3 `PlaybookRecord` (`workflow_steps` + `summary`)
    """

    _MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
    _NUMBERED_STEP_RE = re.compile(
        r"^\s*(?:(?:step\s*)?(\d+)[\.\)\:]|[-*]\s+step\s+\d+[\.\)\:])\s+(.+)$",
        re.I,
    )
    _PROCEDURAL_CUE_RE = re.compile(
        r"\b(?:procedure|runbook|playbook|sop|workflow|escalation|checklist|"
        r"failover\s+steps|remediation|recovery\s+steps|how\s+to|troubleshooting\s+steps)\b",
        re.I,
    )

    @classmethod
    def detect_format(cls, filename: str = "", mime_type: str = "") -> str:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        mt = mime_type.lower()
        if ext in ("md", "markdown") or "markdown" in mt:
            return "markdown"
        if ext in ("html", "htm") or "html" in mt:
            return "html"
        if ext == "csv" or "csv" in mt:
            return "csv"
        if ext == "tsv" or "tab-separated" in mt:
            return "tsv"
        if ext == "json" or "application/json" in mt:
            return "json"
        if ext in ("yaml", "yml") or "yaml" in mt:
            return "yaml"
        if ext == "docx" or "wordprocessingml" in mt:
            return "docx"
        if ext == "pptx" or "presentationml" in mt:
            return "pptx"
        if ext == "xlsx" or "spreadsheetml" in mt:
            return "xlsx"
        if ext == "pdf" or "application/pdf" in mt:
            return "pdf"
        return "markdown"

    @classmethod
    def parse_sections(
        cls,
        content: str | bytes,
        *,
        document_title: str = "Document",
        filename: str = "",
        mime_type: str = "",
    ) -> tuple[str, list[tuple[str, str]]]:
        fmt = cls.detect_format(filename=filename, mime_type=mime_type)
        if fmt == "docx":
            raw_bytes = content if isinstance(content, bytes) else content.encode("utf-8")
            return fmt, cls._parse_docx(raw_bytes, document_title)
        if fmt == "pptx":
            raw_bytes = content if isinstance(content, bytes) else content.encode("utf-8")
            return fmt, cls._parse_pptx(raw_bytes, document_title)
        if fmt == "xlsx":
            raw_bytes = content if isinstance(content, bytes) else content.encode("utf-8")
            return fmt, cls._parse_xlsx(raw_bytes, document_title)
        if fmt == "pdf":
            raw_bytes = content if isinstance(content, bytes) else content.encode("latin-1")
            return fmt, cls._parse_pdf(raw_bytes, document_title)

        text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content
        if fmt == "html":
            parser = _SimpleHTMLSectionParser(document_title)
            parser.feed(text)
            return fmt, parser.finalize()
        if fmt in ("csv", "tsv"):
            delim = "\t" if fmt == "tsv" else ","
            return fmt, cls._parse_delimited(text, document_title, delimiter=delim)
        if fmt == "json":
            data = json.loads(text)
            return fmt, cls._flatten_structured(data, document_title)
        if fmt == "yaml":
            import yaml

            data = yaml.safe_load(text)
            return fmt, cls._flatten_structured(data, document_title)
        return fmt, cls._parse_markdown_or_text(text, document_title)

    @classmethod
    def _parse_markdown_or_text(
        cls, text: str, doc_title: str, max_section_chars: int = 1800
    ) -> list[tuple[str, str]]:
        headings: dict[int, str] = {}
        buf: list[str] = []
        sections: list[tuple[str, str]] = []
        in_fence = False

        def _path() -> str:
            parts = [doc_title] if doc_title else []
            for lvl in sorted(headings.keys()):
                if headings[lvl] and headings[lvl] != doc_title:
                    parts.append(headings[lvl])
            return " > ".join(parts) or "Document"

        def _flush() -> None:
            body = "\n".join(buf).strip()
            buf.clear()
            if not body:
                return
            path = _path()
            if len(body) <= max_section_chars:
                sections.append((path, body))
                return
            # Split long unheaded text cleanly on double-newline paragraph boundaries
            chunk: list[str] = []
            chunk_len = 0
            for para in re.split(r"\n\s*\n", body):
                p = para.strip()
                if not p:
                    continue
                if chunk and chunk_len + len(p) > max_section_chars:
                    sections.append((path, "\n\n".join(chunk)))
                    chunk = [p]
                    chunk_len = len(p)
                else:
                    chunk.append(p)
                    chunk_len += len(p)
            if chunk:
                sections.append((path, "\n\n".join(chunk)))

        for line in text.splitlines():
            if line.strip().startswith("```"):
                in_fence = not in_fence
                buf.append(line)
                continue
            if not in_fence:
                m = cls._MD_HEADING_RE.match(line)
                if m:
                    _flush()
                    lvl = len(m.group(1))
                    headings[lvl] = m.group(2).strip()
                    for deeper in [k for k in headings if k > lvl]:
                        del headings[deeper]
                    continue
            buf.append(line)
        _flush()
        return sections

    @classmethod
    def _parse_delimited(
        cls, text: str, doc_title: str, delimiter: str = ",", rows_per_section: int = 10
    ) -> list[tuple[str, str]]:
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        all_rows = [r for r in reader if any(cell.strip() for cell in r)]
        if not all_rows:
            return []
        headers = [h.strip() or f"col_{i}" for i, h in enumerate(all_rows[0])]
        data_rows = all_rows[1:] if len(all_rows) > 1 else all_rows
        sections: list[tuple[str, str]] = []
        for start in range(0, len(data_rows), rows_per_section):
            batch = data_rows[start : start + rows_per_section]
            lines = []
            for r in batch:
                kv = ", ".join(
                    f"{headers[i] if i < len(headers) else f'col_{i}'}: {val.strip()}"
                    for i, val in enumerate(r)
                    if val.strip()
                )
                if kv:
                    lines.append(kv)
            if lines:
                path = f"{doc_title} > Rows {start + 1}-{start + len(batch)}"
                sections.append((path, "\n".join(lines)))
        return sections

    @classmethod
    def _flatten_structured(
        cls, data: Any, prefix: str
    ) -> list[tuple[str, str]]:
        sections: list[tuple[str, str]] = []
        if isinstance(data, dict):
            scalars = []
            for k, v in data.items():
                if isinstance(v, (dict, list)):
                    sections.extend(cls._flatten_structured(v, f"{prefix} > {k}"))
                else:
                    scalars.append(f"{k}: {v}")
            if scalars:
                sections.insert(0, (prefix, "\n".join(scalars)))
        elif isinstance(data, list):
            if all(not isinstance(x, (dict, list)) for x in data):
                sections.append((prefix, "\n".join(f"- {x}" for x in data)))
            else:
                for idx, item in enumerate(data, start=1):
                    sections.extend(cls._flatten_structured(item, f"{prefix} > Item {idx}"))
        else:
            sections.append((prefix, str(data)))
        return sections

    @classmethod
    def _parse_docx(cls, raw_bytes: bytes, doc_title: str) -> list[tuple[str, str]]:
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        headings: dict[int, str] = {}
        buf: list[str] = []
        sections: list[tuple[str, str]] = []

        def _path() -> str:
            parts = [doc_title] if doc_title else []
            for lvl in sorted(headings.keys()):
                if headings[lvl] and headings[lvl] != doc_title:
                    parts.append(headings[lvl])
            return " > ".join(parts) or "Document"

        def _flush() -> None:
            txt = "\n".join(buf).strip()
            buf.clear()
            if txt:
                sections.append((_path(), txt))

        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        for p in root.findall(".//w:body/w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            line = "".join(texts).strip()
            if not line:
                continue
            style_el = p.find("./w:pPr/w:pStyle", ns)
            style_val = (
                style_el.attrib.get(f"{{{ns['w']}}}val", "") if style_el is not None else ""
            )
            hm = re.match(r"heading\s*([1-4])", style_val, re.I)
            if hm:
                _flush()
                lvl = int(hm.group(1))
                headings[lvl] = line
                for deeper in [k for k in headings if k > lvl]:
                    del headings[deeper]
            else:
                num_pr = p.find("./w:pPr/w:numPr", ns)
                if num_pr is not None and not cls._NUMBERED_STEP_RE.match(line):
                    buf.append(f"{len(buf) + 1}. {line}")
                else:
                    buf.append(line)
        _flush()
        return sections

    @classmethod
    def _parse_pptx(cls, raw_bytes: bytes, doc_title: str) -> list[tuple[str, str]]:
        ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        sections: list[tuple[str, str]] = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            slide_names = sorted(
                [
                    name
                    for name in zf.namelist()
                    if re.match(r"^ppt/slides/slide\d+\.xml$", name)
                ],
                key=lambda s: int(re.findall(r"\d+", s)[0]),
            )
            for idx, sname in enumerate(slide_names, start=1):
                root = ET.fromstring(zf.read(sname))
                paras: list[str] = []
                for p in root.findall(".//a:p", ns):
                    runs = [t.text for t in p.findall(".//a:t", ns) if t.text]
                    line = "".join(runs).strip()
                    if line:
                        paras.append(line)
                if paras:
                    slide_heading = paras[0][:60]
                    body = "\n".join(paras[1:]) if len(paras) > 1 else paras[0]
                    sections.append((f"{doc_title} > Slide {idx}: {slide_heading}", body))
        return sections

    @classmethod
    def _parse_xlsx(cls, raw_bytes: bytes, doc_title: str) -> list[tuple[str, str]]:
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        shared_strings: list[str] = []
        sections: list[tuple[str, str]] = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            if "xl/sharedStrings.xml" in zf.namelist():
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root.findall(".//s:si", ns):
                    txt = "".join(t.text for t in si.findall(".//s:t", ns) if t.text)
                    shared_strings.append(txt)
            sheet_names = sorted(
                name
                for name in zf.namelist()
                if re.match(r"^xl/worksheets/sheet\d+\.xml$", name)
            )
            for s_idx, sname in enumerate(sheet_names, start=1):
                s_root = ET.fromstring(zf.read(sname))
                rows_parsed: list[list[str]] = []
                for row_el in s_root.findall(".//s:sheetData/s:row", ns):
                    vals: list[str] = []
                    for c_el in row_el.findall("./s:c", ns):
                        c_type = c_el.attrib.get("t", "")
                        v_el = c_el.find("./s:v", ns)
                        is_el = c_el.find("./s:is", ns)
                        if c_type == "s" and v_el is not None and v_el.text is not None:
                            si_idx = int(v_el.text)
                            vals.append(
                                shared_strings[si_idx]
                                if 0 <= si_idx < len(shared_strings)
                                else ""
                            )
                        elif c_type == "inlineStr" and is_el is not None:
                            vals.append(
                                "".join(t.text for t in is_el.findall(".//s:t", ns) if t.text)
                            )
                        elif v_el is not None and v_el.text is not None:
                            vals.append(v_el.text)
                        else:
                            vals.append("")
                    if any(v.strip() for v in vals):
                        rows_parsed.append(vals)
                if rows_parsed:
                    csv_buf = io.StringIO()
                    writer = csv.writer(csv_buf)
                    writer.writerows(rows_parsed)
                    sections.extend(
                        cls._parse_delimited(
                            csv_buf.getvalue(), f"{doc_title} > Sheet {s_idx}"
                        )
                    )
        return sections

    @classmethod
    def _parse_pdf(cls, raw_bytes: bytes, doc_title: str) -> list[tuple[str, str]]:
        # Prefer pypdf if installed in the environment
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(io.BytesIO(raw_bytes))
            sections: list[tuple[str, str]] = []
            for p_idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    sections.append((f"{doc_title} > Page {p_idx}", txt))
            if sections:
                return sections
        except ImportError:
            pass

        # Stdlib PDF text-object reader (supports uncompressed & FlateDecode text streams)
        extracted_chunks: list[str] = []
        for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, re.S):
            stream_data = m.group(1)
            decoded: bytes
            try:
                decoded = zlib.decompress(stream_data)
            except zlib.error:
                decoded = stream_data
            text_ops = re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", decoded)
            for arr in re.findall(rb"\[(.*?)\]\s*TJ", decoded, re.S):
                text_ops.extend(re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)", arr))
            if text_ops:
                chunk = " ".join(
                    op.replace(rb"\(", b"(")
                    .replace(rb"\)", b")")
                    .replace(rb"\\", b"\\")
                    .decode("latin-1", errors="ignore")
                    for op in text_ops
                ).strip()
                if chunk:
                    extracted_chunks.append(chunk)
        if not extracted_chunks:
            raise ValueError(
                "Could not extract text from PDF stream (install `pypdf` for complex/compressed font maps or OCR scanned PDFs first)."
            )
        return [
            (f"{doc_title} > Section {idx}", ch)
            for idx, ch in enumerate(extracted_chunks, start=1)
        ]

    @classmethod
    def build_section_entries(
        cls,
        content: str | bytes,
        *,
        document_title: str = "Document",
        filename: str = "",
        mime_type: str = "",
    ) -> tuple[str, list[DocumentSectionEntry]]:
        fmt, raw_sections = cls.parse_sections(
            content,
            document_title=document_title,
            filename=filename,
            mime_type=mime_type,
        )
        entries: list[DocumentSectionEntry] = []
        for hierarchy_path, sec_text in raw_sections:
            leaf_title = hierarchy_path.split(" > ")[-1].strip()
            steps: list[str] = []
            non_step_lines: list[str] = []
            for line in sec_text.splitlines():
                sm = cls._NUMBERED_STEP_RE.match(line)
                if sm:
                    steps.append(sm.group(2).strip())
                elif line.strip():
                    non_step_lines.append(line.strip())

            # Also recognize bulleted steps when heading/body explicitly declares a procedure/runbook
            if len(steps) < 2 and cls._PROCEDURAL_CUE_RE.search(f"{hierarchy_path}\n{sec_text}"):
                bullet_steps = [
                    re.sub(r"^\s*[-*•]\s+", "", ln).strip()
                    for ln in sec_text.splitlines()
                    if re.match(r"^\s*[-*•]\s+\S+", ln)
                ]
                if len(bullet_steps) >= 2:
                    steps = bullet_steps

            is_procedural = len(steps) >= 2
            distilled_leaf = HarmonicDistiller.distill_primary_abstraction(
                f"{leaf_title}: {' '.join(non_step_lines[:2]) or sec_text[:160]}",
                max_words=8,
            )
            if " > " in hierarchy_path:
                ancestors = " > ".join(hierarchy_path.split(" > ")[:-1])
                primary_abs = f"{ancestors} > {distilled_leaf}"[:140]
            else:
                primary_abs = distilled_leaf

            cues = HarmonicDistiller.distill_cue_anchors(
                f"{hierarchy_path}. {sec_text}",
                primary_abstraction=primary_abs,
                max_cues=4,
            )
            summary = (
                " ".join(non_step_lines[:2])[:240]
                if non_step_lines
                else f"{len(steps)}-step procedure for {hierarchy_path}"
            )
            entries.append(
                DocumentSectionEntry(
                    section_title=leaf_title,
                    hierarchy_path=hierarchy_path,
                    memory_type="procedural" if is_procedural else "factual",
                    primary_abstraction=primary_abs,
                    cue_anchors=cues,
                    content_text=f"[{hierarchy_path}]\n{sec_text}",
                    workflow_steps=[
                        f"{idx}. {st}" for idx, st in enumerate(steps, start=1)
                    ]
                    if is_procedural
                    else [],
                    summary=summary,
                )
            )
        return fmt, entries


ATOMIC_FACT_DISTILL_PROMPT_TEMPLATE = """You are a precision factual memory extraction specialist.
Read the conversation segment below and extract ALL distinct, verifiable factual memories (identities, events, dates, plans, preferences, relationships, quantities, locations, hobbies, goals, or state updates). Ignore pure greetings or filler.

RULES:
1. Replace all pronouns ("I", "me", "my", "you", "your", "he", "she", "they", "them", "there") with explicit speaker or entity names.
2. Convert relative time references ("yesterday", "last week", "last month", "last year", "two months ago", "next week", "next month", "a year ago") into explicit calendar dates, months, or years calculated from the Conversation Timestamp ({reference_timestamp}), and include the resolved date directly in `fact_text`.
3. Preserve exact proper nouns, titles, numbers, frequencies, locations, and any shared image details.
4. For each fact, produce:
   - "index": concise 5-10 word self-contained retrieval phrase naming the specific entity and event/attribute.
   - "fact_text": 1-2 complete, self-contained factual sentences with pronouns and relative dates resolved.
   - "cues": list of 2-4 short 2-5 word "<Entity> <key aspect>" cue anchor phrases.

Return STRICT JSON ONLY:
{{"facts": [{{"index": "...", "fact_text": "...", "cues": ["...", "..."]}}]}}

Conversation Timestamp: {reference_timestamp}
Conversation Segment:
{segment_text}
"""


class DistilledAtomicFact:
    """Self-contained, pronoun- and date-decontextualized atomic factual memory distilled from a dialogue segment."""

    __slots__ = ("index", "fact_text", "cues")

    def __init__(self, index: str, fact_text: str, cues: list[str] | None = None):
        self.index = index
        self.fact_text = fact_text
        self.cues = list(cues or [])


class HarmonicAtomicFactDistiller:
    """
    Distills multi-turn topical conversation segments into self-contained, pronoun-resolved,
    and timestamp-anchored atomic factual memories linked bidirectionally to their parent segment.
    """

    _MONTH_MAP: dict[str, int] = {
        "jan": 1,
        "january": 1,
        "feb": 2,
        "february": 2,
        "mar": 3,
        "march": 3,
        "apr": 4,
        "april": 4,
        "may": 5,
        "jun": 6,
        "june": 6,
        "jul": 7,
        "july": 7,
        "aug": 8,
        "august": 8,
        "sep": 9,
        "sept": 9,
        "september": 9,
        "oct": 10,
        "october": 10,
        "nov": 11,
        "november": 11,
        "dec": 12,
        "december": 12,
    }
    _WEEKDAY_NAMES = (
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    )

    @classmethod
    def _enrich_reference_timestamp(cls, reference_timestamp: str) -> str:
        ts = reference_timestamp.strip()
        if not ts:
            return "N/A"
        low = ts.lower()
        if any(w.lower() in low for w in cls._WEEKDAY_NAMES):
            return ts

        parsed_date: date | None = None
        m_iso = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", ts)
        if m_iso:
            try:
                parsed_date = date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            except ValueError:
                parsed_date = None
        if parsed_date is None:
            m_dmy = re.search(
                r"\b(\d{1,2})\s+([A-Za-z]{3,9}),?\s+(\d{4})\b",
                ts,
            )
            if m_dmy and m_dmy.group(2).lower() in cls._MONTH_MAP:
                try:
                    parsed_date = date(
                        int(m_dmy.group(3)),
                        cls._MONTH_MAP[m_dmy.group(2).lower()],
                        int(m_dmy.group(1)),
                    )
                except ValueError:
                    parsed_date = None
        if parsed_date is None:
            m_mdy = re.search(
                r"\b([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\b",
                ts,
            )
            if m_mdy and m_mdy.group(1).lower() in cls._MONTH_MAP:
                try:
                    parsed_date = date(
                        int(m_mdy.group(3)),
                        cls._MONTH_MAP[m_mdy.group(1).lower()],
                        int(m_mdy.group(2)),
                    )
                except ValueError:
                    parsed_date = None
        if parsed_date is None:
            return ts
        weekday = cls._WEEKDAY_NAMES[parsed_date.weekday()]
        return f"{ts} ({weekday}, {parsed_date.isoformat()})"

    @staticmethod
    def _parse_json_payload(raw: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        cleaned = re.sub(r"<think>.*?</think>", "", str(raw), flags=re.S | re.I).strip()
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.S)
        if fence:
            cleaned = fence.group(1).strip()
        try:
            obj = json.loads(cleaned)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    obj = json.loads(cleaned[start : end + 1])
                    return obj if isinstance(obj, dict) else {}
                except json.JSONDecodeError:
                    return {}
            return {}

    @classmethod
    async def distill_segment(
        cls,
        segment_text: str,
        *,
        reference_timestamp: str = "",
        llm_fn: Callable[[str], Awaitable[str | dict[str, Any]]] | None = None,
        max_facts: int = 12,
    ) -> list[DistilledAtomicFact]:
        clean_seg = segment_text.strip()
        if not clean_seg:
            return []

        if llm_fn is not None:
            enriched_ts = cls._enrich_reference_timestamp(reference_timestamp)
            prompt = ATOMIC_FACT_DISTILL_PROMPT_TEMPLATE.format(
                reference_timestamp=enriched_ts,
                segment_text=clean_seg,
            )
            raw = await llm_fn(prompt)
            parsed = cls._parse_json_payload(raw)

            raw_items = (
                parsed.get("facts")
                or parsed.get("entries")
                or parsed.get("memories")
                or []
            )
            out: list[DistilledAtomicFact] = []
            seen_texts: set[str] = set()
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                ft = " ".join(str(item.get("fact_text") or item.get("value") or "").split())
                if len(ft) < 8:
                    continue
                low_ft = ft.lower()
                if low_ft in seen_texts:
                    continue
                seen_texts.add(low_ft)
                idx_str = " ".join(str(item.get("index") or "").split())
                if not idx_str:
                    idx_str = HarmonicDistiller.distill_primary_abstraction(ft)
                raw_cues = item.get("cues") or item.get("cue_anchors") or []
                cues = [
                    " ".join(str(c).split())
                    for c in (raw_cues if isinstance(raw_cues, list) else [])
                    if str(c).strip()
                ][:5]
                if not cues:
                    cues = HarmonicDistiller.distill_cue_anchors(
                        ft, primary_abstraction=idx_str
                    )
                out.append(DistilledAtomicFact(index=idx_str, fact_text=ft, cues=cues))
                if len(out) >= max_facts:
                    break
            if out:
                return out

        # Deterministic zero-LLM fallback: extract non-ephemeral speaker statements
        fallback_out: list[DistilledAtomicFact] = []
        for line in clean_seg.splitlines():
            line_clean = line.strip()
            if len(line_clean) < 12:
                continue
            p_abs, cues = HarmonicDistiller.distill(line_clean)
            if p_abs:
                prefix = f"[{reference_timestamp}] " if reference_timestamp else ""
                fallback_out.append(
                    DistilledAtomicFact(
                        index=p_abs,
                        fact_text=f"{prefix}{line_clean}",
                        cues=cues,
                    )
                )
            if len(fallback_out) >= max_facts:
                break
        return fallback_out


class ConceptAbstractionConsolidator:
    """
    Concept-Level Primary Abstraction Consolidator.

    Consolidates fragmented or evolving `DistilledAtomicFact` entries within a batch and
    across sessions when they share the same lead subject entity, zero conflicting alphanumeric
    identifiers (sibling-ID safety), and high core concept/aspect token overlap.
    Preserves chronological progression, unions `cue_anchors`, and carries forward all
    corroborating `parent_segment_ids` and `source_episode_ids`.
    """

    _EXPLICIT_CODE_RE = re.compile(
        r"\b(?:[A-Z]{2,}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[A-Za-z]+-\d{2,}|\d{3,})\b"
    )
    _TEMPORAL_NOISE = frozenset(
        {
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
            "currently",
            "recently",
            "previously",
            "updated",
            "update",
            "status",
            "detail",
            "details",
        }
    )

    @classmethod
    def concept_signature(
        cls,
        primary_abstraction: str,
        cues: Sequence[str] = (),
        fact_text: str = "",
    ) -> tuple[str, frozenset[str], frozenset[str]]:
        """Returns `(lead_subject_low, explicit_codes_low, core_aspect_tokens)`."""
        ents = HarmonicDistiller._extract_candidate_entities(
            primary_abstraction or fact_text
        )
        lead_subj = ents[0].lower() if ents else ""
        subj_tokens = set(re.findall(r"[a-z0-9_\-]+", lead_subj))

        codes = frozenset(
            m.group(0).lower()
            for m in cls._EXPLICIT_CODE_RE.finditer(f"{primary_abstraction} {fact_text}")
            if not re.fullmatch(r"(?:19|20)\d{2}", m.group(0))  # exclude 4-digit calendar years
        )
        raw_abs_words = HarmonicDistiller._meaningful_words(primary_abstraction)
        aspects = frozenset(
            w.lower()
            for w in raw_abs_words
            if len(w) >= 3
            and w.lower() not in subj_tokens
            and w.lower() not in cls._TEMPORAL_NOISE
            and not re.fullmatch(r"\d+", w)
        )
        if len(aspects) < 2 and cues:
            raw_cue_words = HarmonicDistiller._meaningful_words(
                f"{primary_abstraction} {' '.join(cues[:2])}"
            )
            aspects = frozenset(
                w.lower()
                for w in raw_cue_words
                if len(w) >= 3
                and w.lower() not in subj_tokens
                and w.lower() not in cls._TEMPORAL_NOISE
                and not re.fullmatch(r"\d+", w)
            )
        if not lead_subj and raw_abs_words:
            lead_subj = raw_abs_words[0].lower()
        return lead_subj, codes, aspects

    @classmethod
    def concepts_compatible(
        cls,
        sig_a: tuple[str, frozenset[str], frozenset[str]],
        sig_b: tuple[str, frozenset[str], frozenset[str]],
        *,
        min_aspect_overlap: float = 0.72,
    ) -> bool:
        subj_a, codes_a, asp_a = sig_a
        subj_b, codes_b, asp_b = sig_b
        if not subj_a or not subj_b or subj_a != subj_b:
            return False
        # Never merge sibling IDs (e.g. ORD-99201 vs ORD-99202)
        if codes_a and codes_b and codes_a != codes_b:
            return False
        if not asp_a or not asp_b:
            return False
        overlap = len(asp_a & asp_b) / float(max(1, min(len(asp_a), len(asp_b))))
        return overlap >= min_aspect_overlap

    @staticmethod
    def merge_fact_sentences(
        existing_text: str,
        new_text: str,
        *,
        max_chars: int = 680,
    ) -> str:
        ex_clean = existing_text.strip().rstrip(".")
        nw_clean = new_text.strip()
        if not ex_clean:
            return nw_clean
        if nw_clean.lower().rstrip(".") in ex_clean.lower():
            return existing_text.strip()
        if ex_clean.lower() in nw_clean.lower():
            return nw_clean
        combined = f"{ex_clean}; {nw_clean}"
        if len(combined) <= max_chars:
            return combined
        return combined[-max_chars:]

    @classmethod
    def consolidate_staged_batch(
        cls,
        staged_facts: Sequence[tuple[list[EpisodicRecord], str | None, int, str, str, list[str]]],
        *,
        min_aspect_overlap: float = 0.72,
    ) -> list[tuple[list[EpisodicRecord], list[str], int, str, str, list[str]]]:
        """
        Consolidates intra-batch `(seg_children, parent_id, first_turn_idx, index, fact_text, cues)`
        tuples into `(merged_children, parent_ids, first_turn_idx, index, merged_fact_text, merged_cues)`.
        """
        groups: list[dict[str, Any]] = []
        for seg_children, parent_id, first_turn_idx, c_idx, c_ft, c_cues in staged_facts:
            sig = cls.concept_signature(c_idx, c_cues, c_ft)
            matched_g: dict[str, Any] | None = None
            for g in groups:
                if cls.concepts_compatible(
                    g["sig"], sig, min_aspect_overlap=min_aspect_overlap
                ):
                    matched_g = g
                    break
            if matched_g is None:
                groups.append(
                    {
                        "sig": sig,
                        "children": list(seg_children),
                        "seen_child_ids": {c.episode_id for c in seg_children},
                        "parent_ids": [parent_id] if parent_id else [],
                        "first_turn_idx": first_turn_idx,
                        "index": c_idx,
                        "fact_text": c_ft,
                        "cues": list(dict.fromkeys(c_cues))[:6],
                    }
                )
            else:
                for ch in seg_children:
                    if ch.episode_id not in matched_g["seen_child_ids"]:
                        matched_g["children"].append(ch)
                        matched_g["seen_child_ids"].add(ch.episode_id)
                if parent_id and parent_id not in matched_g["parent_ids"]:
                    matched_g["parent_ids"].append(parent_id)
                matched_g["fact_text"] = cls.merge_fact_sentences(
                    matched_g["fact_text"], c_ft
                )
                matched_g["cues"] = list(
                    dict.fromkeys([*matched_g["cues"], *c_cues])
                )[:6]

        return [
            (
                g["children"],
                g["parent_ids"],
                g["first_turn_idx"],
                g["index"],
                g["fact_text"],
                g["cues"],
            )
            for g in groups
        ]

    @classmethod
    def find_cross_session_concept_match(
        cls,
        *,
        c_idx: str,
        c_ft: str,
        c_cues: Sequence[str],
        reconciliation_pool: Sequence[EpisodicRecord],
        min_aspect_overlap: float = 0.72,
    ) -> EpisodicRecord | None:
        """
        Finds the most recent active `is_atomic_fact` episode in `reconciliation_pool` sharing
        the same core concept abstraction so cross-session updates consolidate rather than fragment.
        """
        new_sig = cls.concept_signature(c_idx, c_cues, c_ft)
        best_ep: EpisodicRecord | None = None
        best_overlap = 0.0
        for ep in reconciliation_pool:
            if not ep.metadata.get("is_atomic_fact"):
                continue
            if ep.metadata.get("reconciled_status") in ("SUPERSEDED", "RESOLVED"):
                continue
            old_idx = ep.primary_abstraction or str(ep.metadata.get("primary_abstraction") or "")
            old_cues = ep.cue_anchors or list(ep.metadata.get("cue_anchors") or [])
            old_sig = cls.concept_signature(old_idx, old_cues, ep.content_text)
            if not cls.concepts_compatible(
                new_sig, old_sig, min_aspect_overlap=min_aspect_overlap
            ):
                continue
            ov = len(new_sig[2] & old_sig[2]) / float(
                max(1, min(len(new_sig[2]), len(old_sig[2])))
            )
            if ov >= best_overlap:
                best_overlap = ov
                best_ep = ep
        return best_ep


