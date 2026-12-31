
import asyncio
from datetime import date, datetime, timezone
import json
import math
import re
from typing import Any, Awaitable, Callable, Sequence


from .models import (
    DecomposedQueryPlan,
    EpisodicRecord,
    TopicalSegment,
    UpperConceptType,
)
from .ports import EmbeddingAdapter

from .harmonic_distiller import HarmonicDistiller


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
        from .act_r import ActRActivationEngine

        cog_norm = ActRActivationEngine.normalize_cognitive_types(
            [
                *(ep.metadata.get("cognitive_types") or []),
                *(ep.metadata.get("cognitive_classes") or []),
            ]
        )
        if UpperConceptType.GUARDRAIL.value in cog_norm or ep.metadata.get("is_guardrail"):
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
            from .act_r import ActRActivationEngine

            cog_norm = ActRActivationEngine.normalize_cognitive_types(
                [
                    *(ep.metadata.get("cognitive_types") or []),
                    *(ep.metadata.get("cognitive_classes") or []),
                ]
            )
            if UpperConceptType.GUARDRAIL.value in cog_norm or ep.metadata.get("is_guardrail"):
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
        now_iso = datetime.now(timezone.utc).isoformat()
        new_sig = cls.concept_signature(c_idx, c_cues, c_ft)
        best_ep: EpisodicRecord | None = None
        best_rank: tuple[float, datetime] | None = None
        for ep in reconciliation_pool:
            if not ep.metadata.get("is_atomic_fact"):
                continue
            if ep.metadata.get("reconciled_status") in (
                "SUPERSEDED",
                "RESOLVED",
                "ARCHIVED_ACT_R",
            ) or ep.metadata.get("archived_at"):
                continue
            exp_ts = ep.expires_at or ep.metadata.get("expires_at")
            if exp_ts and str(exp_ts) <= now_iso:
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
            ep_dt = (
                ep.created_at
                if ep.created_at.tzinfo is not None
                else ep.created_at.replace(tzinfo=timezone.utc)
            )
            cand_rank = (round(ov, 6), ep_dt)
            if best_rank is None or cand_rank >= best_rank:
                best_rank = cand_rank
                best_ep = ep
        return best_ep
