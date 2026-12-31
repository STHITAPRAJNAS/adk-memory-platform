from __future__ import annotations

import json
import math
import operator
import re
import time
from typing import Any, Sequence

from .governance import EntityResolutionGuard, PIIScrubber
from .models import (
    IntentRouteDecision,
    IntentRouteSpec,
    PlaybookRecord,
    SemanticCacheEntry,
)
from .ports import EmbeddingAdapter, PlaybookStoreAdapter


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(map(operator.mul, a, b))
    na = math.sqrt(sum(map(operator.mul, a, a)))
    nb = math.sqrt(sum(map(operator.mul, b, b)))
    return (dot / (na * nb)) if (na and nb) else 0.0


def _norm_entity_key(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def _extract_guard_identifiers(text: str) -> list[str]:
    """
    Extracts distinguishing alphanumeric IDs, numbers, versions, and dates (e.g. `ORD-101`,
    `payment-router-02`, `2026`, `$450`) so semantic cache lookups never serve a cached answer
    for a sibling identifier with high cosine similarity.
    """
    tokens: set[str] = set()
    if hasattr(EntityResolutionGuard, "extract_distinguishing_tokens"):
        extracted = getattr(EntityResolutionGuard, "extract_distinguishing_tokens")(text)
        if (
            isinstance(extracted, tuple)
            and len(extracted) == 2
            and isinstance(extracted[0], (set, list, tuple))
            and isinstance(extracted[1], (set, list, tuple))
        ):
            num_toks, env_toks = extracted
            tokens.update(f"num:{str(t).lower()}" for t in num_toks if str(t).strip())
            tokens.update(f"env:{str(t).lower()}" for t in env_toks if str(t).strip())
        else:
            tokens.update(str(t).lower() for t in extracted if str(t).strip())
    # Explicit typed IDs & numbers (`ORD-88410`, `SKU-99`, `v2.1`, standalone digits)
    for m in re.finditer(r"\b(?:[a-zA-Z]{2,8}-\d+[a-zA-Z0-9\-]*|\d+(?:\.\d+)?)\b", text):
        tokens.add(m.group(0).lower())
    return sorted(tokens)


class FactAwareSemanticCache:
    """
    Tenant- & User-Isolated Semantic Q&A Cache with Automatic Bi-Temporal Fact & Revision Invalidation.

    Solves the #1 enterprise flaw of traditional vector semantic caches (e.g. LangCache):
      - Every cache entry records the `(tenant_id, user_id)` revision watermark AND per-entity
        bi-temporal watermarks (`referenced_entities`) at the moment the response was cached.
      - Whenever `CompositeMemoryService` mutates a user episode, working block, or bi-temporal
        graph edge (or a human steward invalidates a graph fact), `bump_mutation_watermark`
        advances the scope and entity watermarks (both in-memory and atomically in Redis when wired).
      - Subsequent `lookup` calls immediately detect stale watermarks, evict the invalidated
        entry, and prevent serving outdated facts.
      - Distinguishing identifier guard (`ORD-101` vs `ORD-102`) prevents sibling-entity cache collisions.
    """

    def __init__(
        self,
        embedder: EmbeddingAdapter,
        *,
        redis_source: Any = None,
        key_prefix: str = "adk_memory",
        max_entries: int = 4096,
        default_ttl_seconds: int = 3600,
        default_similarity_threshold: float = 0.88,
    ) -> None:
        self.embedder = embedder
        self._redis_source = redis_source
        self.key_prefix = key_prefix
        self.max_entries = max_entries
        self.default_ttl_seconds = default_ttl_seconds
        self.default_similarity_threshold = default_similarity_threshold
        self._entries: dict[str, SemanticCacheEntry] = {}
        self._scope_watermarks: dict[tuple[str, str], int] = {}
        self._entity_watermarks: dict[tuple[str, str], int] = {}
        self.stats: dict[str, int] = {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "stale_evictions": 0,
            "id_guard_rejections": 0,
            "stores": 0,
        }

    async def _get_redis(self) -> Any:
        if self._redis_source is None:
            return None
        if hasattr(self._redis_source, "_get_redis"):
            return await self._redis_source._get_redis()
        if hasattr(self._redis_source, "get"):
            return self._redis_source
        return None

    async def _get_scope_watermark(self, tenant_id: str, user_id: str) -> int:
        local_val = self._scope_watermarks.get((tenant_id, user_id), 0)
        r = await self._get_redis()
        if r is not None:
            raw = await r.get(f"{self.key_prefix}:sc_wm:scope:{tenant_id}:{user_id}")
            if raw is not None:
                return max(local_val, int(raw))
        return local_val

    async def _get_tenant_watermark(self, tenant_id: str) -> int:
        key = (tenant_id, "__tenant__")
        local_val = self._scope_watermarks.get(key, 0)
        r = await self._get_redis()
        if r is not None:
            raw = await r.get(f"{self.key_prefix}:sc_wm:tenant:{tenant_id}")
            if raw is not None:
                return max(local_val, int(raw))
        return local_val

    async def _get_app_watermark(self, tenant_id: str, app_name: str) -> int:
        key = (tenant_id, f"__app__:{app_name}")
        local_val = self._scope_watermarks.get(key, 0)
        r = await self._get_redis()
        if r is not None:
            raw = await r.get(f"{self.key_prefix}:sc_wm:app:{tenant_id}:{app_name}")
            if raw is not None:
                return max(local_val, int(raw))
        return local_val

    async def _get_entity_watermark(self, tenant_id: str, entity_name: str) -> int:
        ek = _norm_entity_key(entity_name)
        local_val = self._entity_watermarks.get((tenant_id, ek), 0)
        r = await self._get_redis()
        if r is not None:
            raw = await r.get(f"{self.key_prefix}:sc_wm:ent:{tenant_id}:{ek}")
            if raw is not None:
                return max(local_val, int(raw))
        return local_val

    def bump_local_scope_watermark_sync(
        self, tenant_id: str, *, user_id: str | None = None, app_name: str | None = None
    ) -> None:
        """Synchronous in-process watermark bump for legacy sync mutation helpers."""
        if user_id:
            sk = (tenant_id, user_id)
            self._scope_watermarks[sk] = self._scope_watermarks.get(sk, 0) + 1
        elif app_name:
            ak = (tenant_id, f"__app__:{app_name}")
            self._scope_watermarks[ak] = self._scope_watermarks.get(ak, 0) + 1
        else:
            tk = (tenant_id, "__tenant__")
            self._scope_watermarks[tk] = self._scope_watermarks.get(tk, 0) + 1

    async def bump_mutation_watermark(
        self,
        tenant_id: str,
        *,
        user_id: str | None = None,
        app_name: str | None = None,
        bump_tenant: bool = False,
        entity_names: Sequence[str] = (),
    ) -> None:
        """Advances tenant/app/user-scope and per-entity mutation watermarks so dependent cached answers auto-invalidate."""
        r = await self._get_redis()
        if bump_tenant:
            tk = (tenant_id, "__tenant__")
            self._scope_watermarks[tk] = self._scope_watermarks.get(tk, 0) + 1
            if r is not None:
                val = await r.incr(f"{self.key_prefix}:sc_wm:tenant:{tenant_id}")
                self._scope_watermarks[tk] = max(self._scope_watermarks[tk], int(val))
        if app_name:
            ak = (tenant_id, f"__app__:{app_name}")
            self._scope_watermarks[ak] = self._scope_watermarks.get(ak, 0) + 1
            if r is not None:
                val = await r.incr(f"{self.key_prefix}:sc_wm:app:{tenant_id}:{app_name}")
                self._scope_watermarks[ak] = max(self._scope_watermarks[ak], int(val))
        if user_id:
            sk = (tenant_id, user_id)
            self._scope_watermarks[sk] = self._scope_watermarks.get(sk, 0) + 1
            if r is not None:
                val = await r.incr(f"{self.key_prefix}:sc_wm:scope:{tenant_id}:{user_id}")
                self._scope_watermarks[sk] = max(self._scope_watermarks[sk], int(val))
        for ent in entity_names:
            if not ent or not ent.strip():
                continue
            ek = _norm_entity_key(ent)
            self._entity_watermarks[(tenant_id, ek)] = (
                self._entity_watermarks.get((tenant_id, ek), 0) + 1
            )
            if r is not None:
                val = await r.incr(f"{self.key_prefix}:sc_wm:ent:{tenant_id}:{ek}")
                self._entity_watermarks[(tenant_id, ek)] = max(
                    self._entity_watermarks[(tenant_id, ek)], int(val)
                )

    async def store(
        self,
        *,
        tenant_id: str,
        app_name: str,
        user_id: str,
        query: str,
        response_text: str,
        referenced_entities: Sequence[str] = (),
        ttl_seconds: int | None = None,
        query_embedding: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SemanticCacheEntry:
        clean_q = PIIScrubber.scrub(query)
        clean_resp = PIIScrubber.scrub(response_text)
        q_vec = query_embedding if query_embedding is not None else await self.embedder.embed(clean_q)
        eff_ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds
        now = time.time()
        exp = (now + eff_ttl) if eff_ttl and eff_ttl > 0 else None

        scope_wm = await self._get_scope_watermark(tenant_id, user_id)
        tenant_wm = await self._get_tenant_watermark(tenant_id)
        app_wm = await self._get_app_watermark(tenant_id, app_name)
        ent_wms: dict[str, int] = {}
        clean_ents: list[str] = []
        for ent in referenced_entities:
            if ent and ent.strip():
                clean_ents.append(ent.strip())
                ek = _norm_entity_key(ent)
                ent_wms[ek] = await self._get_entity_watermark(tenant_id, ent)

        entry = SemanticCacheEntry(
            tenant_id=tenant_id,
            app_name=app_name,
            user_id=user_id,
            query_text=clean_q,
            query_embedding=list(q_vec),
            response_text=clean_resp,
            referenced_entities=clean_ents,
            distinguishing_tokens=_extract_guard_identifiers(clean_q),
            scope_watermark=scope_wm,
            tenant_watermark=tenant_wm,
            app_watermark=app_wm,
            entity_watermarks=ent_wms,
            created_at=now,
            expires_at=exp,
            metadata=dict(metadata or {}),
        )
        while len(self._entries) >= self.max_entries:
            oldest_id = next(iter(self._entries))
            self._entries.pop(oldest_id, None)
        self._entries[entry.cache_id] = entry

        r = await self._get_redis()
        if r is not None:
            rkey = f"{self.key_prefix}:sc_entry:{tenant_id}:{app_name}:{user_id}:{entry.cache_id}"
            payload = json.dumps(entry.model_dump(mode="json"))
            if eff_ttl and eff_ttl > 0:
                await r.set(rkey, payload, ex=int(eff_ttl))
            else:
                await r.set(rkey, payload)
        self.stats["stores"] += 1
        return entry

    async def _is_entry_stale(self, entry: SemanticCacheEntry, now: float) -> bool:
        if entry.expires_at is not None and entry.expires_at <= now:
            return True
        curr_tenant_wm = await self._get_tenant_watermark(entry.tenant_id)
        if curr_tenant_wm > entry.tenant_watermark:
            return True
        curr_app_wm = await self._get_app_watermark(entry.tenant_id, entry.app_name)
        if curr_app_wm > entry.app_watermark:
            return True
        curr_scope_wm = await self._get_scope_watermark(entry.tenant_id, entry.user_id)
        if curr_scope_wm > entry.scope_watermark:
            return True
        for ek, cached_wm in entry.entity_watermarks.items():
            curr_ent_wm = await self._get_entity_watermark(entry.tenant_id, ek)
            if curr_ent_wm > cached_wm:
                return True
        return False

    async def _evict_entry(self, entry: SemanticCacheEntry) -> None:
        self._entries.pop(entry.cache_id, None)
        r = await self._get_redis()
        if r is not None:
            await r.delete(
                f"{self.key_prefix}:sc_entry:{entry.tenant_id}:{entry.app_name}:{entry.user_id}:{entry.cache_id}"
            )

    async def lookup(
        self,
        *,
        tenant_id: str,
        app_name: str,
        user_id: str,
        query: str,
        similarity_threshold: float | None = None,
        query_embedding: list[float] | None = None,
    ) -> tuple[SemanticCacheEntry | None, float, bool]:
        """
        Looks up a valid, fact-fresh cached response for `(tenant_id, app_name, user_id)`.
        Returns `(matched_entry, similarity, stale_evicted)`.
        """
        self.stats["lookups"] += 1
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.default_similarity_threshold
        )
        clean_q = PIIScrubber.scrub(query)
        q_vec = query_embedding if query_embedding is not None else await self.embedder.embed(clean_q)
        q_ids = set(_extract_guard_identifiers(clean_q))
        now = time.time()

        # Merge L1 in-memory entries + Redis shared entries for this scope
        candidates: dict[str, SemanticCacheEntry] = {
            cid: ent
            for cid, ent in self._entries.items()
            if ent.tenant_id == tenant_id
            and ent.app_name == app_name
            and ent.user_id in (user_id, "*")
        }
        r = await self._get_redis()
        if r is not None:
            for u_pat in (user_id, "*"):
                pattern = f"{self.key_prefix}:sc_entry:{tenant_id}:{app_name}:{u_pat}:*"
                async for rkey in r.scan_iter(match=pattern):
                    raw = await r.get(rkey)
                    if not raw:
                        continue
                    ent = SemanticCacheEntry.model_validate(json.loads(raw))
                    candidates.setdefault(ent.cache_id, ent)

        best_entry: SemanticCacheEntry | None = None
        best_sim = -1.0
        stale_evicted = False

        for ent in list(candidates.values()):
            if await self._is_entry_stale(ent, now):
                await self._evict_entry(ent)
                self.stats["stale_evictions"] += 1
                stale_evicted = True
                continue
            ent_ids = set(ent.distinguishing_tokens)
            if (q_ids or ent_ids) and q_ids != ent_ids:
                if _cosine_similarity(q_vec, ent.query_embedding) >= threshold:
                    self.stats["id_guard_rejections"] += 1
                continue
            norm_q_exact = " ".join(clean_q.lower().split())
            norm_ent_exact = " ".join(ent.query_text.lower().split())
            sim = 1.0 if norm_q_exact == norm_ent_exact else _cosine_similarity(q_vec, ent.query_embedding)
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                best_entry = ent

        if best_entry is not None:
            best_entry.hit_count += 1
            self._entries[best_entry.cache_id] = best_entry
            self.stats["hits"] += 1
            return best_entry, round(best_sim, 4), stale_evicted

        self.stats["misses"] += 1
        return None, 0.0, stale_evicted

    async def invalidate_scope(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        user_id: str | None = None,
        entity_names: Sequence[str] = (),
    ) -> int:
        """Explicitly invalidates matching cache entries and advances watermarks."""
        await self.bump_mutation_watermark(
            tenant_id,
            user_id=user_id,
            app_name=app_name if not user_id and not entity_names else None,
            bump_tenant=bool(not app_name and not user_id and not entity_names),
            entity_names=entity_names,
        )
        evicted = 0
        norm_ents = {_norm_entity_key(e) for e in entity_names if e}
        for cid, ent in list(self._entries.items()):
            if ent.tenant_id != tenant_id:
                continue
            if app_name and ent.app_name != app_name:
                continue
            if user_id and ent.user_id != user_id:
                continue
            if norm_ents and not (norm_ents & set(ent.entity_watermarks.keys())):
                continue
            await self._evict_entry(ent)
            evicted += 1
        r = await self._get_redis()
        if r is not None and not norm_ents:
            a_pat = app_name or "*"
            u_pat = user_id or "*"
            keys = [
                k
                async for k in r.scan_iter(
                    match=f"{self.key_prefix}:sc_entry:{tenant_id}:{a_pat}:{u_pat}:*"
                )
            ]
            if keys:
                await r.delete(*keys)
                evicted = max(evicted, len(keys))
        return evicted


class SemanticIntentRouter:
    """
    Fast Embedding + Lexical Hybrid Intent Router unified with Tier-3 Procedural Playbooks
    and `FactAwareSemanticCache`.
    """

    def __init__(
        self,
        embedder: EmbeddingAdapter,
        semantic_cache: FactAwareSemanticCache,
    ) -> None:
        self.embedder = embedder
        self.semantic_cache = semantic_cache
        self._routes: dict[tuple[str, str, str], IntentRouteSpec] = {}

    async def register_route(self, route: IntentRouteSpec) -> IntentRouteSpec:
        vecs = [await self.embedder.embed(u) for u in route.utterances if u.strip()]
        stored = route.model_copy(update={"utterance_embeddings": vecs})
        self._routes[(stored.tenant_id, stored.app_name, stored.intent_name)] = stored
        return stored

    def list_routes(self, tenant_id: str, app_name: str | None = None) -> list[IntentRouteSpec]:
        return [
            r
            for (t_id, a_name, _iname), r in self._routes.items()
            if t_id == tenant_id and (app_name is None or a_name in (app_name, "*"))
        ]

    async def classify(
        self,
        *,
        tenant_id: str,
        app_name: str,
        user_id: str,
        read_namespaces: list[str],
        query: str,
        playbook_adapter: PlaybookStoreAdapter | None = None,
        check_cache: bool = True,
        playbook_threshold: float = 0.65,
        cache_threshold: float | None = None,
    ) -> IntentRouteDecision:
        t0 = time.perf_counter()
        q_vec = await self.embedder.embed(query)
        q_toks = {t for t in re.findall(r"[a-z0-9_]{3,}", query.lower())}

        cache_payload: dict[str, Any] | None = None
        stale_evicted = False
        cache_sim = 0.0
        if check_cache:
            hit, cache_sim, stale_evicted = await self.semantic_cache.lookup(
                tenant_id=tenant_id,
                app_name=app_name,
                user_id=user_id,
                query=query,
                similarity_threshold=cache_threshold,
                query_embedding=q_vec,
            )
            if hit is not None:
                cache_payload = {
                    "cache_id": hit.cache_id,
                    "response_text": hit.response_text,
                    "similarity": cache_sim,
                    "referenced_entities": hit.referenced_entities,
                    "hit_count": hit.hit_count,
                }

        # Match registered custom Intent Routes
        best_route: IntentRouteSpec | None = None
        best_route_score = 0.0
        for r in self.list_routes(tenant_id, app_name):
            for utt, u_vec in zip(r.utterances, r.utterance_embeddings):
                cos = _cosine_similarity(q_vec, u_vec)
                u_toks = {t for t in re.findall(r"[a-z0-9_]{3,}", utt.lower())}
                lex = (len(q_toks & u_toks) / max(1, len(u_toks))) if u_toks else 0.0
                blended = min(1.0, cos * 0.8 + lex * 0.25)
                if blended >= r.min_similarity and blended > best_route_score:
                    best_route_score = blended
                    best_route = r

        # Match Tier-3 Procedural Playbooks (curated or `[AUTO_DREAM_SOP]`)
        best_pb: PlaybookRecord | None = None
        best_pb_score = 0.0
        if playbook_adapter is not None:
            pbs = await playbook_adapter.match_playbooks(
                tenant_id,
                read_namespaces,
                q_vec,
                similarity_threshold=playbook_threshold,
                limit=2,
            )
            for pb in pbs:
                cos = _cosine_similarity(q_vec, pb.embedding) if pb.embedding else 0.0
                p_toks = {t for t in re.findall(r"[a-z0-9_]{3,}", pb.trigger_intent.lower())}
                lex = (len(q_toks & p_toks) / max(1, len(p_toks))) if p_toks else 0.0
                blended = min(1.0, max(cos, cos * 0.75 + lex * 0.3))
                if blended > best_pb_score:
                    best_pb_score = blended
                    best_pb = pb

        route_dict = (
            {
                "route_id": best_route.route_id,
                "intent_name": best_route.intent_name,
                "target_handler": best_route.target_handler,
                "score": round(best_route_score, 4),
                "metadata": best_route.metadata,
            }
            if best_route is not None
            else None
        )
        pb_dict = (
            {
                "playbook_id": best_pb.playbook_id,
                "trigger_intent": best_pb.trigger_intent,
                "workflow_steps": best_pb.workflow_steps,
                "resolution_summary": best_pb.resolution_summary,
                "score": round(best_pb_score, 4),
            }
            if best_pb is not None
            else None
        )

        if cache_payload is not None:
            action: Any = "SERVE_CACHE"
            conf = cache_sim
        elif best_route is not None and best_route_score >= best_pb_score:
            action = "DELEGATE_ROUTE"
            conf = round(best_route_score, 4)
        elif best_pb is not None and best_pb_score >= playbook_threshold:
            action = "EXECUTE_PLAYBOOK"
            conf = round(best_pb_score, 4)
        else:
            action = "FULL_REASONING"
            conf = 0.0

        return IntentRouteDecision(
            query=query,
            recommended_action=action,
            confidence=conf,
            matched_route=route_dict,
            matched_playbook=pb_dict,
            cache_hit=cache_payload,
            stale_cache_evicted=stale_evicted,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
