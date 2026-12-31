from __future__ import annotations

from datetime import datetime, timezone
import json
import re
from typing import Any, Sequence

from ..governance import EntityResolutionGuard
from ..models import (
    CompiledTBox,
    DomainPackSpec,
    EpisodicRecord,
    GraphEdgeMutation,
    GraphFactReadResult,
    GraphVertexUpsert,
    HarmonicCueAnchorRecord,
    OntologyAuditLogEntry,
    OutboxOperation,
    PlatformTenantContext,
    ReasoningTraceStep,
)
from ..ports import (
    EpisodicAndSeedStoreAdapter,
    GraphStoreAdapter,
    RegistryStoreAdapter,
)
from .redis_playbook import RedisPlaybookAndWorkingAdapter


class RedisRegistryAdapter(RedisPlaybookAndWorkingAdapter, RegistryStoreAdapter):
    """
    Standalone Redis implementation of `RegistryStoreAdapter`.
    Can be paired with any Seed, Graph, or Playbook adapter.
    """

    def _k_registry(self, tenant_id: str) -> str:
        return f"{self.key_prefix}:registry:{tenant_id}"

    async def register_app(
        self,
        tenant_id: str,
        app_name: str,
        read_namespaces: list[str],
        write_namespace: str,
        tbox: CompiledTBox,
    ) -> None:
        r = await self._get_redis()
        if r is None:
            raise RuntimeError("RedisRegistryAdapter requires a valid `redis_url`.")
        payload = {
            "tenant_id": tenant_id,
            "app_name": app_name,
            "read_namespaces": read_namespaces,
            "write_namespace": write_namespace,
            "tbox": tbox.model_dump(mode="json"),
        }
        await r.hset(self._k_registry(tenant_id), app_name, json.dumps(payload))

    async def list_registered_apps(
        self, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        r = await self._get_redis()
        if r is None:
            raise RuntimeError("RedisRegistryAdapter requires a valid `redis_url`.")
        apps_out: list[dict[str, Any]] = []
        if tenant_id:
            keys = [self._k_registry(tenant_id)]
        else:
            keys = sorted([k async for k in r.scan_iter(match=f"{self.key_prefix}:registry:*")])
        for hkey in keys:
            raw_vals = await r.hvals(hkey)
            for raw_v in raw_vals:
                parsed = json.loads(raw_v)
                tbox_dict = parsed.get("tbox") or {}
                apps_out.append(
                    {
                        "tenant_id": str(parsed.get("tenant_id", tenant_id or "")),
                        "app_name": str(parsed.get("app_name", "")),
                        "read_namespaces": list(parsed.get("read_namespaces") or []),
                        "write_namespace": str(parsed.get("write_namespace", "")),
                        "tbox_version": str(tbox_dict.get("version", "1.0.0")),
                        "classes_count": len(tbox_dict.get("classes") or {}),
                        "relations_count": len(tbox_dict.get("relations") or {}),
                        "extraction_mode": str(tbox_dict.get("extraction_mode", "hot")),
                    }
                )
        apps_out.sort(key=lambda item: (item["tenant_id"], item["app_name"]))
        return apps_out

    async def upsert_domain_pack(
        self, tenant_id: str, pack: DomainPackSpec
    ) -> None:
        r = await self._get_redis()
        eff_t = tenant_id or "*"
        await r.hset(
            f"{self.key_prefix}:domain_packs:{eff_t}",
            pack.pack_id,
            pack.model_dump_json(),
        )

    async def list_domain_packs(
        self, tenant_id: str = "*"
    ) -> list[DomainPackSpec]:
        r = await self._get_redis()
        eff_t = tenant_id or "*"
        if eff_t == "*":
            keys = sorted([k async for k in r.scan_iter(match=f"{self.key_prefix}:domain_packs:*")])
        else:
            keys = [
                f"{self.key_prefix}:domain_packs:*",
                f"{self.key_prefix}:domain_packs:platform",
                f"{self.key_prefix}:domain_packs:{eff_t}",
            ]
        out: list[DomainPackSpec] = []
        for hk in keys:
            for raw in await r.hvals(hk):
                out.append(DomainPackSpec.model_validate_json(raw))
        return out

    async def append_ontology_audit(
        self, entry: OntologyAuditLogEntry
    ) -> None:
        r = await self._get_redis()
        eff_t = "*" if entry.tenant_id in ("*", "platform", "") else entry.tenant_id
        await r.hset(
            f"{self.key_prefix}:ontology_audit:{eff_t}",
            entry.audit_id,
            entry.model_dump_json(),
        )

    async def list_ontology_audits(
        self, tenant_id: str = "*", limit: int = 200
    ) -> list[OntologyAuditLogEntry]:
        r = await self._get_redis()
        eff_t = tenant_id or "*"
        if eff_t == "*":
            keys = sorted([k async for k in r.scan_iter(match=f"{self.key_prefix}:ontology_audit:*")])
        else:
            keys = [
                f"{self.key_prefix}:ontology_audit:*",
                f"{self.key_prefix}:ontology_audit:platform",
                f"{self.key_prefix}:ontology_audit:{eff_t}",
            ]
        entries: list[OntologyAuditLogEntry] = []
        for hk in keys:
            for raw in await r.hvals(hk):
                entries.append(OntologyAuditLogEntry.model_validate_json(raw))
        entries.sort(key=lambda e: e.timestamp)
        return entries[-limit:]

    async def resolve_context(
        self, tenant_id: str, app_name: str, user_id: str
    ) -> PlatformTenantContext:
        r = await self._get_redis()
        if r is None:
            raise RuntimeError("RedisRegistryAdapter requires a valid `redis_url`.")
        app_private_ns = f"app:{tenant_id}:{app_name}"
        user_private_ns = f"user:{tenant_id}:{user_id}"
        raw = await r.hget(self._k_registry(tenant_id), app_name)
        if not raw:
            return PlatformTenantContext(
                tenant_id=tenant_id,
                app_name=app_name,
                user_id=user_id,
                app_private_namespace=app_private_ns,
                write_namespace=app_private_ns,
                read_namespaces=[
                    app_private_ns,
                    user_private_ns,
                    f"global:{tenant_id}:core",
                ],
                tbox=CompiledTBox(),
            )
        data = json.loads(raw)
        merged_read_ns = list(
            dict.fromkeys([*list(data["read_namespaces"]), user_private_ns])
        )
        return PlatformTenantContext(
            tenant_id=tenant_id,
            app_name=app_name,
            user_id=user_id,
            app_private_namespace=app_private_ns,
            write_namespace=data["write_namespace"],
            read_namespaces=merged_read_ns,
            tbox=CompiledTBox.model_validate(data["tbox"]),
        )


class RedisEpisodicAndSeedAdapter(
    RedisPlaybookAndWorkingAdapter, EpisodicAndSeedStoreAdapter
):
    """
    Standalone Redis implementation of `EpisodicAndSeedStoreAdapter` (Tier 1 Episodic
    Storage, Tier 2 Hybrid RRF Seeding, Entity Resolution Guard, and Transactional Outbox).
    Can be paired with Neo4j, Neptune, PostgresGraphAdapter, or RedisGraphAdapter.
    """

    def _k_episodes(self, tenant_id: str) -> str:
        return f"{self.key_prefix}:episodes:{tenant_id}"

    def _k_cues(self, tenant_id: str) -> str:
        return f"{self.key_prefix}:harmonic_cues:{tenant_id}"

    def _k_vertices(self, tenant_id: str) -> str:
        return f"{self.key_prefix}:vertices:{tenant_id}"

    def _k_outbox(self) -> str:
        return f"{self.key_prefix}:outbox:global"

    async def resolve_existing_vertex_id(
        self,
        ctx: PlatformTenantContext,
        entity_class: str,
        canonical_name: str,
        embedding: list[float],
        similarity_threshold: float = 0.91,
    ) -> str | None:
        r = await self._get_redis()
        raw_vertices = await r.hvals(self._k_vertices(ctx.tenant_id))
        best_vid: str | None = None
        best_score: float = -1.0
        for raw in raw_vertices:
            v = GraphVertexUpsert.model_validate_json(raw)
            if v.namespace not in ctx.read_namespaces or v.entity_class != entity_class:
                continue
            sim = self._cosine(v.embedding, embedding)
            if EntityResolutionGuard.can_merge(
                v.canonical_name, canonical_name, sim, similarity_threshold
            ):
                if v.canonical_name.strip().lower() == canonical_name.strip().lower():
                    return v.vertex_id
                if sim > best_score:
                    best_score = sim
                    best_vid = v.vertex_id
        return best_vid

    async def commit_episodes_and_outbox(
        self,
        ctx: PlatformTenantContext,
        episodes: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
    ) -> None:
        r = await self._get_redis()
        pipe = r.pipeline(transaction=True)
        for ep in episodes:
            pipe.hset(
                self._k_episodes(ctx.tenant_id),
                ep.episode_id,
                ep.model_dump_json(),
            )
        for v in vertex_upserts:
            pipe.hset(
                self._k_vertices(ctx.tenant_id),
                v.vertex_id,
                v.model_dump_json(),
            )
        if outbox_op is not None:
            pipe.hset(
                self._k_outbox(),
                outbox_op.outbox_id,
                outbox_op.model_dump_json(),
            )
        await pipe.execute()

    async def hybrid_seed_search(
        self,
        ctx: PlatformTenantContext,
        query_text: str,
        query_embedding: list[float],
        limit: int = 8,
    ) -> list[GraphVertexUpsert]:
        r = await self._get_redis()
        raw_vertices = await r.hvals(self._k_vertices(ctx.tenant_id))
        candidates: list[GraphVertexUpsert] = []
        pinned_user_seeds: list[GraphVertexUpsert] = []
        user_ns = f"user:{ctx.tenant_id}:{ctx.user_id}"

        for raw in raw_vertices:
            v = GraphVertexUpsert.model_validate_json(raw)
            if v.namespace not in ctx.read_namespaces:
                continue
            if v.namespace == user_ns:
                pinned_user_seeds.append(v)
            candidates.append(v)

        if not candidates:
            return []

        q_tokens = set(re.findall(r"[a-z0-9_]+", query_text.lower()))
        vec_ranked = sorted(
            candidates,
            key=lambda x: self._cosine(x.embedding, query_embedding),
            reverse=True,
        )
        lex_ranked = sorted(
            candidates,
            key=lambda x: len(
                q_tokens
                & set(
                    re.findall(
                        r"[a-z0-9_]+", f"{x.canonical_name} {x.summary}".lower()
                    )
                )
            ),
            reverse=True,
        )

        rrf_scores: dict[str, float] = {}
        by_id: dict[str, GraphVertexUpsert] = {}
        for rank, v in enumerate(vec_ranked, start=1):
            by_id[v.vertex_id] = v
            rrf_scores[v.vertex_id] = rrf_scores.get(v.vertex_id, 0.0) + 1.0 / (
                60 + rank
            )
        for rank, v in enumerate(lex_ranked, start=1):
            by_id[v.vertex_id] = v
            rrf_scores[v.vertex_id] = rrf_scores.get(v.vertex_id, 0.0) + 1.0 / (
                60 + rank
            )

        sorted_ids = sorted(
            rrf_scores.keys(), key=lambda vid: rrf_scores[vid], reverse=True
        )
        top_seeds = [by_id[vid] for vid in sorted_ids[:limit]]
        seen_ids = {v.vertex_id for v in top_seeds}
        for pv in pinned_user_seeds:
            if pv.vertex_id not in seen_ids:
                top_seeds.append(pv)
                seen_ids.add(pv.vertex_id)
        return top_seeds

    async def search_episodes(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 4,
    ) -> list[EpisodicRecord]:
        r = await self._get_redis()
        raw_eps = await r.hvals(self._k_episodes(ctx.tenant_id))
        scored: list[tuple[float, EpisodicRecord]] = []
        for raw in raw_eps:
            ep = EpisodicRecord.model_validate_json(raw)
            if (
                ep.app_name == ctx.app_name
                and ep.user_id == ctx.user_id
                and ep.metadata.get("reconciled_status") != "ARCHIVED_ACT_R"
            ):
                sim = max(0.0, self._cosine(ep.embedding, query_embedding))
                scored.append((sim, ep.model_copy(update={"score": sim})))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ep for _s, ep in scored[:limit]]

    async def upsert_cue_anchors(
        self, ctx: PlatformTenantContext, cues: Sequence[HarmonicCueAnchorRecord]
    ) -> None:
        if not cues:
            return
        r = await self._get_redis()
        cue_key = self._k_cues(ctx.tenant_id)
        for cue in cues:
            if cue.tenant_id != ctx.tenant_id:
                raise PermissionError("Redis Harmonic cue anchor tenant mismatch")
            existing_raw = await r.hget(cue_key, cue.cue_id)
            if existing_raw:
                existing = HarmonicCueAnchorRecord.model_validate_json(existing_raw)
                merged_ids = list(
                    dict.fromkeys([*existing.linked_episode_ids, *cue.linked_episode_ids])
                )
                updated = existing.model_copy(
                    update={
                        "embedding": cue.embedding or existing.embedding,
                        "linked_episode_ids": merged_ids,
                        "updated_at": cue.updated_at,
                    }
                )
                await r.hset(cue_key, cue.cue_id, updated.model_dump_json())
            else:
                await r.hset(cue_key, cue.cue_id, cue.model_dump_json())

    async def search_cue_anchors(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 8,
        min_similarity: float = 0.0,
    ) -> list[tuple[HarmonicCueAnchorRecord, float]]:
        r = await self._get_redis()
        raw_cues = await r.hvals(self._k_cues(ctx.tenant_id))
        scored: list[tuple[HarmonicCueAnchorRecord, float]] = []
        for raw in raw_cues:
            rec = HarmonicCueAnchorRecord.model_validate_json(raw)
            if (
                rec.tenant_id != ctx.tenant_id
                or rec.app_name != ctx.app_name
                or rec.user_id != ctx.user_id
            ):
                continue
            sim = self._cosine(rec.embedding, query_embedding)
            if sim >= min_similarity:
                scored.append((rec, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    async def get_cue_anchors_by_texts(
        self, ctx: PlatformTenantContext, cue_texts: Sequence[str]
    ) -> list[HarmonicCueAnchorRecord]:
        if not cue_texts:
            return []
        r = await self._get_redis()
        cids = list(
            dict.fromkeys(
                HarmonicCueAnchorRecord.deterministic_id(
                    ctx.tenant_id, ctx.app_name, ctx.user_id, ct
                )
                for ct in cue_texts
            )
        )
        raw_vals = await r.hmget(self._k_cues(ctx.tenant_id), cids)
        out: list[HarmonicCueAnchorRecord] = []
        for raw in raw_vals:
            if raw:
                rec = HarmonicCueAnchorRecord.model_validate_json(raw)
                if rec.app_name == ctx.app_name and rec.user_id == ctx.user_id:
                    out.append(rec)
        return out

    async def get_episodes_by_ids(
        self, ctx: PlatformTenantContext, episode_ids: Sequence[str]
    ) -> list[EpisodicRecord]:
        if not episode_ids:
            return []
        r = await self._get_redis()
        raw_vals = await r.hmget(self._k_episodes(ctx.tenant_id), list(episode_ids))
        out: list[EpisodicRecord] = []
        for raw in raw_vals:
            if raw:
                ep = EpisodicRecord.model_validate_json(raw)
                if ep.app_name == ctx.app_name and ep.user_id == ctx.user_id:
                    out.append(ep)
        return out

    async def hybrid_lexical_episodes(
        self, ctx: PlatformTenantContext, query_text: str, limit: int = 8
    ) -> list[EpisodicRecord]:
        from collections import Counter
        import math
        from ..harmonic import HarmonicDistiller

        q_tokens = {
            w
            for w in re.findall(r"[a-z0-9_\-]{2,}", query_text.lower())
            if w not in HarmonicDistiller._STOPWORDS
        }
        if not q_tokens:
            return []
        r = await self._get_redis()
        raw_eps = await r.hvals(self._k_episodes(ctx.tenant_id))
        corpus: list[tuple[EpisodicRecord, Counter[str], int]] = []
        df: Counter[str] = Counter()
        for raw in raw_eps:
            ep = EpisodicRecord.model_validate_json(raw)
            if (
                ep.app_name != ctx.app_name
                or ep.user_id != ctx.user_id
                or ep.metadata.get("reconciled_status") == "ARCHIVED_ACT_R"
            ):
                continue
            doc_text = f"{ep.author} {ep.primary_abstraction} {' '.join(ep.cue_anchors)} {ep.content_text}".lower()
            toks = [
                w
                for w in re.findall(r"[a-z0-9_\-]{2,}", doc_text)
                if w not in HarmonicDistiller._STOPWORDS
            ]
            if not toks:
                continue
            tf = Counter(toks)
            for qt in q_tokens:
                if qt in tf:
                    df[qt] += 1
            corpus.append((ep, tf, len(toks)))
        if not corpus:
            return []
        n_docs = len(corpus)
        avg_dl = sum(dl for _, _, dl in corpus) / max(1, n_docs)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, EpisodicRecord]] = []
        for ep, tf, dl in corpus:
            bm25 = 0.0
            for qt in q_tokens:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                n_q = df.get(qt, 0)
                idf = math.log(((n_docs - n_q + 0.5) / (n_q + 0.5)) + 1.0)
                bm25 += idf * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))))
            if bm25 > 0.0:
                scored.append((bm25, ep.model_copy(update={"score": bm25})))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [ep for _s, ep in scored[:limit]]

    async def unlink_episodes_from_cues(
        self, ctx: PlatformTenantContext, episode_ids: Sequence[str]
    ) -> None:
        rm = set(episode_ids)
        if not rm:
            return
        r = await self._get_redis()
        cue_key = self._k_cues(ctx.tenant_id)
        raw_map = await r.hgetall(cue_key)
        for cid, raw in raw_map.items():
            rec = HarmonicCueAnchorRecord.model_validate_json(raw)
            if rec.app_name != ctx.app_name or rec.user_id != ctx.user_id:
                continue
            rem = [eid for eid in rec.linked_episode_ids if eid not in rm]
            if not rem:
                await r.hdel(cue_key, cid)
            elif len(rem) != len(rec.linked_episode_ids):
                await r.hset(
                    cue_key,
                    cid,
                    rec.model_copy(update={"linked_episode_ids": rem}).model_dump_json(),
                )

    async def fetch_pending_outbox(self, batch_size: int = 25) -> list[OutboxOperation]:
        r = await self._get_redis()
        raw_ops = await r.hvals(self._k_outbox())
        now_iso = datetime.now(timezone.utc).isoformat()
        pending: list[OutboxOperation] = []
        for raw in raw_ops:
            op = OutboxOperation.model_validate_json(raw)
            if op.status in ("PENDING", "RETRY") and op.attempts < 5:
                if op.next_retry_at and op.next_retry_at > now_iso:
                    continue
                pending.append(op)
        return pending[:batch_size]

    async def peek_pending_outbox(
        self, batch_size: int = 50, tenant_id: str = "*"
    ) -> list[OutboxOperation]:
        r = await self._get_redis()
        raw_ops = await r.hvals(self._k_outbox())
        out: list[OutboxOperation] = []
        for raw in raw_ops:
            op = OutboxOperation.model_validate_json(raw)
            if tenant_id != "*" and op.tenant_id != tenant_id:
                continue
            if op.status in ("PENDING", "RETRY", "PROCESSING", "DEAD_LETTER"):
                out.append(op)
        return out[:batch_size]

    async def mark_outbox_processed(self, outbox_id: str) -> None:
        r = await self._get_redis()
        raw = await r.hget(self._k_outbox(), outbox_id)
        if raw:
            op = OutboxOperation.model_validate_json(raw)
            op.status = "PROCESSED"
            await r.hset(self._k_outbox(), outbox_id, op.model_dump_json())

    async def mark_outbox_failed(self, outbox_id: str, error_msg: str) -> None:
        from datetime import timedelta

        r = await self._get_redis()
        raw = await r.hget(self._k_outbox(), outbox_id)
        if raw:
            op = OutboxOperation.model_validate_json(raw)
            op.attempts += 1
            op.last_error = error_msg[:500]
            if op.attempts >= 5:
                op.status = "DEAD_LETTER"
                op.next_retry_at = None
            else:
                op.status = "RETRY"
                op.next_retry_at = (
                    datetime.now(timezone.utc) + timedelta(seconds=2 ** min(op.attempts, 6))
                ).isoformat()
            await r.hset(self._k_outbox(), outbox_id, op.model_dump_json())

    async def replay_dead_letter_outbox(
        self, tenant_id: str = "*", limit: int = 100
    ) -> int:
        r = await self._get_redis()
        raw_map = await r.hgetall(self._k_outbox())
        replayed = 0
        for oid, raw in raw_map.items():
            if replayed >= limit:
                break
            op = OutboxOperation.model_validate_json(raw)
            if op.status == "DEAD_LETTER" and (tenant_id == "*" or op.tenant_id == tenant_id):
                op.status = "PENDING"
                op.attempts = 0
                op.next_retry_at = None
                await r.hset(self._k_outbox(), oid, op.model_dump_json())
                replayed += 1
        return replayed

    async def purge_user_data(self, ctx: PlatformTenantContext) -> list[str]:
        r = await self._get_redis()
        raw_map = await r.hgetall(self._k_episodes(ctx.tenant_id))
        from ..security import get_current_principal

        principal = get_current_principal()
        restrict_to_app = bool(
            principal is not None and principal.allowed_apps is not None
        )
        purged_ids: list[str] = []
        for ep_id, raw in raw_map.items():
            ep = EpisodicRecord.model_validate_json(raw)
            if ep.user_id == ctx.user_id and (
                not restrict_to_app or ep.app_name == ctx.app_name
            ):
                purged_ids.append(ep_id)
        if purged_ids:
            await r.hdel(self._k_episodes(ctx.tenant_id), *purged_ids)
        cue_key = self._k_cues(ctx.tenant_id)
        raw_cues = await r.hgetall(cue_key)
        cue_del = []
        for cid, raw in raw_cues.items():
            cue_rec = HarmonicCueAnchorRecord.model_validate_json(raw)
            if cue_rec.user_id == ctx.user_id and (
                not restrict_to_app or cue_rec.app_name == ctx.app_name
            ):
                cue_del.append(cid)
        if cue_del:
            await r.hdel(cue_key, *cue_del)
        return purged_ids

    async def purge_user_outbox(
        self,
        tenant_id: str,
        user_id: str,
        episode_ids: Sequence[str] = (),
        *,
        app_name: str | None = None,
    ) -> int:
        r = await self._get_redis()
        ep_set = set(episode_ids)
        user_ns = f"user:{tenant_id}:{user_id}"
        raw_map = await r.hgetall(self._k_outbox())
        to_del: list[str] = []
        for oid, raw in raw_map.items():
            op = OutboxOperation.model_validate_json(raw)
            if op.tenant_id != tenant_id:
                continue
            pl = op.payload or {}
            edges = pl.get("edges") or []
            verts = pl.get("vertices") or []
            if app_name is not None:
                matches_user = any(
                    isinstance(ed, dict)
                    and (
                        (ed.get("source_episode_id") and ed.get("source_episode_id") in ep_set)
                        or (ed.get("user_id") == user_id and ed.get("source_app") == app_name)
                    )
                    for ed in edges
                ) or (pl.get("user_id") == user_id and pl.get("app_name") == app_name)
            else:
                matches_user = (
                    any(
                        isinstance(ed, dict)
                        and (
                            ed.get("user_id") == user_id
                            or (ed.get("source_episode_id") and ed.get("source_episode_id") in ep_set)
                        )
                        for ed in edges
                    )
                    or any(
                        isinstance(v, dict) and v.get("namespace") == user_ns
                        for v in verts
                    )
                    or pl.get("user_id") == user_id
                )
            if matches_user:
                to_del.append(oid)
        if to_del:
            await r.hdel(self._k_outbox(), *to_del)
        return len(to_del)

    async def list_episodes_for_maintenance(
        self, tenant_id: str | None = None
    ) -> list[EpisodicRecord]:
        r = await self._get_redis()
        if tenant_id and tenant_id != "*":
            keys = [self._k_episodes(tenant_id)]
        else:
            keys = sorted([k async for k in r.scan_iter(match=f"{self.key_prefix}:episodes:*")])
        out: list[EpisodicRecord] = []
        for hk in keys:
            for raw in await r.hvals(hk):
                out.append(EpisodicRecord.model_validate_json(raw))
        out.sort(key=lambda ep: ep.created_at)
        return out

    async def delete_episodes_by_ids(
        self, tenant_id: str, episode_ids: Sequence[str]
    ) -> int:
        if not episode_ids:
            return 0
        r = await self._get_redis()
        return int(await r.hdel(self._k_episodes(tenant_id), *list(episode_ids)))

    async def clear_extraction_pending_flag(
        self, tenant_id: str, episode_ids: Sequence[str]
    ) -> int:
        if not episode_ids:
            return 0
        r = await self._get_redis()
        updated = 0
        ep_key = self._k_episodes(tenant_id)
        for eid in episode_ids:
            raw = await r.hget(ep_key, eid)
            if not raw:
                continue
            ep = EpisodicRecord.model_validate_json(raw)
            if ep.metadata.pop("extraction_pending", None) is not None:
                await r.hset(ep_key, eid, ep.model_dump_json())
                updated += 1
        return updated

    async def upsert_semantic_seeds(
        self,
        ctx: PlatformTenantContext,
        vertex_upserts: Sequence[GraphVertexUpsert],
    ) -> None:
        if not vertex_upserts:
            return
        r = await self._get_redis()
        pipe = r.pipeline(transaction=True)
        for v in vertex_upserts:
            if v.tenant_id != ctx.tenant_id:
                raise PermissionError("Redis semantic seed write tenant mismatch")
            pipe.hset(self._k_vertices(ctx.tenant_id), v.vertex_id, v.model_dump_json())
        await pipe.execute()

    async def list_namespace_seeds(
        self,
        ctx: PlatformTenantContext,
        namespace: str,
        limit: int = 200,
    ) -> list[GraphVertexUpsert]:
        r = await self._get_redis()
        raw_vertices = await r.hvals(self._k_vertices(ctx.tenant_id))
        out: list[GraphVertexUpsert] = []
        for raw in raw_vertices:
            v = GraphVertexUpsert.model_validate_json(raw)
            if v.namespace == namespace:
                out.append(v)
                if len(out) >= limit:
                    break
        return out

    async def update_seed_dossier(
        self,
        tenant_id: str,
        vertex_id: str,
        dossier_summary: str,
        embedding: list[float] | None = None,
    ) -> bool:
        r = await self._get_redis()
        vkey = self._k_vertices(tenant_id)
        raw = await r.hget(vkey, vertex_id)
        if not raw:
            return False
        v = GraphVertexUpsert.model_validate_json(raw)
        v.summary = dossier_summary
        if embedding:
            v.embedding = list(embedding)
        await r.hset(vkey, vertex_id, v.model_dump_json())
        return True

    async def purge_user_semantic_seeds(self, ctx: PlatformTenantContext) -> int:
        r = await self._get_redis()
        user_ns = f"user:{ctx.tenant_id}:{ctx.user_id}"
        vkey = self._k_vertices(ctx.tenant_id)
        raw_map = await r.hgetall(vkey)
        vids = [
            vid
            for vid, raw in raw_map.items()
            if GraphVertexUpsert.model_validate_json(raw).namespace == user_ns
        ]
        if vids:
            await r.hdel(vkey, *vids)
        return len(vids)

    async def list_user_episodes(
        self,
        ctx: PlatformTenantContext,
        limit: int = 50,
        *,
        include_archived: bool = False,
    ) -> list[EpisodicRecord]:
        r = await self._get_redis()
        raw_eps = await r.hvals(self._k_episodes(ctx.tenant_id))
        matched = [
            EpisodicRecord.model_validate_json(raw)
            for raw in raw_eps
        ]
        filtered = [
            ep
            for ep in matched
            if ep.app_name == ctx.app_name
            and ep.user_id == ctx.user_id
            and (
                include_archived
                or ep.metadata.get("reconciled_status") != "ARCHIVED_ACT_R"
            )
        ]
        filtered.sort(key=lambda ep: ep.created_at, reverse=True)
        return filtered[:limit]

    async def patch_episode_metadata(
        self,
        ctx: PlatformTenantContext,
        episode_id: str,
        metadata_patch: dict,
    ) -> str | None:
        from ..act_r import _is_finite_number

        r = await self._get_redis()
        ekey = self._k_episodes(ctx.tenant_id)
        try:
            from redis.exceptions import WatchError as _RedisWatchError
        except ImportError:
            class _RedisWatchError(Exception):  # type: ignore[no-redef]
                pass

        for _attempt in range(16):
            pipe = r.pipeline()
            try:
                if hasattr(pipe, "watch"):
                    await pipe.watch(ekey)
                raw = await (
                    pipe.hget(ekey, episode_id)
                    if hasattr(pipe, "watch")
                    else r.hget(ekey, episode_id)
                )
                if not raw:
                    if hasattr(pipe, "unwatch"):
                        await pipe.unwatch()
                    return None
                ep = EpisodicRecord.model_validate_json(raw)
                if (
                    ep.tenant_id != ctx.tenant_id
                    or ep.app_name != ctx.app_name
                    or ep.user_id != ctx.user_id
                ):
                    if hasattr(pipe, "unwatch"):
                        await pipe.unwatch()
                    raise PermissionError("Redis episode patch tenant/app/user mismatch")
                ep.metadata.update(metadata_patch)
                if "primary_abstraction" in metadata_patch:
                    ep.primary_abstraction = str(metadata_patch["primary_abstraction"] or "")
                if "cue_anchors" in metadata_patch and isinstance(
                    metadata_patch["cue_anchors"], (list, tuple)
                ):
                    ep.cue_anchors = [str(c) for c in metadata_patch["cue_anchors"]]
                if "expires_at" in metadata_patch:
                    if metadata_patch["expires_at"] is None:
                        ep.expires_at = None
                        ep.metadata.pop("expires_at", None)
                    else:
                        ep.expires_at = str(metadata_patch["expires_at"])
                if "access_count" in metadata_patch and _is_finite_number(
                    metadata_patch["access_count"]
                ):
                    ep.access_count = max(1, int(metadata_patch["access_count"]))
                if (
                    "last_accessed_at" in metadata_patch
                    and metadata_patch["last_accessed_at"] is not None
                ):
                    ep.last_accessed_at = str(metadata_patch["last_accessed_at"])
                if "importance_score" in metadata_patch and _is_finite_number(
                    metadata_patch["importance_score"]
                ):
                    ep.importance_score = min(
                        1.0, max(0.0, float(metadata_patch["importance_score"]))
                    )
                if hasattr(pipe, "multi"):
                    pipe.multi()
                pipe.hset(ekey, episode_id, ep.model_dump_json())
                await pipe.execute()
                return ep.content_text
            except _RedisWatchError:
                continue
            finally:
                if hasattr(pipe, "reset"):
                    res_fn = pipe.reset()
                    if hasattr(res_fn, "__await__"):
                        await res_fn
        raise RuntimeError(
            f"Redis WATCH conflict limit exceeded patching episode '{episode_id}'"
        )

    async def update_user_episode(
        self,
        ctx: PlatformTenantContext,
        episode_id: str,
        content_text: str,
        embedding: list[float],
        metadata_patch: dict | None = None,
    ) -> str | None:
        """Atomically updates an episode's text, embedding, and derived metadata using Redis WATCH + MULTI/EXEC OCC."""
        from ..act_r import _is_finite_number

        r = await self._get_redis()
        ekey = self._k_episodes(ctx.tenant_id)
        try:
            from redis.exceptions import WatchError as _RedisWatchError
        except ImportError:
            class _RedisWatchError(Exception):  # type: ignore[no-redef]
                pass

        for _attempt in range(16):
            pipe = r.pipeline()
            try:
                if hasattr(pipe, "watch"):
                    await pipe.watch(ekey)
                raw = await (
                    pipe.hget(ekey, episode_id)
                    if hasattr(pipe, "watch")
                    else r.hget(ekey, episode_id)
                )
                if not raw:
                    if hasattr(pipe, "unwatch"):
                        await pipe.unwatch()
                    return None
                ep = EpisodicRecord.model_validate_json(raw)
                if (
                    ep.tenant_id != ctx.tenant_id
                    or ep.app_name != ctx.app_name
                    or ep.user_id != ctx.user_id
                ):
                    if hasattr(pipe, "unwatch"):
                        await pipe.unwatch()
                    return None
                prev_text = ep.content_text
                ep.content_text = content_text
                ep.embedding = list(embedding)
                patch = dict(metadata_patch or {})
                remove_keys = patch.pop("__delete_metadata_keys__", None)
                ep.metadata.update(patch)
                if isinstance(remove_keys, (list, tuple, set)):
                    for rk in remove_keys:
                        ep.metadata.pop(str(rk), None)
                if "primary_abstraction" in patch:
                    ep.primary_abstraction = str(patch["primary_abstraction"] or "")
                if "cue_anchors" in patch:
                    ep.cue_anchors = list(patch["cue_anchors"] or [])
                if "expires_at" in patch:
                    ep.expires_at = (
                        str(patch["expires_at"]) if patch["expires_at"] is not None else None
                    )
                elif remove_keys and "expires_at" in remove_keys:
                    ep.expires_at = None
                if "importance_score" in patch and _is_finite_number(patch["importance_score"]):
                    ep.importance_score = min(
                        1.0, max(0.0, float(patch["importance_score"]))
                    )
                if hasattr(pipe, "multi"):
                    pipe.multi()
                pipe.hset(ekey, episode_id, ep.model_dump_json())
                await pipe.execute()
                return prev_text
            except _RedisWatchError:
                continue
            finally:
                if hasattr(pipe, "reset"):
                    res_fn = pipe.reset()
                    if hasattr(res_fn, "__await__"):
                        await res_fn
        raise RuntimeError(
            f"Redis WATCH conflict limit exceeded updating episode '{episode_id}'"
        )

    async def delete_user_episode(
        self, ctx: PlatformTenantContext, episode_id: str
    ) -> str | None:
        """Atomically deletes a single user episode after verifying tenant/app/user ownership via WATCH + MULTI/EXEC OCC."""
        r = await self._get_redis()
        ekey = self._k_episodes(ctx.tenant_id)
        try:
            from redis.exceptions import WatchError as _RedisWatchError
        except ImportError:
            class _RedisWatchError(Exception):  # type: ignore[no-redef]
                pass

        for _attempt in range(16):
            pipe = r.pipeline()
            try:
                if hasattr(pipe, "watch"):
                    await pipe.watch(ekey)
                raw = await (
                    pipe.hget(ekey, episode_id)
                    if hasattr(pipe, "watch")
                    else r.hget(ekey, episode_id)
                )
                if not raw:
                    if hasattr(pipe, "unwatch"):
                        await pipe.unwatch()
                    return None
                ep = EpisodicRecord.model_validate_json(raw)
                if (
                    ep.tenant_id != ctx.tenant_id
                    or ep.app_name != ctx.app_name
                    or ep.user_id != ctx.user_id
                ):
                    if hasattr(pipe, "unwatch"):
                        await pipe.unwatch()
                    return None
                if hasattr(pipe, "multi"):
                    pipe.multi()
                pipe.hdel(ekey, episode_id)
                await pipe.execute()
                return ep.content_text
            except _RedisWatchError:
                continue
            finally:
                if hasattr(pipe, "reset"):
                    res_fn = pipe.reset()
                    if hasattr(res_fn, "__await__"):
                        await res_fn
        raise RuntimeError(
            f"Redis WATCH conflict limit exceeded deleting episode '{episode_id}'"
        )

    async def record_episode_access(
        self,
        ctx: PlatformTenantContext,
        episode_ids: Sequence[str],
        accessed_at_iso: str | None = None,
    ) -> int:
        from ..act_r import ActRActivationEngine

        want = list(dict.fromkeys(str(eid) for eid in episode_ids if eid))
        if not want:
            return 0
        r = await self._get_redis()
        ekey = self._k_episodes(ctx.tenant_id)
        try:
            from redis.exceptions import WatchError as _RedisWatchError
        except ImportError:
            class _RedisWatchError(Exception):  # type: ignore[no-redef]
                pass

        for _attempt in range(16):
            pipe = r.pipeline()
            try:
                if hasattr(pipe, "watch"):
                    await pipe.watch(ekey)
                raw_vals = await (
                    pipe.hmget(ekey, want)
                    if hasattr(pipe, "watch")
                    else r.hmget(ekey, want)
                )
                staged: list[tuple[str, str]] = []
                for eid, raw in zip(want, raw_vals):
                    if not raw:
                        continue
                    ep = EpisodicRecord.model_validate_json(raw)
                    if (
                        ep.tenant_id != ctx.tenant_id
                        or ep.app_name != ctx.app_name
                        or ep.user_id != ctx.user_id
                    ):
                        continue
                    ActRActivationEngine.record_episode_presentation_in_place(
                        ep, accessed_at=accessed_at_iso
                    )
                    staged.append((eid, ep.model_dump_json()))
                if not staged:
                    if hasattr(pipe, "unwatch"):
                        await pipe.unwatch()
                    return 0
                if hasattr(pipe, "multi"):
                    pipe.multi()
                for eid, payload_json in staged:
                    pipe.hset(ekey, eid, payload_json)
                await pipe.execute()
                return len(staged)
            except _RedisWatchError:
                continue
            finally:
                if hasattr(pipe, "reset"):
                    res_fn = pipe.reset()
                    if hasattr(res_fn, "__await__"):
                        await res_fn
        raise RuntimeError("Redis WATCH conflict limit exceeded recording episode access")


class RedisGraphAdapter(RedisPlaybookAndWorkingAdapter, GraphStoreAdapter):
    """
    Standalone Redis implementation of `GraphStoreAdapter` (Bi-Temporal Semantic Graph
    with functional edge invalidation & Tier 3 Procedural Reasoning Traces).
    Can be paired with PostgresPgVectorAdapter, OpenSearchSeedAdapter, or RedisEpisodicAndSeedAdapter.
    """

    def _k_vertices(self, tenant_id: str) -> str:
        return f"{self.key_prefix}:vertices:{tenant_id}"

    def _k_edges(self, tenant_id: str) -> str:
        return f"{self.key_prefix}:edges:{tenant_id}"

    def _k_traces(self, tenant_id: str) -> str:
        return f"{self.key_prefix}:traces:{tenant_id}"

    async def upsert_vertices_and_bitemporal_edges(
        self,
        tenant_id: str,
        vertices: Sequence[GraphVertexUpsert],
        edges: Sequence[GraphEdgeMutation],
    ) -> None:
        r = await self._get_redis()
        for v in vertices:
            existing_raw = await r.hget(self._k_vertices(tenant_id), v.vertex_id)
            if existing_raw and not v.embedding:
                old_v = GraphVertexUpsert.model_validate_json(existing_raw)
                v.embedding = old_v.embedding
            await r.hset(self._k_vertices(tenant_id), v.vertex_id, v.model_dump_json())

        raw_edges = await r.hgetall(self._k_edges(tenant_id))
        existing_edges: dict[str, GraphEdgeMutation] = {
            eid: GraphEdgeMutation.model_validate_json(raw)
            for eid, raw in raw_edges.items()
        }

        for new_e in edges:
            if new_e.is_functional:
                for eid, cur_e in existing_edges.items():
                    if (
                        cur_e.source_vertex_id == new_e.source_vertex_id
                        and cur_e.predicate == new_e.predicate
                        and cur_e.namespace == new_e.namespace
                        and cur_e.t_invalid == "ACTIVE"
                        and cur_e.target_vertex_id != new_e.target_vertex_id
                    ):
                        cur_e.t_invalid = new_e.t_valid
                        await r.hset(
                            self._k_edges(tenant_id), eid, cur_e.model_dump_json()
                        )

            matched_dup = False
            for eid, cur_e in existing_edges.items():
                if (
                    cur_e.source_vertex_id == new_e.source_vertex_id
                    and cur_e.predicate == new_e.predicate
                    and cur_e.target_vertex_id == new_e.target_vertex_id
                    and cur_e.namespace == new_e.namespace
                    and cur_e.t_invalid == "ACTIVE"
                ):
                    cur_e.fact_summary = new_e.fact_summary
                    cur_e.reinforcement_count += 1
                    cur_e.confidence = min(1.0, cur_e.confidence + 0.03)
                    await r.hset(self._k_edges(tenant_id), eid, cur_e.model_dump_json())
                    matched_dup = True
                    break

            if not matched_dup:
                existing_edges[new_e.edge_id] = new_e
                await r.hset(
                    self._k_edges(tenant_id),
                    new_e.edge_id,
                    new_e.model_dump_json(),
                )

    async def expand_active_subgraph(
        self,
        ctx: PlatformTenantContext,
        seed_vertex_ids: Sequence[str],
        as_of_iso: str | None = None,
        max_hops: int = 2,
        limit: int = 25,
    ) -> list[GraphFactReadResult]:
        if not seed_vertex_ids:
            return []
        r = await self._get_redis()
        raw_vertices = await r.hgetall(self._k_vertices(ctx.tenant_id))
        vertices = {
            vid: GraphVertexUpsert.model_validate_json(raw)
            for vid, raw in raw_vertices.items()
        }
        raw_edges = await r.hvals(self._k_edges(ctx.tenant_id))
        all_edges = [GraphEdgeMutation.model_validate_json(raw) for raw in raw_edges]

        frontier = set(seed_vertex_ids)
        visited_vertices = set(seed_vertex_ids)
        seen_edge_ids: set[str] = set()
        results: list[GraphFactReadResult] = []

        for _hop in range(max(1, max_hops)):
            if not frontier or len(results) >= limit:
                break
            next_frontier: set[str] = set()
            for e in all_edges:
                if e.edge_id in seen_edge_ids:
                    continue
                if e.namespace not in ctx.read_namespaces:
                    continue
                if (
                    e.source_vertex_id not in frontier
                    and e.target_vertex_id not in frontier
                ):
                    continue
                if as_of_iso is None:
                    if e.t_invalid != "ACTIVE":
                        continue
                else:
                    if not (
                        e.t_valid <= as_of_iso
                        and (e.t_invalid == "ACTIVE" or e.t_invalid > as_of_iso)
                    ):
                        continue

                src_v = vertices.get(e.source_vertex_id)
                tgt_v = vertices.get(e.target_vertex_id)
                if not src_v or not tgt_v:
                    continue
                if (
                    src_v.namespace not in ctx.read_namespaces
                    or tgt_v.namespace not in ctx.read_namespaces
                ):
                    continue

                seen_edge_ids.add(e.edge_id)
                results.append(
                    GraphFactReadResult(
                        source_name=src_v.canonical_name,
                        source_class=src_v.entity_class,
                        predicate=e.predicate,
                        target_name=tgt_v.canonical_name,
                        target_class=tgt_v.entity_class,
                        fact_summary=e.fact_summary,
                        t_valid=e.t_valid,
                        t_invalid=e.t_invalid,
                        namespace=e.namespace,
                        source_episode_id=e.source_episode_id,
                        confidence=e.confidence,
                        reinforcement_count=e.reinforcement_count,
                    )
                )
                for vid in (e.source_vertex_id, e.target_vertex_id):
                    if vid not in visited_vertices:
                        visited_vertices.add(vid)
                        next_frontier.add(vid)
                if len(results) >= limit:
                    break
            frontier = next_frontier

        return results[:limit]

    async def record_reasoning_trace(
        self,
        ctx: PlatformTenantContext,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
    ) -> None:
        r = await self._get_redis()
        payload = {
            "run_id": run_id,
            "session_id": session_id,
            "app_name": ctx.app_name,
            "user_id": ctx.user_id,
            "namespace": ctx.app_private_namespace,
            "steps": [s.model_dump(mode="json") for s in steps],
        }
        await r.hset(self._k_traces(ctx.tenant_id), run_id, json.dumps(payload))

    async def purge_episode_lineage(
        self,
        tenant_id: str,
        episode_ids: Sequence[str],
        user_id: str,
        *,
        app_name: str | None = None,
    ) -> None:
        from ..security import get_current_principal

        principal = get_current_principal()
        eff_app = app_name
        if eff_app is None and principal is not None and principal.allowed_apps is not None:
            # Fail-closed if called without explicit app_name under app-restricted principal
            allowed_clean = [a.split(":", 1)[-1] for a in principal.allowed_apps if a]
            eff_app = allowed_clean[0] if len(allowed_clean) == 1 else "__restricted__"

        r = await self._get_redis()
        raw_edges = await r.hgetall(self._k_edges(tenant_id))
        to_delete: list[str] = []
        ep_set = set(episode_ids)
        for eid, raw in raw_edges.items():
            e = GraphEdgeMutation.model_validate_json(raw)
            if e.source_episode_id in ep_set or (
                e.user_id == user_id
                and (eff_app is None or e.source_app == eff_app)
            ):
                to_delete.append(eid)
        if to_delete:
            await r.hdel(self._k_edges(tenant_id), *to_delete)

        raw_traces = await r.hgetall(self._k_traces(tenant_id))
        trace_del = []
        for rid, traw in raw_traces.items():
            tp = json.loads(traw)
            if tp.get("user_id") == user_id and (
                eff_app is None or tp.get("app_name") == eff_app
            ):
                trace_del.append(rid)
        if trace_del:
            await r.hdel(self._k_traces(tenant_id), *trace_del)

        if eff_app is None:
            user_ns = f"user:{tenant_id}:{user_id}"
            vkey = self._k_vertices(tenant_id)
            raw_verts = await r.hgetall(vkey)
            vert_del = [
                vid
                for vid, vraw in raw_verts.items()
                if GraphVertexUpsert.model_validate_json(vraw).namespace == user_ns
            ]
            if vert_del:
                await r.hdel(vkey, *vert_del)


class RedisUnifiedAdapter(
    RedisRegistryAdapter,
    RedisEpisodicAndSeedAdapter,
    RedisGraphAdapter,
):
    """
    Single-Stack Pure Redis Unified Adapter (`RegistryStoreAdapter` +
    `EpisodicAndSeedStoreAdapter` + `GraphStoreAdapter` + `PlaybookStoreAdapter`).
    """
