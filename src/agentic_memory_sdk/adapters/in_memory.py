from __future__ import annotations

import math
import operator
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
    PlaybookRecord,
    ReasoningTraceStep,
)
from ..ports import (
    EpisodicAndSeedStoreAdapter,
    GraphStoreAdapter,
    PlaybookStoreAdapter,
    RegistryStoreAdapter,
)


class InMemoryUnifiedAdapter(
    RegistryStoreAdapter,
    EpisodicAndSeedStoreAdapter,
    GraphStoreAdapter,
    PlaybookStoreAdapter,
):
    """
    Zero-dependency in-memory reference adapter enforcing the exact same
    RLS namespace isolation, hybrid RRF search, bi-temporal functional edge invalidation,
    reasoning trace storage, transactional outbox, procedural playbooks, and GDPR lineage purge rules.
    """

    def __init__(self):
        self.registry: dict[tuple[str, str], tuple[list[str], str, CompiledTBox]] = {}
        self.episodes: list[EpisodicRecord] = []
        self.seeds: dict[tuple[str, str], GraphVertexUpsert] = {}
        self.edges: list[dict[str, Any]] = []
        self.traces: dict[tuple[str, str], dict[str, Any]] = {}
        self.outbox: dict[str, OutboxOperation] = {}
        self.playbooks: dict[tuple[str, str], PlaybookRecord] = {}
        self.cue_anchors: dict[tuple[str, str, str, str], HarmonicCueAnchorRecord] = {}
        self.domain_packs: dict[tuple[str, str], DomainPackSpec] = {}
        self.ontology_audits: list[OntologyAuditLogEntry] = []

    @staticmethod
    def _cosine(a: list[float], b: list[float], nb: float | None = None) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(map(operator.mul, a, b))
        na = math.sqrt(sum(map(operator.mul, a, a)))
        norm_b = nb if nb is not None else math.sqrt(sum(map(operator.mul, b, b)))
        return dot / (na * norm_b) if (na and norm_b) else 0.0

    async def register_app(
        self,
        tenant_id: str,
        app_name: str,
        read_namespaces: list[str],
        write_namespace: str,
        tbox: CompiledTBox,
    ) -> None:
        self.registry[(tenant_id, app_name)] = (
            list(read_namespaces),
            write_namespace,
            tbox,
        )

    async def list_registered_apps(
        self, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        apps_out: list[dict[str, Any]] = []
        for (t_id, a_name), (read_ns, write_ns, tbox) in sorted(self.registry.items()):
            if tenant_id and t_id != tenant_id:
                continue
            apps_out.append(
                {
                    "tenant_id": t_id,
                    "app_name": a_name,
                    "read_namespaces": list(read_ns),
                    "write_namespace": write_ns,
                    "tbox_version": tbox.version,
                    "classes_count": len(tbox.classes),
                    "relations_count": len(tbox.relations),
                    "extraction_mode": tbox.extraction_mode.value,
                }
            )
        return apps_out

    async def upsert_domain_pack(
        self, tenant_id: str, pack: DomainPackSpec
    ) -> None:
        eff_tenant = tenant_id or "*"
        self.domain_packs[(eff_tenant, pack.pack_id)] = pack.model_copy(deep=True)

    async def list_domain_packs(
        self, tenant_id: str = "*"
    ) -> list[DomainPackSpec]:
        eff_tenant = tenant_id or "*"
        out: list[DomainPackSpec] = []
        for (t_id, _pid), pack in self.domain_packs.items():
            if eff_tenant == "*" or t_id in (eff_tenant, "*", "platform"):
                out.append(pack.model_copy(deep=True))
        return out

    async def append_ontology_audit(
        self, entry: OntologyAuditLogEntry
    ) -> None:
        if not any(e.audit_id == entry.audit_id for e in self.ontology_audits):
            self.ontology_audits.append(entry.model_copy(deep=True))

    async def list_ontology_audits(
        self, tenant_id: str = "*", limit: int = 200
    ) -> list[OntologyAuditLogEntry]:
        eff_tenant = tenant_id or "*"
        filtered = [
            e.model_copy(deep=True)
            for e in self.ontology_audits
            if eff_tenant == "*" or e.tenant_id in (eff_tenant, "*", "platform")
        ]
        return filtered[-limit:]

    async def resolve_context(
        self, tenant_id: str, app_name: str, user_id: str
    ) -> PlatformTenantContext:
        app_ns = f"app:{tenant_id}:{app_name}"
        user_ns = f"user:{tenant_id}:{user_id}"
        if (tenant_id, app_name) not in self.registry:
            # Zero-config fallback: auto-provision Tier 0 isolated context + cross-app user namespace
            return PlatformTenantContext(
                tenant_id=tenant_id,
                app_name=app_name,
                user_id=user_id,
                app_private_namespace=app_ns,
                write_namespace=app_ns,
                read_namespaces=[app_ns, user_ns, f"global:{tenant_id}:core"],
                tbox=CompiledTBox(),
            )
        read_ns, write_ns, tbox = self.registry[(tenant_id, app_name)]
        merged_read_ns = list(dict.fromkeys([*read_ns, user_ns]))
        return PlatformTenantContext(
            tenant_id=tenant_id,
            app_name=app_name,
            user_id=user_id,
            app_private_namespace=app_ns,
            write_namespace=write_ns,
            read_namespaces=merged_read_ns,
            tbox=tbox,
        )

    async def resolve_existing_vertex_id(
        self,
        ctx: PlatformTenantContext,
        entity_class: str,
        canonical_name: str,
        embedding: list[float],
        similarity_threshold: float = 0.91,
    ) -> str | None:
        best_vid: str | None = None
        best_sim: float = -1.0
        for (t_id, v_id), seed in self.seeds.items():
            if t_id != ctx.tenant_id or seed.namespace not in ctx.read_namespaces:
                continue
            if seed.entity_class == entity_class:
                sim = self._cosine(seed.embedding, embedding)
                if EntityResolutionGuard.can_merge(
                    seed.canonical_name, canonical_name, sim, similarity_threshold
                ):
                    if (
                        EntityResolutionGuard.normalize_name(seed.canonical_name)
                        == EntityResolutionGuard.normalize_name(canonical_name)
                    ):
                        return v_id
                    if sim > best_sim:
                        best_sim = sim
                        best_vid = v_id
        return best_vid

    async def commit_episodes_and_outbox(
        self,
        ctx: PlatformTenantContext,
        episodes: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
    ) -> None:
        allowed_write_ns = {
            ctx.write_namespace,
            ctx.app_private_namespace,
            ctx.user_private_namespace,
        }
        for ep in episodes:
            if ep.tenant_id != ctx.tenant_id or ep.app_name != ctx.app_name:
                raise PermissionError("Episodic RLS violation: mismatched tenant_id or app_name")
            self.episodes.append(ep)

        for v in vertex_upserts:
            if v.tenant_id != ctx.tenant_id or v.namespace not in allowed_write_ns:
                raise PermissionError(
                    f"Seed write RLS violation: {v.namespace} not in {allowed_write_ns}"
                )
            self.seeds[(ctx.tenant_id, v.vertex_id)] = v

        if outbox_op is not None:
            self.outbox[outbox_op.outbox_id] = outbox_op

    async def commit_ingestion_batch(
        self,
        ctx: PlatformTenantContext,
        *,
        episodes: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
        cue_anchors: Sequence[HarmonicCueAnchorRecord] = (),
        reconciliation_patches: Sequence[dict[str, Any]] = (),
        revisions: Sequence[Any] = (),
    ) -> None:
        """
        Atomically applies reconciliation patches, cue unlinks, new episodes, seed vertices,
        cue anchors, and transactional outbox entries with full all-or-nothing rollback.
        """
        prev_ep_len = len(self.episodes)
        patched_originals: list[tuple[EpisodicRecord, dict[str, Any], str | None]] = []
        seeds_snapshot = dict(self.seeds)
        cues_snapshot = dict(self.cue_anchors)
        outbox_snapshot = dict(self.outbox)
        try:
            unlink_ids: list[str] = []
            for patch in reconciliation_patches:
                target_id = str(patch["episode_id"])
                status_val = str(patch["status"])
                exp_iso = patch.get("expires_at")
                for existing in self.episodes:
                    if (
                        existing.episode_id == target_id
                        and existing.tenant_id == ctx.tenant_id
                        and existing.app_name == ctx.app_name
                        and existing.user_id == ctx.user_id
                    ):
                        patched_originals.append(
                            (existing, dict(existing.metadata), existing.expires_at)
                        )
                        existing.metadata["reconciled_status"] = status_val
                        if exp_iso:
                            existing.expires_at = str(exp_iso)
                            existing.metadata["expires_at"] = str(exp_iso)
                        break
                if patch.get("unlink_cues"):
                    unlink_ids.append(target_id)
            if unlink_ids:
                await self.unlink_episodes_from_cues(ctx, unlink_ids)

            await self.commit_episodes_and_outbox(ctx, episodes, vertex_upserts, outbox_op)
            if cue_anchors:
                await self.upsert_cue_anchors(ctx, cue_anchors)
        except Exception:
            del self.episodes[prev_ep_len:]
            for orig_ep, orig_meta, orig_exp in reversed(patched_originals):
                orig_ep.metadata = orig_meta
                orig_ep.expires_at = orig_exp
            self.seeds = seeds_snapshot
            self.cue_anchors = cues_snapshot
            self.outbox = outbox_snapshot
            raise

    async def hybrid_seed_search(
        self,
        ctx: PlatformTenantContext,
        query_text: str,
        query_embedding: list[float],
        limit: int = 8,
    ) -> list[GraphVertexUpsert]:
        candidates = [
            s
            for (t_id, _), s in self.seeds.items()
            if t_id == ctx.tenant_id and s.namespace in ctx.read_namespaces
        ]
        if not candidates:
            return []

        # Reciprocal Rank Fusion (RRF) combining vector cosine rank and lexical BM25-like overlap rank
        vec_ranked = sorted(
            candidates,
            key=lambda s: self._cosine(s.embedding, query_embedding),
            reverse=True,
        )
        q_terms = {
            w.strip(".,!?;:()[]\"'").lower()
            for w in query_text.split()
            if w.strip(".,!?;:()[]\"'")
        }
        lex_ranked = sorted(
            candidates,
            key=lambda s: len(
                q_terms.intersection(
                    {
                        w.strip(".,!?;:()[]\"'").lower()
                        for w in (s.canonical_name + " " + s.summary).split()
                    }
                )
            ),
            reverse=True,
        )

        rrf_scores: dict[str, float] = {}
        by_id: dict[str, GraphVertexUpsert] = {}
        for rank_idx, s in enumerate(vec_ranked, start=1):
            rrf_scores[s.vertex_id] = rrf_scores.get(s.vertex_id, 0.0) + 1.0 / (60 + rank_idx)
            by_id[s.vertex_id] = s
        for rank_idx, s in enumerate(lex_ranked, start=1):
            rrf_scores[s.vertex_id] = rrf_scores.get(s.vertex_id, 0.0) + 1.0 / (60 + rank_idx)
            by_id[s.vertex_id] = s

        sorted_ids = sorted(rrf_scores.keys(), key=lambda vid: rrf_scores[vid], reverse=True)
        return [by_id[vid] for vid in sorted_ids[:limit]]

    async def search_episodes(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 4,
    ) -> list[EpisodicRecord]:
        nb = math.sqrt(sum(map(operator.mul, query_embedding, query_embedding)))
        scored = [
            (self._cosine(e.embedding, query_embedding, nb), e)
            for e in self.episodes
            if e.tenant_id == ctx.tenant_id
            and e.app_name == ctx.app_name
            and e.user_id == ctx.user_id
            and e.metadata.get("reconciled_status") != "ARCHIVED_ACT_R"
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out: list[EpisodicRecord] = []
        for sim, e in scored[:limit]:
            ec = e.model_copy()
            ec.score = max(0.0, sim)
            out.append(ec)
        return out

    async def upsert_cue_anchors(
        self, ctx: PlatformTenantContext, cues: Sequence[HarmonicCueAnchorRecord]
    ) -> None:
        for cue in cues:
            if cue.tenant_id != ctx.tenant_id or cue.app_name != ctx.app_name or cue.user_id != ctx.user_id:
                raise PermissionError("Cue anchor RLS violation: mismatched tenant/app/user scope")
            key = (ctx.tenant_id, ctx.app_name, ctx.user_id, cue.cue_id)
            existing = self.cue_anchors.get(key)
            if existing is not None:
                merged_ids = list(dict.fromkeys([*existing.linked_episode_ids, *cue.linked_episode_ids]))
                updated = existing.model_copy(
                    update={
                        "linked_episode_ids": merged_ids,
                        "embedding": cue.embedding or existing.embedding,
                        "updated_at": cue.updated_at,
                    }
                )
                self.cue_anchors[key] = updated
            else:
                self.cue_anchors[key] = cue.model_copy(
                    update={"linked_episode_ids": list(dict.fromkeys(cue.linked_episode_ids))}
                )

    async def search_cue_anchors(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 8,
        min_similarity: float = 0.0,
    ) -> list[tuple[HarmonicCueAnchorRecord, float]]:
        nb = math.sqrt(sum(map(operator.mul, query_embedding, query_embedding)))
        scored: list[tuple[HarmonicCueAnchorRecord, float]] = []
        for (t_id, a_name, u_id, _cid), cue in self.cue_anchors.items():
            if t_id == ctx.tenant_id and a_name == ctx.app_name and u_id == ctx.user_id:
                sim = self._cosine(cue.embedding, query_embedding, nb)
                if sim >= min_similarity:
                    scored.append((cue, sim))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    async def get_cue_anchors_by_texts(
        self, ctx: PlatformTenantContext, cue_texts: Sequence[str]
    ) -> list[HarmonicCueAnchorRecord]:
        out: list[HarmonicCueAnchorRecord] = []
        seen: set[str] = set()
        for ct in cue_texts:
            cid = HarmonicCueAnchorRecord.deterministic_id(
                ctx.tenant_id, ctx.app_name, ctx.user_id, ct
            )
            if cid in seen:
                continue
            seen.add(cid)
            cue = self.cue_anchors.get((ctx.tenant_id, ctx.app_name, ctx.user_id, cid))
            if cue is not None:
                out.append(cue)
        return out

    async def get_episodes_by_ids(
        self, ctx: PlatformTenantContext, episode_ids: Sequence[str]
    ) -> list[EpisodicRecord]:
        want = set(episode_ids)
        if not want:
            return []
        by_id = {
            e.episode_id: e
            for e in self.episodes
            if e.tenant_id == ctx.tenant_id
            and e.app_name == ctx.app_name
            and e.user_id == ctx.user_id
            and e.episode_id in want
        }
        return [by_id[eid] for eid in episode_ids if eid in by_id]

    async def hybrid_lexical_episodes(
        self, ctx: PlatformTenantContext, query_text: str, limit: int = 8
    ) -> list[EpisodicRecord]:
        from collections import Counter
        import math
        import re
        from ..harmonic import HarmonicDistiller

        q_terms = [
            w
            for w in re.findall(r"[a-z0-9_-]{2,}", query_text.lower())
            if w not in HarmonicDistiller._STOPWORDS
        ]
        if not q_terms:
            return []
        q_unique = set(q_terms)

        corpus: list[tuple[EpisodicRecord, Counter[str], int]] = []
        df: Counter[str] = Counter()
        for e in self.episodes:
            if (
                e.tenant_id != ctx.tenant_id
                or e.app_name != ctx.app_name
                or e.user_id != ctx.user_id
                or e.metadata.get("reconciled_status") == "ARCHIVED_ACT_R"
            ):
                continue
            hay = " ".join([e.author, e.primary_abstraction, " ".join(e.cue_anchors), e.content_text]).lower()
            toks = [
                w
                for w in re.findall(r"[a-z0-9_-]{2,}", hay)
                if w not in HarmonicDistiller._STOPWORDS
            ]
            if not toks:
                continue
            tf = Counter(toks)
            for qt in q_unique:
                if qt in tf:
                    df[qt] += 1
            corpus.append((e, tf, len(toks)))

        if not corpus:
            return []

        n_docs = len(corpus)
        avg_dl = sum(dl for _, _, dl in corpus) / max(1, n_docs)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, EpisodicRecord]] = []
        for e, tf, dl in corpus:
            bm25 = 0.0
            for qt in q_unique:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                n_q = df.get(qt, 0)
                idf = math.log(((n_docs - n_q + 0.5) / (n_q + 0.5)) + 1.0)
                denom = f + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                bm25 += idf * ((f * (k1 + 1.0)) / denom)
            if bm25 > 0.0:
                scored.append((bm25, e.model_copy(update={"score": bm25})))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ep for _, ep in scored[:limit]]

    async def unlink_episodes_from_cues(
        self, ctx: PlatformTenantContext, episode_ids: Sequence[str]
    ) -> None:
        rm = set(episode_ids)
        if not rm:
            return
        for key, cue in list(self.cue_anchors.items()):
            t_id, a_name, u_id, _cid = key
            if t_id == ctx.tenant_id and a_name == ctx.app_name and u_id == ctx.user_id:
                kept = [eid for eid in cue.linked_episode_ids if eid not in rm]
                if kept:
                    self.cue_anchors[key] = cue.model_copy(update={"linked_episode_ids": kept})
                else:
                    del self.cue_anchors[key]

    async def fetch_pending_outbox(self, batch_size: int = 25) -> list[OutboxOperation]:
        pending = [
            op
            for op in self.outbox.values()
            if op.status in ("PENDING", "RETRY") and op.attempts < 5
        ]
        return pending[:batch_size]

    async def peek_pending_outbox(
        self, batch_size: int = 50, tenant_id: str = "*"
    ) -> list[OutboxOperation]:
        items = [
            op
            for op in self.outbox.values()
            if (tenant_id == "*" or op.tenant_id == tenant_id)
            and op.status in ("PENDING", "RETRY", "PROCESSING", "DEAD_LETTER")
        ]
        return items[:batch_size]

    async def mark_outbox_processed(self, outbox_id: str) -> None:
        self.outbox.pop(outbox_id, None)

    async def mark_outbox_failed(self, outbox_id: str, error_msg: str) -> None:
        if outbox_id in self.outbox:
            op = self.outbox[outbox_id]
            op.attempts += 1
            op.last_error = error_msg[:500]
            op.status = "DEAD_LETTER" if op.attempts >= 5 else "RETRY"

    async def replay_dead_letter_outbox(
        self, tenant_id: str = "*", limit: int = 100
    ) -> int:
        replayed = 0
        for op in self.outbox.values():
            if replayed >= limit:
                break
            if op.status == "DEAD_LETTER" and (tenant_id == "*" or op.tenant_id == tenant_id):
                op.status = "PENDING"
                op.attempts = 0
                replayed += 1
        return replayed

    async def upsert_vertices_and_bitemporal_edges(
        self,
        tenant_id: str,
        vertices: Sequence[GraphVertexUpsert],
        edges: Sequence[GraphEdgeMutation],
    ) -> None:
        for v in vertices:
            existing = self.seeds.get((tenant_id, v.vertex_id))
            if existing is None:
                self.seeds[(tenant_id, v.vertex_id)] = v
            else:
                # Preserve existing embedding if outbox stripped it
                merged = v.model_copy()
                if not merged.embedding and existing.embedding:
                    merged.embedding = existing.embedding
                self.seeds[(tenant_id, v.vertex_id)] = merged

        for e in edges:
            if e.is_functional:
                for ex_edge in self.edges:
                    if (
                        ex_edge["tenant_id"] == tenant_id
                        and ex_edge["source_vertex_id"] == e.source_vertex_id
                        and ex_edge["predicate"] == e.predicate
                        and ex_edge["namespace"] == e.namespace
                        and ex_edge["t_invalid"] == "ACTIVE"
                        and ex_edge["target_vertex_id"] != e.target_vertex_id
                    ):
                        ex_edge["t_invalid"] = e.t_valid

            # Idempotent check on (source_vertex_id, predicate, target_vertex_id, namespace, ACTIVE)
            # HippoRAG-inspired Associative Reinforcement: re-confirming an active edge boosts salience!
            already_active = False
            for ex_edge in self.edges:
                if (
                    ex_edge["tenant_id"] == tenant_id
                    and ex_edge["source_vertex_id"] == e.source_vertex_id
                    and ex_edge["target_vertex_id"] == e.target_vertex_id
                    and ex_edge["predicate"] == e.predicate
                    and ex_edge["namespace"] == e.namespace
                    and ex_edge["t_invalid"] == "ACTIVE"
                ):
                    ex_edge["fact_summary"] = e.fact_summary
                    ex_edge["reinforcement_count"] = int(ex_edge.get("reinforcement_count", 1)) + 1
                    ex_edge["confidence"] = min(
                        1.0, max(float(ex_edge.get("confidence", 0.9)), e.confidence) + 0.03
                    )
                    already_active = True
                    break

            if not already_active:
                self.edges.append(
                    {**e.model_dump(), "t_invalid": "ACTIVE", "reinforcement_count": 1}
                )

    async def expand_active_subgraph(
        self,
        ctx: PlatformTenantContext,
        seed_vertex_ids: Sequence[str],
        as_of_iso: str | None = None,
        max_hops: int = 2,
        limit: int = 25,
    ) -> list[GraphFactReadResult]:
        # Letta-inspired Core Persona Fast-Path: automatically include the user's cross-app
        # `user:{tenant}:{user_id}` preference vertices in the initial frontier even if the
        # current query vector is orthogonal to their persona preferences!
        user_persona_vids = [
            vid
            for (t_id, vid), s in self.seeds.items()
            if t_id == ctx.tenant_id and s.namespace == ctx.user_private_namespace
        ]
        combined_seeds = list(dict.fromkeys([*seed_vertex_ids, *user_persona_vids]))
        if not combined_seeds:
            return []
        frontier = set(combined_seeds)
        visited_vertices = set(combined_seeds)
        seen_edge_keys: set[tuple[str, str, str, str, str]] = set()
        out: list[GraphFactReadResult] = []

        for _hop in range(max(1, max_hops)):
            if not frontier or len(out) >= limit:
                break
            next_frontier: set[str] = set()
            for r in self.edges:
                if r["tenant_id"] != ctx.tenant_id or r["namespace"] not in ctx.read_namespaces:
                    continue
                src_id = r["source_vertex_id"]
                tgt_id = r["target_vertex_id"]
                if src_id not in frontier and tgt_id not in frontier:
                    continue
                if as_of_iso is None:
                    if r["t_invalid"] != "ACTIVE":
                        continue
                else:
                    if not (
                        r["t_valid"] <= as_of_iso
                        and (r["t_invalid"] == "ACTIVE" or r["t_invalid"] > as_of_iso)
                    ):
                        continue

                edge_key = (src_id, r["predicate"], tgt_id, r["namespace"], r["t_valid"])
                if edge_key in seen_edge_keys:
                    continue

                src_node = self.seeds.get((ctx.tenant_id, src_id))
                tgt_node = self.seeds.get((ctx.tenant_id, tgt_id))
                if src_node and tgt_node:
                    if (
                        src_node.namespace not in ctx.read_namespaces
                        or tgt_node.namespace not in ctx.read_namespaces
                    ):
                        continue
                    seen_edge_keys.add(edge_key)
                    out.append(
                        GraphFactReadResult(
                            source_name=src_node.canonical_name,
                            source_class=src_node.entity_class,
                            predicate=r["predicate"],
                            target_name=tgt_node.canonical_name,
                            target_class=tgt_node.entity_class,
                            fact_summary=r["fact_summary"],
                            t_valid=r["t_valid"],
                            t_invalid=r["t_invalid"],
                            namespace=r["namespace"],
                            source_episode_id=r.get("source_episode_id", ""),
                            confidence=r["confidence"],
                            reinforcement_count=int(r.get("reinforcement_count", 1)),
                        )
                    )
                    if src_id not in visited_vertices:
                        next_frontier.add(src_id)
                    if tgt_id not in visited_vertices:
                        next_frontier.add(tgt_id)
                    if len(out) >= limit:
                        break
            visited_vertices.update(next_frontier)
            frontier = next_frontier

        return out[:limit]

    async def record_reasoning_trace(
        self,
        ctx: PlatformTenantContext,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
    ) -> None:
        self.traces[(ctx.tenant_id, run_id)] = {
            "tenant_id": ctx.tenant_id,
            "app_name": ctx.app_name,
            "user_id": ctx.user_id,
            "session_id": session_id,
            "namespace": ctx.app_private_namespace,
            "steps": [s.model_dump() for s in steps],
        }

    async def purge_user_outbox(
        self,
        tenant_id: str,
        user_id: str,
        episode_ids: Sequence[str] = (),
        *,
        app_name: str | None = None,
    ) -> int:
        ep_set = set(episode_ids)
        user_ns = f"user:{tenant_id}:{user_id}"
        removed = 0
        for oid, op in list(self.outbox.items()):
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
                del self.outbox[oid]
                removed += 1
        return removed

    async def purge_user_data(self, ctx: PlatformTenantContext) -> list[str]:
        from ..security import get_current_principal

        principal = get_current_principal()
        restrict_to_app = bool(
            principal is not None and principal.allowed_apps is not None
        )
        purged = [
            e.episode_id
            for e in self.episodes
            if e.user_id == ctx.user_id
            and e.tenant_id == ctx.tenant_id
            and (not restrict_to_app or e.app_name == ctx.app_name)
        ]
        purged_set = set(purged)
        self.episodes = [e for e in self.episodes if e.episode_id not in purged_set]
        for key in list(self.cue_anchors.keys()):
            if (
                key[0] == ctx.tenant_id
                and key[2] == ctx.user_id
                and (not restrict_to_app or key[1] == ctx.app_name)
            ):
                del self.cue_anchors[key]
        return purged

    async def upsert_semantic_seeds(
        self,
        ctx: PlatformTenantContext,
        vertex_upserts: Sequence[GraphVertexUpsert],
    ) -> None:
        for v in vertex_upserts:
            if v.tenant_id != ctx.tenant_id:
                raise PermissionError(
                    f"RLS violation: cannot write semantic seed for tenant {v.tenant_id} under {ctx.tenant_id}"
                )
            self.seeds[(ctx.tenant_id, v.vertex_id)] = v

    async def list_namespace_seeds(
        self,
        ctx: PlatformTenantContext,
        namespace: str,
        limit: int = 200,
    ) -> list[GraphVertexUpsert]:
        out = [
            s
            for (t_id, _vid), s in self.seeds.items()
            if t_id == ctx.tenant_id and s.namespace == namespace
        ]
        return out[:limit]

    async def update_seed_dossier(
        self,
        tenant_id: str,
        vertex_id: str,
        dossier_summary: str,
        embedding: list[float] | None = None,
    ) -> bool:
        seed = self.seeds.get((tenant_id, vertex_id))
        if seed is None:
            return False
        seed.summary = dossier_summary
        if embedding:
            seed.embedding = list(embedding)
        return True

    async def purge_user_semantic_seeds(self, ctx: PlatformTenantContext) -> int:
        user_ns = f"user:{ctx.tenant_id}:{ctx.user_id}"
        keys_to_del = [
            k
            for k, s in self.seeds.items()
            if k[0] == ctx.tenant_id and s.namespace == user_ns
        ]
        for k in keys_to_del:
            del self.seeds[k]
        return len(keys_to_del)

    async def list_user_episodes(
        self,
        ctx: PlatformTenantContext,
        limit: int = 50,
        *,
        include_archived: bool = False,
    ) -> list[EpisodicRecord]:
        return [
            ep
            for ep in self.episodes
            if ep.tenant_id == ctx.tenant_id
            and ep.app_name == ctx.app_name
            and ep.user_id == ctx.user_id
            and (
                include_archived
                or ep.metadata.get("reconciled_status") != "ARCHIVED_ACT_R"
            )
        ][-limit:]

    async def patch_episode_metadata(
        self,
        ctx: PlatformTenantContext,
        episode_id: str,
        metadata_patch: dict[str, object],
    ) -> str | None:
        for ep in self.episodes:
            if (
                ep.episode_id == episode_id
                and ep.tenant_id == ctx.tenant_id
                and ep.app_name == ctx.app_name
                and ep.user_id == ctx.user_id
            ):
                ep.metadata.update(metadata_patch)
                from ..act_r import _is_finite_number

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
                if "last_accessed_at" in metadata_patch and metadata_patch["last_accessed_at"] is not None:
                    ep.last_accessed_at = str(metadata_patch["last_accessed_at"])
                if "importance_score" in metadata_patch and _is_finite_number(
                    metadata_patch["importance_score"]
                ):
                    ep.importance_score = min(1.0, max(0.0, float(metadata_patch["importance_score"])))
                return ep.content_text
        return None

    async def record_episode_access(
        self,
        ctx: PlatformTenantContext,
        episode_ids: Sequence[str],
        accessed_at_iso: str | None = None,
    ) -> int:
        from ..act_r import ActRActivationEngine

        want = {eid for eid in episode_ids if eid}
        if not want:
            return 0
        updated = 0
        for ep in self.episodes:
            if (
                ep.episode_id in want
                and ep.tenant_id == ctx.tenant_id
                and ep.app_name == ctx.app_name
                and ep.user_id == ctx.user_id
            ):
                ActRActivationEngine.record_episode_presentation_in_place(
                    ep, accessed_at=accessed_at_iso
                )
                updated += 1
        return updated

    async def purge_episode_lineage(
        self,
        tenant_id: str,
        episode_ids: Sequence[str],
        user_id: str,
        *,
        app_name: str | None = None,
    ) -> None:
        ep_set = set(episode_ids)
        self.edges = [
            r
            for r in self.edges
            if not (
                r["tenant_id"] == tenant_id
                and (
                    r["source_episode_id"] in ep_set
                    or (
                        r["user_id"] == user_id
                        and (app_name is None or r.get("source_app") == app_name)
                    )
                )
            )
        ]
        for t_key, tr in list(self.traces.items()):
            if (
                t_key[0] == tenant_id
                and tr.get("user_id") == user_id
                and (app_name is None or tr.get("app_name") == app_name)
            ):
                del self.traces[t_key]

    async def upsert_playbook(self, playbook: PlaybookRecord) -> PlaybookRecord:
        for (t_id, pb_id), existing in list(self.playbooks.items()):
            if (
                t_id == playbook.tenant_id
                and existing.namespace == playbook.namespace
                and existing.trigger_intent.strip().lower()
                == playbook.trigger_intent.strip().lower()
            ):
                playbook.playbook_id = pb_id
                playbook.success_count = existing.success_count + 1
                self.playbooks[(t_id, pb_id)] = playbook
                return playbook
        self.playbooks[(playbook.tenant_id, playbook.playbook_id)] = playbook
        return playbook

    async def match_playbooks(
        self,
        tenant_id: str,
        read_namespaces: list[str],
        query_embedding: list[float],
        similarity_threshold: float = 0.85,
        limit: int = 2,
        query_text: str = "",
    ) -> list[PlaybookRecord]:
        import re

        q_toks = (
            {w for w in re.findall(r"[a-z0-9_\-]{3,}", query_text.lower())}
            if query_text
            else set()
        )
        scored: list[tuple[float, PlaybookRecord]] = []
        for (t_id, _), pb in self.playbooks.items():
            if t_id == tenant_id and pb.namespace in read_namespaces:
                sim = self._cosine(pb.embedding, query_embedding)
                if q_toks:
                    leaf = pb.trigger_intent.split(" > ")[-1]
                    intent_toks = {w for w in re.findall(r"[a-z0-9_\-]{3,}", leaf.lower())}
                    hits = len(q_toks & intent_toks)
                    if hits >= 2 and intent_toks:
                        cov = hits / len(intent_toks)
                        if cov >= 0.50:
                            sim = max(sim, 0.72 + 0.24 * cov)
                if sim >= similarity_threshold:
                    scored.append((sim, pb))
        scored.sort(key=lambda item: (item[0], item[1].success_count), reverse=True)
        return [pb for _, pb in scored[:limit]]
