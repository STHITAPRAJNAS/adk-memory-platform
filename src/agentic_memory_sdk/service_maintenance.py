from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Any, Sequence

from ._adk_types import (
    Event,
)
from .act_r import ActRActivationEngine, _is_finite_number
from .governance import (
    PlatformOntologyRegistrar,
)
from .models import (
    AutoDreamConfig,
    AutoDreamReport,
    BackgroundTaskRecord,
    EpisodicRecord,
    ExtractionMode,
    GraphEdgeMutation,
    GraphVertexUpsert,
    MemoryRevisionRecord,
    OutboxOperation,
    PlatformTenantContext,
    ReasoningTraceStep,
    UpperConceptType,
)
from ._service_mixin_host import _ServiceMixinHost
from .security import MemoryRole, get_current_principal

logger = logging.getLogger(__name__)


class MemoryMaintenanceAndLifecycleMixin(_ServiceMixinHost):
    """Outbox relay, Sleep-Time maintenance, GDPR purge, background workers, and 7-stage Auto-Dreaming."""

    async def process_outbox_batch(self, batch_size: int = 25) -> int:
        """Idempotent background relay syncing pending graph mutations to the Graph Adapter."""
        ops = await self.episodic_store.fetch_pending_outbox(batch_size=batch_size)
        processed = 0
        for op in ops:
            try:
                if op.operation_type == "UPSERT_GRAPH_BATCH":
                    vertices = [
                        GraphVertexUpsert(**{**v, "embedding": []})
                        for v in op.payload.get("vertices", [])
                    ]
                    edges = [
                        GraphEdgeMutation(**e)
                        for e in op.payload.get("edges", [])
                    ]
                    await self.graph.upsert_vertices_and_bitemporal_edges(
                        op.tenant_id, vertices, edges
                    )
                await self.episodic_store.mark_outbox_processed(op.outbox_id)
                processed += 1
            except Exception as exc:
                logger.error("Outbox op %s failed: %s", op.outbox_id, exc)
                self.observability.inc("outbox_relay_failures")
                if int(op.attempts) + 1 >= 5:
                    self.observability.inc("outbox_dead_letter")
                await self.episodic_store.mark_outbox_failed(op.outbox_id, str(exc))
        return processed

    async def start_outbox_worker(
        self, interval_sec: float = 2.0, batch_size: int = 25
    ) -> None:
        """Starts an asynchronous background worker task that continuously drains the transactional outbox."""
        if self._outbox_task is not None and not self._outbox_task.done():
            return
        self._outbox_stop_event = asyncio.Event()

        async def _worker_loop() -> None:
            while self._outbox_stop_event and not self._outbox_stop_event.is_set():
                try:
                    await self.process_outbox_batch(batch_size=batch_size)
                except Exception as exc:
                    logger.warning("Background outbox worker iteration error: %s", exc)
                try:
                    await asyncio.wait_for(
                        self._outbox_stop_event.wait(), timeout=interval_sec
                    )
                except asyncio.TimeoutError:
                    pass

        self._outbox_task = asyncio.create_task(_worker_loop())

    async def stop_outbox_worker(self) -> None:
        """Cleanly stops the background transactional outbox worker."""
        if self._outbox_stop_event is not None:
            self._outbox_stop_event.set()
        if self._outbox_task is not None:
            try:
                await asyncio.wait_for(self._outbox_task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._outbox_task.cancel()
            self._outbox_task = None

    @property
    def maintenance_worker_running(self) -> bool:
        """Returns True if the built-in background Sleep-Time / Auto-Dreaming Worker is active."""
        return (
            (self._maintenance_task is not None and not self._maintenance_task.done())
            or self.background_tasks.dream_scheduler_running
        )

    async def _run_maintenance_cycle_with_lock(
        self,
        *,
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
        advisory_lock_id: int = 8842102026,
    ) -> dict[str, int] | None:
        """
        Executes a single Sleep-Time Maintenance cycle protected by:
          1. In-process `asyncio.Lock` (prevents overlapping ticks in the same process).
          2. PostgreSQL non-blocking session advisory lock (`pg_try_advisory_lock`) when backed
             by PostgreSQL so multiple stateless API replicas never race on the same batch.
        """
        if self._maintenance_lock.locked():
            self.observability.inc("maintenance_lock_skipped")
            return None
        async with self._maintenance_lock:
            pg_conn = None
            pool = None
            acquired_pg_lock = False
            try:
                pg_lock_store = self._pg_lifecycle_store()
                if pg_lock_store is not None:
                    pool = await getattr(pg_lock_store, "_get_pool")()
                    pg_conn = await pool.acquire()
                    acquired_pg_lock = bool(
                        await pg_conn.fetchval(
                            "SELECT pg_try_advisory_lock($1)", advisory_lock_id
                        )
                    )
                    if not acquired_pg_lock:
                        self.observability.inc("maintenance_lock_skipped")
                        return None

                stats = await self.run_memory_maintenance(
                    min_episodes_to_compact=min_episodes_to_compact,
                    min_overflow_confidence=min_overflow_confidence,
                )
                self._maintenance_last_stats = dict(stats)
                self.observability.inc("maintenance_cycles_completed")
                return stats
            finally:
                if pg_conn is not None:
                    try:
                        if acquired_pg_lock:
                            await pg_conn.execute(
                                "SELECT pg_advisory_unlock($1)", advisory_lock_id
                            )
                    finally:
                        if pool is not None:
                            await pool.release(pg_conn)

    async def start_maintenance_worker(
        self,
        *,
        interval_sec: float = 300.0,
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
        run_immediately: bool = False,
        advisory_lock_id: int = 8842102026,
    ) -> None:
        """
        Starts an optional, multi-replica-safe background scheduler that periodically runs
        `run_memory_maintenance()` (Sleep-Time batch ontology extraction, TTL expiration sweep,
        ephemeral pruning, session compaction, and entity dossier synthesis).

        Ideal for single-node / embedded deployments or as an opt-in alternative to an
        external Kubernetes CronJob / Cloud Scheduler.
        """
        if self._maintenance_task is not None and not self._maintenance_task.done():
            return
        self._maintenance_stop_event = asyncio.Event()

        async def _maintenance_loop() -> None:
            first_tick = True
            while self._maintenance_stop_event and not self._maintenance_stop_event.is_set():
                if not (first_tick and not run_immediately):
                    try:
                        await self._run_maintenance_cycle_with_lock(
                            min_episodes_to_compact=min_episodes_to_compact,
                            min_overflow_confidence=min_overflow_confidence,
                            advisory_lock_id=advisory_lock_id,
                        )
                    except Exception as exc:
                        logger.warning("Background maintenance worker error: %s", exc)
                first_tick = False
                try:
                    await asyncio.wait_for(
                        self._maintenance_stop_event.wait(), timeout=interval_sec
                    )
                except asyncio.TimeoutError:
                    pass

        self._maintenance_task = asyncio.create_task(_maintenance_loop())

    async def stop_maintenance_worker(self) -> None:
        """Cleanly stops the built-in background Sleep-Time Maintenance Worker."""
        if self._maintenance_stop_event is not None:
            self._maintenance_stop_event.set()
        if self._maintenance_task is not None:
            try:
                await asyncio.wait_for(self._maintenance_task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._maintenance_task.cancel()
            self._maintenance_task = None

    async def purge_user_lineage(self, app_name: str, user_id: str) -> list[str]:
        """
        Complete GDPR / CCPA Right-to-be-Forgotten deletion across ALL tiers & audit queues:
        Episodic, Harmonic Cues, Seed Index, Bi-Temporal Graph, Reasoning Traces, Outbox,
        Background Tasks, Working Memory Blocks, Active Sessions, Semantic Cache, and PII-bearing
        Memory Revision History—recording one PII-free hashed compliance tombstone for audit proof.
        """
        import hashlib
        import hmac
        import os as _os
        import uuid as _uuid

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        principal = get_current_principal()
        restrict_to_app = bool(
            principal is not None and principal.allowed_apps is not None
        )
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        purged_episode_ids = await self.episodic_store.purge_user_data(ctx)
        if not restrict_to_app and hasattr(self.semantic_store, "purge_user_semantic_seeds"):
            await self.semantic_store.purge_user_semantic_seeds(ctx)
        scoped_app = clean_app if restrict_to_app else None
        if hasattr(self.episodic_store, "purge_user_outbox"):
            ob_fn = getattr(self.episodic_store, "purge_user_outbox")
            try:
                await ob_fn(
                    ctx.tenant_id, user_id, purged_episode_ids, app_name=scoped_app
                )
            except TypeError:
                await ob_fn(ctx.tenant_id, user_id, purged_episode_ids)
        try:
            await self.graph.purge_episode_lineage(
                ctx.tenant_id, purged_episode_ids, user_id, app_name=scoped_app  # type: ignore[call-arg]
            )
        except TypeError:
            await self.graph.purge_episode_lineage(
                ctx.tenant_id, purged_episode_ids, user_id
            )
        # Purge in-memory trace history & background tasks for (tenant_id, [app_name,] user_id)
        self._recorded_trace_history = [
            tr
            for tr in self._recorded_trace_history
            if not (
                tr.get("tenant_id") == ctx.tenant_id
                and tr.get("user_id") == user_id
                and (not restrict_to_app or tr.get("app_name") == clean_app)
            )
        ]
        await self.background_tasks.purge_user_tasks(
            ctx.tenant_id, user_id, app_name=scoped_app
        )

        # Purge in-memory Working Memory Blocks & PII-bearing Memory Revisions
        block_keys_to_remove = [
            k
            for k in self.working_memory_blocks
            if k[0] == ctx.tenant_id
            and k[2] == user_id
            and (not restrict_to_app or k[1] == clean_app)
        ]
        for k in block_keys_to_remove:
            del self.working_memory_blocks[k]
        self.memory_revisions = [
            rev
            for rev in self.memory_revisions
            if not (
                rev.tenant_id == ctx.tenant_id
                and rev.user_id == user_id
                and (not restrict_to_app or rev.app_name == clean_app)
            )
        ]

        tombstone_salt = (
            _os.getenv("MEMORY_TOMBSTONE_SALT")
            or _os.getenv("MEMORY_JWT_SECRET")
            or getattr(self, "_ephemeral_tombstone_salt", None)
        )
        if not tombstone_salt:
            tombstone_salt = _uuid.uuid4().hex
            setattr(self, "_ephemeral_tombstone_salt", tombstone_salt)
        tombstone_hash = hmac.new(
            tombstone_salt.encode("utf-8"),
            f"{ctx.tenant_id}:{user_id}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:16]
        tombstone_rev = MemoryRevisionRecord(
            tenant_id=ctx.tenant_id,
            app_name=clean_app,
            user_id="__gdpr_tombstone__",
            memory_id=f"gdpr_purge:{tombstone_hash}",
            action="GDPR_PURGE",
            previous_content=None,
            new_content=f"purged_episodes={len(purged_episode_ids)}",
            reason="GDPR Right-to-be-Forgotten cascading lineage purge completed",
            actor="compliance_engine",
        )

        # Purge PostgreSQL Working Memory Blocks & PII-bearing Memory Revisions, writing PII-free tombstone
        pg_store = self._pg_lifecycle_store()
        if pg_store is not None:
            await self._ensure_pg_lifecycle_tables()
            pool = await getattr(pg_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", ctx.tenant_id
                    )
                    if restrict_to_app:
                        await conn.execute(
                            "DELETE FROM working_memory_blocks WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3",
                            ctx.tenant_id,
                            clean_app,
                            user_id,
                        )
                        await conn.execute(
                            "DELETE FROM memory_revisions WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3",
                            ctx.tenant_id,
                            clean_app,
                            user_id,
                        )
                    else:
                        await conn.execute(
                            "DELETE FROM working_memory_blocks WHERE tenant_id = $1 AND user_id = $2",
                            ctx.tenant_id,
                            user_id,
                        )
                        await conn.execute(
                            "DELETE FROM memory_revisions WHERE tenant_id = $1 AND user_id = $2",
                            ctx.tenant_id,
                            user_id,
                        )
                    await conn.execute(
                        """
                        INSERT INTO memory_revisions
                            (revision_id, tenant_id, app_name, user_id, memory_id, action,
                             previous_content, new_content, reason, actor, timestamp_iso)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                        ON CONFLICT (revision_id) DO NOTHING
                        """,
                        tombstone_rev.revision_id,
                        tombstone_rev.tenant_id,
                        tombstone_rev.app_name,
                        tombstone_rev.user_id,
                        tombstone_rev.memory_id,
                        tombstone_rev.action,
                        tombstone_rev.previous_content,
                        tombstone_rev.new_content,
                        tombstone_rev.reason,
                        tombstone_rev.actor,
                        tombstone_rev.timestamp,
                    )
        self.memory_revisions.append(tombstone_rev)
        if len(self.memory_revisions) > 2000:
            self.memory_revisions = self.memory_revisions[-2000:]
        await self.session_store.purge_user_sessions(
            ctx.tenant_id, clean_app if restrict_to_app else "*", user_id
        )
        await self.semantic_cache.invalidate_scope(
            ctx.tenant_id,
            app_name=clean_app if restrict_to_app else None,
            user_id=user_id,
        )
        keys_to_drop = [
            hk
            for hk in self._recent_content_hashes
            if hk[0] == ctx.tenant_id
            and hk[2] == user_id
            and (not restrict_to_app or hk[1] == clean_app)
        ]
        for hk in keys_to_drop:
            self._recent_content_hashes.pop(hk, None)
        return purged_episode_ids

    async def run_memory_maintenance(
        self,
        *,
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
        tenant_filter: str | None = None,
        app_filter: str | None = None,
    ) -> dict[str, int]:
        """
        Behind-the-scenes Auto-Summarization & Auto-Cleanup janitor cycle:
          1. Prunes ephemeral chitchat (`metadata.ephemeral == True`) and expired TTL episodes.
          2. Compacts verbose multi-turn session episodes (`>= min_episodes_to_compact`) into
             dense `[AUTO_SESSION_SUMMARY]` episodic records with fresh embeddings.
          3. Cleans up low-confidence quarantined overflow edges (`confidence < min_overflow_confidence`).
        """
        pruned_ephemeral = 0
        compacted_episodes = 0
        summaries_created = 0
        pruned_overflow_edges = 0
        sleep_time_extracted_batches = 0
        sleep_time_extracted_episodes = 0
        now_iso = datetime.now(timezone.utc).isoformat()
        from collections import defaultdict as _defaultdict

        deleted_by_scope: dict[tuple[str, str, str], list[str]] = _defaultdict(list)
        extracted_scopes: set[tuple[str, str, str]] = set()
        extracted_entities_by_tenant: dict[str, set[str]] = _defaultdict(set)

        principal_maint = get_current_principal()
        maint_allowed_apps: set[str] | None = None
        if principal_maint is not None and not (
            principal_maint.has_role(MemoryRole.PLATFORM_ADMIN)
            and principal_maint.tenant_id == "*"
        ):
            eff_maint_tenant: str | None = principal_maint.tenant_id
            if principal_maint.allowed_apps is not None:
                maint_allowed_apps = {
                    a.split(":", 1)[-1] for a in principal_maint.allowed_apps if a
                }
        else:
            eff_maint_tenant = tenant_filter

        def _maint_allows(t_id: str, a_name: str) -> bool:
            if eff_maint_tenant and t_id != eff_maint_tenant:
                return False
            if app_filter and a_name != app_filter:
                return False
            if maint_allowed_apps is not None and a_name not in maint_allowed_apps:
                return False
            return True

        # Supports InMemoryUnifiedAdapter directly and PostgresPgVectorAdapter via SQL maintenance
        if hasattr(self.seed_store, "episodes"):
            from collections import defaultdict

            episodes_list: list[EpisodicRecord] = getattr(self.seed_store, "episodes")

            # Step 0: Sleep-Time Batch Ontology Extraction for deferred hot-path episodes!
            pending_by_session: dict[tuple[str, str, str, str], list[EpisodicRecord]] = (
                defaultdict(list)
            )
            for ep in episodes_list:
                if (
                    _maint_allows(ep.tenant_id, ep.app_name)
                    and ep.metadata.get("extraction_pending") is True
                    and not ep.metadata.get("ephemeral")
                ):
                    pending_by_session[
                        (ep.tenant_id, ep.app_name, ep.user_id, ep.session_id)
                    ].append(ep)

            for (t_id, a_name, u_id, _s_id), pending_eps in pending_by_session.items():
                ctx = await self.registry.resolve_context(t_id, a_name, u_id)
                batch_transcript = [
                    f"{e.author}: {e.content_text}" for e in pending_eps
                ]
                v_upserts, e_mutations = await self._extract_entities_and_edges(
                    ctx=ctx,
                    sanitized_transcript=batch_transcript,
                    source_ep_id=pending_eps[-1].episode_id,
                    target_episodes=pending_eps,
                )
                outbox_op = None
                if v_upserts or e_mutations:
                    outbox_op = OutboxOperation(
                        tenant_id=ctx.tenant_id,
                        operation_type="UPSERT_GRAPH_BATCH",
                        payload={
                            "vertices": [
                                v.model_dump(exclude={"embedding"}) for v in v_upserts
                            ],
                            "edges": [e.model_dump() for e in e_mutations],
                        },
                    )
                if self.semantic_store is not self.episodic_store and v_upserts:
                    await self.semantic_store.upsert_semantic_seeds(ctx, v_upserts)
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], [], outbox_op
                    )
                else:
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], v_upserts, outbox_op
                    )
                if self.sync_outbox_immediately and outbox_op is not None:
                    await self.process_outbox_batch(batch_size=10)
                for ep in pending_eps:
                    ep.metadata.pop("extraction_pending", None)
                await self._index_episode_cue_anchors(ctx, pending_eps)
                extracted_scopes.add((t_id, a_name, u_id))
                for v in v_upserts:
                    extracted_entities_by_tenant[t_id].add(v.canonical_name)
                sleep_time_extracted_batches += 1
                sleep_time_extracted_episodes += len(pending_eps)

            kept_episodes: list[EpisodicRecord] = []
            for ep in episodes_list:
                if _maint_allows(ep.tenant_id, ep.app_name) and ep.metadata.get("ephemeral") is True:
                    pruned_ephemeral += 1
                    deleted_by_scope[(ep.tenant_id, ep.app_name, ep.user_id)].append(
                        ep.episode_id
                    )
                else:
                    kept_episodes.append(ep)

            # Group non-summary episodes by (tenant_id, app_name, user_id, session_id)
            from collections import defaultdict

            groups: dict[tuple[str, str, str, str], list[EpisodicRecord]] = defaultdict(list)
            passthrough: list[EpisodicRecord] = []
            for ep in kept_episodes:
                if not _maint_allows(ep.tenant_id, ep.app_name):
                    passthrough.append(ep)
                    continue
                exp_ts = ep.expires_at or ep.metadata.get("expires_at")
                if (
                    ep.metadata.get("is_summary")
                    or ep.metadata.get("is_parent_segment")
                    or ep.metadata.get("is_atomic_fact")
                    or ep.metadata.get("pinned_cognitive")
                    or ep.metadata.get("act_r_promoted")
                    or ep.metadata.get("reconciled_status")
                    in ("SUPERSEDED", "RESOLVED", "ARCHIVED_ACT_R")
                    or ep.namespace.startswith("user:")
                    or (exp_ts and str(exp_ts) <= now_iso)
                ):
                    passthrough.append(ep)
                else:
                    groups[(ep.tenant_id, ep.app_name, ep.user_id, ep.session_id)].append(ep)

            final_episodes: list[EpisodicRecord] = list(passthrough)
            for (t_id, a_name, u_id, s_id), group in groups.items():
                if len(group) >= min_episodes_to_compact:
                    bullet_points = " | ".join(
                        f"{e.author}: {e.content_text.strip()}" for e in group
                    )
                    summary_text = f"[AUTO_SESSION_SUMMARY ({len(group)} turns)]: {bullet_points[:600]}"
                    sum_vec = await self.embedder.embed(summary_text)
                    summary_ep = EpisodicRecord(
                        tenant_id=t_id,
                        app_name=a_name,
                        user_id=u_id,
                        session_id=s_id,
                        namespace=group[0].namespace,
                        author="memory_compactor",
                        content_text=summary_text,
                        embedding=sum_vec,
                        metadata={
                            "is_summary": True,
                            "compacted_count": len(group),
                            "source_episode_ids": [e.episode_id for e in group],
                        },
                    )
                    ActRActivationEngine.initialize_episode_state(summary_ep)
                    final_episodes.append(summary_ep)
                    for e in group:
                        deleted_by_scope[(t_id, a_name, u_id)].append(e.episode_id)
                    compacted_episodes += len(group)
                    summaries_created += 1
                else:
                    final_episodes.extend(group)

            setattr(self.episodic_store, "episodes", final_episodes)
        elif hasattr(self.episodic_store, "_get_pool"):
            import json as _json
            from collections import defaultdict

            rls_sweep_tenant = eff_maint_tenant or "*"
            pool = await getattr(self.episodic_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_sweep_tenant
                    )
                    await conn.execute(
                        "SELECT set_config('app.maintenance_sweep', 'true', true)"
                    )
                    eph_clauses = ["custom_metadata->>'ephemeral' = 'true'"]
                    eph_params: list[Any] = []
                    if eff_maint_tenant:
                        eph_params.append(eff_maint_tenant)
                        eph_clauses.append(f"tenant_id = ${len(eph_params)}")
                    if app_filter:
                        eph_params.append(app_filter)
                        eph_clauses.append(f"app_name = ${len(eph_params)}")
                    elif maint_allowed_apps is not None:
                        eph_params.append(sorted(maint_allowed_apps))
                        eph_clauses.append(f"app_name = ANY(${len(eph_params)}::text[])")
                    del_rows = await conn.fetch(
                        f"""
                        DELETE FROM episodic_memories
                        WHERE {' AND '.join(eph_clauses)}
                        RETURNING episode_id::text, tenant_id, app_name, user_id
                        """,
                        *eph_params,
                    )
                    pruned_ephemeral += len(del_rows)
                    for dr in del_rows:
                        deleted_by_scope[
                            (str(dr["tenant_id"]), str(dr["app_name"]), str(dr["user_id"]))
                        ].append(str(dr["episode_id"]))

                    pend_clauses = ["custom_metadata->>'extraction_pending' = 'true'"]
                    pend_params: list[Any] = []
                    if eff_maint_tenant:
                        pend_params.append(eff_maint_tenant)
                        pend_clauses.append(f"tenant_id = ${len(pend_params)}")
                    if app_filter:
                        pend_params.append(app_filter)
                        pend_clauses.append(f"app_name = ${len(pend_params)}")
                    elif maint_allowed_apps is not None:
                        pend_params.append(sorted(maint_allowed_apps))
                        pend_clauses.append(f"app_name = ANY(${len(pend_params)}::text[])")
                    pending_rows = await conn.fetch(
                        f"""
                        SELECT episode_id::text, tenant_id, app_name, user_id, session_id,
                               namespace, author, content_text, custom_metadata
                        FROM episodic_memories
                        WHERE {' AND '.join(pend_clauses)}
                        ORDER BY created_at ASC
                        """,
                        *pend_params,
                    )
                pg_pending: dict[tuple[str, str, str, str], list[Any]] = defaultdict(list)
                for r in pending_rows:
                    if _maint_allows(str(r["tenant_id"]), str(r["app_name"])):
                        pg_pending[
                            (r["tenant_id"], r["app_name"], r["user_id"], r["session_id"])
                        ].append(r)

            for (t_id, a_name, u_id, _s_id), rows_group in pg_pending.items():
                ctx = await self.registry.resolve_context(t_id, a_name, u_id)
                batch_transcript = [
                    f"{r['author']}: {r['content_text']}" for r in rows_group
                ]
                pg_target_eps: list[EpisodicRecord] = []
                for r in rows_group:
                    rm = r["custom_metadata"]
                    parsed_m = _json.loads(rm) if isinstance(rm, str) else dict(rm or {})
                    pg_target_eps.append(
                        EpisodicRecord(
                            episode_id=str(r["episode_id"]),
                            tenant_id=str(t_id),
                            app_name=str(a_name),
                            user_id=str(u_id),
                            session_id=str(r["session_id"]),
                            namespace=str(r["namespace"]),
                            author=str(r["author"]),
                            content_text=str(r["content_text"]),
                            primary_abstraction=str(parsed_m.get("primary_abstraction") or ""),
                            cue_anchors=list(parsed_m.get("cue_anchors") or []),
                            metadata=parsed_m,
                        )
                    )
                v_upserts, e_mutations = await self._extract_entities_and_edges(
                    ctx=ctx,
                    sanitized_transcript=batch_transcript,
                    source_ep_id=rows_group[-1]["episode_id"],
                    target_episodes=pg_target_eps,
                )
                outbox_op = None
                if v_upserts or e_mutations:
                    outbox_op = OutboxOperation(
                        tenant_id=ctx.tenant_id,
                        operation_type="UPSERT_GRAPH_BATCH",
                        payload={
                            "vertices": [
                                v.model_dump(exclude={"embedding"}) for v in v_upserts
                            ],
                            "edges": [e.model_dump() for e in e_mutations],
                        },
                    )
                if self.semantic_store is not self.episodic_store and v_upserts:
                    await self.semantic_store.upsert_semantic_seeds(ctx, v_upserts)
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], [], outbox_op
                    )
                else:
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], v_upserts, outbox_op
                    )
                if self.sync_outbox_immediately and outbox_op is not None:
                    await self.process_outbox_batch(batch_size=10)
                async with pool.acquire() as conn:
                    async with conn.transaction():
                        await conn.execute(
                            "SELECT set_config('app.tenant_id', $1, true)", t_id
                        )
                        await conn.execute(
                            "SELECT set_config('app.maintenance_sweep', 'true', true)"
                        )
                        for p_ep in pg_target_eps:
                            delta_meta: dict[str, Any] = {}
                            if p_ep.primary_abstraction:
                                delta_meta["primary_abstraction"] = p_ep.primary_abstraction
                            if p_ep.cue_anchors:
                                delta_meta["cue_anchors"] = list(p_ep.cue_anchors)
                            if p_ep.metadata.get("entities"):
                                delta_meta["entities"] = p_ep.metadata["entities"]
                            if p_ep.metadata.get("ephemeral"):
                                delta_meta["ephemeral"] = True
                            if p_ep.metadata.get("ephemeral_reason"):
                                delta_meta["ephemeral_reason"] = p_ep.metadata[
                                    "ephemeral_reason"
                                ]
                            await conn.execute(
                                """
                                UPDATE episodic_memories
                                SET custom_metadata = (COALESCE(custom_metadata, '{}'::jsonb) - 'extraction_pending') || $3::jsonb
                                WHERE tenant_id = $1 AND episode_id = $2::uuid
                                """,
                                t_id,
                                p_ep.episode_id,
                                _json.dumps(delta_meta),
                            )
                await self._index_episode_cue_anchors(ctx, pg_target_eps)
                extracted_scopes.add((t_id, a_name, u_id))
                for v in v_upserts:
                    extracted_entities_by_tenant[t_id].add(v.canonical_name)
                sleep_time_extracted_batches += 1
                sleep_time_extracted_episodes += len(rows_group)

            # 3. Compact verbose multi-turn sessions in PostgreSQL (excluding expired/superseded/parent/atomic)
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_sweep_tenant
                    )
                    await conn.execute(
                        "SELECT set_config('app.maintenance_sweep', 'true', true)"
                    )
                    comp_clauses = [
                        "COALESCE(custom_metadata->>'is_summary', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'is_parent_segment', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'is_atomic_fact', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'pinned_cognitive', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'act_r_promoted', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'reconciled_status', '') NOT IN ('SUPERSEDED', 'RESOLVED', 'ARCHIVED_ACT_R')",
                        "namespace NOT LIKE 'user:%'",
                        "NOT (custom_metadata ? 'expires_at' AND (custom_metadata->>'expires_at') <= $1)",
                    ]
                    comp_params: list[Any] = [now_iso]
                    if eff_maint_tenant:
                        comp_params.append(eff_maint_tenant)
                        comp_clauses.append(f"tenant_id = ${len(comp_params)}")
                    if app_filter:
                        comp_params.append(app_filter)
                        comp_clauses.append(f"app_name = ${len(comp_params)}")
                    elif maint_allowed_apps is not None:
                        comp_params.append(sorted(maint_allowed_apps))
                        comp_clauses.append(f"app_name = ANY(${len(comp_params)}::text[])")
                    non_sum_rows = await conn.fetch(
                        f"""
                        SELECT episode_id::text, tenant_id, app_name, user_id, session_id,
                               namespace, author, content_text, custom_metadata
                        FROM episodic_memories
                        WHERE {' AND '.join(comp_clauses)}
                        ORDER BY created_at ASC
                        """,
                        *comp_params,
                    )
            pg_groups: dict[tuple[str, str, str, str], list[Any]] = defaultdict(list)
            for r in non_sum_rows:
                if _maint_allows(str(r["tenant_id"]), str(r["app_name"])):
                    pg_groups[
                        (r["tenant_id"], r["app_name"], r["user_id"], r["session_id"])
                    ].append(r)

            for (t_id, a_name, u_id, s_id), row_group in pg_groups.items():
                if len(row_group) >= min_episodes_to_compact:
                    bullet_points = " | ".join(
                        f"{r['author']}: {str(r['content_text']).strip()}"
                        for r in row_group
                    )
                    summary_text = f"[AUTO_SESSION_SUMMARY ({len(row_group)} turns)]: {bullet_points[:600]}"
                    sum_vec = await self.embedder.embed(summary_text)
                    summary_ep = EpisodicRecord(
                        tenant_id=t_id,
                        app_name=a_name,
                        user_id=u_id,
                        session_id=s_id,
                        namespace=row_group[0]["namespace"],
                        author="memory_compactor",
                        content_text=summary_text,
                        embedding=sum_vec,
                        metadata={
                            "is_summary": True,
                            "compacted_count": len(row_group),
                            "source_episode_ids": [r["episode_id"] for r in row_group],
                        },
                    )
                    ActRActivationEngine.initialize_episode_state(summary_ep)
                    ctx = await self.registry.resolve_context(t_id, a_name, u_id)
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [summary_ep], [], None
                    )
                    async with pool.acquire() as conn:
                        async with conn.transaction():
                            await conn.execute(
                                "SELECT set_config('app.tenant_id', $1, true)", t_id
                            )
                            await conn.execute(
                                "SELECT set_config('app.maintenance_sweep', 'true', true)"
                            )
                            await conn.execute(
                                """
                                DELETE FROM episodic_memories
                                WHERE tenant_id = $1 AND episode_id = ANY($2::uuid[])
                                """,
                                t_id,
                                [r["episode_id"] for r in row_group],
                            )
                    for r in row_group:
                        deleted_by_scope[(str(t_id), str(a_name), str(u_id))].append(
                            str(r["episode_id"])
                        )
                    compacted_episodes += len(row_group)
                    summaries_created += 1
        elif hasattr(self.episodic_store, "list_episodes_for_maintenance"):
            from collections import defaultdict

            all_eps: list[EpisodicRecord] = await getattr(
                self.episodic_store, "list_episodes_for_maintenance"
            )(eff_maint_tenant)

            eph_by_tenant: dict[str, list[str]] = defaultdict(list)
            active_eps: list[EpisodicRecord] = []
            for ep in all_eps:
                if not _maint_allows(ep.tenant_id, ep.app_name):
                    continue
                exp_ts = ep.expires_at or ep.metadata.get("expires_at")
                if ep.metadata.get("ephemeral") is True:
                    eph_by_tenant[ep.tenant_id].append(ep.episode_id)
                    deleted_by_scope[(ep.tenant_id, ep.app_name, ep.user_id)].append(
                        ep.episode_id
                    )
                elif exp_ts and str(exp_ts) <= now_iso:
                    # Leave for Step 5 TTL sweep so an immutable EXPIRE revision is recorded
                    continue
                else:
                    active_eps.append(ep)

            for t_id, eph_ids in eph_by_tenant.items():
                pruned_ephemeral += int(
                    await getattr(self.episodic_store, "delete_episodes_by_ids")(
                        t_id, eph_ids
                    )
                )

            ext_pending: dict[tuple[str, str, str, str], list[EpisodicRecord]] = (
                defaultdict(list)
            )
            for ep in active_eps:
                if ep.metadata.get("extraction_pending") is True:
                    ext_pending[
                        (ep.tenant_id, ep.app_name, ep.user_id, ep.session_id)
                    ].append(ep)

            for (t_id, a_name, u_id, _s_id), pending_group in ext_pending.items():
                ctx = await self.registry.resolve_context(t_id, a_name, u_id)
                batch_transcript = [
                    f"{e.author}: {e.content_text}" for e in pending_group
                ]
                v_upserts, e_mutations = await self._extract_entities_and_edges(
                    ctx=ctx,
                    sanitized_transcript=batch_transcript,
                    source_ep_id=pending_group[-1].episode_id,
                    target_episodes=pending_group,
                )
                outbox_op = None
                if v_upserts or e_mutations:
                    outbox_op = OutboxOperation(
                        tenant_id=ctx.tenant_id,
                        operation_type="UPSERT_GRAPH_BATCH",
                        payload={
                            "vertices": [
                                v.model_dump(exclude={"embedding"}) for v in v_upserts
                            ],
                            "edges": [e.model_dump() for e in e_mutations],
                        },
                    )
                if self.semantic_store is not self.episodic_store and v_upserts:
                    await self.semantic_store.upsert_semantic_seeds(ctx, v_upserts)
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], [], outbox_op
                    )
                else:
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], v_upserts, outbox_op
                    )
                if self.sync_outbox_immediately and outbox_op is not None:
                    await self.process_outbox_batch(batch_size=10)
                await getattr(self.episodic_store, "clear_extraction_pending_flag")(
                    t_id, [e.episode_id for e in pending_group]
                )
                if hasattr(self.episodic_store, "patch_episode_metadata"):
                    for e in pending_group:
                        enr_patch: dict[str, Any] = {}
                        if e.primary_abstraction:
                            enr_patch["primary_abstraction"] = e.primary_abstraction
                        if e.cue_anchors:
                            enr_patch["cue_anchors"] = list(e.cue_anchors)
                        if e.metadata.get("entities"):
                            enr_patch["entities"] = e.metadata["entities"]
                        if e.metadata.get("ephemeral"):
                            enr_patch["ephemeral"] = True
                        if enr_patch:
                            await getattr(self.episodic_store, "patch_episode_metadata")(
                                ctx, e.episode_id, enr_patch
                            )
                await self._index_episode_cue_anchors(ctx, pending_group)
                extracted_scopes.add((t_id, a_name, u_id))
                for v in v_upserts:
                    extracted_entities_by_tenant[t_id].add(v.canonical_name)
                sleep_time_extracted_batches += 1
                sleep_time_extracted_episodes += len(pending_group)

            ext_groups: dict[tuple[str, str, str, str], list[EpisodicRecord]] = (
                defaultdict(list)
            )
            for ep in active_eps:
                if (
                    ep.metadata.get("is_summary")
                    or ep.metadata.get("is_parent_segment")
                    or ep.metadata.get("is_atomic_fact")
                    or ep.metadata.get("pinned_cognitive")
                    or ep.metadata.get("act_r_promoted")
                    or ep.metadata.get("reconciled_status")
                    in ("SUPERSEDED", "RESOLVED", "ARCHIVED_ACT_R")
                    or ep.namespace.startswith("user:")
                ):
                    continue
                ext_groups[
                    (ep.tenant_id, ep.app_name, ep.user_id, ep.session_id)
                ].append(ep)

            for (t_id, a_name, u_id, s_id), ep_group in ext_groups.items():
                if len(ep_group) >= min_episodes_to_compact:
                    bullet_points = " | ".join(
                        f"{e.author}: {e.content_text.strip()}" for e in ep_group
                    )
                    summary_text = f"[AUTO_SESSION_SUMMARY ({len(ep_group)} turns)]: {bullet_points[:600]}"
                    sum_vec = await self.embedder.embed(summary_text)
                    summary_ep = EpisodicRecord(
                        tenant_id=t_id,
                        app_name=a_name,
                        user_id=u_id,
                        session_id=s_id,
                        namespace=ep_group[0].namespace,
                        author="memory_compactor",
                        content_text=summary_text,
                        embedding=sum_vec,
                        metadata={
                            "is_summary": True,
                            "compacted_count": len(ep_group),
                            "source_episode_ids": [e.episode_id for e in ep_group],
                        },
                    )
                    ActRActivationEngine.initialize_episode_state(summary_ep)
                    ctx = await self.registry.resolve_context(t_id, a_name, u_id)
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [summary_ep], [], None
                    )
                    await getattr(self.episodic_store, "delete_episodes_by_ids")(
                        t_id, [e.episode_id for e in ep_group]
                    )
                    for e in ep_group:
                        deleted_by_scope[(t_id, a_name, u_id)].append(e.episode_id)
                    compacted_episodes += len(ep_group)
                    summaries_created += 1

        principal_graph = get_current_principal()
        if principal_graph is not None and not (
            principal_graph.has_role(MemoryRole.PLATFORM_ADMIN)
            and principal_graph.tenant_id == "*"
        ):
            eff_graph_tenant: str | None = principal_graph.tenant_id
        else:
            eff_graph_tenant = tenant_filter

        allowed_graph_apps: set[str] | None = (
            {app_filter}
            if app_filter
            else (set(maint_allowed_apps) if maint_allowed_apps is not None else None)
        )
        allowed_app_namespaces: list[str] | None = (
            [f"app:{eff_graph_tenant}:{a}" for a in sorted(allowed_graph_apps)]
            if (eff_graph_tenant and allowed_graph_apps is not None)
            else None
        )

        def _graph_ns_allowed(ns: str) -> bool:
            if allowed_graph_apps is None:
                return True
            parts = ns.split(":", 2)
            return len(parts) == 3 and parts[0] == "app" and parts[2] in allowed_graph_apps

        if hasattr(self.graph, "edges"):
            edges_list: list[dict[str, Any]] = getattr(self.graph, "edges")
            kept_edges: list[dict[str, Any]] = []
            for edge in edges_list:
                edge_tid = str(edge.get("tenant_id", ""))
                edge_ns = str(edge.get("namespace", ""))
                if eff_graph_tenant and edge_tid != eff_graph_tenant:
                    kept_edges.append(edge)
                    continue
                if not _graph_ns_allowed(edge_ns):
                    kept_edges.append(edge)
                    continue
                is_app_overflow = (
                    edge_ns.startswith("app:")
                    and edge.get("predicate") == "RELATED_TO"
                )
                if is_app_overflow and float(edge.get("confidence", 1.0)) < min_overflow_confidence:
                    pruned_overflow_edges += 1
                else:
                    kept_edges.append(edge)
            setattr(self.graph, "edges", kept_edges)
        elif hasattr(self.graph, "_run_cypher"):
            if eff_graph_tenant:
                pruned_rows = await getattr(self.graph, "_run_cypher")(
                    eff_graph_tenant,
                    """
                    MATCH (s:Entity {tenant_id: $tid})-[r:RELATES]->(t:Entity {tenant_id: $tid})
                    WHERE r.tenant_id = $tid
                      AND ($filter_ns = false OR r.namespace IN $allowed_ns)
                      AND r.namespace STARTS WITH 'app:'
                      AND r.predicate = 'RELATED_TO'
                      AND coalesce(r.confidence, 1.0) < $min_conf
                    WITH r
                    DELETE r
                    RETURN count(*) AS pruned
                    """,
                    {
                        "tid": eff_graph_tenant,
                        "filter_ns": allowed_app_namespaces is not None,
                        "allowed_ns": allowed_app_namespaces or [],
                        "min_conf": min_overflow_confidence,
                    },
                )
            else:
                pruned_rows = await getattr(self.graph, "_run_cypher")(
                    self.default_tenant_id,
                    """
                    MATCH (s:Entity)-[r:RELATES]->(t:Entity)
                    WHERE r.tenant_id = s.tenant_id
                      AND s.tenant_id = t.tenant_id
                      AND r.namespace STARTS WITH 'app:'
                      AND r.predicate = 'RELATED_TO'
                      AND coalesce(r.confidence, 1.0) < $min_conf
                    WITH r
                    DELETE r
                    RETURN count(*) AS pruned
                    """,
                    {"min_conf": min_overflow_confidence},
                )
            if pruned_rows:
                pruned_overflow_edges += int(pruned_rows[0].get("pruned", 0))
        elif hasattr(self.graph, "_get_pool"):
            g_pool = await getattr(self.graph, "_get_pool")()
            async with g_pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)",
                        eff_graph_tenant or "*",
                    )
                    g_clauses = [
                        "namespace LIKE 'app:%'",
                        "predicate = 'RELATED_TO'",
                        "confidence < $1",
                    ]
                    g_params: list[Any] = [float(min_overflow_confidence)]
                    if eff_graph_tenant:
                        g_params.append(eff_graph_tenant)
                        g_clauses.append(f"tenant_id = ${len(g_params)}")
                    if allowed_app_namespaces is not None:
                        g_params.append(allowed_app_namespaces)
                        g_clauses.append(f"namespace = ANY(${len(g_params)}::text[])")
                    del_g = await conn.fetch(
                        f"""
                        DELETE FROM platform_graph_edges
                        WHERE {' AND '.join(g_clauses)}
                        RETURNING edge_id
                        """,
                        *g_params,
                    )
                    pruned_overflow_edges += len(del_g)
        elif hasattr(self.graph, "_get_redis") and hasattr(self.graph, "_k_edges"):
            from .models import GraphEdgeMutation

            r_cli = await getattr(self.graph, "_get_redis")()
            if eff_graph_tenant:
                ekeys = [getattr(self.graph, "_k_edges")(eff_graph_tenant)]
            else:
                g_pref = getattr(self.graph, "key_prefix", "adk_memory")
                ekeys = sorted([k async for k in r_cli.scan_iter(match=f"{g_pref}:edges:*")])
            for ekey in ekeys:
                raw_e_map = await r_cli.hgetall(ekey)
                del_eids = []
                for eid, eraw in raw_e_map.items():
                    e_obj = GraphEdgeMutation.model_validate_json(eraw)
                    if not _graph_ns_allowed(e_obj.namespace):
                        continue
                    if (
                        e_obj.namespace.startswith("app:")
                        and e_obj.predicate == "RELATED_TO"
                        and float(e_obj.confidence) < min_overflow_confidence
                    ):
                        del_eids.append(eid)
                if del_eids:
                    await r_cli.hdel(ekey, *del_eids)
                    pruned_overflow_edges += len(del_eids)

        # Step 4 (Graphiti Gc / Letta Sleep-Time Compute): Synthesize Layer 3 Entity Dossiers
        # Enriches each semantic seed vertex's summary with its active 1-hop relational neighborhood
        synthesized_dossiers = 0
        if hasattr(self.semantic_store, "seeds") and hasattr(self.graph, "edges"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            edges_list = getattr(self.graph, "edges")
            from collections import defaultdict

            active_rels_by_vid: dict[tuple[str, str], list[str]] = defaultdict(list)
            for edge in edges_list:
                if edge.get("t_invalid") != "ACTIVE":
                    continue
                t_id = str(edge.get("tenant_id", ""))
                if eff_graph_tenant and t_id != eff_graph_tenant:
                    continue
                src_vid = str(edge.get("source_vertex_id", ""))
                tgt_vid = str(edge.get("target_vertex_id", ""))
                tgt_seed = seeds_dict.get((t_id, tgt_vid))
                if tgt_seed:
                    active_rels_by_vid[(t_id, src_vid)].append(
                        f"{edge['predicate']}->{tgt_seed.canonical_name}"
                    )

            for (t_id, vid), rel_strs in active_rels_by_vid.items():
                seed = seeds_dict.get((t_id, vid))
                if seed and rel_strs:
                    base_summary = seed.summary.split(" [Dossier:")[0].strip()
                    dossier_str = ", ".join(dict.fromkeys(rel_strs[:5]))
                    new_sum = f"{base_summary} [Dossier: {dossier_str}]"
                    d_vec = await self.embedder.embed(f"{seed.canonical_name}: {new_sum}")
                    await self.semantic_store.update_seed_dossier(
                        t_id, vid, new_sum, embedding=d_vec
                    )
                    synthesized_dossiers += 1
        elif hasattr(self.graph, "_run_cypher") and hasattr(
            self.semantic_store, "update_seed_dossier"
        ):
            from collections import defaultdict

            if eff_graph_tenant:
                cypher_rels = await getattr(self.graph, "_run_cypher")(
                    eff_graph_tenant,
                    """
                    MATCH (s:Entity {tenant_id: $tid})-[r:RELATES {t_invalid: 'ACTIVE'}]->(t:Entity {tenant_id: $tid})
                    WHERE r.tenant_id = $tid
                    RETURN s.tenant_id AS tenant_id,
                           s.`~id` AS src_vid,
                           coalesce(s.canonical_name, '') AS src_name,
                           coalesce(s.summary, '') AS src_summary,
                           r.predicate AS pred,
                           t.canonical_name AS tgt_name
                    """,
                    {"tid": eff_graph_tenant},
                )
            else:
                cypher_rels = await getattr(self.graph, "_run_cypher")(
                    self.default_tenant_id,
                    """
                    MATCH (s:Entity)-[r:RELATES {t_invalid: 'ACTIVE'}]->(t:Entity)
                    WHERE r.tenant_id = s.tenant_id AND s.tenant_id = t.tenant_id
                    RETURN s.tenant_id AS tenant_id,
                           s.`~id` AS src_vid,
                           coalesce(s.canonical_name, '') AS src_name,
                           coalesce(s.summary, '') AS src_summary,
                           r.predicate AS pred,
                           t.canonical_name AS tgt_name
                    """,
                    {},
                )
            rels_by_vid: dict[tuple[str, str], list[str]] = defaultdict(list)
            base_by_vid: dict[tuple[str, str], tuple[str, str]] = {}
            for row in cypher_rels:
                if row.get("tenant_id") and row.get("src_vid") and row.get("tgt_name"):
                    key_vid = (str(row["tenant_id"]), str(row["src_vid"]))
                    rels_by_vid[key_vid].append(f"{row['pred']}->{row['tgt_name']}")
                    base_by_vid.setdefault(
                        key_vid,
                        (str(row.get("src_name") or ""), str(row.get("src_summary") or "")),
                    )
            for (t_id, vid), rel_strs in rels_by_vid.items():
                src_name, src_sum = base_by_vid.get((t_id, vid), ("", ""))
                base_summary = src_sum.split(" [Dossier:")[0].strip()
                dossier_str = ", ".join(dict.fromkeys(rel_strs[:5]))
                new_summary = (
                    f"{base_summary} [Dossier: {dossier_str}]"
                    if base_summary
                    else f"[Dossier: {dossier_str}]"
                )
                d_vec = await self.embedder.embed(f"{src_name}: {new_summary}")
                updated = await self.semantic_store.update_seed_dossier(
                    t_id, vid, new_summary, embedding=d_vec
                )
                if updated:
                    synthesized_dossiers += 1
        elif hasattr(self.graph, "_get_pool") and hasattr(
            self.semantic_store, "update_seed_dossier"
        ):
            from collections import defaultdict

            g_pool = await getattr(self.graph, "_get_pool")()
            async with g_pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)",
                        eff_graph_tenant or "*",
                    )
                    if eff_graph_tenant:
                        pg_rel_rows = await conn.fetch(
                            """
                            SELECT sv.tenant_id, sv.vertex_id AS src_vid, sv.canonical_name AS src_name,
                                   sv.summary AS src_summary, e.predicate AS pred, tv.canonical_name AS tgt_name
                            FROM platform_graph_edges e
                            JOIN platform_graph_vertices sv
                              ON sv.tenant_id = e.tenant_id AND sv.vertex_id = e.source_vertex_id
                            JOIN platform_graph_vertices tv
                              ON tv.tenant_id = e.tenant_id AND tv.vertex_id = e.target_vertex_id
                            WHERE e.tenant_id = $1 AND e.t_invalid = 'ACTIVE'
                            """,
                            eff_graph_tenant,
                        )
                    else:
                        pg_rel_rows = await conn.fetch(
                            """
                            SELECT sv.tenant_id, sv.vertex_id AS src_vid, sv.canonical_name AS src_name,
                                   sv.summary AS src_summary, e.predicate AS pred, tv.canonical_name AS tgt_name
                            FROM platform_graph_edges e
                            JOIN platform_graph_vertices sv
                              ON sv.tenant_id = e.tenant_id AND sv.vertex_id = e.source_vertex_id
                            JOIN platform_graph_vertices tv
                              ON tv.tenant_id = e.tenant_id AND tv.vertex_id = e.target_vertex_id
                            WHERE e.t_invalid = 'ACTIVE'
                            """
                        )
            pg_rels_by_vid: dict[tuple[str, str], list[str]] = defaultdict(list)
            pg_base_by_vid: dict[tuple[str, str], tuple[str, str]] = {}
            for r in pg_rel_rows:
                key_vid = (str(r["tenant_id"]), str(r["src_vid"]))
                pg_rels_by_vid[key_vid].append(f"{r['pred']}->{r['tgt_name']}")
                pg_base_by_vid.setdefault(
                    key_vid,
                    (str(r["src_name"] or ""), str(r["src_summary"] or "")),
                )
            for (t_id, vid), rel_strs in pg_rels_by_vid.items():
                src_name, src_sum = pg_base_by_vid.get((t_id, vid), ("", ""))
                base_summary = src_sum.split(" [Dossier:")[0].strip()
                dossier_str = ", ".join(dict.fromkeys(rel_strs[:5]))
                new_summary = (
                    f"{base_summary} [Dossier: {dossier_str}]"
                    if base_summary
                    else f"[Dossier: {dossier_str}]"
                )
                d_vec = await self.embedder.embed(f"{src_name}: {new_summary}")
                updated = await self.semantic_store.update_seed_dossier(
                    t_id, vid, new_summary, embedding=d_vec
                )
                if updated:
                    synthesized_dossiers += 1
        elif (
            hasattr(self.graph, "_get_redis")
            and hasattr(self.graph, "_k_edges")
            and hasattr(self.semantic_store, "update_seed_dossier")
        ):
            from collections import defaultdict
            from .models import GraphEdgeMutation

            r_cli = await getattr(self.graph, "_get_redis")()
            if eff_graph_tenant:
                t_list = [eff_graph_tenant]
            else:
                g_pref = getattr(self.graph, "key_prefix", "adk_memory")
                edge_prefix = f"{g_pref}:edges:"
                scanned_ekeys = sorted(
                    [str(k) async for k in r_cli.scan_iter(match=f"{edge_prefix}*")]
                )
                t_list = [
                    ek[len(edge_prefix) :]
                    for ek in scanned_ekeys
                    if ek.startswith(edge_prefix) and ek[len(edge_prefix) :]
                ] or [self.default_tenant_id]
            for t_id in t_list:
                raw_verts = await r_cli.hgetall(getattr(self.graph, "_k_vertices")(t_id))
                verts_by_id = {
                    vid: GraphVertexUpsert.model_validate_json(vraw)
                    for vid, vraw in raw_verts.items()
                }
                raw_edges = await r_cli.hvals(getattr(self.graph, "_k_edges")(t_id))
                r_rels_by_vid: dict[str, list[str]] = defaultdict(list)
                for eraw in raw_edges:
                    e_obj = GraphEdgeMutation.model_validate_json(eraw)
                    if e_obj.t_invalid != "ACTIVE":
                        continue
                    tv = verts_by_id.get(e_obj.target_vertex_id)
                    if tv:
                        r_rels_by_vid[e_obj.source_vertex_id].append(
                            f"{e_obj.predicate}->{tv.canonical_name}"
                        )
                for vid, rel_strs in r_rels_by_vid.items():
                    sv = verts_by_id.get(vid)
                    if not sv or not rel_strs:
                        continue
                    base_summary = sv.summary.split(" [Dossier:")[0].strip()
                    dossier_str = ", ".join(dict.fromkeys(rel_strs[:5]))
                    new_summary = (
                        f"{base_summary} [Dossier: {dossier_str}]"
                        if base_summary
                        else f"[Dossier: {dossier_str}]"
                    )
                    d_vec = await self.embedder.embed(f"{sv.canonical_name}: {new_summary}")
                    updated = await self.semantic_store.update_seed_dossier(
                        t_id, vid, new_summary, embedding=d_vec
                    )
                    if updated:
                        synthesized_dossiers += 1

        # Step 5: TTL Expiration Sweep (InMemory, PostgreSQL & External Stores; spares pinned/promoted)
        expired_memories = 0
        now_iso_maint = datetime.now(timezone.utc).isoformat()
        if hasattr(self.seed_store, "episodes"):
            eps_list_exp: list[EpisodicRecord] = getattr(self.seed_store, "episodes")
            unexpired_eps: list[EpisodicRecord] = []
            expired_revs: list[MemoryRevisionRecord] = []
            for ep in eps_list_exp:
                if not _maint_allows(ep.tenant_id, ep.app_name):
                    unexpired_eps.append(ep)
                    continue
                exp_ts = ep.expires_at or ep.metadata.get("expires_at")
                is_pinned = bool(
                    ep.metadata.get("pinned_cognitive")
                    or ep.metadata.get("act_r_promoted")
                )
                if not is_pinned and exp_ts and str(exp_ts) <= now_iso_maint:
                    expired_memories += 1
                    deleted_by_scope[(ep.tenant_id, ep.app_name, ep.user_id)].append(
                        ep.episode_id
                    )
                    expired_revs.append(
                        MemoryRevisionRecord(
                            tenant_id=ep.tenant_id,
                            app_name=ep.app_name,
                            user_id=ep.user_id,
                            memory_id=ep.episode_id,
                            action="EXPIRE",
                            previous_content=ep.content_text,
                            reason=f"TTL expired at {exp_ts}",
                            actor="retention_policy_sweeper",
                        )
                    )
                else:
                    unexpired_eps.append(ep)
            setattr(self.seed_store, "episodes", unexpired_eps)
            for exp_rev in expired_revs:
                await self._persist_revision(exp_rev)
        elif hasattr(self.episodic_store, "_get_pool"):
            rls_exp_tenant = eff_maint_tenant or "*"
            pool = await getattr(self.episodic_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_exp_tenant
                    )
                    await conn.execute(
                        "SELECT set_config('app.maintenance_sweep', 'true', true)"
                    )
                    exp_clauses = [
                        "custom_metadata ? 'expires_at'",
                        "custom_metadata->>'expires_at' IS NOT NULL",
                        "(custom_metadata->>'expires_at') <= $1",
                        "COALESCE(custom_metadata->>'pinned_cognitive', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'act_r_promoted', 'false') != 'true'",
                    ]
                    exp_params: list[Any] = [now_iso_maint]
                    if eff_maint_tenant:
                        exp_params.append(eff_maint_tenant)
                        exp_clauses.append(f"tenant_id = ${len(exp_params)}")
                    if app_filter:
                        exp_params.append(app_filter)
                        exp_clauses.append(f"app_name = ${len(exp_params)}")
                    elif maint_allowed_apps is not None:
                        exp_params.append(sorted(maint_allowed_apps))
                        exp_clauses.append(f"app_name = ANY(${len(exp_params)}::text[])")
                    exp_rows = await conn.fetch(
                        f"""
                        DELETE FROM episodic_memories
                        WHERE {' AND '.join(exp_clauses)}
                        RETURNING episode_id::text, tenant_id, app_name, user_id, content_text
                        """,
                        *exp_params,
                    )
                expired_memories += len(exp_rows)
                for er in exp_rows:
                    deleted_by_scope[
                        (str(er["tenant_id"]), str(er["app_name"]), str(er["user_id"]))
                    ].append(str(er["episode_id"]))
                    await self._persist_revision(
                        MemoryRevisionRecord(
                            tenant_id=er["tenant_id"],
                            app_name=er["app_name"],
                            user_id=er["user_id"],
                            memory_id=er["episode_id"],
                            action="EXPIRE",
                            previous_content=er["content_text"],
                            reason="TTL expired in PostgreSQL",
                            actor="retention_policy_sweeper",
                        )
                    )
        elif hasattr(self.episodic_store, "list_episodes_for_maintenance"):
            from collections import defaultdict

            rem_eps: list[EpisodicRecord] = await getattr(
                self.episodic_store, "list_episodes_for_maintenance"
            )(eff_maint_tenant)
            exp_ids_by_t: dict[str, list[str]] = defaultdict(list)
            exp_recs: list[EpisodicRecord] = []
            for ep in rem_eps:
                if not _maint_allows(ep.tenant_id, ep.app_name):
                    continue
                exp_ts = ep.expires_at or ep.metadata.get("expires_at")
                is_pinned = bool(
                    ep.metadata.get("pinned_cognitive")
                    or ep.metadata.get("act_r_promoted")
                )
                if not is_pinned and exp_ts and str(exp_ts) <= now_iso_maint:
                    exp_ids_by_t[ep.tenant_id].append(ep.episode_id)
                    exp_recs.append(ep)
                    deleted_by_scope[(ep.tenant_id, ep.app_name, ep.user_id)].append(
                        ep.episode_id
                    )
            for t_id, eids in exp_ids_by_t.items():
                expired_memories += int(
                    await getattr(self.episodic_store, "delete_episodes_by_ids")(
                        t_id, eids
                    )
                )
            for ep in exp_recs:
                await self._persist_revision(
                    MemoryRevisionRecord(
                        tenant_id=ep.tenant_id,
                        app_name=ep.app_name,
                        user_id=ep.user_id,
                        memory_id=ep.episode_id,
                        action="EXPIRE",
                        previous_content=ep.content_text,
                        reason=f"TTL expired at {ep.expires_at or ep.metadata.get('expires_at')}",
                        actor="retention_policy_sweeper",
                    )
                )
        if expired_memories:
            self.observability.inc("expired_memories", expired_memories)

        # Synchronize secondary cue indexes, content-hash caches, and semantic cache watermarks!
        for (t_id, a_name, u_id), del_eids in deleted_by_scope.items():
            unique_del = list(dict.fromkeys(del_eids))
            if hasattr(self.episodic_store, "unlink_episodes_from_cues"):
                ctx_del = await self.registry.resolve_context(t_id, a_name, u_id)
                await getattr(self.episodic_store, "unlink_episodes_from_cues")(
                    ctx_del, unique_del
                )
            self._recent_content_hashes.pop((t_id, a_name, u_id), None)
            await self.semantic_cache.bump_mutation_watermark(
                t_id, user_id=u_id, app_name=a_name
            )
        for t_id, a_name, u_id in extracted_scopes:
            await self.semantic_cache.bump_mutation_watermark(
                t_id,
                user_id=u_id,
                app_name=a_name,
                entity_names=sorted(extracted_entities_by_tenant.get(t_id, set())),
            )

        return {
            "sleep_time_extracted_batches": sleep_time_extracted_batches,
            "sleep_time_extracted_episodes": sleep_time_extracted_episodes,
            "pruned_ephemeral_episodes": pruned_ephemeral,
            "expired_memories": expired_memories,
            "pruned_expired": expired_memories,
            "compacted_raw_episodes": compacted_episodes,
            "summaries_created": summaries_created,
            "pruned_low_confidence_overflow_edges": pruned_overflow_edges,
            "synthesized_entity_dossiers": synthesized_dossiers,
        }

    # ========================================================================
    # APP-MANAGED BACKGROUND TASK SUPERVISOR & 7-STAGE AUTO-DREAMING ENGINE
    # ========================================================================
    async def start_background_workers(
        self,
        *,
        enable_queue_workers: bool = True,
        enable_outbox_relay: bool = True,
        enable_auto_dream: bool | None = None,
        run_dream_immediately: bool = False,
    ) -> dict[str, Any]:
        """Starts the app-managed background queue workers, outbox relay, and Auto-Dreaming scheduler."""
        return await self.background_tasks.start(
            enable_queue_workers=enable_queue_workers,
            enable_outbox_relay=enable_outbox_relay,
            enable_auto_dream=enable_auto_dream,
            run_dream_immediately=run_dream_immediately,
        )

    async def stop_background_workers(
        self, *, drain: bool = True, timeout_sec: float = 10.0
    ) -> None:
        """Gracefully drains in-flight background jobs and stops all managed daemons."""
        await self.background_tasks.stop(drain=drain, timeout_sec=timeout_sec)
        await self.stop_outbox_worker()
        await self.stop_maintenance_worker()

    async def drain_background_tasks(self, timeout_sec: float = 15.0) -> bool:
        """Blocks until all queued background ingestion, trace, and dreaming tasks complete."""
        return await self.background_tasks.drain(timeout_sec=timeout_sec)

    async def enqueue_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: dict[str, Any] | None = None,
        defer_extraction: bool | None = None,
        extraction_mode: ExtractionMode | str | None = None,
        extraction_profile: Any = None,
        segment_topically: bool = False,
        extract_atomic_facts: bool = False,
        consolidate_concepts: bool = True,
    ) -> BackgroundTaskRecord:
        """
        Enqueues turn ingestion onto the app-managed `BackgroundTaskManager` queue with
        captured `AuthPrincipal` security context, exponential-backoff retries, and tracking.
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        events_snapshot = list(events)
        meta_snapshot = dict(custom_metadata or {})

        async def _run() -> dict[str, Any]:
            await self.add_events_to_memory(
                app_name=f"{tenant_id}:{clean_app}",
                user_id=user_id,
                events=events_snapshot,
                session_id=session_id,
                custom_metadata=meta_snapshot,
                defer_extraction=defer_extraction,
                extraction_mode=extraction_mode,
                extraction_profile=extraction_profile,
                segment_topically=segment_topically,
                extract_atomic_facts=extract_atomic_facts,
                consolidate_concepts=consolidate_concepts,
            )
            return {
                "events_ingested": len(events_snapshot),
                "session_id": session_id or "default_session",
                "segment_topically": segment_topically,
                "extract_atomic_facts": extract_atomic_facts,
            }

        return await self.background_tasks.submit_job(
            task_type="INGEST_EVENTS",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            payload_summary={
                "events_count": len(events_snapshot),
                "session_id": session_id or "default_session",
                "extraction_mode": str(
                    extraction_mode.value
                    if isinstance(extraction_mode, ExtractionMode)
                    else (extraction_mode or self.default_extraction_mode.value)
                ),
            },
            runner_factory=_run,
        )

    async def enqueue_document_ingestion(
        self,
        *,
        app_name: str,
        user_id: str,
        content: str | bytes = "",
        content_base64: str | None = None,
        document_title: str = "Document",
        filename: str = "",
        mime_type: str = "",
        session_id: str | None = None,
        extract_ontology: bool = True,
        register_playbooks: bool = True,
        share_playbooks_in_domain: bool = True,
    ) -> BackgroundTaskRecord:
        """Enqueues multi-format document/SOP ingestion onto the managed background queue."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)

        async def _run() -> dict[str, Any]:
            rep = await self.ingest_document(
                app_name=f"{tenant_id}:{clean_app}",
                user_id=user_id,
                content=content,
                content_base64=content_base64,
                document_title=document_title,
                filename=filename,
                mime_type=mime_type,
                session_id=session_id,
                extract_ontology=extract_ontology,
                register_playbooks=register_playbooks,
                share_playbooks_in_domain=share_playbooks_in_domain,
            )
            return rep.model_dump()

        return await self.background_tasks.submit_job(
            task_type="INGEST_DOCUMENT",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            payload_summary={"document_title": document_title, "filename": filename},
            runner_factory=_run,
        )

    async def enqueue_decision_trace(
        self,
        *,
        app_name: str,
        user_id: str,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
    ) -> BackgroundTaskRecord:
        """Enqueues Tier-3 procedural tool-trace persistence onto the managed background queue."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        steps_snapshot = list(steps)

        async def _run() -> dict[str, Any]:
            await self.record_decision_trace(
                app_name=f"{tenant_id}:{clean_app}",
                user_id=user_id,
                run_id=run_id,
                session_id=session_id,
                steps=steps_snapshot,
            )
            return {"run_id": run_id, "steps_recorded": len(steps_snapshot)}

        return await self.background_tasks.submit_job(
            task_type="RECORD_TRACE",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            payload_summary={"run_id": run_id, "steps_count": len(steps_snapshot)},
            runner_factory=_run,
        )

    async def enqueue_auto_dream(
        self,
        *,
        app_name: str | None = None,
        tenant_id: str | None = None,
        triggered_by: str = "api_async",
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> BackgroundTaskRecord:
        """Enqueues an asynchronous 7-Stage Auto-Dreaming consolidation cycle."""
        principal = get_current_principal()
        resolved_tenant = tenant_id
        resolved_app = "*"
        if app_name:
            resolved_tenant, resolved_app = self._split_tenant_app(app_name)
        elif principal is not None and principal.tenant_id != "*":
            resolved_tenant = principal.tenant_id
        eff_tenant = resolved_tenant or self.default_tenant_id

        async def _run() -> dict[str, Any]:
            rep = await self.background_tasks.run_dream_with_distributed_lock(
                triggered_by=triggered_by,
                tenant_id=resolved_tenant,
                app_name=None if resolved_app == "*" else resolved_app,
                registrar=registrar,
            )
            return rep.model_dump()

        return await self.background_tasks.submit_job(
            task_type="AUTO_DREAM_CYCLE",
            tenant_id=eff_tenant,
            app_name=resolved_app,
            user_id=principal.subject if principal is not None else "dream_scheduler",
            payload_summary={"triggered_by": triggered_by, "app_filter": resolved_app},
            runner_factory=_run,
        )

    async def _synthesize_playbooks_from_recurring_traces(
        self,
        *,
        min_support: int = 2,
        tenant_filter: str | None = None,
        app_filter: str | None = None,
    ) -> int:
        """
        Stage 5 (Procedural Dreaming):
        Discovers recurring multi-step tool trajectories (`>= min_support` runs with `>= 2` steps)
        across recorded decision traces (both in-process & Neo4j/Neptune `:AgentRun -> :ToolCall`)
        and synthesizes reusable Tier-3 `PlaybookRecord` SOPs into `self.playbook_adapter`.
        """
        from collections import defaultdict

        trajectories: list[tuple[str, str, tuple[str, ...], str]] = []
        seen_runs: set[tuple[str, str]] = set()

        for tr in self._recorded_trace_history:
            t_id = str(tr["tenant_id"])
            a_name = str(tr["app_name"])
            r_id = str(tr["run_id"])
            if tenant_filter and t_id != tenant_filter:
                continue
            if app_filter and a_name != app_filter:
                continue
            seen_runs.add((t_id, r_id))
            ordered_steps = sorted(
                tr.get("steps") or [], key=lambda s: int(s.get("step_index", 0))
            )
            tool_seq = tuple(
                str(s["tool_name"]).strip()
                for s in ordered_steps
                if str(s.get("tool_name", "")).strip()
            )
            if len(tool_seq) >= 2:
                first_in = str(ordered_steps[0].get("tool_input_summary") or "")[:100]
                trajectories.append((t_id, a_name, tool_seq, first_in))

        if hasattr(self.graph, "_run_cypher"):
            c_tid = tenant_filter or self.default_tenant_id
            if tenant_filter:
                cypher_runs = await getattr(self.graph, "_run_cypher")(
                    c_tid,
                    """
                    MATCH (run:AgentRun {tenant_id: $tid})-[es:EXECUTED_STEP]->(tc:ToolCall {tenant_id: $tid})
                    WHERE ($app = '' OR coalesce(run.app_name, 'agent') = $app)
                    RETURN run.tenant_id AS tenant_id,
                           coalesce(run.app_name, 'agent') AS app_name,
                           run.`~id` AS run_id,
                           es.step_index AS step_index,
                           tc.tool_name AS tool_name,
                           coalesce(tc.input_summary, '') AS input_summary
                    ORDER BY run.`~id` ASC, es.step_index ASC
                    LIMIT 400
                    """,
                    {"tid": tenant_filter, "app": app_filter or ""},
                )
            else:
                cypher_runs = await getattr(self.graph, "_run_cypher")(
                    c_tid,
                    """
                    MATCH (run:AgentRun)-[es:EXECUTED_STEP]->(tc:ToolCall)
                    WHERE run.tenant_id = tc.tenant_id
                      AND ($app = '' OR coalesce(run.app_name, 'agent') = $app)
                    RETURN run.tenant_id AS tenant_id,
                           coalesce(run.app_name, 'agent') AS app_name,
                           run.`~id` AS run_id,
                           es.step_index AS step_index,
                           tc.tool_name AS tool_name,
                           coalesce(tc.input_summary, '') AS input_summary
                    ORDER BY run.`~id` ASC, es.step_index ASC
                    LIMIT 400
                    """,
                    {"app": app_filter or ""},
                )
            by_run: dict[tuple[str, str, str], list[tuple[int, str, str]]] = defaultdict(list)
            for r in cypher_runs:
                t_id = str(r.get("tenant_id") or "")
                a_name = str(r.get("app_name") or "agent")
                r_id = str(r.get("run_id") or "")
                if not t_id or not r_id or (t_id, r_id) in seen_runs:
                    continue
                if tenant_filter and t_id != tenant_filter:
                    continue
                if app_filter and a_name != app_filter:
                    continue
                by_run[(t_id, a_name, r_id)].append(
                    (
                        int(r.get("step_index") or 0),
                        str(r.get("tool_name") or ""),
                        str(r.get("input_summary") or ""),
                    )
                )
            for (t_id, a_name, _r_id), st_list in by_run.items():
                st_list.sort(key=lambda x: x[0])
                tool_seq = tuple(t for (_idx, t, _inp) in st_list if t)
                if len(tool_seq) >= 2:
                    trajectories.append((t_id, a_name, tool_seq, st_list[0][2][:100]))
        elif hasattr(self.graph, "_get_pool"):
            import json as _json

            g_pool = await getattr(self.graph, "_get_pool")()
            async with g_pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)",
                        tenant_filter or "*",
                    )
                    tr_clauses: list[str] = []
                    tr_params: list[Any] = []
                    if tenant_filter:
                        tr_params.append(tenant_filter)
                        tr_clauses.append(f"tenant_id = ${len(tr_params)}")
                    if app_filter:
                        tr_params.append(app_filter)
                        tr_clauses.append(f"app_name = ${len(tr_params)}")
                    tr_where = ("WHERE " + " AND ".join(tr_clauses)) if tr_clauses else ""
                    pg_tr_rows = await conn.fetch(
                        f"""
                        SELECT tenant_id, app_name, run_id, steps_json
                        FROM platform_reasoning_traces
                        {tr_where}
                        ORDER BY created_at DESC
                        LIMIT 200
                        """,
                        *tr_params,
                    )
            for r in pg_tr_rows:
                t_id = str(r["tenant_id"] or "")
                a_name = str(r["app_name"] or "agent")
                r_id = str(r["run_id"] or "")
                if not t_id or not r_id or (t_id, r_id) in seen_runs:
                    continue
                seen_runs.add((t_id, r_id))
                raw_st = r["steps_json"]
                steps_arr = _json.loads(raw_st) if isinstance(raw_st, str) else list(raw_st or [])
                ordered_st = sorted(steps_arr, key=lambda s: int(s.get("step_index", 0)))
                tool_seq = tuple(
                    str(s["tool_name"]).strip()
                    for s in ordered_st
                    if str(s.get("tool_name", "")).strip()
                )
                if len(tool_seq) >= 2:
                    first_in = str(ordered_st[0].get("tool_input_summary") or "")[:100]
                    trajectories.append((t_id, a_name, tool_seq, first_in))
        elif hasattr(self.graph, "_get_redis") and hasattr(self.graph, "_k_traces"):
            import json as _json

            r_cli = await getattr(self.graph, "_get_redis")()
            if tenant_filter:
                tkeys = [(tenant_filter, getattr(self.graph, "_k_traces")(tenant_filter))]
            else:
                g_pref = getattr(self.graph, "key_prefix", "adk_memory")
                tr_pref = f"{g_pref}:traces:"
                tkeys = [
                    (str(k)[len(tr_pref) :], str(k))
                    async for k in r_cli.scan_iter(match=f"{tr_pref}*")
                    if str(k).startswith(tr_pref)
                ]
            for t_id, tkey in tkeys:
                raw_tr_map = await r_cli.hgetall(tkey)
                for r_id, traw in raw_tr_map.items():
                    if (t_id, str(r_id)) in seen_runs:
                        continue
                    tp = _json.loads(traw)
                    a_name = str(tp.get("app_name") or "agent")
                    if app_filter and a_name != app_filter:
                        continue
                    seen_runs.add((t_id, str(r_id)))
                    ordered_st = sorted(
                        tp.get("steps") or [], key=lambda s: int(s.get("step_index", 0))
                    )
                    tool_seq = tuple(
                        str(s["tool_name"]).strip()
                        for s in ordered_st
                        if str(s.get("tool_name", "")).strip()
                    )
                    if len(tool_seq) >= 2:
                        first_in = str(ordered_st[0].get("tool_input_summary") or "")[:100]
                        trajectories.append((t_id, a_name, tool_seq, first_in))

        grouped: dict[tuple[str, str, tuple[str, ...]], list[str]] = defaultdict(list)
        for t_id, a_name, seq, sample_in in trajectories:
            grouped[(t_id, a_name, seq)].append(sample_in)

        synthesized = 0
        for (t_id, a_name, seq), inputs in grouped.items():
            if len(inputs) < min_support:
                continue
            existing_pbs = await self.list_playbooks(f"{t_id}:{a_name}", user_id="auto_dreamer")
            if any(tuple(pb.workflow_steps) == seq for pb in existing_pbs):
                continue
            readable_chain = " -> ".join(seq)
            intent_str = f"[AUTO_DREAM_SOP] {a_name} workflow: {readable_chain}"
            sample_hint = next((s for s in inputs if s.strip()), "")
            summary_str = (
                f"Auto-synthesized during Dream Consolidation from {len(inputs)} recurring "
                f"executions ({readable_chain}). Sample trigger context: {sample_hint or 'standard run'}."
            )
            pb = await self.register_playbook(
                app_name=f"{t_id}:{a_name}",
                user_id="auto_dreamer",
                trigger_intent=intent_str,
                workflow_steps=list(seq),
                resolution_summary=summary_str,
                share_in_domain=True,
            )
            await self._persist_revision(
                MemoryRevisionRecord(
                    tenant_id=t_id,
                    app_name=a_name,
                    user_id="auto_dreamer",
                    memory_id=f"playbook:{pb.playbook_id}",
                    action="AUTO_DREAM_PLAYBOOK",
                    new_content=intent_str,
                    reason=f"Synthesized from {len(inputs)} recurring tool traces during Auto-Dreaming",
                    actor="auto_dream_engine",
                )
            )
            synthesized += 1
        return synthesized

    async def _run_act_r_lifecycle_stage(
        self,
        *,
        cfg: AutoDreamConfig,
        tenant_filter: str | None = None,
        app_filter: str | None = None,
    ) -> tuple[int, int]:
        """
        ACT-R Base-Level Cognitive Promotion & Cold-Archival Stage:
          1. Auto-Promotes high-activation repeatedly recalled memories
             (`access_count >= promote_min_accesses` and `B_i >= promote_threshold`)
             by pinning them (`pinned_cognitive=True`), appending their distilled fact
             into Tier-3 `WorkingMemoryBlock(label='promoted_core_memories')`, upserting
             a Tier-2 `GraphVertexUpsert` semantic seed, and logging a `PROMOTE_ACT_R` revision.
          2. Cold-Archives aged low-activation unpinned memories (`age >= archive_min_age_days`
             and `B_i < archive_threshold`, when `archive_threshold` is configured), sparing
             all guardrails, lessons, user preferences, and pinned episodes, unlinking cue
             anchors, and logging an immutable `ARCHIVE_ACT_R` revision.
        """
        import json as _json

        if not cfg.enable_act_r_lifecycle:
            return 0, 0

        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        promoted_count = 0
        archived_count = 0

        principal = get_current_principal()
        allowed_apps_set: set[str] | None = None
        allowed_users_set: set[str] | None = None
        if principal is not None and not (
            principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
        ):
            eff_tenant: str | None = principal.tenant_id
            if principal.allowed_apps is not None:
                allowed_apps_set = {
                    a.split(":", 1)[-1] for a in principal.allowed_apps if a
                }
            if principal.allowed_users is not None:
                allowed_users_set = set(principal.allowed_users)
        else:
            eff_tenant = tenant_filter

        def _principal_allows_episode(t_id: str, a_name: str, u_id: str) -> bool:
            if eff_tenant and t_id != eff_tenant:
                return False
            if app_filter and a_name != app_filter:
                return False
            if allowed_apps_set is not None and a_name not in allowed_apps_set:
                return False
            if allowed_users_set is not None and u_id not in allowed_users_set:
                return False
            return True

        candidates: list[EpisodicRecord] = []
        is_in_memory = hasattr(self.episodic_store, "episodes")
        is_pg = (not is_in_memory) and hasattr(self.episodic_store, "_get_pool")

        if is_in_memory:
            for ep in getattr(self.episodic_store, "episodes"):
                if not _principal_allows_episode(ep.tenant_id, ep.app_name, ep.user_id):
                    continue
                candidates.append(ep)
        elif is_pg:
            rls_tenant = eff_tenant or "*"
            pool = await getattr(self.episodic_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_tenant
                    )
                    await conn.execute(
                        "SELECT set_config('app.maintenance_sweep', 'true', true)"
                    )
                    has_act_r_cols = (
                        await getattr(self.episodic_store, "_has_act_r_columns")(conn)
                        if hasattr(self.episodic_store, "_has_act_r_columns")
                        else False
                    )
                    extra_cols = (
                        ", access_count, last_accessed_at, importance_score"
                        if has_act_r_cols
                        else ""
                    )
                    arch_where = "AND archived_at IS NULL" if has_act_r_cols else ""
                    params: list[Any] = []
                    where_parts: list[str] = [
                        "COALESCE(custom_metadata->>'ephemeral', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'is_summary', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'is_parent_segment', 'false') != 'true'",
                        "COALESCE(custom_metadata->>'reconciled_status', '') NOT IN ('SUPERSEDED', 'RESOLVED', 'ARCHIVED_ACT_R')",
                    ]
                    if arch_where:
                        where_parts.append("archived_at IS NULL")
                    if eff_tenant:
                        params.append(eff_tenant)
                        where_parts.append(f"tenant_id = ${len(params)}")
                    if app_filter:
                        params.append(app_filter)
                        where_parts.append(f"app_name = ${len(params)}")
                    rows = await conn.fetch(
                        f"""
                        SELECT episode_id::text, tenant_id, app_name, user_id, session_id,
                               namespace, author, content_text, created_at, custom_metadata{extra_cols}
                        FROM episodic_memories
                        WHERE {' AND '.join(where_parts)}
                        ORDER BY created_at ASC
                        """,
                        *params,
                    )
            for r in rows:
                t_val = str(r["tenant_id"])
                a_val = str(r["app_name"])
                u_val = str(r["user_id"])
                if not _principal_allows_episode(t_val, a_val, u_val):
                    continue
                raw_meta = r["custom_metadata"]
                meta = (
                    _json.loads(raw_meta)
                    if isinstance(raw_meta, str)
                    else dict(raw_meta or {})
                )
                raw_acc = r.get("access_count") if has_act_r_cols else None
                meta_acc = meta.get("access_count")
                acc_val = (
                    max(1, int(raw_acc))
                    if _is_finite_number(raw_acc)
                    else (max(1, int(meta_acc)) if _is_finite_number(meta_acc) else 1)
                )
                raw_last = r.get("last_accessed_at") if has_act_r_cols else None
                last_iso = (
                    raw_last.isoformat()
                    if isinstance(raw_last, datetime)
                    else (
                        str(raw_last)
                        if raw_last is not None
                        else (
                            str(meta["last_accessed_at"])
                            if meta.get("last_accessed_at")
                            else None
                        )
                    )
                )
                raw_imp = r.get("importance_score") if has_act_r_cols else None
                meta_imp = meta.get("importance_score")
                imp_val = (
                    float(raw_imp)
                    if _is_finite_number(raw_imp)
                    else (float(meta_imp) if _is_finite_number(meta_imp) else 0.5)
                )
                candidates.append(
                    EpisodicRecord(
                        episode_id=str(r["episode_id"]),
                        tenant_id=t_val,
                        app_name=a_val,
                        user_id=u_val,
                        session_id=str(r["session_id"]),
                        namespace=str(r["namespace"]),
                        author=str(r["author"]),
                        content_text=str(r["content_text"]),
                        primary_abstraction=str(meta.get("primary_abstraction", "") or ""),
                        cue_anchors=list(meta.get("cue_anchors") or []),
                        created_at=r["created_at"],
                        expires_at=meta.get("expires_at"),
                        access_count=acc_val,
                        last_accessed_at=last_iso,
                        importance_score=min(1.0, max(0.0, imp_val)),
                        metadata=meta,
                    )
                )
        elif hasattr(self.episodic_store, "list_episodes_for_maintenance"):
            maint_eps: list[EpisodicRecord] = await getattr(
                self.episodic_store, "list_episodes_for_maintenance"
            )(eff_tenant)
            for ep in maint_eps:
                if not _principal_allows_episode(ep.tenant_id, ep.app_name, ep.user_id):
                    continue
                candidates.append(ep)

        if not candidates:
            return 0, 0

        ctx_cache: dict[tuple[str, str, str], PlatformTenantContext] = {}
        immune_cog_types = {
            UpperConceptType.GUARDRAIL.value,
            UpperConceptType.LESSON.value,
            UpperConceptType.PREFERENCE.value,
        }

        for ep in candidates:
            if (
                ep.metadata.get("ephemeral")
                or ep.metadata.get("is_summary")
                or ep.metadata.get("is_parent_segment")
                or ep.metadata.get("reconciled_status")
                in ("SUPERSEDED", "RESOLVED", "ARCHIVED_ACT_R")
            ):
                continue
            exp_ts = ep.expires_at or ep.metadata.get("expires_at")
            if exp_ts and str(exp_ts) <= now_iso:
                continue

            scope_key = (ep.tenant_id, ep.app_name, ep.user_id)
            ctx = ctx_cache.get(scope_key)
            if ctx is None:
                ctx = await self.registry.resolve_context(
                    ep.tenant_id, ep.app_name, ep.user_id
                )
                ctx_cache[scope_key] = ctx

            pol = ctx.tbox.retention_policy
            eff_min_acc = (
                cfg.act_r_promote_min_accesses
                if cfg.act_r_promote_min_accesses is not None
                else pol.act_r_promote_min_accesses
            )
            eff_promote_thresh = (
                cfg.act_r_promote_threshold
                if cfg.act_r_promote_threshold is not None
                else pol.act_r_promote_threshold
            )
            eff_archive_thresh = (
                cfg.act_r_archive_threshold
                if cfg.act_r_archive_threshold is not None
                else pol.act_r_archive_threshold
            )
            eff_archive_min_days = (
                cfg.act_r_archive_min_age_days
                if cfg.act_r_archive_min_age_days is not None
                else pol.act_r_archive_min_age_days
            )

            act_res = ActRActivationEngine.compute_activation(
                ep,
                now_dt=now_dt,
                decay_d=pol.act_r_decay_d,
                threshold_tau=pol.act_r_threshold_tau,
                noise_s=pol.act_r_noise_s,
                importance_weight=pol.act_r_importance_weight,
            )

            # 1. ACT-R Auto-Promotion into Pinned Core Working Memory & Tier-2 Semantic Store
            if (
                not ep.metadata.get("act_r_promoted")
                and act_res.access_count >= eff_min_acc
                and act_res.total_activation >= eff_promote_thresh
            ):
                promo_patch = {
                    "pinned_cognitive": True,
                    "act_r_promoted": True,
                    "act_r_promoted_at": now_iso,
                    "act_r_activation": round(act_res.total_activation, 4),
                    "act_r_probability": round(act_res.retrieval_probability, 4),
                    "expires_at": None,
                }
                if is_in_memory:
                    ep.metadata.update(promo_patch)
                    ep.metadata.pop("expires_at", None)
                    ep.expires_at = None
                elif hasattr(self.episodic_store, "patch_episode_metadata"):
                    await getattr(self.episodic_store, "patch_episode_metadata")(
                        ctx, ep.episode_id, promo_patch
                    )

                bullet = " ".join(ep.content_text.strip().split())[:240]
                existing_blocks = await self.async_get_working_memory_blocks(
                    f"{ep.tenant_id}:{ep.app_name}", ep.user_id
                )
                existing_promo_blk = next(
                    (b for b in existing_blocks if b.label == "promoted_core_memories"),
                    None,
                )
                if not existing_promo_blk or bullet.lower() not in existing_promo_blk.value.lower():
                    await self.async_upsert_working_memory_block(
                        app_name=f"{ep.tenant_id}:{ep.app_name}",
                        user_id=ep.user_id,
                        label="promoted_core_memories",
                        value=f"- {bullet}",
                        mode="append",
                        max_chars=2500,
                        actor="act_r_auto_promoter",
                    )

                cog_set = ActRActivationEngine.normalize_cognitive_types(
                    ep.metadata.get("cognitive_types")
                )
                if UpperConceptType.GUARDRAIL.value in cog_set:
                    seed_cls = UpperConceptType.GUARDRAIL.value
                elif UpperConceptType.LESSON.value in cog_set:
                    seed_cls = UpperConceptType.LESSON.value
                elif UpperConceptType.PREFERENCE.value in cog_set or ep.namespace.startswith("user:"):
                    seed_cls = UpperConceptType.PREFERENCE.value
                elif UpperConceptType.GOAL.value in cog_set:
                    seed_cls = UpperConceptType.GOAL.value
                else:
                    seed_cls = UpperConceptType.CONCEPT.value

                # Strictly isolate promoted per-user episodic seeds in `user:{tenant_id}:{user_id}`
                # to prevent cross-user/cross-app leakage and guarantee complete GDPR `purge_user_lineage` deletion!
                target_ns = ctx.user_private_namespace
                canon_name = (ep.primary_abstraction or bullet[:64]).strip()[:80]
                if canon_name:
                    seed_vec = await self.embedder.embed(f"{canon_name}: {bullet}")
                    vid = GraphVertexUpsert.deterministic_id(
                        ctx.tenant_id, target_ns, seed_cls, canon_name
                    )
                    await self.semantic_store.upsert_semantic_seeds(
                        ctx,
                        [
                            GraphVertexUpsert(
                                vertex_id=vid,
                                tenant_id=ctx.tenant_id,
                                namespace=target_ns,
                                entity_class=seed_cls,
                                upper_class=seed_cls,
                                canonical_name=canon_name,
                                summary=bullet,
                                embedding=seed_vec,
                            )
                        ],
                    )

                await self._persist_revision(
                    MemoryRevisionRecord(
                        tenant_id=ep.tenant_id,
                        app_name=ep.app_name,
                        user_id=ep.user_id,
                        memory_id=ep.episode_id,
                        action="PROMOTE_ACT_R",
                        previous_content=ep.content_text,
                        new_content=bullet,
                        reason=(
                            f"Auto-promoted via ACT-R (access_count={act_res.access_count}, "
                            f"activation={act_res.total_activation:.3f} >= {eff_promote_thresh:.3f}, "
                            f"importance={act_res.importance_score:.2f})"
                        ),
                        actor="act_r_auto_promoter",
                    )
                )
                promoted_count += 1
                self.observability.inc("act_r_promotions")
                continue

            # 2. ACT-R Opt-In Cold Archival for Aged Low-Activation Non-Pinned Episodes
            if eff_archive_thresh is not None:
                cog_set = ActRActivationEngine.normalize_cognitive_types(
                    ep.metadata.get("cognitive_types")
                )
                is_immune = (
                    bool(ep.metadata.get("pinned_cognitive"))
                    or bool(ep.metadata.get("act_r_promoted"))
                    or bool(ep.metadata.get("extraction_pending"))
                    or ep.namespace.startswith("user:")
                    or bool(cog_set & immune_cog_types)
                )
                age_days = act_res.age_seconds / 86400.0
                if (
                    not is_immune
                    and age_days >= eff_archive_min_days
                    and act_res.total_activation < eff_archive_thresh
                ):
                    arch_patch = {
                        "reconciled_status": "ARCHIVED_ACT_R",
                        "archived_at": now_iso,
                        "act_r_archived_activation": round(act_res.total_activation, 4),
                    }
                    if is_in_memory:
                        ep.metadata.update(arch_patch)
                    elif hasattr(self.episodic_store, "patch_episode_metadata"):
                        await getattr(self.episodic_store, "patch_episode_metadata")(
                            ctx, ep.episode_id, arch_patch
                        )
                    if hasattr(self.episodic_store, "unlink_episodes_from_cues"):
                        await getattr(self.episodic_store, "unlink_episodes_from_cues")(
                            ctx, [ep.episode_id]
                        )
                    archived_sha = ep.metadata.get("content_sha256")
                    scope_hashes = self._recent_content_hashes.get(scope_key)
                    if scope_hashes is not None and archived_sha:
                        scope_hashes.discard(str(archived_sha))
                    await self.semantic_cache.bump_mutation_watermark(
                        ep.tenant_id, user_id=ep.user_id
                    )
                    await self._persist_revision(
                        MemoryRevisionRecord(
                            tenant_id=ep.tenant_id,
                            app_name=ep.app_name,
                            user_id=ep.user_id,
                            memory_id=ep.episode_id,
                            action="ARCHIVE_ACT_R",
                            previous_content=ep.content_text,
                            new_content=None,
                            reason=(
                                f"Cold-archived via ACT-R (age_days={age_days:.1f}, "
                                f"access_count={act_res.access_count}, "
                                f"activation={act_res.total_activation:.3f} < {eff_archive_thresh:.3f})"
                            ),
                            actor="act_r_cold_archiver",
                        )
                    )
                    archived_count += 1
                    self.observability.inc("act_r_archivals")

        return promoted_count, archived_count

    async def run_auto_dream_cycle(
        self,
        *,
        triggered_by: str = "manual",
        tenant_id: str | None = None,
        app_name: str | None = None,
        config: AutoDreamConfig | None = None,
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> AutoDreamReport:
        """
        Executes the full 7-Stage Auto-Dreaming Cognitive Consolidation Pipeline:
          1. Sleep-Time Deferred Ontology Extraction (& optional Atomic-Fact Distillation)
          2. Transactional Graph Outbox Relay Drain
          3. Ephemeral Chitchat & Expired TTL Memory Sweep
          4. Verbose Multi-Turn Session Compaction (`[AUTO_SESSION_SUMMARY]`)
          5. Procedural Dreaming: Implicit Playbook Synthesis from Recurring Tool Traces
          6. Ontology Dreaming: Bucket-2 Overflow Consensus Scan (Recommend or Auto-Promote)
          7. Semantic Dreaming: Layer-3 Relational Entity Dossier Synthesis & Re-Embedding
        """
        app_tenant_prefix: str | None = None
        clean_app: str | None = None
        if app_name:
            if ":" in app_name:
                app_tenant_prefix, clean_app = app_name.split(":", 1)
            else:
                clean_app = app_name
        if tenant_id and app_tenant_prefix and tenant_id != app_tenant_prefix:
            raise PermissionError(
                f"Conflicting tenant_id='{tenant_id}' and app_name='{app_name}'"
            )
        if app_tenant_prefix and not tenant_id:
            tenant_id = app_tenant_prefix

        principal = get_current_principal()
        if principal is not None:
            is_global = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN)
                and principal.tenant_id == "*"
            )
            if not is_global:
                if not (
                    principal.has_role(MemoryRole.ONTOLOGY_STEWARD)
                    or principal.has_role(MemoryRole.PLATFORM_ADMIN)
                    or principal.has_role(MemoryRole.AGENT)
                ):
                    raise PermissionError(
                        f"Forbidden: Auto-Dreaming requires AGENT, ONTOLOGY_STEWARD, or PLATFORM_ADMIN (caller '{principal.subject}')"
                    )
                if tenant_id and tenant_id != principal.tenant_id:
                    raise PermissionError(
                        f"Tenant isolation violation: principal '{principal.subject}' cannot trigger Auto-Dreaming for tenant '{tenant_id}'"
                    )
                tenant_id = principal.tenant_id
                if (
                    principal.allowed_apps is not None
                    and clean_app is not None
                    and clean_app not in principal.allowed_apps
                    and f"{tenant_id}:{clean_app}" not in principal.allowed_apps
                ):
                    raise PermissionError(
                        f"App scope violation: principal '{principal.subject}' cannot trigger Auto-Dreaming on app '{clean_app}'"
                    )

        cfg = config or self.background_tasks.dream_config
        t0 = time.perf_counter()

        # Stage 2 pre-drain + ACT-R cognitive promotion/archival (pins high-activation episodes before compaction!)
        outbox_flushed = await self.process_outbox_batch(batch_size=50)
        act_r_promoted, act_r_archived = await self._run_act_r_lifecycle_stage(
            cfg=cfg,
            tenant_filter=tenant_id,
            app_filter=clean_app,
        )
        maint = await self.run_memory_maintenance(
            min_episodes_to_compact=cfg.min_episodes_to_compact,
            min_overflow_confidence=cfg.min_overflow_confidence,
            tenant_filter=tenant_id,
            app_filter=clean_app,
        )
        outbox_flushed += await self.process_outbox_batch(batch_size=50)

        # Stage 5: Procedural Dreaming — Synthesize Playbooks from Recurring Multi-Step Tool Traces
        synthesized_pbs = 0
        if cfg.synthesize_playbooks_from_traces:
            synthesized_pbs = await self._synthesize_playbooks_from_recurring_traces(
                min_support=cfg.min_trace_support_for_playbook,
                tenant_filter=tenant_id,
                app_filter=clean_app,
            )

        # Stage 6: Ontology Dreaming — Scan Bucket-2 Overflow across registered apps
        auto_evolved_apps: list[str] = []
        overflow_recommendations: list[dict[str, Any]] = []
        registered_apps = await self.list_registered_apps(tenant_id=tenant_id)
        for app_row in registered_apps:
            t_id = str(app_row["tenant_id"])
            a_name = str(app_row["app_name"])
            if clean_app and a_name != clean_app:
                continue
            ov = await self.inspect_app_ontology_overflow(f"{t_id}:{a_name}")
            qualifying_classes = [
                c
                for c in ov.get("candidate_classes", [])
                if int(c.get("support_count", 0)) >= cfg.auto_evolve_min_support
                and not c.get("already_in_tbox")
            ]
            qualifying_rels = [
                r
                for r in ov.get("candidate_relations", [])
                if int(r.get("support_count", 0)) >= cfg.auto_evolve_min_support
                and float(r.get("max_confidence", 0.0)) >= cfg.auto_evolve_min_confidence
                and not r.get("already_in_tbox")
            ]
            if qualifying_classes or qualifying_rels:
                if cfg.auto_evolve_overflow:
                    await self.evolve_app_ontology_from_overflow(
                        f"{t_id}:{a_name}",
                        min_confidence_to_promote=cfg.auto_evolve_min_confidence,
                        min_support_count=cfg.auto_evolve_min_support,
                        registrar=registrar,
                    )
                    auto_evolved_apps.append(f"{t_id}:{a_name}")
                else:
                    overflow_recommendations.append(
                        {
                            "app_name": f"{t_id}:{a_name}",
                            "recommended_classes": [
                                c["proposed_class"] for c in qualifying_classes
                            ],
                            "recommended_relations": [
                                r["proposed_predicate"] for r in qualifying_rels
                            ],
                        }
                    )

        return AutoDreamReport(
            triggered_by=triggered_by,
            tenant_filter=tenant_id,
            app_filter=clean_app,
            sleep_time_extracted_batches=int(maint.get("sleep_time_extracted_batches", 0)),
            sleep_time_extracted_episodes=int(maint.get("sleep_time_extracted_episodes", 0)),
            outbox_flushed=outbox_flushed,
            pruned_ephemeral_episodes=int(maint.get("pruned_ephemeral_episodes", 0)),
            expired_ttl_episodes=int(maint.get("expired_memories", 0)),
            compacted_raw_episodes=int(maint.get("compacted_raw_episodes", 0)),
            summaries_created=int(maint.get("summaries_created", 0)),
            pruned_low_confidence_overflow_edges=int(
                maint.get("pruned_low_confidence_overflow_edges", 0)
            ),
            synthesized_playbooks=synthesized_pbs,
            auto_evolved_apps=auto_evolved_apps,
            overflow_recommendations=overflow_recommendations,
            synthesized_entity_dossiers=int(maint.get("synthesized_entity_dossiers", 0)),
            act_r_promoted_episodes=act_r_promoted,
            act_r_archived_episodes=act_r_archived,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
