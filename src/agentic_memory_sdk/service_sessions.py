from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
import time
import uuid
from typing import Any, Sequence

from ._adk_types import (
    Event,
    types,
)

from .act_r import ActRActivationEngine
from .adapters.session_stores import (
    StaleSessionRevisionError,
)
from .governance import (
    PIIScrubber,
)
from .models import (
    ActiveSessionTurn,
    EpisodicRecord,
    HydratedPromptResponse,
    IntentRouteDecision,
    IntentRouteSpec,
    ManagedSessionRecord,
    MemoryRevisionRecord,
    PlatformTenantContext,
    RetrievalStrategy,
    SemanticCacheEntry,
    WorkingMemoryBlock,
)
from ._service_mixin_host import _ServiceMixinHost
from .security import MemoryRole, get_current_principal

logger = logging.getLogger(__name__)


class SessionCacheAndMemoryCrudMixin(_ServiceMixinHost):
    """User memory CRUD/revisions, working blocks, multi-pod sessions, semantic cache, intent router, and prompt hydration."""

    # ========================================================================
    # COGNITIVE LIFECYCLE, MEMORY REVISIONS, MANUAL EDIT & WORKING BLOCKS
    # ========================================================================
    async def _fetch_user_episodes_for_reconciliation(
        self,
        ctx: PlatformTenantContext,
        limit: int = 250,
        *,
        include_archived: bool = False,
    ) -> list[EpisodicRecord]:
        if hasattr(self.seed_store, "episodes"):
            eps_list: list[EpisodicRecord] = getattr(self.seed_store, "episodes")
            return [
                ep
                for ep in eps_list
                if ep.tenant_id == ctx.tenant_id
                and ep.user_id == ctx.user_id
                and ep.app_name == ctx.app_name
                and (
                    include_archived
                    or ep.metadata.get("reconciled_status") != "ARCHIVED_ACT_R"
                )
            ][-limit:]
        if hasattr(self.seed_store, "list_user_episodes"):
            list_fn = getattr(self.seed_store, "list_user_episodes")
            try:
                return await list_fn(
                    ctx, limit=limit, include_archived=include_archived
                )
            except TypeError:
                raw_eps: list[EpisodicRecord] = await list_fn(ctx, limit=limit)
                if include_archived:
                    return raw_eps
                return [
                    ep
                    for ep in raw_eps
                    if ep.metadata.get("reconciled_status") != "ARCHIVED_ACT_R"
                ]
        return []

    async def _apply_reconciliation_to_target(
        self,
        ctx: PlatformTenantContext,
        target_episode_id: str,
        action: str,
        reason: str,
        new_content: str,
    ) -> None:
        status_val = "SUPERSEDED" if action == "UPDATE" else "RESOLVED"
        exp_iso = (
            datetime.now(timezone.utc)
            + timedelta(days=ctx.tbox.retention_policy.completed_goal_ttl_days)
        ).isoformat()
        prev_text: str | None = None
        if hasattr(self.seed_store, "episodes"):
            for ep in getattr(self.seed_store, "episodes"):
                if (
                    ep.episode_id == target_episode_id
                    and ep.tenant_id == ctx.tenant_id
                    and ep.app_name == ctx.app_name
                    and ep.user_id == ctx.user_id
                ):
                    prev_text = ep.content_text
                    ep.metadata["reconciled_status"] = status_val
                    if action == "RESOLVE":
                        ep.expires_at = exp_iso
                        ep.metadata["expires_at"] = exp_iso
                    break
        elif hasattr(self.seed_store, "_get_pool"):
            import json as _json

            pool = await getattr(self.seed_store, "_get_pool")()
            patch: dict[str, Any] = {"reconciled_status": status_val}
            if action == "RESOLVE":
                patch["expires_at"] = exp_iso
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", ctx.tenant_id)
                    await conn.execute("SELECT set_config('app.app_name', $1, true)", ctx.app_name)
                    await conn.execute("SELECT set_config('app.user_id', $1, true)", ctx.user_id)
                    row = await conn.fetchrow(
                        """
                        UPDATE episodic_memories
                        SET custom_metadata = COALESCE(custom_metadata, '{}'::jsonb) || $5::jsonb
                        WHERE tenant_id = $1
                          AND app_name = $2
                          AND user_id = $3
                          AND episode_id = $4::uuid
                        RETURNING content_text
                        """,
                        ctx.tenant_id,
                        ctx.app_name,
                        ctx.user_id,
                        target_episode_id,
                        _json.dumps(patch),
                    )
                if row:
                    prev_text = row["content_text"]
        elif hasattr(self.seed_store, "patch_episode_metadata"):
            patch_meta: dict[str, Any] = {"reconciled_status": status_val}
            if action == "RESOLVE":
                patch_meta["expires_at"] = exp_iso
            prev_text = await getattr(self.seed_store, "patch_episode_metadata")(
                ctx, target_episode_id, patch_meta
            )

        if action == "UPDATE" and hasattr(self.seed_store, "unlink_episodes_from_cues"):
            await getattr(self.seed_store, "unlink_episodes_from_cues")(ctx, [target_episode_id])

        await self._persist_revision(
            MemoryRevisionRecord(
                tenant_id=ctx.tenant_id,
                app_name=ctx.app_name,
                user_id=ctx.user_id,
                memory_id=target_episode_id,
                action="UPDATE" if action == "UPDATE" else "RESOLVE",
                previous_content=prev_text,
                new_content=new_content,
                reason=reason,
                actor="memory_reconciliation_engine",
            )
        )

    async def list_user_memories(
        self,
        app_name: str,
        user_id: str,
        *,
        include_expired: bool = False,
        include_archived: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Lists stored episodic memories (with live ACT-R activation telemetry) for inspection in the Console UI or API."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        pol = ctx.tbox.retention_policy
        eps = await self._fetch_user_episodes_for_reconciliation(
            ctx, limit=limit, include_archived=include_archived
        )
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        results: list[dict[str, Any]] = []
        for ep in eps:
            if ep.metadata.get("reconciled_status") == "ARCHIVED_ACT_R" and not include_archived:
                continue
            exp_ts = ep.expires_at or ep.metadata.get("expires_at")
            is_pinned = bool(
                ep.metadata.get("pinned_cognitive") or ep.metadata.get("act_r_promoted")
            )
            is_expired = bool(not is_pinned and exp_ts and str(exp_ts) <= now_iso)
            if is_expired and not include_expired:
                continue
            act_res = ActRActivationEngine.compute_activation(
                ep,
                now_dt=now_dt,
                decay_d=pol.act_r_decay_d,
                threshold_tau=pol.act_r_threshold_tau,
                noise_s=pol.act_r_noise_s,
                importance_weight=pol.act_r_importance_weight,
            )
            results.append(
                {
                    "episode_id": ep.episode_id,
                    "tenant_id": ep.tenant_id,
                    "app_name": ep.app_name,
                    "user_id": ep.user_id,
                    "session_id": ep.session_id,
                    "namespace": ep.namespace,
                    "author": ep.author,
                    "content_text": ep.content_text,
                    "primary_abstraction": ep.primary_abstraction
                    or ep.metadata.get("primary_abstraction", ""),
                    "cue_anchors": ep.cue_anchors or list(ep.metadata.get("cue_anchors") or []),
                    "created_at": ep.created_at.isoformat(),
                    "expires_at": exp_ts,
                    "access_count": act_res.access_count,
                    "last_accessed_at": ep.last_accessed_at or ep.metadata.get("last_accessed_at"),
                    "importance_score": act_res.importance_score,
                    "act_r_activation": round(act_res.total_activation, 4),
                    "act_r_probability": round(act_res.retrieval_probability, 4),
                    "metadata": ep.metadata,
                }
            )
        return results

    async def edit_user_memory(
        self,
        app_name: str,
        user_id: str,
        episode_id: str,
        new_content: str,
        *,
        actor: str = "operator",
        reason: str = "Manual edit via Console/API",
    ) -> dict[str, Any]:
        """
        Manually edits a stored memory across any configured `EpisodicStoreAdapter`,
        recomputes DLP-scrubbed `content_sha256`, `primary_abstraction`, `cue_anchors`,
        cognitive markers, and `importance_score`, refreshes `harmonic_cue_anchors`,
        and records an immutable `MANUAL_EDIT` `MemoryRevisionRecord`.
        """
        import json as _json
        from .governance import MemoryReconciliationEngine, SmartMemoryClassifier
        from .harmonic_distiller import HarmonicDistiller

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx_edit = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        clean_new = self._scrub_text(new_content)
        prev_text: str | None = None
        ep_author = "user"
        ep_namespace = ctx_edit.app_private_namespace
        ep_session_id = "default_session"
        existing_meta: dict[str, Any] = {}
        found = False

        def _compute_edit_derived_fields(
            author_val: str, namespace_val: str, base_meta: dict[str, Any]
        ) -> tuple[str, list[str], float, dict[str, Any], list[str]]:
            is_synth = bool(
                base_meta.get("is_parent_segment")
                or base_meta.get("is_atomic_fact")
                or base_meta.get("is_summary")
                or base_meta.get("is_rolling_summary")
            )
            is_eph = SmartMemoryClassifier.is_ephemeral_turn(clean_new)
            primary_abs = ""
            cue_list: list[str] = []
            cog_types: list[str] = []
            pinned = bool(base_meta.get("act_r_promoted"))
            if not is_eph:
                cog = SmartMemoryClassifier.classify_cognitive_markers(clean_new)
                cog_types = list(cog["cognitive_types"])
                pinned = bool(pinned or cog["pinned_cognitive"])
                primary_abs, cue_list = HarmonicDistiller.distill(clean_new)
            delete_keys: list[str] = ["reconciled_status", "archived_at"]
            patch: dict[str, Any] = {
                "manually_edited": True,
                "primary_abstraction": primary_abs,
                "cue_anchors": list(cue_list),
            }
            if is_eph:
                patch["ephemeral"] = True
            else:
                delete_keys.append("ephemeral")
            if cog_types:
                patch["cognitive_types"] = cog_types
            else:
                delete_keys.append("cognitive_types")
            if pinned:
                patch["pinned_cognitive"] = True
            else:
                delete_keys.append("pinned_cognitive")
            inferred_topics = list(
                dict.fromkeys(
                    [
                        *cog_types,
                        *([c.split()[0].lower() for c in cue_list if c.strip()]),
                    ]
                )
            )
            if inferred_topics:
                patch["topics"] = inferred_topics
            else:
                delete_keys.append("topics")

            if not is_synth and not is_eph:
                patch["content_sha256"] = self._compute_turn_content_sha256(
                    tenant_id, clean_app, user_id, author_val, clean_new
                )
            else:
                delete_keys.append("content_sha256")

            computed_exp = (
                None
                if pinned
                else MemoryReconciliationEngine.compute_default_expiration(
                    datetime.now(timezone.utc), cog_types, ctx_edit.tbox.retention_policy
                )
            )
            if computed_exp:
                patch["expires_at"] = computed_exp
            else:
                delete_keys.append("expires_at")

            cand_meta_for_imp = {
                k: v
                for k, v in {**base_meta, **patch}.items()
                if k not in delete_keys and k != "importance_score"
            }
            explicit_imp = ActRActivationEngine._resolve_explicit_importance(
                {k: v for k, v in base_meta.items() if k != "importance_score"}
            )
            new_imp = (
                explicit_imp
                if explicit_imp is not None
                else ActRActivationEngine.compute_intrinsic_importance(
                    content_text=clean_new,
                    author=author_val,
                    namespace=namespace_val,
                    metadata=cand_meta_for_imp,
                    primary_abstraction=primary_abs,
                )
            )
            patch["importance_score"] = new_imp
            return primary_abs, cue_list, new_imp, patch, delete_keys

        updated_ep_for_cues: EpisodicRecord | None = None

        if hasattr(self.seed_store, "episodes"):
            for ep in getattr(self.seed_store, "episodes"):
                if (
                    ep.episode_id == episode_id
                    and ep.tenant_id == tenant_id
                    and ep.app_name == clean_app
                    and ep.user_id == user_id
                ):
                    prev_text = ep.content_text
                    ep_author = ep.author or "user"
                    ep_namespace = ep.namespace
                    ep_session_id = ep.session_id
                    existing_meta = dict(ep.metadata or {})
                    embed_in = (
                        f"{ep_author}: {clean_new}"
                        if self._is_named_dialogue_author(ep_author)
                        else clean_new
                    )
                    new_vec = await self.embedder.embed(embed_in)
                    p_abs, c_list, new_imp, patch, del_keys = _compute_edit_derived_fields(
                        ep_author, ep_namespace, existing_meta
                    )
                    for dk in del_keys:
                        ep.metadata.pop(dk, None)
                    ep.metadata.update(patch)
                    ep.content_text = clean_new
                    ep.embedding = new_vec
                    ep.primary_abstraction = p_abs
                    ep.cue_anchors = list(c_list)
                    ep.importance_score = new_imp
                    ep.expires_at = str(patch["expires_at"]) if patch.get("expires_at") else None
                    updated_ep_for_cues = ep
                    found = True
                    break
        elif hasattr(self.seed_store, "_get_pool"):
            pool = await getattr(self.seed_store, "_get_pool")()
            # Pre-read author outside the FOR UPDATE transaction so external embedder latency never holds DB row locks
            pre_author: str | None = None
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                    await conn.execute("SELECT set_config('app.app_name', $1, true)", clean_app)
                    await conn.execute("SELECT set_config('app.user_id', $1, true)", user_id)
                    pre_row = await conn.fetchrow(
                        """
                        SELECT author
                        FROM episodic_memories
                        WHERE tenant_id = $1
                          AND app_name = $2
                          AND user_id = $3
                          AND episode_id = $4::uuid
                        """,
                        tenant_id,
                        clean_app,
                        user_id,
                        episode_id,
                    )
                    if pre_row:
                        pre_author = str(pre_row["author"] or "user")

            if pre_author is not None:
                pre_embed_in = (
                    f"{pre_author}: {clean_new}"
                    if self._is_named_dialogue_author(pre_author)
                    else clean_new
                )
                pre_vec = await self.embedder.embed(pre_embed_in)
                async with pool.acquire() as conn:
                    async with conn.transaction():
                        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                        await conn.execute("SELECT set_config('app.app_name', $1, true)", clean_app)
                        await conn.execute("SELECT set_config('app.user_id', $1, true)", user_id)
                        row = await conn.fetchrow(
                            """
                            SELECT content_text, author, namespace, session_id, custom_metadata
                            FROM episodic_memories
                            WHERE tenant_id = $1
                              AND app_name = $2
                              AND user_id = $3
                              AND episode_id = $4::uuid
                            FOR UPDATE
                            """,
                            tenant_id,
                            clean_app,
                            user_id,
                            episode_id,
                        )
                        if row:
                            prev_text = str(row["content_text"])
                            ep_author = str(row["author"] or "user")
                            ep_namespace = str(row["namespace"] or ctx_edit.app_private_namespace)
                            ep_session_id = str(row["session_id"] or "default_session")
                            raw_m = row["custom_metadata"]
                            existing_meta = (
                                _json.loads(raw_m) if isinstance(raw_m, str) else dict(raw_m or {})
                            )
                            new_vec = (
                                pre_vec
                                if ep_author == pre_author
                                else await self.embedder.embed(
                                    f"{ep_author}: {clean_new}"
                                    if self._is_named_dialogue_author(ep_author)
                                    else clean_new
                                )
                            )
                            p_abs, c_list, new_imp, patch, del_keys = _compute_edit_derived_fields(
                                ep_author, ep_namespace, existing_meta
                            )
                            merged_pg_meta = dict(existing_meta)
                            for dk in del_keys:
                                merged_pg_meta.pop(dk, None)
                            merged_pg_meta.update(patch)
                            has_act_r_cols = (
                                await getattr(self.seed_store, "_has_act_r_columns")(conn)
                                if hasattr(self.seed_store, "_has_act_r_columns")
                                else False
                            )
                            if has_act_r_cols:
                                await conn.execute(
                                    """
                                    UPDATE episodic_memories
                                    SET content_text = $5,
                                        embedding = $6::vector,
                                        custom_metadata = $7::jsonb,
                                        importance_score = $8,
                                        archived_at = NULL
                                    WHERE tenant_id = $1
                                      AND app_name = $2
                                      AND user_id = $3
                                      AND episode_id = $4::uuid
                                    """,
                                    tenant_id,
                                    clean_app,
                                    user_id,
                                    episode_id,
                                    clean_new,
                                    str(new_vec),
                                    _json.dumps(merged_pg_meta),
                                    float(new_imp),
                                )
                            else:
                                await conn.execute(
                                    """
                                    UPDATE episodic_memories
                                    SET content_text = $5,
                                        embedding = $6::vector,
                                        custom_metadata = $7::jsonb
                                    WHERE tenant_id = $1
                                      AND app_name = $2
                                      AND user_id = $3
                                      AND episode_id = $4::uuid
                                    """,
                                    tenant_id,
                                    clean_app,
                                    user_id,
                                    episode_id,
                                    clean_new,
                                    str(new_vec),
                                    _json.dumps(merged_pg_meta),
                                )
                            updated_ep_for_cues = EpisodicRecord(
                                episode_id=episode_id,
                                tenant_id=tenant_id,
                                app_name=clean_app,
                                user_id=user_id,
                                session_id=ep_session_id,
                                namespace=ep_namespace,
                                author=ep_author,
                                content_text=clean_new,
                                primary_abstraction=p_abs,
                                cue_anchors=list(c_list),
                                embedding=new_vec,
                                expires_at=(
                                    str(patch["expires_at"]) if patch.get("expires_at") else None
                                ),
                                importance_score=new_imp,
                                metadata=merged_pg_meta,
                            )
                            found = True
        elif hasattr(self.seed_store, "update_user_episode"):
            if hasattr(self.seed_store, "_get_redis") and hasattr(
                self.seed_store, "_k_episodes"
            ):
                r_cli = await getattr(self.seed_store, "_get_redis")()
                raw_ep = await r_cli.hget(
                    getattr(self.seed_store, "_k_episodes")(tenant_id), episode_id
                )
                if raw_ep:
                    parsed_ep = EpisodicRecord.model_validate_json(raw_ep)
                    if (
                        parsed_ep.tenant_id == tenant_id
                        and parsed_ep.app_name == clean_app
                        and parsed_ep.user_id == user_id
                    ):
                        ep_author = parsed_ep.author or "user"
                        ep_namespace = parsed_ep.namespace
                        ep_session_id = parsed_ep.session_id
                        existing_meta = dict(parsed_ep.metadata or {})
            elif hasattr(self.seed_store, "_get_client") and hasattr(
                self.seed_store, "episodic_index"
            ):
                os_cli = getattr(self.seed_store, "_get_client")()
                ep_idx = getattr(self.seed_store, "episodic_index")
                if await os_cli.exists(index=ep_idx, id=episode_id):
                    os_doc = await os_cli.get(index=ep_idx, id=episode_id)
                    os_src = os_doc.get("_source", {})
                    if (
                        os_src.get("tenant_id") == tenant_id
                        and os_src.get("app_name") == clean_app
                        and os_src.get("user_id") == user_id
                    ):
                        ep_author = str(os_src.get("author") or "user")
                        ep_namespace = str(
                            os_src.get("namespace") or ctx_edit.app_private_namespace
                        )
                        ep_session_id = str(
                            os_src.get("session_id") or "default_session"
                        )
                        existing_meta = dict(os_src.get("metadata") or {})
            else:
                prior_eps = await self._fetch_user_episodes_for_reconciliation(
                    ctx_edit, limit=500, include_archived=True
                )
                for p_ep in prior_eps:
                    if p_ep.episode_id == episode_id:
                        ep_author = p_ep.author or "user"
                        ep_namespace = p_ep.namespace
                        ep_session_id = p_ep.session_id
                        existing_meta = dict(p_ep.metadata or {})
                        break

            embed_in = (
                f"{ep_author}: {clean_new}"
                if self._is_named_dialogue_author(ep_author)
                else clean_new
            )
            new_vec = await self.embedder.embed(embed_in)
            p_abs, c_list, new_imp, patch, del_keys = _compute_edit_derived_fields(
                ep_author, ep_namespace, existing_meta
            )
            ext_patch = {**patch, "__delete_metadata_keys__": del_keys}
            prev_res = await getattr(self.seed_store, "update_user_episode")(
                ctx_edit,
                episode_id,
                clean_new,
                new_vec,
                ext_patch,
            )
            if prev_res is not None:
                prev_text = prev_res
                merged_ext_meta = {
                    k: v for k, v in {**existing_meta, **patch}.items() if k not in del_keys
                }
                updated_ep_for_cues = EpisodicRecord(
                    episode_id=episode_id,
                    tenant_id=tenant_id,
                    app_name=clean_app,
                    user_id=user_id,
                    session_id=ep_session_id,
                    namespace=ep_namespace,
                    author=ep_author,
                    content_text=clean_new,
                    primary_abstraction=p_abs,
                    cue_anchors=list(c_list),
                    embedding=new_vec,
                    importance_score=new_imp,
                    metadata=merged_ext_meta,
                )
                found = True

        if not found:
            raise ValueError(f"Episode '{episode_id}' not found for user '{user_id}'")

        if hasattr(self.seed_store, "unlink_episodes_from_cues"):
            await getattr(self.seed_store, "unlink_episodes_from_cues")(
                ctx_edit, [episode_id]
            )
        if updated_ep_for_cues is not None and updated_ep_for_cues.cue_anchors:
            await self._index_episode_cue_anchors(ctx_edit, [updated_ep_for_cues])

        rev = MemoryRevisionRecord(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            memory_id=episode_id,
            action="MANUAL_EDIT",
            previous_content=prev_text,
            new_content=clean_new,
            reason=reason,
            actor=actor,
        )
        await self._persist_revision(rev)
        self._recent_content_hashes.pop((tenant_id, clean_app, user_id), None)
        await self.semantic_cache.bump_mutation_watermark(
            tenant_id, user_id=user_id, app_name=clean_app
        )
        self.observability.inc("manual_edits")
        return {"status": "updated", "episode_id": episode_id, "revision": rev.model_dump()}

    async def delete_user_memory(
        self,
        app_name: str,
        user_id: str,
        episode_id: str,
        *,
        actor: str = "operator",
        reason: str = "Manual delete via Console/API",
    ) -> dict[str, Any]:
        """Deletes a single memory record and logs an immutable DELETE MemoryRevisionRecord."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        prev_text: str | None = None
        found = False
        if hasattr(self.seed_store, "episodes"):
            eps_list: list[EpisodicRecord] = getattr(self.seed_store, "episodes")
            kept: list[EpisodicRecord] = []
            for ep in eps_list:
                if (
                    ep.episode_id == episode_id
                    and ep.tenant_id == tenant_id
                    and ep.app_name == clean_app
                    and ep.user_id == user_id
                ):
                    prev_text = ep.content_text
                    found = True
                else:
                    kept.append(ep)
            setattr(self.seed_store, "episodes", kept)
        elif hasattr(self.seed_store, "_get_pool"):
            pool = await getattr(self.seed_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                    await conn.execute("SELECT set_config('app.app_name', $1, true)", clean_app)
                    await conn.execute("SELECT set_config('app.user_id', $1, true)", user_id)
                    row = await conn.fetchrow(
                        """
                        DELETE FROM episodic_memories
                        WHERE tenant_id = $1
                          AND app_name = $2
                          AND user_id = $3
                          AND episode_id = $4::uuid
                        RETURNING content_text
                        """,
                        tenant_id,
                        clean_app,
                        user_id,
                        episode_id,
                    )
                if row:
                    prev_text = row["content_text"]
                    found = True
        elif hasattr(self.seed_store, "delete_user_episode"):
            ctx_del = await self.registry.resolve_context(tenant_id, clean_app, user_id)
            prev_res = await getattr(self.seed_store, "delete_user_episode")(ctx_del, episode_id)
            if prev_res is not None:
                prev_text = prev_res
                found = True

        if not found:
            raise ValueError(f"Episode '{episode_id}' not found for user '{user_id}'")

        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        if hasattr(self.seed_store, "unlink_episodes_from_cues"):
            await getattr(self.seed_store, "unlink_episodes_from_cues")(ctx, [episode_id])

        rev = MemoryRevisionRecord(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            memory_id=episode_id,
            action="DELETE",
            previous_content=prev_text,
            reason=reason,
            actor=actor,
        )
        await self._persist_revision(rev)
        self._recent_content_hashes.pop((tenant_id, clean_app, user_id), None)
        await self.semantic_cache.bump_mutation_watermark(
            tenant_id, user_id=user_id, app_name=clean_app
        )
        self.observability.inc("manual_deletes")
        return {"status": "deleted", "episode_id": episode_id, "revision": rev.model_dump()}

    def get_memory_revisions(
        self,
        app_name: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[MemoryRevisionRecord]:
        """Returns immutable memory revision audit records (Vertex AI Memory Bank Revisions parity)."""
        tenant_filter: str | None = None
        app_filter: str | None = None
        if app_name:
            tenant_filter, app_filter = self._split_tenant_app(app_name)
        principal = get_current_principal()
        allowed_apps_set: set[str] | None = None
        if principal is not None:
            is_global_admin = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
            )
            if not is_global_admin:
                # Always scope unfiltered queries to the authenticated caller's tenant
                tenant_filter = principal.tenant_id
                if principal.allowed_apps is not None:
                    allowed_apps_set = {
                        a.split(":", 1)[-1] for a in principal.allowed_apps if a
                    }
                    if app_filter and app_filter not in allowed_apps_set:
                        raise PermissionError(
                            f"App scope violation: principal '{principal.subject}' not allowed on app '{app_filter}'"
                        )
                if principal.allowed_users is not None and user_id and user_id not in principal.allowed_users:
                    raise PermissionError(
                        f"User scope violation: principal '{principal.subject}' not allowed on user '{user_id}'"
                    )
        out: list[MemoryRevisionRecord] = []
        for rev in reversed(self.memory_revisions):
            if tenant_filter and rev.tenant_id != tenant_filter:
                continue
            if app_filter and rev.app_name != app_filter:
                continue
            if user_id and rev.user_id != user_id:
                continue
            if allowed_apps_set is not None and rev.app_name not in allowed_apps_set:
                continue
            if (
                principal is not None
                and principal.allowed_users is not None
                and rev.user_id not in principal.allowed_users
            ):
                continue
            out.append(rev)
            if len(out) >= limit:
                break
        return out

    def get_working_memory_blocks(
        self, app_name: str, user_id: str
    ) -> list[WorkingMemoryBlock]:
        """Returns all Letta-style self-editable Core Working Memory Blocks for this user/app."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return [
            blk
            for (t, a, u, _lbl), blk in self.working_memory_blocks.items()
            if t == tenant_id and a == clean_app and u == user_id
        ]

    def upsert_working_memory_block(
        self,
        *,
        app_name: str,
        user_id: str,
        label: str,
        value: str,
        mode: str = "replace",
        max_chars: int = 2000,
        actor: str = "agent",
    ) -> WorkingMemoryBlock:
        """
        Letta / MemGPT-style self-editing Core Working Memory Block (`replace` or `append`).
        Automatically PII-scrubs the block value and bounds it to `max_chars`.
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        clean_val = self._scrub_text(value)
        key = (tenant_id, clean_app, user_id, label)
        existing = self.working_memory_blocks.get(key)
        prev_val = existing.value if existing else None
        if existing and mode == "append":
            combined = f"{existing.value}\n{clean_val}".strip() if existing.value else clean_val
        else:
            combined = clean_val
        bounded = combined[:max_chars]
        blk = WorkingMemoryBlock(
            block_id=existing.block_id if existing else f"blk_{uuid.uuid4().hex[:10]}",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            label=label,
            value=bounded,
            max_chars=max_chars,
            updated_by=actor,
        )
        self.working_memory_blocks[key] = blk
        self.memory_revisions.append(
            MemoryRevisionRecord(
                tenant_id=tenant_id,
                app_name=clean_app,
                user_id=user_id,
                memory_id=f"block:{label}",
                action="UPDATE" if existing else "ADD",
                previous_content=prev_val,
                new_content=bounded,
                reason=f"Working memory block '{label}' ({mode})",
                actor=actor,
            )
        )
        if len(self.memory_revisions) > 2000:
            self.memory_revisions = self.memory_revisions[-2000:]
        self.observability.inc("working_blocks_updated")
        self.semantic_cache.bump_local_scope_watermark_sync(
            tenant_id, user_id=user_id, app_name=clean_app
        )
        return blk

    async def _ensure_pg_lifecycle_tables(self) -> None:
        """Idempotently ensures durable `memory_revisions` and `working_memory_blocks` tables exist on Postgres."""
        pg_store = self._pg_lifecycle_store()
        if self._pg_lifecycle_tables_ready or pg_store is None:
            return
        ddl_lock = getattr(self, "_pg_lifecycle_ddl_lock", None)
        if ddl_lock is None:
            ddl_lock = asyncio.Lock()
            setattr(self, "_pg_lifecycle_ddl_lock", ddl_lock)
        async with ddl_lock:
            if self._pg_lifecycle_tables_ready:
                return
            pool = await getattr(pg_store, "_get_pool")()
            from .adapters.postgres_pgvector import is_pg_privilege_or_readonly_error

            async with pool.acquire() as conn:
                both_exist = await conn.fetchval(
                    "SELECT (to_regclass('memory_revisions') IS NOT NULL "
                    "AND to_regclass('working_memory_blocks') IS NOT NULL)"
                )
                if not both_exist:
                    try:
                        await conn.execute(
                            """
                            CREATE TABLE IF NOT EXISTS memory_revisions (
                                revision_id      TEXT PRIMARY KEY,
                                tenant_id        TEXT NOT NULL,
                                app_name         TEXT NOT NULL,
                                user_id          TEXT NOT NULL,
                                memory_id        TEXT NOT NULL,
                                action           TEXT NOT NULL,
                                previous_content TEXT,
                                new_content      TEXT,
                                reason           TEXT NOT NULL DEFAULT '',
                                actor            TEXT NOT NULL DEFAULT 'memory_service',
                                timestamp_iso    TEXT NOT NULL
                            );
                            ALTER TABLE memory_revisions ENABLE ROW LEVEL SECURITY;
                            ALTER TABLE memory_revisions FORCE ROW LEVEL SECURITY;
                            DROP POLICY IF EXISTS memory_revisions_tenant_policy ON memory_revisions;
                            CREATE POLICY memory_revisions_tenant_policy ON memory_revisions
                                USING (tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*')
                                WITH CHECK (tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*');

                            CREATE TABLE IF NOT EXISTS working_memory_blocks (
                                tenant_id   TEXT NOT NULL,
                                app_name    TEXT NOT NULL,
                                user_id     TEXT NOT NULL,
                                label       TEXT NOT NULL,
                                block_id    TEXT NOT NULL,
                                value       TEXT NOT NULL DEFAULT '',
                                max_chars   INTEGER NOT NULL DEFAULT 2000,
                                updated_by  TEXT NOT NULL DEFAULT 'agent',
                                updated_at  TEXT NOT NULL,
                                PRIMARY KEY (tenant_id, app_name, user_id, label)
                            );
                            ALTER TABLE working_memory_blocks ENABLE ROW LEVEL SECURITY;
                            ALTER TABLE working_memory_blocks FORCE ROW LEVEL SECURITY;
                            DROP POLICY IF EXISTS working_blocks_tenant_policy ON working_memory_blocks;
                            CREATE POLICY working_blocks_tenant_policy ON working_memory_blocks
                                USING (tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*')
                                WITH CHECK (tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*');
                            """
                        )
                    except Exception as exc:
                        if is_pg_privilege_or_readonly_error(exc):
                            raise RuntimeError(
                                "PostgreSQL lifecycle tables ('memory_revisions', 'working_memory_blocks') "
                                "are missing and current DB role lacks DDL privileges. Run 'adk-memory migrate-db' first."
                            ) from exc
                        raise
            self._pg_lifecycle_tables_ready = True

    async def _persist_pg_revision_only(self, rev: MemoryRevisionRecord) -> None:
        pg_store = self._pg_lifecycle_store()
        if pg_store is None:
            return
        await self._ensure_pg_lifecycle_tables()
        pool = await getattr(pg_store, "_get_pool")()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", rev.tenant_id
                )
                await conn.execute(
                    """
                    INSERT INTO memory_revisions
                        (revision_id, tenant_id, app_name, user_id, memory_id, action,
                         previous_content, new_content, reason, actor, timestamp_iso)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    ON CONFLICT (revision_id) DO NOTHING
                    """,
                    rev.revision_id,
                    rev.tenant_id,
                    rev.app_name,
                    rev.user_id,
                    rev.memory_id,
                    rev.action,
                    rev.previous_content,
                    rev.new_content,
                    rev.reason,
                    rev.actor,
                    rev.timestamp,
                )

    async def _persist_revision(self, rev: MemoryRevisionRecord) -> None:
        """Appends a MemoryRevisionRecord in memory (bounded ring buffer) AND persists it to PostgreSQL when available."""
        self.memory_revisions.append(rev)
        if len(self.memory_revisions) > 2000:
            self.memory_revisions = self.memory_revisions[-2000:]
        await self._persist_pg_revision_only(rev)

    async def async_get_memory_revisions(
        self,
        app_name: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[MemoryRevisionRecord]:
        """Reads durable memory revisions from PostgreSQL when available, else in-memory."""
        pg_store = self._pg_lifecycle_store()
        if pg_store is not None:
            await self._ensure_pg_lifecycle_tables()
            tenant_filter: str | None = None
            app_filter: str | None = None
            if app_name:
                tenant_filter, app_filter = self._split_tenant_app(app_name)
            allowed_apps_list: list[str] | None = None
            allowed_users_list: list[str] | None = None
            principal = get_current_principal()
            if principal is not None:
                is_global_admin = (
                    principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
                )
                if not is_global_admin:
                    tenant_filter = principal.tenant_id
                    if principal.allowed_apps is not None:
                        allowed_apps_list = sorted(
                            {a.split(":", 1)[-1] for a in principal.allowed_apps if a}
                        )
                        if app_filter and app_filter not in allowed_apps_list:
                            raise PermissionError(
                                f"App scope violation: principal '{principal.subject}' not allowed on app '{app_filter}'"
                            )
                    if principal.allowed_users is not None:
                        allowed_users_list = sorted(set(principal.allowed_users))
                        if user_id and user_id not in allowed_users_list:
                            raise PermissionError(
                                f"User scope violation: principal '{principal.subject}' not allowed on user '{user_id}'"
                            )
            pool = await getattr(pg_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    rls_tenant = tenant_filter if tenant_filter else "*"
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_tenant
                    )
                    clauses: list[str] = []
                    params: list[Any] = []
                    if tenant_filter:
                        params.append(tenant_filter)
                        clauses.append(f"tenant_id = ${len(params)}")
                    if app_filter:
                        params.append(app_filter)
                        clauses.append(f"app_name = ${len(params)}")
                    elif allowed_apps_list is not None:
                        params.append(allowed_apps_list)
                        clauses.append(f"app_name = ANY(${len(params)}::text[])")
                    if user_id:
                        params.append(user_id)
                        clauses.append(f"user_id = ${len(params)}")
                    elif allowed_users_list is not None:
                        params.append(allowed_users_list)
                        clauses.append(f"user_id = ANY(${len(params)}::text[])")
                    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
                    params.append(limit)
                    rows = await conn.fetch(
                        f"""
                        SELECT revision_id, tenant_id, app_name, user_id, memory_id, action,
                               previous_content, new_content, reason, actor, timestamp_iso
                        FROM memory_revisions
                        {where_sql}
                        ORDER BY timestamp_iso DESC
                        LIMIT ${len(params)}
                        """,
                        *params,
                    )
            return [
                MemoryRevisionRecord(
                    revision_id=r["revision_id"],
                    tenant_id=r["tenant_id"],
                    app_name=r["app_name"],
                    user_id=r["user_id"],
                    memory_id=r["memory_id"],
                    action=r["action"],
                    previous_content=r["previous_content"],
                    new_content=r["new_content"],
                    reason=r["reason"],
                    actor=r["actor"],
                    timestamp=r["timestamp_iso"],
                )
                for r in rows
            ]
        return self.get_memory_revisions(app_name=app_name, user_id=user_id, limit=limit)

    async def async_get_working_memory_blocks(
        self, app_name: str, user_id: str
    ) -> list[WorkingMemoryBlock]:
        """Reads durable Working Memory Blocks from PostgreSQL when available, else in-memory."""
        pg_store = self._pg_lifecycle_store()
        if pg_store is not None:
            await self._ensure_pg_lifecycle_tables()
            tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
            pool = await getattr(pg_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    rows = await conn.fetch(
                        """
                        SELECT block_id, tenant_id, app_name, user_id, label, value,
                               max_chars, updated_by, updated_at
                        FROM working_memory_blocks
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                        ORDER BY label ASC
                        """,
                        tenant_id,
                        clean_app,
                        user_id,
                    )
            return [
                WorkingMemoryBlock(
                    block_id=r["block_id"],
                    tenant_id=r["tenant_id"],
                    app_name=r["app_name"],
                    user_id=r["user_id"],
                    label=r["label"],
                    value=r["value"],
                    max_chars=r["max_chars"],
                    updated_by=r["updated_by"],
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]
        return self.get_working_memory_blocks(app_name, user_id)

    async def async_upsert_working_memory_block(
        self,
        *,
        app_name: str,
        user_id: str,
        label: str,
        value: str,
        mode: str = "replace",
        max_chars: int = 2000,
        actor: str = "agent",
    ) -> WorkingMemoryBlock:
        """Persists a Letta-style Core Working Memory Block atomically in PostgreSQL (when available) and in memory."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        clean_val = self._scrub_text(value)
        blk_key = (tenant_id, clean_app, user_id, label)

        pg_store = self._pg_lifecycle_store()
        if pg_store is not None:
            await self._ensure_pg_lifecycle_tables()
            pool = await getattr(pg_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    db_row = await conn.fetchrow(
                        """
                        SELECT block_id, value
                        FROM working_memory_blocks
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND label = $4
                        FOR UPDATE
                        """,
                        tenant_id,
                        clean_app,
                        user_id,
                        label,
                    )
                    prev_val = str(db_row["value"]) if db_row is not None else None
                    ex_block_id = (
                        str(db_row["block_id"])
                        if db_row is not None
                        else f"blk_{uuid.uuid4().hex[:10]}"
                    )
                    if db_row is not None and mode == "append":
                        combined = (
                            f"{prev_val}\n{clean_val}".strip() if prev_val else clean_val
                        )
                    else:
                        combined = clean_val
                    bounded = combined[:max_chars]
                    blk = WorkingMemoryBlock(
                        block_id=ex_block_id,
                        tenant_id=tenant_id,
                        app_name=clean_app,
                        user_id=user_id,
                        label=label,
                        value=bounded,
                        max_chars=max_chars,
                        updated_by=actor,
                    )
                    rev = MemoryRevisionRecord(
                        tenant_id=tenant_id,
                        app_name=clean_app,
                        user_id=user_id,
                        memory_id=f"block:{label}",
                        action="UPDATE" if db_row is not None else "ADD",
                        previous_content=prev_val,
                        new_content=bounded,
                        reason=f"Working memory block '{label}' ({mode})",
                        actor=actor,
                    )
                    await conn.execute(
                        """
                        INSERT INTO working_memory_blocks
                            (tenant_id, app_name, user_id, label, block_id, value,
                             max_chars, updated_by, updated_at)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                        ON CONFLICT (tenant_id, app_name, user_id, label) DO UPDATE
                        SET value = EXCLUDED.value,
                            max_chars = EXCLUDED.max_chars,
                            updated_by = EXCLUDED.updated_by,
                            updated_at = EXCLUDED.updated_at
                        """,
                        blk.tenant_id,
                        blk.app_name,
                        blk.user_id,
                        blk.label,
                        blk.block_id,
                        blk.value,
                        blk.max_chars,
                        blk.updated_by,
                        blk.updated_at,
                    )
                    await conn.execute(
                        """
                        INSERT INTO memory_revisions
                            (revision_id, tenant_id, app_name, user_id, memory_id, action,
                             previous_content, new_content, reason, actor, timestamp_iso)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                        ON CONFLICT (revision_id) DO NOTHING
                        """,
                        rev.revision_id,
                        rev.tenant_id,
                        rev.app_name,
                        rev.user_id,
                        rev.memory_id,
                        rev.action,
                        rev.previous_content,
                        rev.new_content,
                        rev.reason,
                        rev.actor,
                        rev.timestamp,
                    )
        else:
            existing = self.working_memory_blocks.get(blk_key)
            prev_val = existing.value if existing else None
            if existing and mode == "append":
                combined = (
                    f"{existing.value}\n{clean_val}".strip()
                    if existing.value
                    else clean_val
                )
            else:
                combined = clean_val
            bounded = combined[:max_chars]
            blk = WorkingMemoryBlock(
                block_id=(
                    existing.block_id if existing else f"blk_{uuid.uuid4().hex[:10]}"
                ),
                tenant_id=tenant_id,
                app_name=clean_app,
                user_id=user_id,
                label=label,
                value=bounded,
                max_chars=max_chars,
                updated_by=actor,
            )
            rev = MemoryRevisionRecord(
                tenant_id=tenant_id,
                app_name=clean_app,
                user_id=user_id,
                memory_id=f"block:{label}",
                action="UPDATE" if existing else "ADD",
                previous_content=prev_val,
                new_content=bounded,
                reason=f"Working memory block '{label}' ({mode})",
                actor=actor,
            )

        self.working_memory_blocks[blk_key] = blk
        self.memory_revisions.append(rev)
        if len(self.memory_revisions) > 2000:
            self.memory_revisions = self.memory_revisions[-2000:]
        self.observability.inc("working_blocks_updated")
        await self.semantic_cache.bump_mutation_watermark(blk.tenant_id, user_id=user_id)
        return blk

    # ========================================================================
    # ACTIVE SESSION MANAGEMENT, COMPACTION, SEMANTIC CACHE, ROUTER & PROMPT HYDRATION
    # ========================================================================
    async def create_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: dict[str, Any] | None = None,
        session_id: str | None = None,
        ttl_seconds: int | None = None,
    ) -> ManagedSessionRecord:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        persisted_user_state = await self.session_store.get_user_state(
            tenant_id, clean_app, user_id
        )
        merged_state: dict[str, Any] = {
            f"user:{k}": v for k, v in persisted_user_state.items()
        }
        scrubbed_init_state: dict[str, Any] = (
            self._scrub_value(dict(state)) if state else {}
        )
        user_patch: dict[str, Any] = {}
        for k, v in scrubbed_init_state.items():
            merged_state[k] = v
            if k.startswith("user:"):
                user_patch[k[5:]] = v
        if user_patch:
            await self.session_store.upsert_user_state(
                tenant_id, clean_app, user_id, user_patch
            )
        now = time.time()
        rec = ManagedSessionRecord(
            session_id=session_id or f"sess_{uuid.uuid4().hex[:14]}",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            state=merged_state,
            events=[],
            created_at=now,
            last_update_time=now,
        )
        return await self.session_store.upsert_session(
            tenant_id, rec, ttl_seconds=ttl_seconds
        )

    async def upsert_managed_session_checkpoint(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        checkpoint_blob_b64: str,
        expected_revision: int | None = None,
        events: Sequence[ActiveSessionTurn] | None = None,
        rolling_summary: str | None = None,
        compacted_event_count: int | None = None,
        consolidated_event_count: int | None = None,
        state: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
    ) -> ManagedSessionRecord:
        """
        Atomically updates a LangGraph/agent session checkpoint using optimistic Compare-And-Swap
        (`expected_revision`). Raises `StaleSessionRevisionError` if another pod committed first.
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        existing = await self.session_store.get_session(
            tenant_id, clean_app, user_id, session_id
        )
        now = time.time()
        if existing is None:
            if expected_revision not in (None, 0):
                raise StaleSessionRevisionError(
                    session_id, int(expected_revision), None
                )
            rec = ManagedSessionRecord(
                session_id=session_id,
                tenant_id=tenant_id,
                app_name=clean_app,
                user_id=user_id,
                state=self._scrub_value(dict(state)) if state else {},
                events=[
                    t.model_copy(update={"text": self._scrub_text(t.text)})
                    for t in (events or [])
                ],
                rolling_summary=self._scrub_text(rolling_summary or ""),
                compacted_event_count=int(compacted_event_count or 0),
                consolidated_event_count=int(consolidated_event_count or 0),
                checkpoint_blob_b64=checkpoint_blob_b64,
                revision=0,
                created_at=now,
                last_update_time=now,
            )
            eff_expected = 0 if expected_revision == 0 else None
        else:
            rec = existing.model_copy(deep=True)
            rec.checkpoint_blob_b64 = checkpoint_blob_b64
            rec.last_update_time = now
            if state is not None:
                rec.state = self._scrub_value(dict(state))
            if events is not None:
                rec.events = [
                    t.model_copy(update={"text": self._scrub_text(t.text)})
                    for t in events
                ]
            if rolling_summary is not None:
                rec.rolling_summary = self._scrub_text(rolling_summary)
            if compacted_event_count is not None:
                rec.compacted_event_count = int(compacted_event_count)
            if consolidated_event_count is not None:
                rec.consolidated_event_count = int(consolidated_event_count)
            eff_expected = expected_revision

        return await self.session_store.upsert_session(
            tenant_id,
            rec,
            ttl_seconds=ttl_seconds,
            expected_revision=eff_expected,
        )

    async def get_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> ManagedSessionRecord | None:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return await self.session_store.get_session(
            tenant_id, clean_app, user_id, session_id
        )

    async def list_managed_sessions(
        self,
        *,
        app_name: str,
        user_id: str | None = None,
    ) -> list[ManagedSessionRecord]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        principal = get_current_principal()
        sessions = await self.session_store.list_sessions(
            tenant_id, clean_app, user_id=user_id
        )
        if principal is not None and principal.allowed_users is not None:
            sessions = [s for s in sessions if s.user_id in principal.allowed_users]
        return sessions

    async def get_managed_user_state(
        self, *, app_name: str, user_id: str
    ) -> dict[str, Any]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return await self.session_store.get_user_state(tenant_id, clean_app, user_id)

    async def upsert_managed_user_state(
        self, *, app_name: str, user_id: str, state_patch: dict[str, Any]
    ) -> dict[str, Any]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        scrubbed_patch: dict[str, Any] = self._scrub_value(dict(state_patch))
        return await self.session_store.upsert_user_state(
            tenant_id, clean_app, user_id, scrubbed_patch
        )

    @staticmethod
    def _build_rolling_window_summary(
        existing_summary: str,
        turns_to_compact: Sequence[ActiveSessionTurn],
        max_chars: int = 1200,
        *,
        scrubber_fn: Any = None,
    ) -> str:
        scrub = scrubber_fn if callable(scrubber_fn) else PIIScrubber.scrub
        lines: list[str] = []
        if existing_summary.strip():
            lines.append(existing_summary.strip())
        for t in turns_to_compact:
            clean_txt = " ".join(str(scrub(t.text)).split())
            if clean_txt:
                lines.append(f"{t.author}: {clean_txt[:220]}")
        joined = " | ".join(lines)
        if len(joined) > max_chars:
            joined = "..." + joined[-(max_chars - 3) :]
        return joined

    async def append_managed_session_turn(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        turn: ActiveSessionTurn,
        state_update: dict[str, Any] | None = None,
        max_verbatim_events: int = 12,
        max_window_tokens: int = 2400,
        auto_consolidate_every_n: int = 4,
        consolidate_in_background: bool = False,
        ttl_seconds: int | None = None,
        summarizer_llm_fn: Any = None,
        max_cas_retries: int = 128,
    ) -> ManagedSessionRecord:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        scope_lock_key = (tenant_id, clean_app, user_id, session_id)
        if len(self._session_write_locks) > 4096 and scope_lock_key not in self._session_write_locks:
            unlocked = [lk_key for lk_key, lk in self._session_write_locks.items() if not lk.locked()]
            for lk_key in unlocked[:2048]:
                self._session_write_locks.pop(lk_key, None)
        in_proc_lock = self._session_write_locks.setdefault(scope_lock_key, asyncio.Lock())

        clean_turn_delta: dict[str, Any] = (
            self._scrub_value(dict(turn.state_delta)) if turn.state_delta else {}
        )
        clean_state_upd: dict[str, Any] = (
            self._scrub_value(dict(state_update)) if state_update else {}
        )
        clean_turn = turn.model_copy(
            update={
                "text": self._scrub_text(turn.text),
                "state_delta": clean_turn_delta,
            }
        )
        combined_delta = {**clean_turn.state_delta, **clean_state_upd}
        user_patch: dict[str, Any] = {
            k[5:]: v
            for k, v in combined_delta.items()
            if not k.startswith("temp:") and k.startswith("user:")
        }

        saved: ManagedSessionRecord | None = None
        delta_turns_to_promote: list[ActiveSessionTurn] = []
        compacted_this_write = False

        async with in_proc_lock:
            for attempt in range(max(1, max_cas_retries)):
                rec = await self.session_store.get_session(
                    tenant_id, clean_app, user_id, session_id
                )
                if rec is None:
                    persisted_user_state = await self.session_store.get_user_state(
                        tenant_id, clean_app, user_id
                    )
                    now_init = time.time()
                    rec = ManagedSessionRecord(
                        session_id=session_id,
                        tenant_id=tenant_id,
                        app_name=clean_app,
                        user_id=user_id,
                        state={f"user:{k}": v for k, v in persisted_user_state.items()},
                        events=[],
                        revision=0,
                        created_at=now_init,
                        last_update_time=now_init,
                    )
                base_rev = rec.revision
                rec.events.append(clean_turn)
                rec.last_update_time = time.time()
                for k, v in combined_delta.items():
                    if not k.startswith("temp:"):
                        rec.state[k] = v

                compacted_this_write = False
                uncompacted = rec.events[rec.compacted_event_count :]
                est_window_tokens = sum(max(1, len(t.text) // 4) for t in uncompacted)
                if (
                    max_verbatim_events > 0
                    and len(uncompacted) > max_verbatim_events
                ) or (
                    max_window_tokens > 0
                    and est_window_tokens > max_window_tokens
                    and len(uncompacted) > 2
                ):
                    keep_count = max(2, min(max_verbatim_events, len(uncompacted) // 2))
                    cut_idx = len(rec.events) - keep_count
                    if cut_idx > rec.compacted_event_count:
                        newly_compacted = rec.events[rec.compacted_event_count : cut_idx]
                        if summarizer_llm_fn is not None:
                            prompt = (
                                "Update the concise factual rolling session summary with these turns:\n"
                                f"Existing summary: {rec.rolling_summary or '(none)'}\n"
                                + "\n".join(f"{t.author}: {t.text}" for t in newly_compacted)
                            )
                            rec.rolling_summary = self._scrub_text(
                                str(await summarizer_llm_fn(prompt)).strip()
                            )[:1500]
                        else:
                            rec.rolling_summary = self._build_rolling_window_summary(
                                rec.rolling_summary,
                                newly_compacted,
                                scrubber_fn=self._scrub_text,
                            )
                        rec.compacted_event_count = cut_idx
                        compacted_this_write = True

                delta_turns_to_promote = []
                unconsolidated = len(rec.events) - rec.consolidated_event_count
                if auto_consolidate_every_n > 0 and unconsolidated >= auto_consolidate_every_n:
                    delta_turns_to_promote = list(rec.events[rec.consolidated_event_count :])
                    rec.consolidated_event_count = len(rec.events)

                try:
                    saved = await self.session_store.upsert_session(
                        tenant_id,
                        rec,
                        ttl_seconds=ttl_seconds,
                        expected_revision=base_rev,
                    )
                    break
                except StaleSessionRevisionError:
                    self.observability.inc("session_cas_retries")
                    if attempt + 1 >= max_cas_retries:
                        raise
                    import random as _random

                    await asyncio.sleep(_random.uniform(0.001, min(0.04, 0.0015 * (attempt + 1))))

        assert saved is not None
        if user_patch:
            await self.session_store.upsert_user_state(
                tenant_id, clean_app, user_id, user_patch
            )
        if compacted_this_write:
            self.observability.inc("session_windows_compacted")

        # Promote claimed delta turns AFTER winning the CAS commit so concurrent retries never double-promote!
        if delta_turns_to_promote:
            adk_events = [
                Event(
                    author=dt.author,
                    content=types.Content(
                        role=dt.role or "user",
                        parts=[types.Part.from_text(text=dt.text)],
                    ),
                )
                for dt in delta_turns_to_promote
                if dt.text.strip()
            ]
            if adk_events:
                if consolidate_in_background:
                    await self.enqueue_events_to_memory(
                        app_name=f"{tenant_id}:{clean_app}",
                        user_id=user_id,
                        events=adk_events,
                        session_id=session_id,
                    )
                else:
                    await self.add_events_to_memory(
                        app_name=f"{tenant_id}:{clean_app}",
                        user_id=user_id,
                        events=adk_events,
                        session_id=session_id,
                    )
                self.observability.inc("session_auto_consolidations")

        return saved

    async def consolidate_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        background: bool = False,
        max_cas_retries: int = 64,
    ) -> dict[str, Any]:
        """Flushes any remaining unconsolidated session turns into 4-Tier Long-Term Memory using CAS watermark claiming."""
        import random as _random

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        scope_lock_key = (tenant_id, clean_app, user_id, session_id)
        if len(self._session_write_locks) > 4096 and scope_lock_key not in self._session_write_locks:
            unlocked = [lk_key for lk_key, lk in self._session_write_locks.items() if not lk.locked()]
            for lk_key in unlocked[:2048]:
                self._session_write_locks.pop(lk_key, None)
        in_proc_lock = self._session_write_locks.setdefault(scope_lock_key, asyncio.Lock())

        delta_turns: list[ActiveSessionTurn] = []
        claimed_watermark = 0
        async with in_proc_lock:
            for attempt in range(max(1, max_cas_retries)):
                rec = await self.session_store.get_session(
                    tenant_id, clean_app, user_id, session_id
                )
                if rec is None:
                    raise ValueError(f"Session '{session_id}' not found for user '{user_id}'")
                delta_turns = list(rec.events[rec.consolidated_event_count :])
                claimed_watermark = len(rec.events)
                if not delta_turns:
                    break
                base_rev = rec.revision
                rec.consolidated_event_count = claimed_watermark
                try:
                    await self.session_store.upsert_session(
                        tenant_id, rec, expected_revision=base_rev
                    )
                    break
                except StaleSessionRevisionError:
                    self.observability.inc("session_cas_retries")
                    if attempt + 1 >= max_cas_retries:
                        raise
                    await asyncio.sleep(_random.uniform(0.001, min(0.04, 0.0015 * (attempt + 1))))

        adk_events = [
            Event(
                author=dt.author,
                content=types.Content(
                    role=dt.role or "user",
                    parts=[types.Part.from_text(text=dt.text)],
                ),
            )
            for dt in delta_turns
            if dt.text.strip()
        ]
        task_id: str | None = None
        if adk_events:
            if background:
                bg_rec = await self.enqueue_events_to_memory(
                    app_name=f"{tenant_id}:{clean_app}",
                    user_id=user_id,
                    events=adk_events,
                    session_id=session_id,
                )
                task_id = bg_rec.task_id
            else:
                await self.add_events_to_memory(
                    app_name=f"{tenant_id}:{clean_app}",
                    user_id=user_id,
                    events=adk_events,
                    session_id=session_id,
                )
            self.observability.inc("session_auto_consolidations")
        return {
            "session_id": session_id,
            "promoted_events": len(adk_events),
            "consolidated_event_count": claimed_watermark,
            "background": background,
            "task_id": task_id,
        }

    async def delete_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        consolidate_before_delete: bool = True,
    ) -> bool:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        if consolidate_before_delete:
            existing = await self.session_store.get_session(
                tenant_id, clean_app, user_id, session_id
            )
            if existing is not None and len(existing.events) > existing.consolidated_event_count:
                await self.consolidate_managed_session(
                    app_name=f"{tenant_id}:{clean_app}",
                    user_id=user_id,
                    session_id=session_id,
                )
        return await self.session_store.delete_session(
            tenant_id, clean_app, user_id, session_id
        )

    async def register_intent_route(
        self,
        *,
        app_name: str,
        intent_name: str,
        utterances: list[str],
        target_handler: str,
        min_similarity: float = 0.72,
        metadata: dict[str, Any] | None = None,
    ) -> IntentRouteSpec:
        tenant_id, clean_app = self._split_tenant_app(app_name)
        spec = IntentRouteSpec(
            tenant_id=tenant_id,
            app_name=clean_app,
            intent_name=intent_name,
            utterances=utterances,
            target_handler=target_handler,
            min_similarity=min_similarity,
            metadata=dict(metadata or {}),
        )
        return await self.intent_router.register_route(spec)

    async def store_semantic_cache(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        response_text: str,
        referenced_entities: Sequence[str] = (),
        ttl_seconds: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SemanticCacheEntry:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return await self.semantic_cache.store(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            query=query,
            response_text=response_text,
            referenced_entities=referenced_entities,
            ttl_seconds=ttl_seconds,
            metadata=metadata,
        )

    async def lookup_semantic_cache(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        similarity_threshold: float | None = None,
    ) -> dict[str, Any]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        hit, sim, stale_evicted = await self.semantic_cache.lookup(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            query=query,
            similarity_threshold=similarity_threshold,
        )
        return {
            "hit": hit is not None,
            "similarity": sim,
            "stale_evicted": stale_evicted,
            "entry": hit.model_dump() if hit is not None else None,
        }

    async def invalidate_semantic_cache(
        self,
        *,
        app_name: str,
        user_id: str | None = None,
        entity_names: Sequence[str] = (),
    ) -> dict[str, Any]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        evicted = await self.semantic_cache.invalidate_scope(
            tenant_id,
            app_name=clean_app,
            user_id=user_id,
            entity_names=entity_names,
        )
        return {"status": "invalidated", "evicted_entries": evicted}

    async def classify_intent_and_cache(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        check_cache: bool = True,
        playbook_threshold: float = 0.65,
        cache_threshold: float | None = None,
    ) -> IntentRouteDecision:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        return await self.intent_router.classify(
            tenant_id=ctx.tenant_id,
            app_name=ctx.app_name,
            user_id=user_id,
            read_namespaces=ctx.read_namespaces,
            query=query,
            playbook_adapter=self.playbook_adapter,
            check_cache=check_cache,
            playbook_threshold=playbook_threshold,
            cache_threshold=cache_threshold,
        )

    async def hydrate_session_prompt(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        session_id: str | None = None,
        max_tokens: int = 2000,
        max_recent_turns: int = 8,
        base_system_prompt: str = "You are a helpful enterprise assistant grounded in verified memory.",
        check_semantic_cache: bool = True,
        retrieval_strategy: RetrievalStrategy | str = RetrievalStrategy.HARMONIC_RRF,
        topics: Sequence[str] | None = None,
        entities: Sequence[str] | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        recency_weight: float | None = None,
        decay_mode: str | None = None,
        record_rehearsal: bool | None = None,
    ) -> HydratedPromptResponse:
        """
        Single-Call Token-Budgeted Prompt Hydration (`/v1/memory/prompt`):
        Packs all 5 context layers under a deterministic `max_tokens` budget (~4 chars/token)
        and propagates an explicit `truncated` flag when budget limits are reached:
          1. Core Working Memory Blocks (`[WORKING_MEMORY_BLOCKS]`)
          2. Matched Procedural Playbooks (`[MATCHED_PROCEDURAL_PLAYBOOKS]`)
          3. Active Bi-Temporal Knowledge Graph & User-Global Preferences (`[COMPOSITE_MEMORY_CONTEXT]`)
          4. Dual-Fidelity + Recency-Weighted Episodic Context (`[RECALLED_EPISODES]`)
          5. Rolling Session Summary + Active Verbatim Session Window (`messages`)
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        route_dec = await self.classify_intent_and_cache(
            app_name=f"{tenant_id}:{clean_app}",
            user_id=user_id,
            query=query,
            check_cache=check_semantic_cache,
        )

        search_resp = await self.search_memory(
            app_name=f"{tenant_id}:{clean_app}",
            user_id=user_id,
            query=query,
            retrieval_strategy=retrieval_strategy,
            topics=topics,
            entities=entities,
            created_after=created_after,
            created_before=created_before,
            recency_weight=recency_weight,
            decay_mode=decay_mode,
            record_rehearsal=record_rehearsal,
        )

        session_rec: ManagedSessionRecord | None = None
        if session_id:
            session_rec = await self.session_store.get_session(
                tenant_id, clean_app, user_id, session_id
            )

        max_chars = max(256, max_tokens * 4)
        used_chars = len(base_system_prompt) + len(query)
        truncated = False
        layers_included: list[str] = []
        sys_sections: list[str] = [base_system_prompt.strip()]

        # Reserve ~35% of budget for active session conversation turns when a session exists
        ltm_char_budget = int(max_chars * 0.68) if session_rec and session_rec.events else max_chars

        ep_snippets: list[str] = []
        for m in search_resp.memories:
            author = getattr(m, "author", None) or "memory"
            txt = ""
            if getattr(m, "content", None) and getattr(m.content, "parts", None):
                txt = "\n".join(str(p.text) for p in (m.content.parts or []) if getattr(p, "text", None))
            if not txt.strip():
                continue
            if author == "working_memory_blocks":
                layer_name = "working_memory_blocks"
                block_txt = txt
            elif author == "platform_playbook_cache":
                layer_name = "procedural_playbooks"
                block_txt = txt
            elif author == "platform_knowledge_graph":
                layer_name = "bitemporal_knowledge_graph"
                block_txt = txt
            else:
                ep_snippets.append(f"- ({author}): {txt}")
                continue

            if used_chars + len(block_txt) + 2 <= ltm_char_budget:
                sys_sections.append(block_txt)
                used_chars += len(block_txt) + 2
                if layer_name not in layers_included:
                    layers_included.append(layer_name)
            else:
                rem = ltm_char_budget - used_chars
                if rem > 100:
                    sys_sections.append(block_txt[:rem] + "...[truncated]")
                    used_chars += rem
                    if layer_name not in layers_included:
                        layers_included.append(layer_name)
                truncated = True

        if ep_snippets:
            ep_block = "[RECALLED_EPISODES]\n" + "\n".join(ep_snippets)
            if used_chars + len(ep_block) + 2 <= ltm_char_budget:
                sys_sections.append(ep_block)
                used_chars += len(ep_block) + 2
                layers_included.append("episodic_memories")
            else:
                rem = ltm_char_budget - used_chars
                if rem > 80:
                    sys_sections.append(ep_block[:rem] + "...[truncated]")
                    used_chars += rem
                    layers_included.append("episodic_memories")
                truncated = True

        if session_rec and session_rec.rolling_summary.strip():
            sum_sec = f"[ACTIVE_SESSION_ROLLING_SUMMARY]\n{session_rec.rolling_summary.strip()}"
            if used_chars + len(sum_sec) + 2 <= max_chars:
                sys_sections.append(sum_sec)
                used_chars += len(sum_sec) + 2
                layers_included.append("rolling_session_summary")
            else:
                truncated = True

        messages: list[dict[str, str]] = []
        if session_rec and session_rec.events:
            active_turns = session_rec.events[session_rec.compacted_event_count :]
            if max_recent_turns > 0 and len(active_turns) > max_recent_turns:
                active_turns = active_turns[-max_recent_turns:]
                truncated = True
            kept_turn_msgs: list[dict[str, str]] = []
            # Walk newest-first so most recent verbatim turns always fit under budget
            for t in reversed(active_turns):
                role_norm = (
                    "assistant"
                    if t.author.lower() in ("agent", "assistant", "model", "ai")
                    or t.role.lower() in ("assistant", "model", "ai")
                    else "user"
                )
                if used_chars + len(t.text) <= max_chars:
                    kept_turn_msgs.append({"role": role_norm, "content": t.text})
                    used_chars += len(t.text)
                else:
                    truncated = True
                    break
            if kept_turn_msgs:
                kept_turn_msgs.reverse()
                messages.extend(kept_turn_msgs)
                layers_included.append("active_session_window")

        messages.append({"role": "user", "content": query})
        system_instruction = "\n\n".join(sys_sections)
        est_tokens = max(1, (len(system_instruction) + sum(len(m["content"]) for m in messages)) // 4)

        return HydratedPromptResponse(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            session_id=session_id,
            query=query,
            system_instruction=system_instruction,
            messages=messages,
            estimated_tokens=est_tokens,
            token_budget=max_tokens,
            truncated=truncated,
            layers_included=layers_included,
            cache_hit=route_dec.cache_hit,
            route_decision=route_dec,
        )
