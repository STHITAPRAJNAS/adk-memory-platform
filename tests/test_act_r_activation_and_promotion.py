"""
Adversarial Unit & Live Docker PostgreSQL 16 (`platform_app_user` `NOBYPASSRLS`) Tests
for Petrov (2006) Bounded-O(1) Hybrid ACT-R Base-Level Activation, Read/Write Rehearsal,
Intrinsic Cognitive Importance, and Auto-Dreaming Promotion & Cold Archival.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import socket
import uuid

from fastapi.testclient import TestClient
import pytest

from agentic_composite_memory import (
    ActRActivationEngine,
    AppMemoryManifest,
    AuthPrincipal,
    AutoDreamConfig,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    EpisodicRecord,
    Event,
    InMemoryUnifiedAdapter,
    LangGraphCompositeMemoryStore,
    MemoryRetentionPolicy,
    MemoryRole,
    PlatformOntologyRegistrar,
    PostgresPgVectorAdapter,
    RemoteCompositeMemoryService,
    RuleBasedMockExtractorAdapter,
    create_memory_platform_app,
    reset_current_principal,
    set_current_principal,
    types,
)


def _port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _make_event(text: str, author: str = "user") -> Event:
    return Event(
        author=author,
        content=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
    )


def test_petrov_2006_bounded_o1_approximation_and_spacing_effect() -> None:
    """
    Adversarial Mathematical Guarantees:
      1. Bounded O(1) Storage: After 200 rehearsals, `access_timestamps` retains strictly
         `k = 16` timestamps while `access_count == 201`, and Petrov's (2006) closed-form
         hybrid tail matches the exact 201-term power-law sum `ln(sum_{j=1..201} dt_j^-0.5)`
         within < 0.08 log-activation units (< 2.5% relative error).
      2. Cognitive Spacing Effect: 6 spaced presentations across 30 days yield strictly
         higher base-level activation `B_i` than 6 massed burst presentations 30 days ago,
         which in turn yield strictly higher `B_i` than 1 presentation 30 days ago.
      3. Intrinsic Importance Prior: Guardrail/Lesson memories receive higher `I_i` and
         higher total activation than ephemeral or unconfirmed hypothesis memories of
         identical age and presentation history.
    """
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    now_dt = t0 + timedelta(days=100)
    d = 0.5

    ep = EpisodicRecord(
        tenant_id="t1",
        app_name="ops",
        user_id="alice",
        session_id="s1",
        namespace="app:t1:ops",
        author="user",
        content_text="Primary payment failover cluster is us-west-2b.",
        created_at=t0,
    )
    ActRActivationEngine.initialize_episode_state(ep)

    all_epochs: list[float] = [t0.timestamp()]
    step_sec = (99.5 * 86400.0) / 200.0
    for i in range(1, 201):
        pres_dt = t0 + timedelta(seconds=i * step_sec)
        all_epochs.append(pres_dt.timestamp())
        ActRActivationEngine.record_episode_presentation_in_place(ep, accessed_at=pres_dt)

    assert ep.access_count == 201
    assert len(ep.metadata["access_timestamps"]) == ActRActivationEngine.MAX_RECENT_TIMESTAMPS == 16

    exact_sum = sum(
        math.pow(max(1.0, now_dt.timestamp() - ts), -d) for ts in all_epochs
    )
    exact_b = math.log(exact_sum)

    approx_res = ActRActivationEngine.compute_activation(
        ep, now_dt=now_dt, decay_d=d, importance_weight=0.0
    )
    assert approx_res.access_count == 201
    assert approx_res.stored_recent_count == 16
    assert abs(approx_res.base_level_b - exact_b) < 0.08

    # Also verify d -> 1.0 continuous logarithmic limit branch
    approx_d1 = ActRActivationEngine.compute_activation(
        ep, now_dt=now_dt, decay_d=1.0, importance_weight=0.0
    )
    exact_b_d1 = math.log(
        sum(math.pow(max(1.0, now_dt.timestamp() - ts), -1.0) for ts in all_epochs)
    )
    assert abs(approx_d1.base_level_b - exact_b_d1) < 0.15

    # Spacing effect test (all evaluated at day 30, 6 hours after last spaced access)
    eval_dt = t0 + timedelta(days=30, hours=6)
    ep_single = EpisodicRecord(
        tenant_id="t1",
        app_name="ops",
        user_id="alice",
        session_id="s1",
        namespace="app:t1:ops",
        author="user",
        content_text="Fact single",
        created_at=t0,
        access_count=1,
        metadata={"access_timestamps": [t0.timestamp()]},
    )
    ep_massed = EpisodicRecord(
        tenant_id="t1",
        app_name="ops",
        user_id="alice",
        session_id="s1",
        namespace="app:t1:ops",
        author="user",
        content_text="Fact massed",
        created_at=t0,
        access_count=6,
        metadata={
            "access_timestamps": [(t0 + timedelta(seconds=k * 10)).timestamp() for k in range(6)]
        },
    )
    ep_spaced = EpisodicRecord(
        tenant_id="t1",
        app_name="ops",
        user_id="alice",
        session_id="s1",
        namespace="app:t1:ops",
        author="user",
        content_text="Fact spaced",
        created_at=t0,
        access_count=6,
        metadata={
            "access_timestamps": [
                (t0 + timedelta(days=d_off)).timestamp() for d_off in (0, 6, 12, 18, 24, 30)
            ]
        },
    )
    b_single = ActRActivationEngine.compute_activation(ep_single, now_dt=eval_dt).total_activation
    b_massed = ActRActivationEngine.compute_activation(ep_massed, now_dt=eval_dt).total_activation
    b_spaced = ActRActivationEngine.compute_activation(ep_spaced, now_dt=eval_dt).total_activation
    assert b_spaced > b_massed > b_single

    # Intrinsic cognitive importance prior test
    imp_guardrail = ActRActivationEngine.compute_intrinsic_importance(
        content_text="Never deploy unreviewed migrations to production.",
        metadata={"cognitive_types": ["p:PolicyGuardrail"], "pinned_cognitive": True},
    )
    imp_hypothesis = ActRActivationEngine.compute_intrinsic_importance(
        content_text="Maybe cache latency spiked due to DNS.",
        metadata={"cognitive_types": ["p:WorkingHypothesis"]},
    )
    imp_ephemeral = ActRActivationEngine.compute_intrinsic_importance(
        content_text="Thanks!",
        metadata={"ephemeral": True},
    )
    assert imp_guardrail >= 0.85
    assert imp_guardrail > 0.50 > imp_hypothesis > imp_ephemeral

    # Boolean, NaN, Inf, `importance: None` masking, and future-timestamp historical eval guards
    assert ActRActivationEngine._to_utc_epoch(True, 42.0) == 42.0
    assert ActRActivationEngine.compute_intrinsic_importance(
        content_text="Test explicit score fallback",
        metadata={"importance": None, "importance_score": 0.91, "access_count": True},
    ) == 0.91

    ep_nan_meta = EpisodicRecord(
        tenant_id="t1",
        app_name="ops",
        user_id="alice",
        session_id="s1",
        namespace="app:t1:ops",
        author="user",
        content_text="Resilient against malformed metadata",
        created_at=t0,
        metadata={
            "access_count": float("nan"),
            "importance": None,
            "importance_score": 0.88,
            "access_timestamps": [True, float("nan"), t0.timestamp(), (t0 + timedelta(days=50)).timestamp()],
        },
    )
    # Historical evaluation at day 10 ignores the day-50 future presentation (no 1-second clamp boost!)
    hist_res = ActRActivationEngine.compute_activation(
        ep_nan_meta, now_dt=t0 + timedelta(days=10)
    )
    assert hist_res.access_count == 1
    assert hist_res.importance_score == 0.88
    assert hist_res.base_level_b < -6.0

    for bad_val in (float("nan"), float("inf"), -0.5, True):
        with pytest.raises(ValueError):
            ActRActivationEngine.compute_activation(ep_single, decay_d=bad_val)  # type: ignore[arg-type]
    for bad_tau in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ActRActivationEngine.compute_activation(ep_single, threshold_tau=bad_tau)


@pytest.mark.asyncio
async def test_act_r_rehearsal_outranks_unrehearsed_distractor_and_auto_promotes() -> None:
    """
    Verifies end-to-end:
      1. A 90-day-old high-value operational fact rehearsed 5 times across sessions outranks
         a 2-day-old never-rehearsed distractor of equal raw semantic similarity under
         `decay_mode='act_r'`, whereas creation-only `decay_mode='exponential'` buries the
         90-day-old memory below the 2-day-old distractor!
      2. Re-ingesting a duplicate fact records a zero-LLM write-rehearsal (`access_count += 1`)
         without creating a duplicate episode.
      3. `run_auto_dream_cycle` promotes the rehearsed high-activation memory into:
           - `pinned_cognitive = True` & `act_r_promoted = True` (protecting it from session compaction!)
           - Tier-3 `WorkingMemoryBlock(label='promoted_core_memories')`
           - Tier-2 `SemanticStoreAdapter` concept seed
           - Immutable `MemoryRevisionRecord(action='PROMOTE_ACT_R')`
         while cold-archiving an aged 60-day low-activation distractor (`ARCHIVE_ACT_R`) and
         sparing pinned guardrails!
    """
    class _ConstantEmbedder:
        async def embed(self, _text: str) -> list[float]:
            return [0.25] * 32

    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        playbook_adapter=store,
        embedding_adapter=_ConstantEmbedder(),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="sre_agent",
            retention_policy=MemoryRetentionPolicy(
                decay_model="act_r",
                decay_half_life_days=14.0,
                recency_boost_weight=0.45,
                act_r_promote_min_accesses=4,
                act_r_promote_threshold=-4.5,
                act_r_archive_threshold=-7.0,
                act_r_archive_min_age_days=30.0,
            ),
        )
    )

    now_dt = datetime.now(timezone.utc)
    ctx = await store.resolve_context("t1", "sre_agent", "u_ops")

    # 1. Insert 3 memories with identical embeddings so ranking depends purely on temporal activation:
    #    - ep_veteran: 90 days old, rehearsed across weeks including 20 minutes ago
    #    - ep_recent_noise: 2 days old, never rehearsed (n = 1)
    #    - ep_stale_cold: 65 days old, low importance (0.25), never rehearsed (n = 1) -> should cold-archive
    #    - ep_old_guardrail: 75 days old, guardrail, never rehearsed -> immune from cold archival!
    ep_veteran = EpisodicRecord(
        tenant_id="t1",
        app_name="sre_agent",
        user_id="u_ops",
        session_id="sess_compact",
        namespace=ctx.app_private_namespace,
        author="user",
        content_text="Runbook: failover database replica is pg-dr-west-02 on port 5432.",
        primary_abstraction="Failover database replica pg-dr-west-02",
        embedding=[0.25] * 32,
        created_at=now_dt - timedelta(days=90),
        access_count=5,
        importance_score=0.75,
        metadata={
            "access_count": 5,
            "importance_score": 0.75,
            "access_timestamps": [
                (now_dt - timedelta(days=90)).timestamp(),
                (now_dt - timedelta(days=45)).timestamp(),
                (now_dt - timedelta(days=14)).timestamp(),
                (now_dt - timedelta(days=2)).timestamp(),
                (now_dt - timedelta(minutes=20)).timestamp(),
            ],
        },
    )
    ep_recent_noise = EpisodicRecord(
        tenant_id="t1",
        app_name="sre_agent",
        user_id="u_ops",
        session_id="sess_compact",
        namespace=ctx.app_private_namespace,
        author="user",
        content_text="Temporary staging scratch note about log formatting.",
        primary_abstraction="Temporary staging scratch note",
        embedding=[0.25] * 32,
        created_at=now_dt - timedelta(days=2),
        access_count=1,
        importance_score=0.45,
        metadata={
            "access_count": 1,
            "importance_score": 0.45,
            "access_timestamps": [(now_dt - timedelta(days=2)).timestamp()],
        },
    )
    ep_stale_cold = EpisodicRecord(
        tenant_id="t1",
        app_name="sre_agent",
        user_id="u_ops",
        session_id="sess_old",
        namespace=ctx.app_private_namespace,
        author="user",
        content_text="Old one-off debug ping from two months ago.",
        primary_abstraction="Old debug ping",
        embedding=[(-0.25 if i % 2 == 0 else 0.25) for i in range(32)],
        created_at=now_dt - timedelta(days=65),
        access_count=1,
        importance_score=0.25,
        metadata={
            "access_count": 1,
            "importance_score": 0.25,
            "access_timestamps": [(now_dt - timedelta(days=65)).timestamp()],
        },
    )
    ep_old_guardrail = EpisodicRecord(
        tenant_id="t1",
        app_name="sre_agent",
        user_id="u_ops",
        session_id="sess_policy",
        namespace=ctx.app_private_namespace,
        author="user",
        content_text="Guardrail: never truncate audit ledger tables in production.",
        primary_abstraction="Never truncate audit ledger tables",
        embedding=[0.25] * 32,
        created_at=now_dt - timedelta(days=75),
        access_count=1,
        importance_score=0.90,
        metadata={
            "pinned_cognitive": True,
            "cognitive_types": ["p:PolicyGuardrail"],
            "access_count": 1,
            "importance_score": 0.90,
            "access_timestamps": [(now_dt - timedelta(days=75)).timestamp()],
        },
    )
    await store.commit_episodes_and_outbox(
        ctx, [ep_recent_noise, ep_veteran, ep_stale_cold, ep_old_guardrail], [], None
    )

    # Add 3 routine turns (with matching `[0.25]*32` vectors, 3 days old) in `sess_compact`
    # so the top-6 window contains `ep_veteran`, `ep_old_guardrail`, `ep_recent_noise`, and the
    # 3 routine turns, while `ep_stale_cold` (orthogonal vector `sim = 0.0`, 65 days old) sits at
    # rank #7 outside top-6 recall and remains genuinely un-recalled!
    for idx in range(3):
        await store.commit_episodes_and_outbox(
            ctx,
            [
                EpisodicRecord(
                    tenant_id="t1",
                    app_name="sre_agent",
                    user_id="u_ops",
                    session_id="sess_compact",
                    namespace=ctx.app_private_namespace,
                    author="user",
                    content_text=f"Routine health check turn {idx} ok.",
                    embedding=[0.25] * 32,
                    created_at=now_dt - timedelta(days=3),
                )
            ],
            [],
            None,
        )

    # Under exponential creation-age decay (without rehearsals), 2-day-old noise beats 90-day-old veteran
    exp_resp = await service.search_memory(
        app_name="t1:sre_agent",
        user_id="u_ops",
        query="operational cluster topology",
        query_mode="primary_only",
        decay_mode="exponential",
        recency_weight=0.45,
        record_rehearsal=False,
    )
    exp_ep_texts = [
        m.content.parts[0].text
        for m in exp_resp.memories
        if m.author not in ("working_memory_blocks", "platform_playbook_cache", "platform_knowledge_graph")
    ]
    assert exp_ep_texts.index(ep_recent_noise.content_text) < exp_ep_texts.index(
        ep_veteran.content_text
    )

    # Under ACT-R (`decay_mode='act_r'` or `auto` via manifest), 90-day rehearsed veteran outranks 2-day noise
    # AND read rehearsal increments `ep_veteran.access_count` from 5 -> 6!
    act_resp = await service.search_memory(
        app_name="t1:sre_agent",
        user_id="u_ops",
        query="operational cluster topology",
        query_mode="primary_only",
        decay_mode="auto",
        record_rehearsal=True,
    )
    act_ep_texts = [
        m.content.parts[0].text
        for m in act_resp.memories
        if m.author not in ("working_memory_blocks", "platform_playbook_cache", "platform_knowledge_graph")
    ]
    assert act_ep_texts.index(ep_veteran.content_text) < act_ep_texts.index(
        ep_recent_noise.content_text
    )
    assert ep_veteran.access_count == 6

    # Duplicate turn ingestion records write-rehearsal (6 -> 7) without adding a duplicate episode
    before_count = len(store.episodes)
    await service.add_events_to_memory(
        app_name="t1:sre_agent",
        user_id="u_ops",
        session_id="sess_dup",
        events=[_make_event(ep_veteran.content_text)],
    )
    assert len(store.episodes) == before_count
    assert ep_veteran.access_count == 7

    dream_report = await service.run_auto_dream_cycle(
        tenant_id="t1",
        app_name="sre_agent",
        config=AutoDreamConfig(
            min_episodes_to_compact=4,
            enable_act_r_lifecycle=True,
        ),
    )
    assert dream_report.act_r_promoted_episodes == 1
    assert dream_report.act_r_archived_episodes == 1
    assert dream_report.compacted_raw_episodes == 4  # 3 routine turns + ep_recent_noise compacted; ep_veteran preserved!

    # Verify `ep_veteran` survived compaction, is pinned, and was promoted into WorkingMemoryBlock + SemanticStore
    remaining_ids = {e.episode_id for e in store.episodes}
    assert ep_veteran.episode_id in remaining_ids
    assert ep_veteran.metadata.get("act_r_promoted") is True
    assert ep_veteran.metadata.get("pinned_cognitive") is True

    blocks = await service.async_get_working_memory_blocks("t1:sre_agent", "u_ops")
    promo_blk = next((b for b in blocks if b.label == "promoted_core_memories"), None)
    assert promo_blk is not None
    assert "pg-dr-west-02" in promo_blk.value

    # P0-1 Verification: Promoted episodic seed lives strictly in `user:t1:u_ops` (never `ctx.write_namespace`),
    # so `u_bob` in the same app CANNOT read `u_ops`'s promoted memory!
    user_seeds = await store.list_namespace_seeds(ctx, ctx.user_private_namespace)
    assert any("pg-dr-west-02" in s.summary for s in user_seeds)
    shared_app_seeds = await store.list_namespace_seeds(ctx, ctx.write_namespace)
    assert not any("pg-dr-west-02" in s.summary for s in shared_app_seeds)

    ctx_bob = await store.resolve_context("t1", "sre_agent", "u_bob")
    bob_seed_hits = await store.hybrid_seed_search(
        ctx_bob, "pg-dr-west-02", [0.25] * 32, limit=10
    )
    assert not any("pg-dr-west-02" in s.summary for s in bob_seed_hits)

    # Verify `ep_stale_cold` was cold-archived and excluded from default `list_user_memories` & search,
    # while `ep_old_guardrail` remained completely immune!
    visible_items = await service.list_user_memories("t1:sre_agent", "u_ops")
    visible_ids = {it["episode_id"] for it in visible_items}
    assert ep_stale_cold.episode_id not in visible_ids
    assert ep_old_guardrail.episode_id in visible_ids

    all_items = await service.list_user_memories(
        "t1:sre_agent", "u_ops", include_archived=True
    )
    assert ep_stale_cold.episode_id in {it["episode_id"] for it in all_items}

    revs = await service.async_get_memory_revisions("t1:sre_agent", "u_ops")
    rev_actions = {r.action for r in revs}
    assert "PROMOTE_ACT_R" in rev_actions
    assert "ARCHIVE_ACT_R" in rev_actions

    # P2-3 Verification: Re-ingesting a previously cold-archived fact creates a fresh active episode!
    await service.add_events_to_memory(
        app_name="t1:sre_agent",
        user_id="u_ops",
        session_id="sess_reingest",
        events=[_make_event(ep_stale_cold.content_text)],
    )
    visible_after_reingest = await service.list_user_memories("t1:sre_agent", "u_ops")
    assert any(
        it["content_text"] == ep_stale_cold.content_text
        and it["episode_id"] != ep_stale_cold.episode_id
        for it in visible_after_reingest
    )

    # GDPR Right-to-be-Forgotten Verification: `purge_user_lineage` erases promoted `user:t1:u_ops` seeds,
    # `promoted_core_memories` working blocks, and PII revisions completely!
    await service.purge_user_lineage("t1:sre_agent", "u_ops")
    assert await store.list_namespace_seeds(ctx, ctx.user_private_namespace) == []
    assert await service.async_get_working_memory_blocks("t1:sre_agent", "u_ops") == []
    assert await service.async_get_memory_revisions("t1:sre_agent", "u_ops") == []


@pytest.mark.asyncio
async def test_cognitive_taxonomy_archived_parent_hydration_rbac_and_langgraph_parity() -> None:
    """
    Adversarial Regression Suite for Multi-Model Review Findings:
      1. End-to-end `SmartMemoryClassifier` ingestion (`hypothesis`, `guardrail`, `lesson`)
         assigns canonical Layer-0 `cognitive_types`, `14d` hypothesis `expires_at`, and accurate
         ACT-R `importance_score` without manually injecting metadata.
      2. Archived `[TOPICAL_EPISODE]` parent segment (`ARCHIVED_ACT_R`) never collapses or drops
         an active child turn when `hydrate_parent_segments=True`.
      3. Scoped `AuthPrincipal` (`allowed_apps=['app_a']`, `allowed_users=['alice']`) cannot
         trigger Auto-Dreaming on `app_b` or mutate `app_b`/`bob` episodes during tenant dream sweeps,
         and `patch_episode_metadata` blocks cross-app mutations.
      4. `LangGraphCompositeMemoryStore.asearch` forwards `decay_mode='act_r'` and `record_rehearsal`.
    """
    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        playbook_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )

    await service.add_events_to_memory(
        app_name="t1:app_a",
        user_id="alice",
        session_id="s_tax",
        events=[
            _make_event("Working hypothesis: DNS cache TTL caused the spike."),
            _make_event("Guardrail: never execute unreviewed DROP TABLE in prod."),
            _make_event("Lesson learned: always pin asyncpg minor versions."),
        ],
    )
    alice_items = await service.list_user_memories("t1:app_a", "alice")
    by_text = {it["content_text"]: it for it in alice_items}
    hyp_it = by_text["Working hypothesis: DNS cache TTL caused the spike."]
    grd_it = by_text["Guardrail: never execute unreviewed DROP TABLE in prod."]
    les_it = by_text["Lesson learned: always pin asyncpg minor versions."]

    assert hyp_it["expires_at"] is not None
    assert hyp_it["importance_score"] < 0.50
    assert "p:PolicyGuardrail" in grd_it["metadata"]["cognitive_types"]
    assert grd_it["importance_score"] >= 0.85
    assert "p:EpisodicLesson" in les_it["metadata"]["cognitive_types"]
    assert les_it["importance_score"] >= 0.80

    # Archived parent segment must NOT collapse active child during `hydrate_parent_segments=True`
    ctx_a = await store.resolve_context("t1", "app_a", "alice")
    parent_id = str(uuid.uuid4())
    child_vec = await service.embedder.embed("Active child fact: Redis sentinel port is 26379.")
    archived_parent = EpisodicRecord(
        episode_id=parent_id,
        tenant_id="t1",
        app_name="app_a",
        user_id="alice",
        session_id="s_seg",
        namespace=ctx_a.app_private_namespace,
        author="segment_summary",
        content_text="[TOPICAL_EPISODE: Redis sentinel]\nOld archived parent segment",
        embedding=child_vec,
        metadata={
            "is_parent_segment": True,
            "reconciled_status": "ARCHIVED_ACT_R",
            "archived_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    active_child = EpisodicRecord(
        tenant_id="t1",
        app_name="app_a",
        user_id="alice",
        session_id="s_seg",
        namespace=ctx_a.app_private_namespace,
        author="user",
        content_text="Active child fact: Redis sentinel port is 26379.",
        embedding=child_vec,
        metadata={"parent_segment_id": parent_id},
    )
    archived_parent.metadata["child_episode_ids"] = [active_child.episode_id]
    await store.commit_episodes_and_outbox(ctx_a, [archived_parent, active_child], [], None)

    seg_resp = await service.search_memory(
        app_name="t1:app_a",
        user_id="alice",
        query="Redis sentinel port 26379",
        hydrate_parent_segments=True,
        record_rehearsal=False,
    )
    seg_texts = [m.content.parts[0].text for m in seg_resp.memories]
    assert any("26379" in t for t in seg_texts)

    # Cross-app `patch_episode_metadata` isolation check (`app_b` cannot patch `app_a`'s episode!)
    ctx_b_alice = await store.resolve_context("t1", "app_b", "alice")
    assert (
        await store.patch_episode_metadata(
            ctx_b_alice, active_child.episode_id, {"reconciled_status": "ARCHIVED_ACT_R"}
        )
        is None
    )

    # RBAC `allowed_apps` & `allowed_users` check in `run_auto_dream_cycle`
    bob_ep = EpisodicRecord(
        tenant_id="t1",
        app_name="app_b",
        user_id="bob",
        session_id="s_bob",
        namespace="app:t1:app_b",
        author="user",
        content_text="Bob high-rehearsal secret runbook.",
        embedding=child_vec,
        access_count=8,
        importance_score=0.9,
        metadata={
            "access_count": 8,
            "importance_score": 0.9,
            "access_timestamps": [datetime.now(timezone.utc).timestamp()] * 8,
        },
    )
    ctx_bob = await store.resolve_context("t1", "app_b", "bob")
    await store.commit_episodes_and_outbox(ctx_bob, [bob_ep], [], None)

    scoped_principal = AuthPrincipal(
        subject="agent_a_alice",
        tenant_id="t1",
        roles=[MemoryRole.AGENT],
        allowed_apps=["app_a"],
        allowed_users=["alice"],
    )
    tok = set_current_principal(scoped_principal)
    try:
        with pytest.raises(PermissionError):
            await service.run_auto_dream_cycle(app_name="t1:app_b")
        rep_scoped = await service.run_auto_dream_cycle()
        assert rep_scoped.act_r_promoted_episodes == 0
        assert not bob_ep.metadata.get("act_r_promoted")
    finally:
        reset_current_principal(tok)

    # LangGraphCompositeMemoryStore `decay_mode` + `record_rehearsal` parity
    lg_store = LangGraphCompositeMemoryStore(service, default_app_name="t1:app_a")
    before_acc = active_child.access_count
    lg_hits = await lg_store.asearch(
        ("memories", "alice"),
        query="Redis sentinel port 26379",
        filter={"decay_mode": "act_r", "record_rehearsal": True},
    )
    assert len(lg_hits) >= 1
    assert active_child.access_count == before_acc + 1


def test_fastapi_mcp_and_remote_client_act_r_wire_contract() -> None:
    """Verifies FastAPI `/v1/memory/search`, `/v1/memory/items`, MCP `recall_context`, and `RemoteCompositeMemoryService` pass `decay_mode` and `record_rehearsal` cleanly."""
    import httpx

    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        playbook_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    app = create_memory_platform_app(service=service)

    with TestClient(app) as client:
        r_ing = client.post(
            "/v1/memory/events",
            json={
                "app_name": "t_http:support_bot",
                "user_id": "carol",
                "session_id": "s_http_1",
                "events": [
                    {
                        "author": "user",
                        "text": "Guardrail: always require MFA before issuing enterprise API keys.",
                    }
                ],
            },
        )
        assert r_ing.status_code == 200

        # Search with `record_rehearsal=False` leaves `access_count == 1`
        r_s1 = client.post(
            "/v1/memory/search",
            json={
                "app_name": "t_http:support_bot",
                "user_id": "carol",
                "query": "MFA enterprise API keys",
                "decay_mode": "act_r",
                "record_rehearsal": False,
            },
        )
        assert r_s1.status_code == 200
        items_1 = client.get(
            "/v1/memory/items",
            params={"app_name": "t_http:support_bot", "user_id": "carol"},
        ).json()["memories"]
        assert len(items_1) == 1
        assert items_1[0]["access_count"] == 1
        assert items_1[0]["importance_score"] >= 0.85

        # Search via MCP `recall_context` with `decay_mode='act_r'` and `record_rehearsal=True`
        r_mcp = client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "recall_context",
                "arguments": {
                    "app_name": "t_http:support_bot",
                    "user_id": "carol",
                    "query": "MFA enterprise API keys",
                    "decay_mode": "act_r",
                    "record_rehearsal": True,
                },
            },
        )
        assert r_mcp.status_code == 200

        items_2 = client.get(
            "/v1/memory/items",
            params={"app_name": "t_http:support_bot", "user_id": "carol"},
        ).json()["memories"]
        assert items_2[0]["access_count"] == 2
        assert items_2[0]["last_accessed_at"] is not None
        assert isinstance(items_2[0]["act_r_activation"], float)

        # Also test `RemoteCompositeMemoryService` over ASGI transport
        async def _run_remote() -> None:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as async_cli:
                remote = RemoteCompositeMemoryService(
                    base_url="http://testserver", client=async_cli
                )
                resp = await remote.search_memory(
                    app_name="t_http:support_bot",
                    user_id="carol",
                    query="MFA enterprise API keys",
                    decay_mode="act_r",
                    record_rehearsal=True,
                )
                assert len(resp.memories) >= 1
                hydrated = await remote.hydrate_session_prompt(
                    app_name="t_http:support_bot",
                    user_id="carol",
                    query="MFA enterprise API keys",
                    decay_mode="act_r",
                    record_rehearsal=False,
                )
                assert "MFA" in hydrated.system_instruction
                rem_items = await remote.list_user_memories(
                    "t_http:support_bot", "carol", include_archived=True
                )
                assert len(rem_items) == 1

        import asyncio

        asyncio.run(_run_remote())
        items_3 = client.get(
            "/v1/memory/items",
            params={"app_name": "t_http:support_bot", "user_id": "carol"},
        ).json()["memories"]
        assert items_3[0]["access_count"] == 3


@pytest.mark.asyncio
async def test_live_postgres_nobypassrls_migration_005_act_r_rehearsal_and_promotion() -> None:
    """
    Live Docker PostgreSQL 16 (`platform_app_user` `NOBYPASSRLS`) Integration & Security Test:
      1. Applies Migration `005_act_r_activation_and_promotion.sql` via `platform_admin` and
         runs all runtime operations strictly as non-superuser `platform_app_user` (`NOBYPASSRLS`).
      2. Verifies atomic single-statement SQL `record_episode_access` increments `access_count`,
         populates `last_accessed_at`, and caps `custom_metadata['access_timestamps']` to 16 entries.
      3. Adversarial RLS Isolation Probe: Tenant B (`platform_app_user`) attempting to call
         `record_episode_access` with Tenant A's `episode_id` updates `0` rows and cannot increment
         or observe Tenant A's `access_count`!
      4. Verifies `run_auto_dream_cycle` against live PostgreSQL promotes the rehearsed episode
         into `working_memory_blocks`, `graph_seed_index`, and `memory_revisions` (`PROMOTE_ACT_R`),
         and cold-archives a 45-day-old low-activation episode (`archived_at IS NOT NULL`,
         `ARCHIVE_ACT_R`) so subsequent `pgvector` HNSW & FTS searches exclude it!
    """
    if not _port_open("127.0.0.1", 5433):
        pytest.skip("Docker Postgres (:5433) not running.")

    tenant_a = f"t_actr_a_{uuid.uuid4().hex[:6]}"
    tenant_b = f"t_actr_b_{uuid.uuid4().hex[:6]}"
    user_a = "dana"

    admin_pg = PostgresPgVectorAdapter(
        dsn="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=2,
    )
    mig_report = await admin_pg.run_migrations(embedding_dim=1536, default_tenant=tenant_a)
    assert any(m["version"] == "005" for m in mig_report)
    await admin_pg.close()

    pg_app = PostgresPgVectorAdapter(
        dsn="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=4,
    )
    in_mem_graph = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=pg_app,
        seed_store_adapter=pg_app,
        graph_adapter=in_mem_graph,
        playbook_adapter=in_mem_graph,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=1536),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
        sync_outbox_immediately=False,
    )
    registrar = PlatformOntologyRegistrar(pg_app)

    try:
        await registrar.register_adk_app(
            AppMemoryManifest(
                tenant_id=tenant_a,
                app_name="cloud_ops",
                retention_policy=MemoryRetentionPolicy(
                    decay_model="act_r",
                    recency_boost_weight=0.35,
                    act_r_promote_min_accesses=4,
                    act_r_promote_threshold=-4.5,
                    act_r_archive_threshold=-7.0,
                    act_r_archive_min_age_days=30.0,
                ),
            )
        )
        await registrar.register_adk_app(
            AppMemoryManifest(tenant_id=tenant_b, app_name="cloud_ops")
        )

        # 1. Ingest critical memory for Tenant A and rehearse it across 18 recalls (testing 16-item ring buffer cap in SQL!)
        await service.add_events_to_memory(
            app_name=f"{tenant_a}:cloud_ops",
            user_id=user_a,
            session_id="s_pg_1",
            events=[
                _make_event(
                    "Production Kafka broker bootstrap endpoint is kafka-prod-01.internal:9094."
                )
            ],
        )
        items_init = await service.list_user_memories(f"{tenant_a}:cloud_ops", user_a)
        assert len(items_init) == 1
        target_eid = items_init[0]["episode_id"]
        assert items_init[0]["access_count"] == 1

        ctx_a = await pg_app.resolve_context(tenant_a, "cloud_ops", user_a)
        ctx_b = await pg_app.resolve_context(tenant_b, "cloud_ops", user_a)

        # Insert an aged 45-day-old cold memory directly under Tenant A RLS to test Postgres `archived_at` cold archival
        old_dt = datetime.now(timezone.utc) - timedelta(days=45)
        cold_vec = await service.embedder.embed("Obsolete scratch note about test sandbox.")
        cold_ep = EpisodicRecord(
            tenant_id=tenant_a,
            app_name="cloud_ops",
            user_id=user_a,
            session_id="s_pg_old",
            namespace=ctx_a.app_private_namespace,
            author="user",
            content_text="Obsolete scratch note about test sandbox.",
            embedding=cold_vec,
            created_at=old_dt,
            access_count=1,
            importance_score=0.20,
            metadata={
                "access_count": 1,
                "importance_score": 0.20,
                "access_timestamps": [round(old_dt.timestamp(), 3)],
            },
        )
        await pg_app.commit_ingestion_batch(
            ctx_a, episodes=[cold_ep], vertex_upserts=[], outbox_op=None
        )

        # 2. Adversarial RLS Isolation Probe: Tenant B cannot increment Tenant A's `access_count`!
        tampered = await pg_app.record_episode_access(ctx_b, [target_eid])
        assert tampered == 0

        # Same tenant, wrong user cannot increment `dana`'s `access_count` either!
        ctx_a_other_user = await pg_app.resolve_context(tenant_a, "cloud_ops", "intruder")
        tampered_user = await pg_app.record_episode_access(ctx_a_other_user, [target_eid])
        assert tampered_user == 0

        # 3. 18 legitimate rehearsals (including an out-of-order backdated timestamp!) ->
        #    `access_count` = 19, JSONB `access_timestamps` capped at 16 & sorted ascending numerically!
        base_rehearse = datetime.now(timezone.utc) - timedelta(hours=2)
        for step_i in range(17):
            ts_iso = (base_rehearse + timedelta(minutes=(step_i + 1) * 5)).isoformat()
            cnt_upd = await pg_app.record_episode_access(
                ctx_a, [target_eid], accessed_at_iso=ts_iso
            )
            assert cnt_upd == 1
        # Out-of-order older timestamp (older than all 17 above) must NOT evict a newer timestamp or regress `last_accessed_at`!
        newest_expected_iso = (base_rehearse + timedelta(minutes=17 * 5)).isoformat()
        ancient_iso = (base_rehearse - timedelta(days=5)).isoformat()
        assert await pg_app.record_episode_access(
            ctx_a, [target_eid], accessed_at_iso=ancient_iso
        ) == 1

        eps_after = await pg_app.get_episodes_by_ids(ctx_a, [target_eid])
        assert len(eps_after) == 1
        assert eps_after[0].access_count == 19
        assert eps_after[0].last_accessed_at == newest_expected_iso
        ts_ring = eps_after[0].metadata["access_timestamps"]
        assert len(ts_ring) == 16
        assert ts_ring == sorted(ts_ring)
        assert round((base_rehearse - timedelta(days=5)).timestamp(), 3) not in ts_ring

        # 4. Run 7-Stage Auto-Dreaming against live PostgreSQL (`platform_app_user`)
        dream_rep = await service.run_auto_dream_cycle(
            tenant_id=tenant_a,
            app_name="cloud_ops",
        )
        assert dream_rep.act_r_promoted_episodes == 1
        assert dream_rep.act_r_archived_episodes == 1

        # Simulate multi-pod restart (`working_memory_blocks.clear()`) and append a second note:
        # must preserve `kafka-prod-01.internal:9094` in PostgreSQL via `SELECT ... FOR UPDATE`!
        service.working_memory_blocks.clear()
        await service.async_upsert_working_memory_block(
            app_name=f"{tenant_a}:cloud_ops",
            user_id=user_a,
            label="promoted_core_memories",
            value="- Secondary schema registry is sr-prod-02.internal:8081.",
            mode="append",
            actor="pod_2_dreamer",
        )
        pg_blocks = await service.async_get_working_memory_blocks(
            f"{tenant_a}:cloud_ops", user_a
        )
        promo_pg_blk = next(
            (b for b in pg_blocks if b.label == "promoted_core_memories"), None
        )
        assert promo_pg_blk is not None
        assert "kafka-prod-01.internal:9094" in promo_pg_blk.value
        assert "sr-prod-02.internal:8081" in promo_pg_blk.value
        pg_revs = await service.async_get_memory_revisions(f"{tenant_a}:cloud_ops", user_a)
        pg_rev_actions = {r.action for r in pg_revs}
        assert "PROMOTE_ACT_R" in pg_rev_actions
        assert "ARCHIVE_ACT_R" in pg_rev_actions

        # Cold-archived episode has `archived_at IS NOT NULL` in SQL and is excluded from active pgvector & lexical search!
        vec_hits = await pg_app.search_episodes(ctx_a, cold_vec, limit=10)
        assert all(h.episode_id != cold_ep.episode_id for h in vec_hits)
        lex_hits = await pg_app.hybrid_lexical_episodes(ctx_a, "Obsolete scratch sandbox", limit=10)
        assert all(h.episode_id != cold_ep.episode_id for h in lex_hits)

        # Clean up test tenants via GDPR purge
        await service.purge_user_lineage(f"{tenant_a}:cloud_ops", user_a)
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_live_redis_watch_occ_empty_list_fidelity_and_rehearsal() -> None:
    """
    Live Docker Redis 7 (:6379) Regression Test for `[R2-P1-1]`:
      1. Verifies `RedisUnifiedAdapter` (`WATCH` + `MULTI/EXEC`) preserves empty JSON arrays
         (`cue_anchors=[]`, `embedding=[]`) after `record_episode_access` and `patch_episode_metadata`
         (avoiding Lua `cjson` empty-table `{}` corruption!).
      2. Verifies concurrent `record_episode_access` increments, cross-app isolation, and full
         `search_episodes` / `list_user_episodes` / `purge_user_data` Pydantic deserialization.
    """
    import asyncio
    from agentic_composite_memory import RedisUnifiedAdapter

    if not _port_open("127.0.0.1", 6379):
        pytest.skip("Docker Redis (:6379) not running.")

    tenant_r = f"t_actr_redis_{uuid.uuid4().hex[:6]}"
    redis_adp = RedisUnifiedAdapter(
        redis_url="redis://127.0.0.1:6379/0",
        key_prefix=f"test_actr_{uuid.uuid4().hex[:6]}",
    )
    try:
        ctx_r = await redis_adp.resolve_context(tenant_r, "ops_app", "maya")
        ctx_other_app = await redis_adp.resolve_context(tenant_r, "other_app", "maya")
        ep_empty_lists = EpisodicRecord(
            tenant_id=tenant_r,
            app_name="ops_app",
            user_id="maya",
            session_id="sr_1",
            namespace=ctx_r.app_private_namespace,
            author="user",
            content_text="Redis cluster failover quorum is 3 sentinels.",
            cue_anchors=[],
            embedding=[],
        )
        ActRActivationEngine.initialize_episode_state(ep_empty_lists)
        await redis_adp.commit_episodes_and_outbox(ctx_r, [ep_empty_lists], [], None)

        # Concurrent rehearsals under `WATCH` + `MULTI/EXEC`
        results = await asyncio.gather(
            *[
                redis_adp.record_episode_access(ctx_r, [ep_empty_lists.episode_id])
                for _ in range(5)
            ]
        )
        assert sum(results) == 5

        # Cross-app `patch_episode_metadata` must raise `PermissionError`
        with pytest.raises(PermissionError):
            await redis_adp.patch_episode_metadata(
                ctx_other_app, ep_empty_lists.episode_id, {"pinned_cognitive": True}
            )

        await redis_adp.patch_episode_metadata(
            ctx_r, ep_empty_lists.episode_id, {"pinned_cognitive": True}
        )

        # Verify `list_user_episodes`, `search_episodes`, and `purge_user_data` deserialize cleanly
        listed = await redis_adp.list_user_episodes(ctx_r, limit=10)
        assert len(listed) == 1
        assert listed[0].cue_anchors == []
        assert listed[0].access_count == 6
        assert listed[0].metadata.get("pinned_cognitive") is True

        searched = await redis_adp.search_episodes(ctx_r, [0.1, 0.2], limit=5)
        assert len(searched) == 1

        purged = await redis_adp.purge_user_data(ctx_r)
        assert purged == [ep_empty_lists.episode_id]
    finally:
        await redis_adp.close()

