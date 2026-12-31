from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import os
import unittest

import pytest

from agentic_memory_sdk import (
    AppMemoryManifest,
    AutoDreamConfig,
    CompositeAdkSessionService,
    CompositeLangGraphCheckpointer,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    DomainPackSpec,
    EpisodicRecord,
    ExtractedEntity,
    ExtractedFact,
    ExtractionPayload,
    InMemoryUnifiedAdapter,
    LangGraphCompositeMemoryStore,
    MemoryRetentionPolicy,
    OntologyExtractorAdapter,
    PlatformOntologyRegistrar,
    RelationRule,
    RemoteCompositeMemoryService,
    RuleBasedMockExtractorAdapter,
    UpperConceptType,
    create_langgraph_model_hooks,
    create_memory_platform_app,
)
from agentic_memory_sdk.harmonic_pipeline import (
    ConceptAbstractionConsolidator,
    HarmonicRelevanceFilter,
)
from agentic_memory_sdk.security import (
    AuthPrincipal,
    MemoryRole,
    reset_current_principal,
    set_current_principal,
)
from agentic_memory_sdk.semantic_cache import (
    FactAwareSemanticCache,
    _extract_guard_identifiers,
)
from agentic_memory_sdk.service import Event, types


def _ev(text: str, author: str = "user") -> Event:
    return Event(
        author=author,
        content=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
    )


class _MultiValuedExtractor(OntologyExtractorAdapter):
    async def extract(self, text: str, tbox: object) -> ExtractionPayload:
        _ = (text, tbox)
        return ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="Order-700",
                    entity_class="Order",
                    summary="Enterprise order 700",
                ),
                ExtractedEntity(
                    canonical_name="SKU-Alpha",
                    entity_class="SkuItem",
                    summary="Alpha hardware kit",
                ),
                ExtractedEntity(
                    canonical_name="SKU-Beta",
                    entity_class="SkuItem",
                    summary="Beta hardware kit",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="Order-700",
                    source_class="Order",
                    predicate="CONTAINS_SKU",
                    target_entity="SKU-Alpha",
                    target_class="SkuItem",
                    fact_summary="Order-700 includes SKU-Alpha",
                    confidence=0.95,
                ),
                ExtractedFact(
                    source_entity="Order-700",
                    source_class="Order",
                    predicate="CONTAINS_SKU",
                    target_entity="SKU-Beta",
                    target_class="SkuItem",
                    fact_summary="Order-700 includes SKU-Beta",
                    confidence=0.94,
                ),
            ],
        )


class TestStateDriftAndAdapterParityV110(unittest.IsolatedAsyncioTestCase):
    async def test_leo_edit_content_sha256_recompute_casing_dlp_and_cue_sync(self) -> None:
        """
        Verifies Leo's exact `Seattle-North -> edit Portland-East -> resend Seattle-North` scenario,
        mixed-casing/whitespace edit normalization before hashing, custom `dlp_scrubber_fn` parity,
        cue-anchor unlinking/re-indexing, and cross-app edit/delete isolation.
        """
        store = InMemoryUnifiedAdapter()
        emb = DeterministicHashEmbeddingAdapter(dim=64)
        svc = CompositeMemoryService(
            registry_adapter=store,
            seed_store_adapter=store,
            graph_adapter=store,
            embedding_adapter=emb,
            extractor_adapter=RuleBasedMockExtractorAdapter(),
            playbook_adapter=store,
            dlp_scrubber_fn=lambda s: s.replace("BADGE-999", "[REDACTED_BADGE]"),
        )

        # 1. Ingest Seattle-North
        await svc.add_events_to_memory(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            events=[_ev("Preferred fulfillment warehouse is Seattle-North.")],
        )
        mems_initial = await svc.list_user_memories("t1:inventory_assistant", "buyer_42")
        self.assertEqual(len(mems_initial), 1)
        ep_id = mems_initial[0]["episode_id"]

        # Cross-app edit/delete must NOT touch inventory_assistant's episode
        with self.assertRaises(ValueError):
            await svc.edit_user_memory(
                app_name="t1:other_app",
                user_id="buyer_42",
                episode_id=ep_id,
                new_content="Tampered across apps",
            )
        with self.assertRaises(ValueError):
            await svc.delete_user_memory(
                app_name="t1:other_app",
                user_id="buyer_42",
                episode_id=ep_id,
            )

        # 2. Manual edit with irregular casing, extra whitespace, and custom DLP token!
        await svc.edit_user_memory(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            episode_id=ep_id,
            new_content="  PREFERRED   fulfillment warehouse\n  is PORTLAND-EAST for BADGE-999.  ",
        )
        edited = (await svc.list_user_memories("t1:inventory_assistant", "buyer_42"))[0]
        self.assertIn("[REDACTED_BADGE]", edited["content_text"])
        self.assertNotIn("BADGE-999", edited["content_text"])
        # Old Seattle-North cues must be unlinked, and Portland-East cues indexed
        active_cue_texts = [
            c.cue_text.lower()
            for (tid, app, uid, _cid), c in store.cue_anchors.items()
            if tid == "t1" and app == "inventory_assistant" and uid == "buyer_42"
        ]
        self.assertFalse(any("seattle" in ct for ct in active_cue_texts))
        self.assertTrue(any("portland" in ct for ct in active_cue_texts))

        # 3. Repeating Portland-East with normal casing/spacing MUST hit O(1) SHA-256 pre-dedup & ACT-R rehearse!
        await svc.add_events_to_memory(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            events=[_ev("Preferred fulfillment warehouse is Portland-East for BADGE-999.")],
        )
        self.assertEqual(svc.observability.counters.get("content_hash_dedup_hits", 0), 1)
        after_repeat = await svc.list_user_memories("t1:inventory_assistant", "buyer_42")
        self.assertEqual(len(after_repeat), 1)
        self.assertEqual(after_repeat[0]["access_count"], 2)

        # 4. Now buyer_42 sends the EXACT original Seattle-North sentence again ->
        #    MUST NOT hit dedup or falsely rehearse Portland-East; Seattle-North MUST be stored!
        await svc.add_events_to_memory(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            events=[_ev("Preferred fulfillment warehouse is Seattle-North.")],
        )
        # Dedup hits remained 1 (did NOT increment on Seattle-North!)
        self.assertEqual(svc.observability.counters.get("content_hash_dedup_hits", 0), 1)
        all_mems = await svc.list_user_memories("t1:inventory_assistant", "buyer_42")
        seattle_mems = [m for m in all_mems if "Seattle-North" in m["content_text"]]
        portland_mems = [m for m in all_mems if "PORTLAND-EAST" in m["content_text"]]
        self.assertEqual(len(seattle_mems), 1)
        self.assertEqual(len(portland_mems), 1)
        # Portland-East's access_count stayed 2 (was NOT falsely bumped to 3 by Seattle-North!)
        self.assertEqual(portland_mems[0]["access_count"], 2)
        await svc.close()

    async def test_intra_batch_supersede_and_expired_episode_do_not_poison_hash_dedup(self) -> None:
        store = InMemoryUnifiedAdapter()
        emb = DeterministicHashEmbeddingAdapter(dim=64)
        svc = CompositeMemoryService(
            registry_adapter=store,
            seed_store_adapter=store,
            graph_adapter=store,
            embedding_adapter=emb,
            extractor_adapter=RuleBasedMockExtractorAdapter(),
            playbook_adapter=store,
        )

        # 1. Expired un-swept episode must NOT block re-ingesting the same turn
        past_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        await svc.add_events_to_memory(
            app_name="t1:ops_bot",
            user_id="u_exp",
            events=[_ev("Primary oncall engineer is Dana.")],
            custom_metadata={"expires_at": past_iso},
        )
        await svc.add_events_to_memory(
            app_name="t1:ops_bot",
            user_id="u_exp",
            events=[_ev("Primary oncall engineer is Dana.")],
        )
        self.assertEqual(svc.observability.counters.get("content_hash_dedup_hits", 0), 0)
        unexpired = await svc.list_user_memories("t1:ops_bot", "u_exp", include_expired=False)
        self.assertEqual(len(unexpired), 1)

        # 2. Intra-batch A -> switch to B -> revert to A must store the final A instead of skipping it!
        await svc.add_events_to_memory(
            app_name="t1:ops_bot",
            user_id="u_flip",
            events=[
                _ev("Preferred region is us-west-2."),
                _ev("Preferred region is us-east-1 instead of us-west-2."),
                _ev("Preferred region is us-west-2."),
            ],
        )
        flip_mems = [
            m
            for m in await svc.list_user_memories("t1:ops_bot", "u_flip")
            if m["metadata"].get("reconciled_status") != "SUPERSEDED"
        ]
        self.assertTrue(any("us-west-2" in m["content_text"] for m in flip_mems))
        await svc.close()

    async def test_semantic_cache_deterministic_id_tokens_and_shared_watermark_invalidation(self) -> None:
        # Must unpack (num_tokens, env_tokens) deterministically — never contain "set(" or "{'"
        toks = _extract_guard_identifiers("Check status of ORD-101 in prod cluster 2026")
        self.assertTrue(all("{" not in t and "set(" not in t for t in toks))
        self.assertIn("ord-101", toks)
        self.assertIn("env:prod", toks)

        emb = DeterministicHashEmbeddingAdapter(dim=64)
        cache_pod_a = FactAwareSemanticCache(emb)
        await cache_pod_a.store(
            tenant_id="t1",
            app_name="retail_app",
            user_id="*",
            query="What is the global return window?",
            response_text="30 days",
        )
        hit1, _, _ = await cache_pod_a.lookup(
            tenant_id="t1",
            app_name="retail_app",
            user_id="alice",
            query="What is the global return window?",
        )
        self.assertIsNotNone(hit1)

        # App-level watermark bump must invalidate shared user_id="*" entries!
        await cache_pod_a.bump_mutation_watermark("t1", app_name="retail_app")
        hit2, _, stale_evicted = await cache_pod_a.lookup(
            tenant_id="t1",
            app_name="retail_app",
            user_id="alice",
            query="What is the global return window?",
        )
        self.assertIsNone(hit2)
        self.assertTrue(stale_evicted)

    async def test_guardrail_relevance_pinning_and_concept_consolidation_desc_tiebreak(self) -> None:
        guardrail_ep = EpisodicRecord(
            tenant_id="t1",
            app_name="sre",
            user_id="u1",
            session_id="s1",
            namespace="app:t1:sre",
            author="user",
            content_text="NEVER drop production database tables without change approval.",
            metadata={"cognitive_types": [UpperConceptType.GUARDRAIL.value], "pinned_cognitive": True},
        )
        distractor_ep = EpisodicRecord(
            tenant_id="t1",
            app_name="sre",
            user_id="u1",
            session_id="s1",
            namespace="app:t1:sre",
            author="user",
            content_text="Unrelated lunch menu note.",
        )
        kept, dropped = await HarmonicRelevanceFilter.filter_and_rerank(
            query="Check kubernetes pod memory limits",
            episodes=[guardrail_ep, distractor_ep],
        )
        self.assertEqual(dropped, 1)
        self.assertIn(guardrail_ep.episode_id, [e.episode_id for e in kept])

        # Concept consolidator must pick NEWEST matching fact even when pool is sorted DESC, and ignore ARCHIVED_ACT_R
        t_base = datetime(2026, 5, 1, tzinfo=timezone.utc)
        newest_archived = EpisodicRecord(
            episode_id="ep_arch",
            tenant_id="t1",
            app_name="sre",
            user_id="u1",
            session_id="s3",
            namespace="app:t1:sre",
            author="atomic_fact",
            content_text="Alice manages cluster alpha-archived.",
            primary_abstraction="Alice cluster ownership",
            cue_anchors=["Alice cluster"],
            created_at=t_base + timedelta(days=3),
            metadata={"is_atomic_fact": True, "reconciled_status": "ARCHIVED_ACT_R"},
        )
        newer_active = EpisodicRecord(
            episode_id="ep_newer",
            tenant_id="t1",
            app_name="sre",
            user_id="u1",
            session_id="s2",
            namespace="app:t1:sre",
            author="atomic_fact",
            content_text="Alice manages cluster beta-v2.",
            primary_abstraction="Alice cluster ownership",
            cue_anchors=["Alice cluster"],
            created_at=t_base + timedelta(days=2),
            metadata={"is_atomic_fact": True},
        )
        older_active = EpisodicRecord(
            episode_id="ep_older",
            tenant_id="t1",
            app_name="sre",
            user_id="u1",
            session_id="s1",
            namespace="app:t1:sre",
            author="atomic_fact",
            content_text="Alice manages cluster beta-v1.",
            primary_abstraction="Alice cluster ownership",
            cue_anchors=["Alice cluster"],
            created_at=t_base + timedelta(days=1),
            metadata={"is_atomic_fact": True},
        )
        # Pass DESC order [newest_archived, newer_active, older_active] as returned by Postgres/Redis/OpenSearch
        matched = ConceptAbstractionConsolidator.find_cross_session_concept_match(
            c_idx="Alice cluster ownership",
            c_ft="Alice manages cluster beta-v3.",
            c_cues=["Alice cluster"],
            reconciliation_pool=[newest_archived, newer_active, older_active],
        )
        assert matched is not None
        self.assertEqual(matched.episode_id, "ep_newer")

    async def test_maintenance_tenant_isolation_cue_unlinking_and_promoted_ttl_immunity(self) -> None:
        store = InMemoryUnifiedAdapter()
        emb = DeterministicHashEmbeddingAdapter(dim=64)
        svc = CompositeMemoryService(
            registry_adapter=store,
            seed_store_adapter=store,
            graph_adapter=store,
            embedding_adapter=emb,
            extractor_adapter=RuleBasedMockExtractorAdapter(),
            playbook_adapter=store,
        )
        reg = PlatformOntologyRegistrar(store)
        for tid in ("t1", "t2"):
            await reg.register_adk_app(
                AppMemoryManifest(
                    tenant_id=tid,
                    app_name="app_a",
                    retention_policy=MemoryRetentionPolicy(
                        default_episode_ttl_days=30,
                        act_r_promote_min_accesses=2,
                        act_r_promote_threshold=-10.0,
                    ),
                )
            )

        # Add ephemeral turn in t2 -> running maintenance scoped to t1 MUST NOT touch t2!
        await svc.add_events_to_memory(
            app_name="t2:app_a",
            user_id="bob",
            events=[_ev("ok thanks")],
        )
        t2_count_before = len([e for e in store.episodes if e.tenant_id == "t2"])
        self.assertEqual(t2_count_before, 1)

        # Add episode in t1 with an already-past expires_at AFTER promotion -> promoted episode must survive TTL sweep!
        await svc.add_events_to_memory(
            app_name="t1:app_a",
            user_id="alice",
            events=[_ev("Critical failover database endpoint is db-failover-west.")],
        )
        await svc.search_memory(
            app_name="t1:app_a",
            user_id="alice",
            query="failover database endpoint",
            decay_mode="act_r",
            record_rehearsal=True,
        )
        rep = await svc.run_auto_dream_cycle(
            tenant_id="t1",
            app_name="t1:app_a",
            config=AutoDreamConfig(
                act_r_promote_min_accesses=2,
                act_r_promote_threshold=-10.0,
            ),
        )
        self.assertEqual(rep.act_r_promoted_episodes, 1)
        # t2's ephemeral episode was untouched!
        self.assertEqual(len([e for e in store.episodes if e.tenant_id == "t2"]), 1)

        t1_ep = next(e for e in store.episodes if e.tenant_id == "t1")
        self.assertIsNone(t1_ep.expires_at)
        self.assertNotIn("expires_at", t1_ep.metadata)

        # Also verify unpromoted expired episode unlinks its harmonic_cue_anchors on TTL sweep
        past_iso = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        await svc.add_events_to_memory(
            app_name="t1:app_a",
            user_id="alice",
            events=[_ev("Temporary staging freeze ticket STG-404.")],
            custom_metadata={"expires_at": past_iso},
        )
        self.assertTrue(
            any("stg-404" in c.cue_text.lower() for c in store.cue_anchors.values())
        )
        maint_stats = await svc.run_memory_maintenance(tenant_filter="t1", app_filter="app_a")
        self.assertEqual(maint_stats["expired_memories"], 1)
        self.assertFalse(
            any("stg-404" in c.cue_text.lower() for c in store.cue_anchors.values())
        )
        # Promoted episode still intact!
        self.assertEqual(len([e for e in store.episodes if e.tenant_id == "t1"]), 1)
        await svc.close()

    async def test_langgraph_hooks_user_isolation_store_overwrite_delete_and_adk_flush_tenant(self) -> None:
        store = InMemoryUnifiedAdapter()
        emb = DeterministicHashEmbeddingAdapter(dim=64)
        svc = CompositeMemoryService(
            registry_adapter=store,
            seed_store_adapter=store,
            graph_adapter=store,
            embedding_adapter=emb,
            extractor_adapter=RuleBasedMockExtractorAdapter(),
            playbook_adapter=store,
        )

        # 1. LangGraph hooks MUST isolate cached context and committed turns by user_id even on shared session_id
        await svc.add_events_to_memory(
            app_name="t1:lg_app",
            user_id="user_alpha",
            events=[_ev("Alpha secret project codename is Project-Orion.")],
        )
        await svc.add_events_to_memory(
            app_name="t1:lg_app",
            user_id="user_beta",
            events=[_ev("Beta secret project codename is Project-Vega.")],
        )
        hooks = create_langgraph_model_hooks(
            svc, default_app_name="t1:lg_app", background_commit=False
        )
        shared_msgs = [{"role": "user", "content": "What is my secret project codename?"}]
        out_alpha = await hooks.pre_model_hook(
            {"messages": shared_msgs},
            {"configurable": {"user_id": "user_alpha", "thread_id": "shared_thread"}},
        )
        out_beta = await hooks.pre_model_hook(
            {"messages": shared_msgs},
            {"configurable": {"user_id": "user_beta", "thread_id": "shared_thread"}},
        )
        sys_alpha = str(getattr(out_alpha["llm_input_messages"][0], "content", ""))
        sys_beta = str(getattr(out_beta["llm_input_messages"][0], "content", ""))
        self.assertIn("Project-Orion", sys_alpha)
        self.assertNotIn("Project-Orion", sys_beta)
        self.assertIn("Project-Vega", sys_beta)

        done_msgs = [
            {"role": "user", "content": "Save my desk number D-12."},
            {"role": "assistant", "content": "Saved desk D-12."},
        ]
        await hooks.post_model_hook(
            {"messages": done_msgs},
            {"configurable": {"user_id": "user_alpha", "thread_id": "shared_thread"}},
        )
        await hooks.post_model_hook(
            {"messages": done_msgs},
            {"configurable": {"user_id": "user_beta", "thread_id": "shared_thread"}},
        )
        alpha_mems = await svc.list_user_memories("t1:lg_app", "user_alpha")
        beta_mems = await svc.list_user_memories("t1:lg_app", "user_beta")
        self.assertTrue(any("D-12" in m["content_text"] for m in alpha_mems))
        self.assertTrue(any("D-12" in m["content_text"] for m in beta_mems))

        # 2. LangGraphCompositeMemoryStore aput overwrite & adelete propagate to backing CompositeMemoryService
        lg_store = LangGraphCompositeMemoryStore(svc, default_app_name="t1:lg_app")
        await lg_store.aput(("t1:lg_app", "store_user"), "pref_tz", {"text": "Timezone is America/Denver."})
        await lg_store.aput(("t1:lg_app", "store_user"), "pref_tz", {"text": "Timezone is Europe/London."})
        su_mems = await svc.list_user_memories("t1:lg_app", "store_user")
        self.assertEqual(len(su_mems), 1)
        self.assertIn("Europe/London", su_mems[0]["content_text"])
        await lg_store.adelete(("t1:lg_app", "store_user"), "pref_tz")
        self.assertEqual(len(await svc.list_user_memories("t1:lg_app", "store_user")), 0)

        # 3. CompositeAdkSessionService.flush_session_to_memory qualifies bare app_name with default_tenant_id
        adk_sess_svc = CompositeAdkSessionService(svc, default_tenant_id="t_custom")
        adk_sess = await adk_sess_svc.create_session(
            app_name="support_bot", user_id="cust_9", session_id="s_flush_1"
        )
        await adk_sess_svc.append_event(adk_sess, _ev("Customer prefers SMS alerts."))
        flushed = await adk_sess_svc.flush_session_to_memory(
            app_name="support_bot", user_id="cust_9", session_id="s_flush_1"
        )
        self.assertGreaterEqual(flushed["promoted_events"], 1)
        cust_mems = await svc.list_user_memories("t_custom:support_bot", "cust_9")
        self.assertEqual(len(cust_mems), 1)

        # 4. CompositeLangGraphCheckpointer adelete_thread uses tracked non-default (app_name, user_id)
        cp = CompositeLangGraphCheckpointer(
            svc, default_app_name="t1:default_cp", default_user_id="default_u"
        )
        custom_cfg = {
            "configurable": {
                "app_name": "t1:custom_cp_app",
                "user_id": "custom_cp_user",
                "thread_id": "thr_scoped_99",
            }
        }
        await cp._ensure_hydrated(custom_cfg)
        await svc.create_managed_session(
            app_name="t1:custom_cp_app",
            user_id="custom_cp_user",
            session_id="thr_scoped_99",
        )
        await cp.adelete_thread("thr_scoped_99")
        self.assertIsNone(
            await svc.get_managed_session(
                app_name="t1:custom_cp_app",
                user_id="custom_cp_user",
                session_id="thr_scoped_99",
            )
        )
        await svc.close()

    async def test_remote_client_query_encoding_and_search_window_parity(self) -> None:
        import httpx

        store = InMemoryUnifiedAdapter()
        emb = DeterministicHashEmbeddingAdapter(dim=64)
        svc = CompositeMemoryService(
            registry_adapter=store,
            seed_store_adapter=store,
            graph_adapter=store,
            embedding_adapter=emb,
            extractor_adapter=RuleBasedMockExtractorAdapter(),
            playbook_adapter=store,
        )
        app = create_memory_platform_app(svc)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as hc:
            remote = RemoteCompositeMemoryService(base_url="http://testserver", http_client=hc)
            await remote.add_events_to_memory(
                app_name="t1:enc_app",
                user_id="alice+ops@example.com",
                events=[_ev("Router config v1."), _ev("Router config v2.")],
                consolidate_concepts=True,
            )
            items = await svc.list_user_memories("t1:enc_app", "alice+ops@example.com")
            self.assertGreaterEqual(len(items), 1)
            sr = await remote.search_memory(
                app_name="t1:enc_app",
                user_id="alice+ops@example.com",
                query="Router config",
                hydrate_session_window=True,
                chronological_order=True,
            )
            self.assertGreaterEqual(len(sr.memories), 1)
            del_res = await remote.delete_user_memory(
                "t1:enc_app",
                "alice+ops@example.com",
                items[0]["episode_id"],
                actor="ops & admin",
                reason="Cleanup #1 & #2",
            )
            self.assertEqual(del_res["status"], "deleted")
            revs = await remote.get_memory_revisions(
                app_name="t1:enc_app", user_id="alice+ops@example.com"
            )
            self.assertTrue(any(r["reason"] == "Cleanup #1 & #2" for r in revs))
        await svc.close()

    async def test_live_postgres_nobypassrls_unified_graph_nonfunctional_edges_revisions_and_migration_006(self) -> None:
        """
        Live Docker PostgreSQL 16 (`platform_app_user` `NOBYPASSRLS`) verification of:
          1. Migration `006` (`graph_seed_index` maintenance-sweep RLS for `update_seed_dossier`).
          2. `PostgresGraphAdapter` persisting BOTH functional and non-functional (`is_functional=False`) edges.
          3. `query_graph_facts`, `invalidate_graph_fact`, `list_playbooks`, and `list_registered_apps`
             working under non-superuser `platform_app_user` (`FORCE ROW LEVEL SECURITY`).
          4. `edit_user_memory` recomputing `content_sha256` & refreshing `harmonic_cue_anchors` in PostgreSQL.
          5. `async_get_memory_revisions` enforcing `principal.allowed_users` & `principal.allowed_apps` in SQL.
        """
        import asyncpg
        from agentic_memory_sdk.adapters.postgres_pgvector import PostgresPgVectorAdapter
        from agentic_memory_sdk.adapters.postgres_unified import (
            PostgresGraphAdapter,
            PostgresPlaybookAdapter,
        )

        admin_dsn = os.getenv(
            "TEST_POSTGRES_ADMIN_DSN",
            "postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
        )
        app_dsn = os.getenv(
            "TEST_POSTGRES_APP_DSN",
            "postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
        )
        try:
            probe = await asyncpg.connect(admin_dsn, timeout=2.5)
            await probe.close()
        except Exception as exc:
            pytest.skip(f"Live PostgreSQL not reachable on 127.0.0.1:5433: {exc}")

        tid = f"t_v110_{int(datetime.now(timezone.utc).timestamp() * 1000) % 1_000_000}"
        admin_adapter = PostgresPgVectorAdapter(dsn=admin_dsn)
        mig_report = await admin_adapter.run_migrations(embedding_dim=1536, default_tenant=tid)
        versions = [m["version"] for m in mig_report]
        self.assertIn("006", versions)
        await admin_adapter.close()

        pg_seed = PostgresPgVectorAdapter(dsn=app_dsn)
        pg_graph = PostgresGraphAdapter(dsn=app_dsn)
        pg_pb = PostgresPlaybookAdapter(dsn=app_dsn)
        emb = DeterministicHashEmbeddingAdapter(dim=1536)
        svc = CompositeMemoryService(
            registry_adapter=pg_seed,
            seed_store_adapter=pg_seed,
            graph_adapter=pg_graph,
            embedding_adapter=emb,
            extractor_adapter=_MultiValuedExtractor(),
            playbook_adapter=pg_pb,
            default_tenant_id=tid,
        )
        reg = PlatformOntologyRegistrar(pg_seed)
        pack = DomainPackSpec(
            pack_id=f"fulfillment_{tid}@1.0.0",
            domain_name=f"fulfillment_{tid}",
            version="1.0.0",
            classes={
                "Order": UpperConceptType.OBJECT.value,
                "SkuItem": UpperConceptType.OBJECT.value,
            },
            relations={
                "CONTAINS_SKU": RelationRule(
                    predicate="CONTAINS_SKU",
                    domain_class="Order",
                    range_class="SkuItem",
                    is_functional=False,
                )
            },
        )
        await reg.async_register_domain_pack(pack, tenant_id=tid)
        await reg.register_adk_app(
            AppMemoryManifest(
                tenant_id=tid,
                app_name="order_bot",
                subscribed_domain_packs=[pack.pack_id],
            )
        )
        await reg.register_adk_app(
            AppMemoryManifest(tenant_id=tid, app_name="billing_bot")
        )

        # 1. Ingest event producing TWO non-functional CONTAINS_SKU edges -> both must persist!
        await svc.add_events_to_memory(
            app_name=f"{tid}:order_bot",
            user_id="buyer_pg",
            events=[_ev("Preferred fulfillment warehouse is Seattle-North for Order-700.")],
        )
        facts = await svc.query_graph_facts(f"{tid}:order_bot", user_id="buyer_pg")
        sku_targets = {f.target_name for f in facts if f.predicate == "CONTAINS_SKU"}
        self.assertEqual(sku_targets, {"SKU-Alpha", "SKU-Beta"})

        # 2. Playbook namespace isolation + list_playbooks + list_registered_apps + dossier synthesis under NOBYPASSRLS
        await svc.register_playbook(
            app_name=f"{tid}:order_bot",
            user_id="buyer_pg",
            trigger_intent="Handle damaged parcel",
            workflow_steps=["inspect_photo", "issue_replacement"],
            resolution_summary="Order bot workflow",
            share_in_domain=False,
        )
        await svc.register_playbook(
            app_name=f"{tid}:billing_bot",
            user_id="buyer_pg",
            trigger_intent="Handle damaged parcel",
            workflow_steps=["verify_invoice", "credit_ledger"],
            resolution_summary="Billing bot workflow",
            share_in_domain=False,
        )
        order_pbs = await svc.list_playbooks(f"{tid}:order_bot", user_id="buyer_pg")
        billing_pbs = await svc.list_playbooks(f"{tid}:billing_bot", user_id="buyer_pg")
        self.assertEqual(order_pbs[0].workflow_steps, ["inspect_photo", "issue_replacement"])
        self.assertEqual(billing_pbs[0].workflow_steps, ["verify_invoice", "credit_ledger"])

        apps_listed = await svc.list_registered_apps(tenant_id=tid)
        self.assertGreaterEqual(len(apps_listed), 2)

        maint_res = await svc.run_memory_maintenance(tenant_filter=tid)
        self.assertGreaterEqual(maint_res["synthesized_entity_dossiers"], 1)

        inv_res = await svc.invalidate_graph_fact(
            app_name=f"{tid}:order_bot",
            source_name="Order-700",
            predicate="CONTAINS_SKU",
            target_name="SKU-Beta",
        )
        self.assertEqual(inv_res["invalidated_count"], 1)

        # 3. Leo's edit -> resend sequence on live Postgres NOBYPASSRLS
        pg_items = await svc.list_user_memories(f"{tid}:order_bot", "buyer_pg")
        ep_id = pg_items[0]["episode_id"]
        await svc.edit_user_memory(
            app_name=f"{tid}:order_bot",
            user_id="buyer_pg",
            episode_id=ep_id,
            new_content="Preferred fulfillment warehouse is Portland-East for Order-700.",
        )
        await svc.add_events_to_memory(
            app_name=f"{tid}:order_bot",
            user_id="buyer_pg",
            events=[_ev("Preferred fulfillment warehouse is Seattle-North for Order-700.")],
        )
        pg_after = [
            m
            for m in await svc.list_user_memories(f"{tid}:order_bot", "buyer_pg")
            if m["metadata"].get("reconciled_status") != "SUPERSEDED"
        ]
        self.assertTrue(any("Seattle-North" in m["content_text"] for m in pg_after))

        # 4. Scoped principal calling async_get_memory_revisions with user_id=None / app_name=None
        await svc.add_events_to_memory(
            app_name=f"{tid}:billing_bot",
            user_id="other_user",
            events=[_ev("Secret billing ledger account 9981.")],
        )
        tok = set_current_principal(
            AuthPrincipal(
                subject="scoped_agent",
                tenant_id=tid,
                roles=frozenset({MemoryRole.AGENT}),
                allowed_apps=frozenset({"order_bot"}),
                allowed_users=frozenset({"buyer_pg"}),
            )
        )
        try:
            scoped_revs = await svc.async_get_memory_revisions()
            self.assertGreaterEqual(len(scoped_revs), 1)
            self.assertTrue(
                all(
                    r.app_name == "order_bot" and r.user_id == "buyer_pg"
                    for r in scoped_revs
                )
            )
        finally:
            reset_current_principal(tok)

        await svc.close()

    async def test_live_redis_edit_delete_and_graph_fact_invalidation_parity(self) -> None:
        from agentic_memory_sdk.adapters.redis_unified import RedisUnifiedAdapter

        redis_url = os.getenv("TEST_REDIS_URL", "redis://127.0.0.1:6379/0")
        prefix = f"adk_v110_redis_{int(datetime.now(timezone.utc).timestamp() * 1000) % 1_000_000}"
        adapter = RedisUnifiedAdapter(redis_url=redis_url, key_prefix=prefix)
        try:
            r = await adapter._get_redis()
            await r.ping()
        except Exception as exc:
            await adapter.close()
            pytest.skip(f"Live Redis not reachable on 127.0.0.1:6379: {exc}")

        emb = DeterministicHashEmbeddingAdapter(dim=64)
        svc = CompositeMemoryService(
            registry_adapter=adapter,
            seed_store_adapter=adapter,
            graph_adapter=adapter,
            embedding_adapter=emb,
            extractor_adapter=_MultiValuedExtractor(),
            playbook_adapter=adapter,
            default_tenant_id="t_red",
        )
        reg = PlatformOntologyRegistrar(adapter)
        pack = DomainPackSpec(
            pack_id="fulfillment_red@1.0.0",
            domain_name="fulfillment_red",
            version="1.0.0",
            classes={
                "Order": UpperConceptType.OBJECT.value,
                "SkuItem": UpperConceptType.OBJECT.value,
            },
            relations={
                "CONTAINS_SKU": RelationRule(
                    predicate="CONTAINS_SKU",
                    domain_class="Order",
                    range_class="SkuItem",
                    is_functional=False,
                )
            },
        )
        await reg.async_register_domain_pack(pack, tenant_id="t_red")
        await reg.register_adk_app(
            AppMemoryManifest(
                tenant_id="t_red",
                app_name="redis_app",
                subscribed_domain_packs=[pack.pack_id],
            )
        )

        try:
            await svc.add_events_to_memory(
                app_name="t_red:redis_app",
                user_id="u_red",
                events=[_ev("Preferred fulfillment warehouse is Seattle-North.")],
            )
            items = await svc.list_user_memories("t_red:redis_app", "u_red")
            self.assertEqual(len(items), 1)
            ep_id = items[0]["episode_id"]

            # Edit on Redis stack (previously raised ValueError!) + resend Seattle-North
            await svc.edit_user_memory(
                app_name="t_red:redis_app",
                user_id="u_red",
                episode_id=ep_id,
                new_content="Preferred fulfillment warehouse is Portland-East.",
            )
            edited = await svc.list_user_memories("t_red:redis_app", "u_red")
            self.assertIn("Portland-East", edited[0]["content_text"])

            await svc.add_events_to_memory(
                app_name="t_red:redis_app",
                user_id="u_red",
                events=[_ev("Preferred fulfillment warehouse is Seattle-North.")],
            )
            after_resend = await svc.list_user_memories("t_red:redis_app", "u_red")
            seattle_red = [m for m in after_resend if "Seattle-North" in m["content_text"]]
            self.assertEqual(len(seattle_red), 1)

            # Graph query & steward invalidation on RedisGraphAdapter
            g_facts = await svc.query_graph_facts("t_red:redis_app", user_id="u_red")
            self.assertGreaterEqual(len(g_facts), 2)
            inv = await svc.invalidate_graph_fact(
                app_name="t_red:redis_app",
                source_name="Order-700",
                predicate="CONTAINS_SKU",
                target_name="SKU-Beta",
            )
            self.assertGreaterEqual(inv["invalidated_count"], 1)

            # Delete on Redis stack (previously raised ValueError!)
            del_res = await svc.delete_user_memory(
                app_name="t_red:redis_app",
                user_id="u_red",
                episode_id=seattle_red[0]["episode_id"],
            )
            self.assertEqual(del_res["status"], "deleted")
        finally:
            keys = [k async for k in r.scan_iter(match=f"{prefix}:*")]
            if keys:
                await r.delete(*keys)
            await svc.close()


if __name__ == "__main__":
    asyncio.run(unittest.main())
