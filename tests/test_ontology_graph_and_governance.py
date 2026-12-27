from __future__ import annotations

from pathlib import Path
from typing import Sequence

import httpx
import pytest
from pydantic import BaseModel

from agentic_memory_sdk import (
    AppMemoryManifest,
    CompiledTBox,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    DomainPackLoader,
    DomainPackSpec,
    EntityResolutionGuard,
    ExtractedEntity,
    ExtractedFact,
    ExtractionMode,
    ExtractionPayload,
    GovernanceTier,
    GraphFactReadResult,
    GraphVertexUpsert,
    InMemoryUnifiedAdapter,
    MemoryScope,
    PIIScrubber,
    PlatformOntologyRegistrar,
    PlatformTenantContext,
    RedisPlaybookAndWorkingAdapter,
    RelationRule,
    RemoteCompositeMemoryService,
    RuleBasedMockExtractorAdapter,
    SmartMemoryClassifier,
    UpperConceptType,
    create_mcp_server,
    create_memory_platform_app,
    get_adk_memory_tools,
)
from agentic_memory_sdk.service import Event, types


def _make_event(text: str, author: str = "user") -> Event:
    return Event(
        author=author,
        content=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
    )



@pytest.mark.asyncio
async def test_domain_agnostic_loader_json_pydantic_and_turtle():
    """Verifies that arbitrary domains can be loaded via JSON, Pydantic models, or OWL Turtle (.ttl)."""
    repo_root = Path(__file__).parent.parent

    # 1. Load SRE Domain Pack from JSON
    sre_pack = DomainPackLoader.from_json_file(
        repo_root / "examples" / "domain_packs" / "sre_incident_ops.json"
    )
    assert sre_pack.domain_name == "sre_infra"
    assert sre_pack.relations["DEPLOYED_IN_PRIMARY"].is_functional is True
    assert sre_pack.relations["DEPENDS_ON"].is_transitive is True

    # 2. Load Clinical Trials Domain Pack from JSON
    clinical_pack = DomainPackLoader.from_json_file(
        repo_root / "examples" / "domain_packs" / "healthcare_clinical.json"
    )
    assert clinical_pack.domain_name == "clinical_trials"
    assert clinical_pack.relations["CURRENT_PHASE"].is_functional is True

    # 3. Load Custom Domain Pack from Python Pydantic classes
    class Ticket(BaseModel):
        id: str

    class SupportAgent(BaseModel):
        name: str

    pyd_pack = DomainPackLoader.from_pydantic_models(
        pack_id="helpdesk@v1.0",
        entity_models=[
            (Ticket, UpperConceptType.EVENT),
            (SupportAgent, UpperConceptType.ACTOR),
        ],
        relations=[
            RelationRule(
                predicate="HANDLED_BY",
                domain_class="Ticket",
                range_class="SupportAgent",
                is_functional=True,
            )
        ],
    )
    assert pyd_pack.classes["Ticket"] == "p:Event"
    assert pyd_pack.relations["HANDLED_BY"].is_functional is True

    # 4. Load OWL/RDFS Turtle (.ttl) file
    ttl_text = (
        repo_root / "examples" / "domain_packs" / "payments_tbox.ttl"
    ).read_text(encoding="utf-8")
    ttl_pack = DomainPackLoader.from_turtle("payments@v2.1", ttl_text)
    assert "Microservice" in ttl_pack.classes
    assert ttl_pack.relations["DEPLOYED_IN_PRIMARY"].is_functional is True


@pytest.mark.asyncio
async def test_bitemporal_conflict_invalidation_and_point_in_time_travel():
    """
    Verifies:
      - Subclass hierarchy validation (Microservice -> SoftwareAsset -> Asset)
      - Functional property (`is_functional=True`) automatically closes `t_invalid` on old edge
      - Non-functional property (`is_functional=False`) keeps multiple active edges
      - Point-in-time historical queries (`as_of_iso`) recover the superseded state
    """
    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=64)
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=True,
    )
    registrar = PlatformOntologyRegistrar(store)

    repo_root = Path(__file__).parent.parent
    sre_pack = DomainPackLoader.from_json_file(
        repo_root / "examples" / "domain_packs" / "sre_incident_ops.json"
    )
    registrar.register_domain_pack(sre_pack)

    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="sre_agent",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["sre_infra@v1.2"],
        )
    )

    # Turn 1 (Jan 2026): Auth-Service deployed in us-east-1 and reads from DB-1
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="Auth-Service",
                    entity_class="Microservice",
                    summary="Authentication microservice",
                ),
                ExtractedEntity(
                    canonical_name="us-east-1",
                    entity_class="CloudRegion",
                    summary="US East region",
                ),
                ExtractedEntity(
                    canonical_name="Aurora-01",
                    entity_class="DatabaseCluster",
                    summary="Primary relational DB",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="Auth-Service",
                    source_class="Microservice",
                    predicate="DEPLOYED_IN_PRIMARY",
                    target_entity="us-east-1",
                    target_class="CloudRegion",
                    fact_summary="Auth-Service runs in us-east-1",
                    valid_from="2026-01-15T00:00:00Z",
                ),
                ExtractedFact(
                    source_entity="Auth-Service",
                    source_class="Microservice",
                    predicate="READS_FROM",
                    target_entity="Aurora-01",
                    target_class="DatabaseCluster",
                    fact_summary="Auth-Service reads from Aurora-01",
                    valid_from="2026-01-15T00:00:00Z",
                ),
            ],
        )
    )
    await service.add_events_to_memory(
        app_name="t1:sre_agent",
        user_id="u1",
        events=[_make_event("Auth-Service is in us-east-1 and reads from Aurora-01")],
    )

    # Turn 2 (Nov 2026): Auth-Service fails over to us-west-2 and adds Replica-02
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="Auth-Service",
                    entity_class="Microservice",
                    summary="Authentication microservice",
                ),
                ExtractedEntity(
                    canonical_name="us-west-2",
                    entity_class="CloudRegion",
                    summary="US West region",
                ),
                ExtractedEntity(
                    canonical_name="Replica-02",
                    entity_class="DatabaseCluster",
                    summary="Read replica DB",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="Auth-Service",
                    source_class="Microservice",
                    predicate="DEPLOYED_IN_PRIMARY",
                    target_entity="us-west-2",
                    target_class="CloudRegion",
                    fact_summary="Auth-Service failed over to us-west-2",
                    valid_from="2026-11-01T00:00:00Z",
                ),
                ExtractedFact(
                    source_entity="Auth-Service",
                    source_class="Microservice",
                    predicate="READS_FROM",
                    target_entity="Replica-02",
                    target_class="DatabaseCluster",
                    fact_summary="Auth-Service also reads from Replica-02",
                    valid_from="2026-11-01T00:00:00Z",
                ),
            ],
        )
    )
    await service.add_events_to_memory(
        app_name="t1:sre_agent",
        user_id="u1",
        events=[_make_event("Auth-Service failed over to us-west-2 and added Replica-02")],
    )

    # Active query should show us-west-2 (NOT us-east-1) and BOTH Aurora-01 and Replica-02
    active_resp = await service.search_memory(
        app_name="t1:sre_agent", user_id="u1", query="Auth-Service deployment and databases"
    )
    graph_text = active_resp.memories[0].content.parts[0].text
    assert "us-west-2" in graph_text
    assert "(us-east-1)" not in graph_text
    assert "Aurora-01" in graph_text
    assert "Replica-02" in graph_text

    # Point-in-time historical query for June 2026 should show us-east-1 and NOT us-west-2
    historical_resp = await service.search_memory(
        app_name="t1:sre_agent",
        user_id="u1",
        query="Auth-Service deployment",
        as_of_iso="2026-06-01T00:00:00Z",
    )
    hist_text = historical_resp.memories[0].content.parts[0].text
    assert "(us-east-1)" in hist_text
    assert "(us-west-2)" not in hist_text


@pytest.mark.asyncio
async def test_two_bucket_shacl_overflow_and_multi_tenant_isolation():
    """
    Verifies:
      - Valid domain facts land in `domain:t1:customer_crm` (shared across CRM apps)
      - Invalid/emergent classes or low-confidence facts are quarantined to `app:t1:crm_bot_a`
      - `crm_bot_b` (in the same domain) sees the governed `domain:t1:customer_crm` facts,
        but CANNOT see `crm_bot_a`'s quarantined overflow or private episodes!
      - Tenant `t2` CANNOT see anything from Tenant `t1`.
    """
    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=64)
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=True,
    )
    registrar = PlatformOntologyRegistrar(store)

    repo_root = Path(__file__).parent.parent
    crm_pack = DomainPackLoader.from_json_file(
        repo_root / "examples" / "domain_packs" / "customer_crm.json"
    )
    registrar.register_domain_pack(crm_pack)

    for bot in ("crm_bot_a", "crm_bot_b"):
        await registrar.register_adk_app(
            AppMemoryManifest(
                tenant_id="t1",
                app_name=bot,
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["customer_crm@v2.0"],
                allow_emergent_overflow=True,
                min_domain_confidence=0.85,
            )
        )

    # `crm_bot_a` extracts 1 valid domain fact + 1 novel/unregistered entity class ("QuantumWidget")
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="GlobalCorp",
                    entity_class="CustomerAccount",
                    summary="Enterprise customer GlobalCorp",
                    confidence=0.95,
                ),
                ExtractedEntity(
                    canonical_name="Enterprise-Platinum",
                    entity_class="SubscriptionPlan",
                    summary="Platinum subscription plan",
                    confidence=0.95,
                ),
                ExtractedEntity(
                    canonical_name="SecretPrototypeX",
                    entity_class="UnregisteredExperimentalClass",
                    summary="Experimental feature mentioned in chat",
                    confidence=0.92,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="GlobalCorp",
                    source_class="CustomerAccount",
                    predicate="SUBSCRIBED_TO_TIER",
                    target_entity="Enterprise-Platinum",
                    target_class="SubscriptionPlan",
                    fact_summary="GlobalCorp is on the Enterprise-Platinum plan",
                    confidence=0.95,
                ),
                ExtractedFact(
                    source_entity="GlobalCorp",
                    source_class="CustomerAccount",
                    predicate="INVENTED_PREDICATE",
                    target_entity="SecretPrototypeX",
                    target_class="UnregisteredExperimentalClass",
                    fact_summary="GlobalCorp asked about SecretPrototypeX",
                    confidence=0.90,
                ),
            ],
        )
    )

    await service.add_events_to_memory(
        app_name="t1:crm_bot_a",
        user_id="alice",
        events=[_make_event("GlobalCorp upgraded to Enterprise-Platinum and asked about SecretPrototypeX")],
    )

    # 1. `crm_bot_a` can see BOTH the shared domain fact AND its own `app:t1:crm_bot_a` overflow fact
    res_a = await service.search_memory(
        app_name="t1:crm_bot_a", user_id="alice", query="GlobalCorp SecretPrototypeX"
    )
    text_a = res_a.memories[0].content.parts[0].text
    assert "[domain:t1:customer_crm] (GlobalCorp) -[SUBSCRIBED_TO_TIER]-> (Enterprise-Platinum)" in text_a
    assert "[app:t1:crm_bot_a] (GlobalCorp) -[RELATED_TO]-> (SecretPrototypeX)" in text_a

    # 2. `crm_bot_b` (different app in the same `customer_crm` domain) sees the governed domain fact,
    #    but is strictly blocked from seeing `crm_bot_a`'s private overflow or episodic turns!
    res_b = await service.search_memory(
        app_name="t1:crm_bot_b", user_id="bob", query="GlobalCorp SecretPrototypeX"
    )
    text_b = res_b.memories[0].content.parts[0].text
    assert "[domain:t1:customer_crm] (GlobalCorp) -[SUBSCRIBED_TO_TIER]-> (Enterprise-Platinum)" in text_b
    assert "SecretPrototypeX" not in text_b
    assert len(res_b.memories) == 1  # No private episodes from `crm_bot_a` leaked

    # 3. Tenant `t2` sees zero memories
    res_t2 = await service.search_memory(
        app_name="t2:crm_bot_a", user_id="alice", query="GlobalCorp"
    )
    assert len(res_t2.memories) == 0


@pytest.mark.asyncio
async def test_edge_cases_pii_circuit_breaker_and_gdpr_purge():
    """
    Verifies:
      - Edge 7: PII / API keys are scrubbed before embedding and extraction
      - Edge 5: Graph DB outage triggers circuit breaker fallback to verified seed summaries
      - Edge 8: GDPR `purge_user_lineage` cascades deletion across episodes and derived graph edges
    """
    raw = "My SSN is 123-45-6789 and api_key='sk-1234567890abcdef12345678'."
    scrubbed = PIIScrubber.scrub(raw)
    assert "123-45-6789" not in scrubbed
    assert "[REDACTED_SSN]" in scrubbed
    assert "sk-1234567890abcdef12345678" not in scrubbed

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=64)
    extractor = RuleBasedMockExtractorAdapter()

    # Broken Graph Adapter to simulate Neptune / Neo4j outage
    class BrokenGraphAdapter(InMemoryUnifiedAdapter):
        async def expand_active_subgraph(
            self,
            ctx: PlatformTenantContext,
            seed_vertex_ids: Sequence[str],
            as_of_iso: str | None = None,
            max_hops: int = 2,
            limit: int = 25,
        ) -> list[GraphFactReadResult]:
            raise ConnectionError("Simulated Graph DB cluster timeout")

    broken_graph = BrokenGraphAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=broken_graph,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=False,
    )

    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="Project-Apollo",
                    entity_class="p:Concept",
                    summary="Next-gen platform migration initiative",
                )
            ],
            facts=[],
        )
    )
    await service.add_events_to_memory(
        app_name="t1:notes_app",
        user_id="user_99",
        events=[_make_event("Working on Project-Apollo with SSN 123-45-6789")],
    )

    # Search when Graph is down -> Degrades gracefully to Seed Cache without failing the ADK turn
    resp = await service.search_memory(
        app_name="t1:notes_app", user_id="user_99", query="Project-Apollo"
    )
    assert len(resp.memories) >= 1
    assert "GRAPH_DEGRADED_FALLBACK_MODE" in resp.memories[0].content.parts[0].text
    assert "Project-Apollo" in resp.memories[0].content.parts[0].text

    # GDPR Purge removes all user episodes
    purged = await service.purge_user_lineage(app_name="t1:notes_app", user_id="user_99")
    assert len(purged) == 1
    assert len(store.episodes) == 0


@pytest.mark.asyncio
async def test_hardened_entity_resolution_guard_multihop_outbox_and_mcp():
    """
    Verifies all 5 pre-PyPI hardening upgrades:
      1. `EntityResolutionGuard` prevents false-merging of distinct identifiers (`us-east-1` vs `us-east-2`,
         `aurora-01` vs `aurora-02`) even under 0.99 vector similarity, while merging `Checkout API` and `checkout-api`.
      2. Multi-hop (`max_hops=2`) subgraph traversal discovers 2-hop chains (`Gateway-API -> Checkout-API -> Aurora-01`).
      3. Background Outbox Worker (`start_outbox_worker` / `stop_outbox_worker`) drains queued graph writes asynchronously.
      4. `create_mcp_server` (`FastMCP`) and `get_adk_memory_tools` expose full MCP & ADK tool surfaces.
    """
    # 1. Unit check on EntityResolutionGuard
    assert EntityResolutionGuard.can_merge("us-east-1", "us-east-2", 0.99, 0.91) is False
    assert EntityResolutionGuard.can_merge("aurora-01", "aurora-02", 0.98, 0.91) is False
    assert EntityResolutionGuard.can_merge("phase-2", "phase-3", 0.97, 0.91) is False
    assert EntityResolutionGuard.can_merge("Checkout API", "checkout-api", 0.80, 0.91) is True
    assert EntityResolutionGuard.can_merge("Payment Gateway", "Payment Gateway Service", 0.94, 0.91) is True

    # 2. End-to-end check with Constant-Vector Embedder (simulating 1.0 cosine similarity between all entities)
    class ConstantHighSimEmbedder:
        async def embed(self, text: str) -> list[float]:
            return [0.5] * 16

    store = InMemoryUnifiedAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=ConstantHighSimEmbedder(),
        extractor_adapter=extractor,
        sync_outbox_immediately=False,  # Test async background worker!
    )
    registrar = PlatformOntologyRegistrar(store)
    repo_root = Path(__file__).parent.parent
    sre_pack = DomainPackLoader.from_json_file(
        repo_root / "examples" / "domain_packs" / "sre_incident_ops.json"
    )
    registrar.register_domain_pack(sre_pack)
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="sre_topology_agent",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["sre_infra@v1.2"],
        )
    )

    # Start background outbox worker with fast 50ms interval
    await service.start_outbox_worker(interval_sec=0.05)
    try:
        extractor.enqueue(
            ExtractionPayload(
                entities=[
                    ExtractedEntity(
                        canonical_name="api-gateway-01",
                        entity_class="Microservice",
                        summary="Edge ingress gateway 01",
                    ),
                    ExtractedEntity(
                        canonical_name="api-gateway-02",
                        entity_class="Microservice",
                        summary="Edge ingress gateway 02 (must NOT merge with 01 despite 1.0 cosine sim)",
                    ),
                    ExtractedEntity(
                        canonical_name="checkout-service",
                        entity_class="Microservice",
                        summary="Middle tier checkout microservice",
                    ),
                    ExtractedEntity(
                        canonical_name="aurora-orders-01",
                        entity_class="DatabaseCluster",
                        summary="Backend Aurora database cluster",
                    ),
                ],
                facts=[
                    ExtractedFact(
                        source_entity="api-gateway-01",
                        source_class="Microservice",
                        predicate="DEPENDS_ON",
                        target_entity="checkout-service",
                        target_class="Microservice",
                        fact_summary="api-gateway-01 depends on checkout-service",
                    ),
                    ExtractedFact(
                        source_entity="checkout-service",
                        source_class="Microservice",
                        predicate="READS_FROM",
                        target_entity="aurora-orders-01",
                        target_class="DatabaseCluster",
                        fact_summary="checkout-service reads from aurora-orders-01",
                    ),
                ],
            )
        )

        await service.add_events_to_memory(
            app_name="t1:sre_topology_agent",
            user_id="sre_1",
            events=[_make_event("api-gateway-01 depends on checkout-service which reads from aurora-orders-01")],
        )

        # Wait briefly for background outbox worker to drain pending graph batch
        import asyncio

        for _ in range(20):
            if not store.outbox:
                break
            await asyncio.sleep(0.03)
        assert len(store.outbox) == 0, "Background outbox worker should have drained the outbox"

        # Verify `api-gateway-01` and `api-gateway-02` were NOT merged into one vertex despite 1.0 cosine similarity
        canonical_names = {s.canonical_name for s in store.seeds.values()}
        assert "api-gateway-01" in canonical_names
        assert "api-gateway-02" in canonical_names

        # Verify 1-hop vs 2-hop expansion starting strictly from `api-gateway-01`
        ctx = await store.resolve_context("t1", "sre_topology_agent", "sre_1")
        gw1_vid = GraphVertexUpsert.deterministic_id(
            "t1", "domain:t1:sre_infra", "Microservice", "api-gateway-01"
        )
        hop1_facts = await store.expand_active_subgraph(ctx, [gw1_vid], max_hops=1)
        assert len(hop1_facts) == 1
        assert hop1_facts[0].target_name == "checkout-service"

        hop2_facts = await store.expand_active_subgraph(ctx, [gw1_vid], max_hops=2)
        assert len(hop2_facts) == 2
        hop2_targets = {f.target_name for f in hop2_facts}
        assert "checkout-service" in hop2_targets
        assert "aurora-orders-01" in hop2_targets

        # Verify FastMCP Server creation and ADK tools helper
        mcp_server = create_mcp_server(service, registrar)
        assert mcp_server is not None

        adk_tools = get_adk_memory_tools(
            service, default_app_name="t1:sre_topology_agent", default_user_id="sre_1"
        )
        assert len(adk_tools) == 8
        recall_res = await adk_tools[0](query="api-gateway-01")
        assert len(recall_res["memories"]) >= 1
    finally:
        await service.stop_outbox_worker()


@pytest.mark.asyncio
async def test_smart_memory_classification_cross_app_user_sharing_and_auto_maintenance():
    """
    Verifies:
      1. Smart Memory Classification (`SmartMemoryClassifier` + `MemoryScope`):
         - Ephemeral chitchat ("ok", "thanks!") is flagged as ephemeral and skips LLM extraction.
         - User preferences (`p:UserPreference` / `PREFERS`) route to `user:{tenant}:{user_id}` and
           follow the SAME user across different domain apps (`crm_agent` -> `sre_agent`), while remaining
           invisible to other users (`bob`).
      2. Behind-the-scenes Auto-Summarization & Auto-Cleanup (`run_memory_maintenance`):
         - Prunes ephemeral chitchat episodes.
         - Compacts multi-turn session episodes into a single `[AUTO_SESSION_SUMMARY]` record.
         - Cleans up stale low-confidence (`< 0.55`) emergent overflow edges.
    """
    assert SmartMemoryClassifier.is_ephemeral_turn("Thanks!") is True
    assert SmartMemoryClassifier.is_ephemeral_turn("ok sounds good") is True
    assert SmartMemoryClassifier.is_ephemeral_turn("checkout-api is down in us-east-1") is False
    # Contextual confirmation check: "Yes" or "ok" after a question is NOT dropped!
    assert (
        SmartMemoryClassifier.is_ephemeral_turn(
            "Yes", preceding_text="Should I fail checkout-api over to us-west-2?"
        )
        is False
    )

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=64)
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=True,
    )
    registrar = PlatformOntologyRegistrar(store)
    repo_root = Path(__file__).parent.parent
    registrar.register_domain_pack(
        DomainPackLoader.from_json_file(repo_root / "examples" / "domain_packs" / "customer_crm.json")
    )
    registrar.register_domain_pack(
        DomainPackLoader.from_json_file(repo_root / "examples" / "domain_packs" / "sre_incident_ops.json")
    )

    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="crm_agent",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["customer_crm@v2.0"],
        )
    )
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="sre_agent",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["sre_infra@v1.2"],
        )
    )

    # 1. User `alice` tells `crm_agent` her personal communication preference + a noisy low-confidence rumour
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="Alice",
                    entity_class="p:Actor",
                    summary="VP of Engineering Alice",
                    scope=MemoryScope.USER_GLOBAL,
                ),
                ExtractedEntity(
                    canonical_name="Concise-Markdown-Tables",
                    entity_class="p:UserPreference",
                    summary="Prefers executive updates formatted as concise markdown tables",
                    scope=MemoryScope.USER_GLOBAL,
                ),
                ExtractedEntity(
                    canonical_name="Unverified-Rumour-Node",
                    entity_class="UnknownClass",
                    summary="Low-confidence rumor",
                    confidence=0.40,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="Alice",
                    source_class="p:Actor",
                    predicate="PREFERS",
                    target_entity="Concise-Markdown-Tables",
                    target_class="p:UserPreference",
                    fact_summary="Alice prefers concise markdown tables in all responses",
                    confidence=0.95,
                    scope=MemoryScope.USER_GLOBAL,
                ),
                ExtractedFact(
                    source_entity="Alice",
                    source_class="p:Actor",
                    predicate="HEARD_RUMOUR",
                    target_entity="Unverified-Rumour-Node",
                    target_class="UnknownClass",
                    fact_summary="Low confidence rumor",
                    confidence=0.40,
                ),
            ],
        )
    )
    await service.add_events_to_memory(
        app_name="t1:crm_agent",
        user_id="alice",
        session_id="sess_alice_1",
        events=[
            _make_event("I always prefer concise markdown tables in responses."),
            _make_event("Understood, I will format summaries as markdown tables.", author="crm_agent"),
            _make_event("Also check ACME renewal pipeline for Q4."),
            _make_event("ACME Q4 renewal pipeline is on track.", author="crm_agent"),
            _make_event("Thanks!"),  # Ephemeral chitchat!
        ],
    )

    # 2. Verify cross-app user preference sharing:
    #    When `alice` talks to `sre_agent` (a completely different domain!), `sre_agent` sees `user:t1:alice`
    sre_alice = await service.search_memory(
        app_name="t1:sre_agent",
        user_id="alice",
        query="Alice Concise-Markdown-Tables preference",
    )
    sre_alice_text = sre_alice.memories[0].content.parts[0].text
    assert "[user:t1:alice] (Alice) -[PREFERS]-> (Concise-Markdown-Tables)" in sre_alice_text

    # 3. Verify User Isolation: when `bob` talks to `sre_agent` or `crm_agent`, Bob CANNOT see Alice's preference!
    sre_bob = await service.search_memory(
        app_name="t1:sre_agent",
        user_id="bob",
        query="Alice Concise-Markdown-Tables preference",
    )
    assert len(sre_bob.memories) == 0

    # 3.5. Verify LLM-based ephemeral classification on a long 14-word pleasantry that bypasses word-count heuristics!
    extractor.enqueue(
        ExtractionPayload(
            is_ephemeral_chitchat=True,
            classification_reason="Multi-sentence weekend pleasantry with no durable facts",
            entities=[],
            facts=[],
        )
    )
    await service.add_events_to_memory(
        app_name="t1:crm_agent",
        user_id="alice",
        session_id="sess_alice_1",
        events=[
            _make_event(
                "Hey everyone, hope you all have a wonderful weekend ahead and talk Monday!"
            )
        ],
    )
    assert store.episodes[-1].metadata.get("ephemeral") is True
    assert (
        store.episodes[-1].metadata.get("ephemeral_reason")
        == "Multi-sentence weekend pleasantry with no durable facts"
    )

    # 4. Run behind-the-scenes Auto-Summarization & Auto-Cleanup
    stats = await service.run_memory_maintenance(
        min_episodes_to_compact=4,
        min_overflow_confidence=0.55,
    )
    assert stats["pruned_ephemeral_episodes"] == 2
    assert stats["compacted_raw_episodes"] == 4
    assert stats["summaries_created"] == 1
    assert stats["pruned_low_confidence_overflow_edges"] == 1
    assert len(store.episodes) == 1
    assert store.episodes[0].metadata["is_summary"] is True
    assert "[AUTO_SESSION_SUMMARY (4 turns)]" in store.episodes[0].content_text


@pytest.mark.asyncio
async def test_ontology_review_auto_evolution_from_overflow_and_audit_provenance():
    """
    Verifies:
      1. Rich Layer 0 Defaults (`CompiledTBox()`): Zero-config agents automatically have
         functional `HAS_STATUS`, `ASSIGNED_TO`, `OWNED_BY`, `LOCATED_IN` and transitive `DEPENDS_ON`, `PART_OF`.
      2. Top-Down Ontology Review (`review_and_refine_domain_pack`): Automatically anchors unrooted classes
         under Layer 0 `UpperConceptType`, normalizes predicates, infers `is_functional=True` / `is_transitive=True`,
         repairs missing domain/range classes, and logs an `OntologyAuditLogEntry`.
      3. Bottom-Up Schema Evolution (`evolve_app_ontology_from_overflow`): Promotes high-confidence
         quarantined overflow classes & predicates into the live TBox and promotes the quarantined ABox
         vertices/edges while keeping `source_episode_id`, `t_valid`, `t_created`, and `user_id` provenance intact!
    """
    # 1. Verify rich Layer 0 defaults out-of-the-box
    default_tbox = CompiledTBox()
    assert default_tbox.relations["HAS_STATUS"].is_functional is True
    assert default_tbox.relations["ASSIGNED_TO"].is_functional is True
    assert default_tbox.relations["DEPENDS_ON"].is_transitive is True

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=64)
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=True,
    )
    registrar = PlatformOntologyRegistrar(store)

    # 2. Top-Down Review of an incomplete/imperfect DomainPackSpec submitted by a service team
    draft_pack = DomainPackSpec(
        pack_id="logistics@v1.0",
        domain_name="logistics",
        version="1.0.0",
        classes={
            "ShipmentOrder": "",  # Unanchored!
            "CarrierAgent": "owl:Thing",  # Unanchored!
        },
        relations={
            "assigned-to-primary": RelationRule(
                predicate="assigned-to-primary",
                domain_class="ShipmentOrder",
                range_class="WarehouseFacility",  # Missing from classes!
                is_functional=False,  # Author forgot is_functional=True on a primary relation!
            ),
            "depends-on": RelationRule(
                predicate="depends-on",
                domain_class="ShipmentOrder",
                range_class="ShipmentOrder",
                is_transitive=False,  # Author forgot is_transitive=True!
            ),
        },
    )
    refined_pack, review_audit = registrar.review_and_refine_domain_pack(draft_pack, tenant_id="t1")
    assert refined_pack.version == "1.0.1"
    assert refined_pack.classes["CarrierAgent"] == "p:Actor"
    assert refined_pack.classes["WarehouseFacility"] == "p:Object"
    assert refined_pack.relations["ASSIGNED_TO_PRIMARY"].is_functional is True
    assert refined_pack.relations["DEPENDS_ON"].is_transitive is True
    assert review_audit.action == "LLM_REVIEW_AND_REFINE"
    assert len(review_audit.modifications_summary) >= 4

    # 3. Bottom-Up Evolution from Quarantined Overflow with Full Provenance Preservation
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="logistics_bot",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["logistics@v1.0"],
            allow_emergent_overflow=True,
        )
    )

    # During runtime, agent encounters a novel class `AutonomousDroneService` and predicate `DEPLOYED_IN_PRIMARY`
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="Drone-Alpha-01",
                    entity_class="AutonomousDroneService",  # Not in logistics@v1.0 yet!
                    summary="Heavy-lift delivery drone",
                    confidence=0.92,
                ),
                ExtractedEntity(
                    canonical_name="Hub-East-01",
                    entity_class="WarehouseFacility",
                    summary="Eastern fulfillment hub",
                    confidence=0.95,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="Drone-Alpha-01",
                    source_class="AutonomousDroneService",
                    predicate="deployed-in-primary",  # Not in logistics@v1.0 yet!
                    target_entity="Hub-East-01",
                    target_class="WarehouseFacility",
                    fact_summary="Drone-Alpha-01 is deployed in Hub-East-01",
                    confidence=0.92,
                    valid_from="2026-11-10T00:00:00Z",
                )
            ],
        )
    )
    await service.add_events_to_memory(
        app_name="t1:logistics_bot",
        user_id="ops_lead",
        events=[_make_event("Drone-Alpha-01 is deployed in Hub-East-01")],
    )

    # Before evolution: edge is quarantined in `app:t1:logistics_bot` as `RELATED_TO`
    assert store.edges[0]["namespace"] == "app:t1:logistics_bot"
    assert store.edges[0]["predicate"] == "RELATED_TO"
    original_ep_id = store.edges[0]["source_episode_id"]
    original_t_valid = store.edges[0]["t_valid"]
    original_t_created = store.edges[0]["t_created"]

    # Trigger behind-the-scenes Bottom-Up Ontology Evolution!
    evolve_audit = await service.evolve_app_ontology_from_overflow(
        "t1:logistics_bot",
        min_confidence_to_promote=0.80,
        registrar=registrar,
    )
    assert evolve_audit.action == "AUTO_EVOLVE_FROM_OVERFLOW"
    assert evolve_audit.new_version == "1.1.0"
    assert evolve_audit.added_or_modified_classes["AutonomousDroneService"] == "p:Object"
    assert "DEPLOYED_IN_PRIMARY" in evolve_audit.added_or_modified_relations
    assert evolve_audit.added_or_modified_relations["DEPLOYED_IN_PRIMARY"]["is_functional"] is True
    assert evolve_audit.source_episode_ids == [original_ep_id]

    # Verify quarantined edge was promoted to `domain:t1:logistics` with 100% intact provenance!
    promoted_edge = store.edges[0]
    assert promoted_edge["namespace"] == "domain:t1:logistics"
    assert promoted_edge["predicate"] == "DEPLOYED_IN_PRIMARY"
    assert promoted_edge["source_episode_id"] == original_ep_id
    assert promoted_edge["t_valid"] == original_t_valid
    assert promoted_edge["t_created"] == original_t_created
    assert promoted_edge["source_app"] == "logistics_bot"
    assert promoted_edge["user_id"] == "ops_lead"


@pytest.mark.asyncio
async def test_hot_path_vs_sleep_time_batch_extraction_and_redis_playbook_cache():
    """
    Verifies:
      1. Both `ExtractionMode.HOT` and `ExtractionMode.SLEEP_TIME` are supported per-app or per-call:
         - In `SLEEP_TIME` mode, 3 separate `add_events_to_memory` turns commit in <10ms with ZERO
           LLM extraction calls (`len(store.seeds) == 0`).
         - When `run_memory_maintenance()` runs, all 3 pending turns are batch-extracted in 1 single
           LLM call (`sleep_time_extracted_batches == 1`, `sleep_time_extracted_episodes == 3`)!
      2. `RedisPlaybookAndWorkingAdapter` (`register_playbook`):
         - Caches and reinforces proven Tier 3 procedural playbooks (`trigger_intent -> workflow_steps`)
           and automatically injects `[MATCHED_PROCEDURAL_PLAYBOOKS]` on `search_memory()`.
    """
    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=64)
    extractor = RuleBasedMockExtractorAdapter()
    playbook_cache = RedisPlaybookAndWorkingAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        playbook_adapter=playbook_cache,
        sync_outbox_immediately=True,
    )
    registrar = PlatformOntologyRegistrar(store)
    repo_root = Path(__file__).parent.parent
    registrar.register_domain_pack(
        DomainPackLoader.from_json_file(
            repo_root / "examples" / "domain_packs" / "sre_incident_ops.json"
        )
    )

    # Register `sre_batch_bot` with `ExtractionMode.SLEEP_TIME`
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="sre_batch_bot",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["sre_infra@v1.2"],
            extraction_mode=ExtractionMode.SLEEP_TIME,
        )
    )

    # Queue only ONE extraction payload to prove 3 hot turns only consume 1 batched LLM call during sleep-time!
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="billing-worker",
                    entity_class="Microservice",
                    summary="Async billing worker service",
                ),
                ExtractedEntity(
                    canonical_name="us-east-1",
                    entity_class="CloudRegion",
                    summary="AWS US East 1",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="billing-worker",
                    source_class="Microservice",
                    predicate="DEPLOYED_IN_PRIMARY",
                    target_entity="us-east-1",
                    target_class="CloudRegion",
                    fact_summary="billing-worker runs in us-east-1",
                )
            ],
        )
    )

    # Ingest 3 separate turns on the hot path -> Should defer extraction!
    for msg in (
        "Investigating billing-worker latency.",
        "Confirmed billing-worker is deployed in us-east-1.",
        "Restarted billing-worker pods.",
    ):
        await service.add_events_to_memory(
            app_name="t1:sre_batch_bot",
            user_id="sre_oncall",
            session_id="sess_batch_1",
            events=[_make_event(msg)],
        )

    # Verify zero graph vertices were extracted on the hot path and queued_payloads still has the 1 item!
    assert len(store.seeds) == 0
    assert len(extractor.queued_payloads) == 1

    # Now run Sleep-Time Maintenance -> Batches all 3 pending turns into 1 LLM call!
    maint_stats = await service.run_memory_maintenance(min_episodes_to_compact=10)
    assert maint_stats["sleep_time_extracted_batches"] == 1
    assert maint_stats["sleep_time_extracted_episodes"] == 3
    assert len(extractor.queued_payloads) == 0
    assert len(store.seeds) == 2
    assert len(store.edges) == 1

    # Register a reusable Tier 3 Agent Playbook (reinforced twice)
    await service.register_playbook(
        app_name="t1:sre_batch_bot",
        user_id="sre_oncall",
        trigger_intent="billing-worker us-east-1 pod restart runbook",
        workflow_steps=["drain_envoy_ingress", "kubectl_rollout_restart", "verify_prometheus_p99"],
        resolution_summary="Drain Envoy before rolling restart of billing-worker in us-east-1",
    )
    pb = await service.register_playbook(
        app_name="t1:sre_batch_bot",
        user_id="sre_oncall",
        trigger_intent="billing-worker us-east-1 pod restart runbook",
        workflow_steps=["drain_envoy_ingress", "kubectl_rollout_restart", "verify_prometheus_p99"],
        resolution_summary="Drain Envoy before rolling restart of billing-worker in us-east-1",
    )
    assert pb.success_count == 2

    # Search memory -> Should recall BOTH `[MATCHED_PROCEDURAL_PLAYBOOKS]` AND `[ACTIVE_ONTOLOGY_GRAPH_FACTS]`!
    recall = await service.search_memory(
        app_name="t1:sre_batch_bot",
        user_id="sre_oncall",
        query="billing-worker us-east-1 pod restart runbook",
    )
    authors = [m.author for m in recall.memories]
    assert "platform_playbook_cache" in authors
    assert "platform_knowledge_graph" in authors
    pb_text = recall.memories[0].content.parts[0].text
    assert "drain_envoy_ingress -> kubectl_rollout_restart -> verify_prometheus_p99" in pb_text
    assert "verified=2x" in pb_text


@pytest.mark.asyncio
async def test_autonomous_ontology_induction_canonicalization_and_empirical_cardinality():
    """
    Verifies all 4 Autonomous Ontology Discovery & Evolution upgrades:
      1. LLM Extractor Two-Bucket Prompt instructs models to emit descriptive PascalCase classes
         and UPPER_SNAKE_CASE predicates when `allow_emergent_overflow=True`.
      2. Class & Predicate Canonicalization (`ColdChainShipments` / `cold_chain_shipment` -> `ColdChainShipment`,
         `shippedViaCarrier` -> `SHIPPED_VIA_CARRIER`) + Multi-Domain Layer-0 Upper Ontology parent inference
         (Retail, Healthcare, Supply Chain, Finance, SRE).
      3. Multi-occurrence `min_support_count` gating + Empirical ABox Graph Cardinality inference
         (`1:1` functional vs. `1:N` multi-valued) in `evolve_app_ontology_from_overflow`.
      4. Cold-Start Autonomous Domain Pack Induction (`induce_domain_pack`) across SDK, FastAPI REST
         (`POST /v1/domains/packs/induce`), and MCP (`induce_domain_pack`).
    """
    from agentic_memory_sdk.llm_extractors import GeminiOntologyExtractorAdapter

    # 1. Verify Two-Bucket Discovery Prompt vs Strict Closed-World Prompt
    open_tbox = CompiledTBox(allow_emergent_overflow=True)
    closed_tbox = CompiledTBox(allow_emergent_overflow=False)
    open_prompt = GeminiOntologyExtractorAdapter.build_tbox_system_instruction(open_tbox)
    closed_prompt = GeminiOntologyExtractorAdapter.build_tbox_system_instruction(closed_tbox)
    assert "EMERGENT ONTOLOGY DISCOVERY" in open_prompt
    assert "PascalCase" in open_prompt
    assert "STRICT CLOSED-WORLD TBOX MODE" in closed_prompt

    # 2. Verify Canonicalization & Expanded Multi-Domain Layer-0 Alignment
    assert PlatformOntologyRegistrar.canonicalize_class_name("cold_chain_shipments") == "ColdChainShipment"
    assert PlatformOntologyRegistrar.canonicalize_class_name("ColdChainShipments") == "ColdChainShipment"
    assert PlatformOntologyRegistrar.canonicalize_class_name("ReturnPolicies") == "ReturnPolicy"
    assert PlatformOntologyRegistrar.canonicalize_class_name("OrderStatus") == "OrderStatus"
    assert PlatformOntologyRegistrar.canonicalize_predicate_name("shippedViaCarrier") == "SHIPPED_VIA_CARRIER"

    assert PlatformOntologyRegistrar.infer_upper_concept_parent("FulfillmentWarehouse") == "p:Object"
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("AttendingPhysician") == "p:Actor"
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("ColdChainShipment") == "p:Event"
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("LoyaltyTier") == "p:Concept"

    # Empirical 1:N observation overrides non-explicit functional assumption, while >=3 1:1 pairs infer functional
    func_1_to_1, _ = PlatformOntologyRegistrar.infer_relation_flags(
        "HANDLED_BY_COURIER",
        observed_pairs=[("SHP-1", "COUR-A"), ("SHP-2", "COUR-B"), ("SHP-3", "COUR-A")],
    )
    assert func_1_to_1 is True
    func_1_to_n, _ = PlatformOntologyRegistrar.infer_relation_flags(
        "INCLUDES_SKU",
        observed_pairs=[("ORD-1", "SKU-1"), ("ORD-1", "SKU-2")],
    )
    assert func_1_to_n is False

    # 3. Verify `min_support_count=2` gating + synonym pooling in `evolve_app_ontology_from_overflow`
    store = InMemoryUnifiedAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=extractor,
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t_induce",
            app_name="cold_chain_agent",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            allow_emergent_overflow=True,
        )
    )

    # Turn 1: `ColdChainShipments` appears once, `NoiseArtifact` appears once
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="SHP-901",
                    entity_class="ColdChainShipments",
                    summary="Vaccine cold chain shipment 901",
                    confidence=0.92,
                ),
                ExtractedEntity(
                    canonical_name="NOISE-1",
                    entity_class="OneOffHallucination",
                    summary="Single-occurrence noise entity",
                    confidence=0.85,
                ),
            ],
            facts=[],
        )
    )
    await service.add_events_to_memory(
        app_name="t_induce:cold_chain_agent",
        user_id="ops_1",
        events=[_make_event("ColdChainShipments SHP-901 departed")],
    )

    # Turn 2: `cold_chain_shipment` appears a second time (pools with `ColdChainShipments` -> support=2!)
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="SHP-902",
                    entity_class="cold_chain_shipment",
                    summary="Biologics cold chain shipment 902",
                    confidence=0.94,
                ),
            ],
            facts=[],
        )
    )
    await service.add_events_to_memory(
        app_name="t_induce:cold_chain_agent",
        user_id="ops_1",
        events=[_make_event("cold_chain_shipment SHP-902 departed")],
    )

    # Evolve with min_support_count=2: `ColdChainShipment` (support=2) is promoted, `OneOffHallucination` (support=1) stays quarantined!
    audit = await service.evolve_app_ontology_from_overflow(
        "t_induce:cold_chain_agent",
        min_confidence_to_promote=0.80,
        min_support_count=2,
        registrar=registrar,
    )
    assert "ColdChainShipment" in audit.added_or_modified_classes
    assert audit.added_or_modified_classes["ColdChainShipment"] == "p:Event"
    assert "OneOffHallucination" not in audit.added_or_modified_classes

    # 4. Verify Cold-Start Autonomous Domain Pack Induction (`induce_domain_pack`) via FastAPI & MCP
    app = create_memory_platform_app(
        service=service, registrar=registrar, enable_outbox_worker=False
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://127.0.0.1",
    ) as client:
        remote_client = RemoteCompositeMemoryService(
            base_url="http://127.0.0.1", http_client=client
        )
        induced_res = await remote_client.induce_domain_pack(
            domain_name="supply_chain_auto",
            transcripts=[
                "Order ORD-501 shipped from FC-Seattle-01 and includes SKU-100 and SKU-200.",
                "Order ORD-502 shipped from FC-Reno-02 and includes SKU-300.",
                "Microservice order-router-01 depends on inventory-service-01 and deployed in us-west-2.",
            ],
            min_support_count=1,
            auto_register=True,
        )
        assert induced_res["status"] == "induced_and_registered"
        pack_data = induced_res["pack"]
        assert pack_data["classes"]["CustomerOrder"] == "p:Event"
        assert pack_data["classes"]["FulfillmentCenter"] == "p:Object"
        assert pack_data["classes"]["ProductSku"] == "p:Object"
        assert pack_data["relations"]["SHIPPED_FROM_PRIMARY"]["is_functional"] is True
        assert pack_data["relations"]["INCLUDES_SKU"]["is_functional"] is False
        assert pack_data["relations"]["DEPENDS_ON"]["is_transitive"] is True

        # Also test MCP `induce_domain_pack` via `/v1/mcp/call`
        mcp_induce = await client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "induce_domain_pack",
                "arguments": {
                    "domain_name": "secops_auto",
                    "transcripts": [
                        "Incident INC-9001 affects payment-gateway-01 and mitigated by Patch(KB-5501)."
                    ],
                },
            },
        )
        assert mcp_induce.status_code == 200
        mcp_pack = mcp_induce.json()["result"]["pack"]
        assert "IncidentEvent" in mcp_pack["classes"]
        assert "MITIGATED_BY" in mcp_pack["relations"]


@pytest.mark.asyncio
async def test_sql_ddl_ossie_yaml_check_answerable_and_steward_certification():
    """
    Verifies the 3 lightweight capabilities inspired by NVIDIA Auto-Ontology:
      1. `DomainPackLoader.from_sql_ddl()` and `POST /v1/domains/packs/sql-ddl`:
         Parses relational `CREATE TABLE` DDL, foreign keys, and bridge tables into
         a Layer-1 `DomainPackSpec` anchored under Layer 0 Upper Ontology.
      2. `DomainPackLoader.from_ossie_yaml()` and `POST /v1/domains/packs/ossie`:
         Parses Apache Ossie / BI Semantic Model YAML (`terms`, `synonyms`, `relationships`,
         `sql_attributes`) into a Layer-1 `DomainPackSpec`.
      3. `check_answerable()` across SDK, FastAPI (`POST /v1/memory/check-answerable`),
         `RemoteCompositeMemoryService`, and MCP (`check_answerable`):
         Accurately distinguishes `ANSWERABLE` (coverage=1.0), `PARTIAL` (e.g., order covered
         but "ad spend" missing from ontology and memory), and `UNANSWERABLE` (coverage=0.0).
      4. Steward Certification (`certify_domain_pack`) across SDK, FastAPI, and MCP.
    """
    # 1. Test `DomainPackLoader.from_sql_ddl` directly
    sample_ddl = """
    CREATE TABLE sales.customers (
        customer_id TEXT PRIMARY KEY,
        full_name TEXT NOT NULL
    );
    CREATE TABLE warehouse.fulfillment_centers (
        fc_id TEXT PRIMARY KEY,
        region_code TEXT NOT NULL
    );
    CREATE TABLE warehouse.stock_items (
        sku_id TEXT PRIMARY KEY,
        item_name TEXT NOT NULL
    );
    CREATE TABLE sales.customer_orders (
        order_id TEXT PRIMARY KEY,
        customer_id TEXT REFERENCES sales.customers(customer_id),
        primary_fc_id TEXT REFERENCES warehouse.fulfillment_centers(fc_id)
    );
    CREATE TABLE sales.order_lines (
        line_id TEXT PRIMARY KEY,
        FOREIGN KEY (order_id) REFERENCES sales.customer_orders(order_id),
        FOREIGN KEY (sku_id) REFERENCES warehouse.stock_items(sku_id)
    );
    """
    sql_pack = DomainPackLoader.from_sql_ddl("wwi_sales@1.0.0", sample_ddl)
    assert sql_pack.classes["Customer"] == "p:Actor"
    assert sql_pack.classes["CustomerOrder"] == "p:Event"
    assert sql_pack.classes["FulfillmentCenter"] == "p:Object"
    assert sql_pack.classes["StockItem"] == "p:Object"
    assert sql_pack.relations["HAS_CUSTOMER"].domain_class == "CustomerOrder"
    assert sql_pack.relations["HAS_CUSTOMER"].range_class == "Customer"
    assert sql_pack.relations["HAS_CUSTOMER"].is_functional is True
    assert sql_pack.relations["HAS_PRIMARY_FC"].is_functional is True
    # Bridge table `order_lines` synthesizes `INCLUDES_STOCK_ITEM` (many-to-many -> is_functional=False)
    assert "INCLUDES_STOCK_ITEM" in sql_pack.relations
    assert sql_pack.relations["INCLUDES_STOCK_ITEM"].is_functional is False

    # 2. Test `DomainPackLoader.from_ossie_yaml` directly
    sample_ossie_yaml = """
terms:
  - name: CustomerOrder
    synonyms: [purchase_order, invoice, sales_order]
  - name: FulfillmentCenter
    synonyms: [warehouse, depot]
  - name: LoyaltyTier
    synonyms: [membership_level, vip_tier]
relationships:
  - name: SHIPPED_FROM_PRIMARY
    source: CustomerOrder
    target: FulfillmentCenter
    cardinality: many_to_one
  - name: ENROLLED_IN_TIER
    source: RetailCustomer
    target: LoyaltyTier
    cardinality: many_to_one
"""
    ossie_pack = DomainPackLoader.from_ossie_yaml(
        "retail_ossie@1.0.0", sample_ossie_yaml
    )
    assert "CustomerOrder" in ossie_pack.classes
    assert "RetailCustomer" in ossie_pack.classes
    assert "purchase_order" in ossie_pack.synonyms["CustomerOrder"]
    assert ossie_pack.relations["SHIPPED_FROM_PRIMARY"].is_functional is True
    assert ossie_pack.relations["ENROLLED_IN_TIER"].is_functional is True

    # 3. End-to-End FastAPI + RemoteClient + MCP test for SQL DDL, Ossie, Certification & `check_answerable`
    store = InMemoryUnifiedAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=extractor,
    )
    registrar = PlatformOntologyRegistrar(store)
    app = create_memory_platform_app(
        service=service, registrar=registrar, enable_outbox_worker=False
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://127.0.0.1",
    ) as client:
        remote_client = RemoteCompositeMemoryService(
            base_url="http://127.0.0.1", http_client=client
        )

        # Register via REST `/v1/domains/packs/sql-ddl` & `/v1/domains/packs/ossie`
        ddl_resp = await remote_client.register_domain_pack_from_sql_ddl(
            "wwi_sales@1.0.0", sample_ddl
        )
        assert ddl_resp["status"] == "reviewed_and_registered"

        ossie_resp = await remote_client.register_domain_pack_from_ossie(
            "retail_ossie@1.0.0", sample_ossie_yaml
        )
        assert ossie_resp["status"] == "reviewed_and_registered"
        assert ossie_resp["certified"] is False

        # Certify `retail_ossie@1.0.0` via REST `/v1/domains/packs/certify`
        cert_resp = await remote_client.certify_domain_pack(
            "retail_ossie@1.0.0", certified_by="chief_data_steward"
        )
        assert cert_resp["status"] == "certified"
        assert cert_resp["certified"] is True
        assert cert_resp["certified_by"] == "chief_data_steward"

        # Onboard app subscribed to `retail_ossie@1.0.0` and ingest order ORD-88410
        await remote_client.register_manifest(
            AppMemoryManifest(
                tenant_id="nordstrom",
                app_name="analytics_concierge",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["retail_ossie@1.0.0"],
            )
        )
        extractor.enqueue(
            ExtractionPayload(
                entities=[
                    ExtractedEntity(
                        canonical_name="ORD-88410",
                        entity_class="CustomerOrder",
                        summary="Order ORD-88410 shipped from FC-Seattle-01",
                    ),
                    ExtractedEntity(
                        canonical_name="FC-Seattle-01",
                        entity_class="FulfillmentCenter",
                        summary="Primary Seattle fulfillment center",
                    ),
                ],
                facts=[
                    ExtractedFact(
                        source_entity="ORD-88410",
                        source_class="CustomerOrder",
                        predicate="SHIPPED_FROM_PRIMARY",
                        target_entity="FC-Seattle-01",
                        target_class="FulfillmentCenter",
                        fact_summary="Order ORD-88410 shipped from FC-Seattle-01",
                    )
                ],
            )
        )
        await remote_client.add_events_to_memory(
            app_name="nordstrom:analytics_concierge",
            user_id="analyst_maya",
            events=[_make_event("Order ORD-88410 shipped from FC-Seattle-01.")],
        )

        # Case A: Fully Answerable Question (100% coverage)
        ans_full = await remote_client.check_answerable(
            app_name="nordstrom:analytics_concierge",
            user_id="analyst_maya",
            query="Where was order ORD-88410 shipped from?",
        )
        assert ans_full["answerable"] is True
        assert ans_full["status"] == "ANSWERABLE"
        assert ans_full["coverage_score"] == 1.0
        assert "ORD-88410" in ans_full["matched_entities"]

        # Case B: Partial Coverage Question (asks about 'ad spend' which is not in the ontology or memory!)
        ans_partial = await remote_client.check_answerable(
            app_name="nordstrom:analytics_concierge",
            user_id="analyst_maya",
            query="What was the ad spend for order ORD-88410?",
        )
        assert ans_partial["answerable"] is False
        assert ans_partial["status"] == "PARTIAL"
        assert 0.0 < ans_partial["coverage_score"] < 1.0
        assert "ad spend" in ans_partial["unmatched_concepts"]

        # Case C: Completely Unanswerable Question (0.0 coverage) via MCP `check_answerable`
        mcp_unans = await client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "check_answerable",
                "arguments": {
                    "app_name": "nordstrom:analytics_concierge",
                    "user_id": "analyst_maya",
                    "query": "What is the payroll tax and carbon footprint in Antarctica?",
                },
            },
        )
        assert mcp_unans.status_code == 200
        unans_res = mcp_unans.json()["result"]
        assert unans_res["answerable"] is False
        assert unans_res["status"] == "UNANSWERABLE"
        assert unans_res["coverage_score"] == 0.0


@pytest.mark.asyncio
async def test_layer0_cognitive_memory_primitives_guardrails_hypotheses_lessons_and_goals():
    """
    Verifies the 6 expanded Layer-0 Cognitive Memory Primitives & Runtime Contracts:
      1. `p:PolicyGuardrail` (`MUST_NOT_EXECUTE`, `REQUIRES_APPROVAL_FOR`, `CONSTRAINED_BY_POLICY`):
         Auto-detected by `SmartMemoryClassifier`, pinned against session compaction, and boosted
         in `TokenBudgetSerializer.compute_salience`.
      2. `p:WorkingHypothesis` (`HYPOTHESIZES_CAUSE`, `ASSUMES_STATE`):
         Prevents Epistemic Collapse—an unconfirmed hypothesis on a functional predicate (`HAS_STATUS`)
         NEVER invalidates the confirmed functional edge, and gets tagged `[UNCONFIRMED_HYPOTHESIS]`.
      3. `p:EpisodicLesson` (`LEARNED_FROM_FAILURE`, `AVOIDS_PITFALL`, `CORRECTED_BY_USER`):
         Pinned against session compaction and given top salience priority.
      4. `p:ProspectiveGoal` (`HAS_PENDING_GOAL`, `HAS_GOAL_STATUS`, `BLOCKED_BY`):
         Functional lifecycle transitions (`PENDING` -> `COMPLETED`) supersede prior goal states.
      5. `p:QuantitativeMetric` (`MEASURED_AT_VALUE`, `HAS_THRESHOLD`) & `p:SpatialLocation`:
         Functional metric measurement superseding and head-noun Layer-0 alignment.
    """
    from agentic_memory_sdk.governance import TokenBudgetSerializer

    # 1. Verify Head-Noun Alignment for all new Layer-0 Cognitive Classes
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("ComplianceGuardrail") == "p:PolicyGuardrail"
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("RootCauseHypothesis") == "p:WorkingHypothesis"
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("PostmortemLesson") == "p:EpisodicLesson"
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("MigrationGoal") == "p:ProspectiveGoal"
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("LatencyMetric") == "p:QuantitativeMetric"
    assert PlatformOntologyRegistrar.infer_upper_concept_parent("DeliveryVenue") == "p:SpatialLocation"

    store = InMemoryUnifiedAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=extractor,
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t_cog",
            app_name="cognitive_agent",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
        )
    )

    # 2. Verify Epistemic Collapse Protection (`p:WorkingHypothesis` never invalidates a confirmed functional edge!)
    # Step 2a: Ingest confirmed functional fact: (ORD-500) -[HAS_STATUS]-> (DELIVERED)
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-500", entity_class="p:Event", summary="Order 500"),
                ExtractedEntity(canonical_name="DELIVERED", entity_class="p:Concept", summary="Confirmed delivered status"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-500",
                    source_class="p:Event",
                    predicate="HAS_STATUS",
                    target_entity="DELIVERED",
                    target_class="p:Concept",
                    fact_summary="ORD-500 confirmed delivered at locker",
                    confidence=0.95,
                )
            ],
        )
    )
    await service.add_events_to_memory(
        app_name="t_cog:cognitive_agent",
        user_id="u1",
        session_id="cog_sess",
        events=[_make_event("Order ORD-500 is confirmed DELIVERED.")],
    )

    # Step 2b: Ingest an unconfirmed WorkingHypothesis on the SAME functional predicate HAS_STATUS!
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-500", entity_class="p:Event", summary="Order 500"),
                ExtractedEntity(
                    canonical_name="LOST_IN_TRANSIT_THEORY",
                    entity_class="p:WorkingHypothesis",
                    summary="Unconfirmed theory that parcel was lost",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-500",
                    source_class="p:Event",
                    predicate="HAS_STATUS",
                    target_entity="LOST_IN_TRANSIT_THEORY",
                    target_class="p:Concept",
                    fact_summary="Hypothesis: ORD-500 might be lost in transit (unconfirmed)",
                    confidence=0.90,
                )
            ],
        )
    )
    await service.add_events_to_memory(
        app_name="t_cog:cognitive_agent",
        user_id="u1",
        session_id="cog_sess",
        events=[_make_event("Hypothesis: ORD-500 might be lost in transit (unconfirmed).")],
    )

    # Verify the confirmed `(ORD-500) -[HAS_STATUS]-> (DELIVERED)` edge is STILL ACTIVE!
    active_edges = [
        e for e in store.edges if e["tenant_id"] == "t_cog" and e["t_invalid"] == "ACTIVE"
    ]
    delivered_edges = [
        e for e in active_edges if e["predicate"] == "HAS_STATUS" and "DELIVERED" in e["fact_summary"] or "confirmed delivered" in e["fact_summary"]
    ]
    assert len(delivered_edges) == 1, "Confirmed functional edge must NOT be invalidated by a WorkingHypothesis!"
    hyp_edges = [
        e for e in active_edges if "[UNCONFIRMED_HYPOTHESIS]" in e["fact_summary"]
    ]
    assert len(hyp_edges) == 1

    # 3. Verify Compaction Immunity for `p:PolicyGuardrail`, `p:EpisodicLesson`, and `p:ProspectiveGoal`
    await service.add_events_to_memory(
        app_name="t_cog:cognitive_agent",
        user_id="u1",
        session_id="compact_sess",
        events=[
            _make_event("Policy Guardrail: Must never restart aurora-ledger-01 during market hours."),
            _make_event("Lesson learned: Do not use DHL for Alaska locker deliveries; use FedEx."),
            _make_event("Prospective goal: Follow up when WH-Dallas-02 scans parcel."),
            _make_event("Routine status check 1: conveyor nominal."),
            _make_event("Routine status check 2: temperature nominal."),
            _make_event("Routine status check 3: scanner nominal."),
        ],
    )
    maint = await service.run_memory_maintenance(min_episodes_to_compact=3)
    assert maint["compacted_raw_episodes"] == 3  # Only the 3 routine status checks were compacted!

    remaining_texts = [ep.content_text for ep in store.episodes if ep.session_id == "compact_sess"]
    assert any("Policy Guardrail: Must never restart aurora-ledger-01" in t for t in remaining_texts)
    assert any("Lesson learned: Do not use DHL" in t for t in remaining_texts)
    assert any("Prospective goal: Follow up when WH-Dallas-02" in t for t in remaining_texts)
    assert any("[AUTO_SESSION_SUMMARY (3 turns)]" in t for t in remaining_texts)

    # 4. Verify Salience Ranking: Guardrail / Lesson > Standard Fact > Unconfirmed Hypothesis
    guardrail_fact = GraphFactReadResult(
        source_name="aurora-ledger-01",
        source_class="p:Object",
        predicate="CONSTRAINED_BY_POLICY",
        target_name="No-Market-Hours-Restart",
        target_class="p:PolicyGuardrail",
        fact_summary="Never restart during market hours",
        t_valid="2026-11-21T00:00:00Z",
        t_invalid="ACTIVE",
        namespace="app:t_cog:cognitive_agent",
        confidence=0.90,
    )
    standard_fact = GraphFactReadResult(
        source_name="aurora-ledger-01",
        source_class="p:Object",
        predicate="LOCATED_IN",
        target_name="us-east-1",
        target_class="p:Object",
        fact_summary="Located in us-east-1",
        t_valid="2026-11-21T00:00:00Z",
        t_invalid="ACTIVE",
        namespace="app:t_cog:cognitive_agent",
        confidence=0.90,
    )
    hypothesis_fact = GraphFactReadResult(
        source_name="aurora-ledger-01",
        source_class="p:Object",
        predicate="HYPOTHESIZES_CAUSE",
        target_name="Noisy-Neighbor",
        target_class="p:WorkingHypothesis",
        fact_summary="[UNCONFIRMED_HYPOTHESIS] Suspected noisy neighbor",
        t_valid="2026-11-21T00:00:00Z",
        t_invalid="ACTIVE",
        namespace="app:t_cog:cognitive_agent",
        confidence=0.90,
    )
    assert TokenBudgetSerializer.compute_salience(guardrail_fact) > TokenBudgetSerializer.compute_salience(standard_fact)
    assert TokenBudgetSerializer.compute_salience(standard_fact) > TokenBudgetSerializer.compute_salience(hypothesis_fact)
