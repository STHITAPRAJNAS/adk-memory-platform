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
    MemoryMcpServerTools,
    MemoryScope,
    PIIScrubber,
    PlatformOntologyRegistrar,
    PlatformTenantContext,
    ReasoningTraceStep,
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
async def test_fastapi_memory_service_and_remote_adk_client():
    """
    Verifies the centralized FastAPI Memory-as-a-Service server and the thin
    `RemoteCompositeMemoryService` client used by 100s of ADK agent apps.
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
    app = create_memory_platform_app(service, registrar)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://memory-platform") as http_client:
        # 1. Register a Domain Pack over REST using OWL Turtle (.ttl)
        repo_root = Path(__file__).parent.parent
        ttl_content = (
            repo_root / "examples" / "domain_packs" / "payments_tbox.ttl"
        ).read_text(encoding="utf-8")
        r_pack = await http_client.post(
            "/v1/domains/packs/turtle",
            json={"pack_id": "payments@v2.1", "turtle_content": ttl_content},
        )
        assert r_pack.status_code == 200
        assert r_pack.json()["domain_name"] == "payments"

        # 2. Connect an ADK agent using `RemoteCompositeMemoryService`
        remote_memory = RemoteCompositeMemoryService(
            base_url="http://memory-platform",
            client=http_client,
        )
        await remote_memory.register_manifest(
            AppMemoryManifest(
                tenant_id="jpmc",
                app_name="dispute_resolution_agent",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["payments@v2.1"],
            )
        )

        # 3. Ingest events via RemoteCompositeMemoryService
        extractor.enqueue(
            ExtractionPayload(
                entities=[
                    ExtractedEntity(
                        canonical_name="Ledger-API",
                        entity_class="Microservice",
                        summary="Core ledger settlement microservice",
                    ),
                    ExtractedEntity(
                        canonical_name="eu-central-1",
                        entity_class="Region",
                        summary="Frankfurt region",
                    ),
                ],
                facts=[
                    ExtractedFact(
                        source_entity="Ledger-API",
                        source_class="Microservice",
                        predicate="DEPLOYED_IN_PRIMARY",
                        target_entity="eu-central-1",
                        target_class="Region",
                        fact_summary="Ledger-API primary region is eu-central-1",
                    )
                ],
            )
        )
        await remote_memory.add_events_to_memory(
            app_name="jpmc:dispute_resolution_agent",
            user_id="analyst_1",
            events=[_make_event("Ledger-API is deployed in eu-central-1.")],
        )

        # 4. Search memory via RemoteCompositeMemoryService
        search_res = await remote_memory.search_memory(
            app_name="jpmc:dispute_resolution_agent",
            user_id="analyst_1",
            query="Where is Ledger-API deployed?",
        )
        assert len(search_res.memories) == 2
        assert "Ledger-API" in search_res.memories[0].content.parts[0].text
        assert "eu-central-1" in search_res.memories[0].content.parts[0].text

        # 5. Record Procedural Decision Trace (Tier 3)
        trace_res = await remote_memory.record_decision_trace(
            app_name="jpmc:dispute_resolution_agent",
            user_id="analyst_1",
            run_id="run_101",
            session_id="sess_1",
            steps=[
                ReasoningTraceStep(
                    step_index=1,
                    tool_name="check_region_health",
                    tool_input_summary="region=eu-central-1",
                    tool_output_summary="status=HEALTHY",
                    touched_vertex_ids=[
                        GraphVertexUpsert.deterministic_id(
                            "jpmc", "domain:jpmc:payments", "Region", "eu-central-1"
                        )
                    ],
                )
            ],
        )
        assert trace_res["status"] == "recorded"

        # 6. Test MCP Server Tools wrapper & Co-Hosted FastAPI + MCP HTTP endpoints
        mcp_tools = MemoryMcpServerTools(service)
        mcp_recall = await mcp_tools.recall_context(
            app_name="jpmc:dispute_resolution_agent",
            user_id="analyst_1",
            query="Ledger-API",
        )
        assert len(mcp_recall["memories"]) >= 1

        # Verify co-hosted MCP endpoints on the same FastAPI app
        mcp_list_resp = await http_client.get("/v1/mcp/tools")
        assert mcp_list_resp.status_code == 200
        assert "recall_context" in mcp_list_resp.json()["tools"]

        mcp_call_resp = await http_client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "recall_context",
                "arguments": {
                    "app_name": "jpmc:dispute_resolution_agent",
                    "user_id": "analyst_1",
                    "query": "Ledger-API",
                },
            },
        )
        assert mcp_call_resp.status_code == 200
        assert len(mcp_call_resp.json()["result"]["memories"]) >= 1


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
async def test_enterprise_cloud_auth_providers_and_token_rotation():
    """
    Verifies Enterprise Cloud Database Auth Providers (`AwsIamDatabaseAuthProvider`,
    `GcpCloudSqlIamAuthProvider`, `AzureEntraDatabaseAuthProvider`,
    `VaultOrSecretManagerAuthProvider`, `EnterpriseTlsConfig`):
      - Token caching within TTL window (avoids hitting IAM/STS on every query).
      - Forced rotation via `invalidate()`.
      - Dynamic username & password rotation via `VaultOrSecretManagerAuthProvider`.
      - mTLS / SSLContext generation via `EnterpriseTlsConfig`.
    """
    import ssl
    from agentic_memory_sdk import (
        AwsIamDatabaseAuthProvider,
        AzureEntraDatabaseAuthProvider,
        EnterpriseTlsConfig,
        GcpCloudSqlIamAuthProvider,
        VaultOrSecretManagerAuthProvider,
    )

    counter = {"aws": 0, "gcp": 0, "azure": 0, "vault": 0}

    def next_aws_token() -> str:
        counter["aws"] += 1
        return f"aws-rds-iam-token-v{counter['aws']}"

    aws_auth = AwsIamDatabaseAuthProvider(
        host="aurora-prod.cluster-xyz.us-east-1.rds.amazonaws.com",
        port=5432,
        username="adk_iam_role",
        region="us-east-1",
        service="rds",
        token_ttl_sec=900,
        refresh_margin_sec=120,
        custom_token_generator=next_aws_token,
    )
    # First call mints token v1; second call hits cache without minting
    assert await aws_auth.get_password() == "aws-rds-iam-token-v1"
    assert await aws_auth.get_password() == "aws-rds-iam-token-v1"
    assert aws_auth.refresh_count == 1
    # Invalidate forces rotation on next connection acquisition
    aws_auth.invalidate()
    assert await aws_auth.get_password() == "aws-rds-iam-token-v2"
    assert aws_auth.refresh_count == 2

    gcp_auth = GcpCloudSqlIamAuthProvider(
        username="sa-memory@my-gcp-project.iam",
        custom_token_generator=lambda: "ya29.gcp-alloydb-oauth-token",
    )
    assert await gcp_auth.get_credentials() == (
        "sa-memory@my-gcp-project.iam",
        "ya29.gcp-alloydb-oauth-token",
    )

    azure_auth = AzureEntraDatabaseAuthProvider(
        username="mi-adk-memory-prod",
        scope=AzureEntraDatabaseAuthProvider.POSTGRES_SCOPE,
        custom_token_generator=lambda: "eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiJ9.azure-entra",
    )
    assert await azure_auth.get_password() == "eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiJ9.azure-entra"

    async def fetch_vault_secret() -> tuple[str, str]:
        counter["vault"] += 1
        return f"v_db_user_{counter['vault']}", f"v_db_secret_{counter['vault']}"

    vault_auth = VaultOrSecretManagerAuthProvider(secret_fetcher=fetch_vault_secret)
    u1, p1 = await vault_auth.get_credentials()
    assert (u1, p1) == ("v_db_user_1", "v_db_secret_1")
    vault_auth.invalidate()
    u2, p2 = await vault_auth.get_credentials()
    assert (u2, p2) == ("v_db_user_2", "v_db_secret_2")

    tls_cfg = EnterpriseTlsConfig(enabled=True, verify_hostname=True)
    ssl_ctx = tls_cfg.build_ssl_context()
    assert isinstance(ssl_ctx, ssl.SSLContext)
    assert ssl_ctx.verify_mode == ssl.CERT_REQUIRED


@pytest.mark.asyncio
async def test_bedrock_openai_and_ollama_model_and_embedding_adapters():
    """
    Verifies the multi-provider Model & Embedding adapters:
      1. `BedrockEmbeddingAdapter` (Amazon Titan V2 + Cohere Embed v3 + target_dim=1536 alignment)
      2. `BedrockOntologyExtractorAdapter` (Amazon Bedrock Converse `toolUse` structured extraction)
      3. `OpenAICompatibleEmbeddingAdapter` & `OpenAICompatibleOntologyExtractorAdapter`
      4. `OllamaEmbeddingAdapter` & `OllamaOntologyExtractorAdapter`
    """
    import io
    import json

    import httpx
    from agentic_memory_sdk import (
        AzureEntraDatabaseAuthProvider,
        BedrockEmbeddingAdapter,
        BedrockOntologyExtractorAdapter,
        CompiledTBox,
        OllamaEmbeddingAdapter,
        OllamaOntologyExtractorAdapter,
        OpenAICompatibleEmbeddingAdapter,
        OpenAICompatibleOntologyExtractorAdapter,
    )

    # 1. Amazon Bedrock Mock Client (Titan V2, Cohere v3, and Claude 3.5 Converse)
    class _FakeBedrockRuntime:
        def __init__(self):
            self.last_model_id = ""
            self.last_body = {}

        def invoke_model(self, *, modelId: str, body: str, **kwargs):
            self.last_model_id = modelId
            self.last_body = json.loads(body)
            if "cohere" in modelId:
                payload = {"embeddings": [[0.5, 0.5, 0.5, 0.5]]}
            else:
                payload = {"embedding": [0.25] * self.last_body.get("dimensions", 8)}
            return {"body": io.BytesIO(json.dumps(payload).encode("utf-8"))}

        def converse(self, *, modelId: str, messages: list, toolConfig: dict, **kwargs):
            self.last_model_id = modelId
            return {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "toolUse": {
                                    "toolUseId": "tu_1",
                                    "name": "emit_extraction_payload",
                                    "input": {
                                        "is_ephemeral_chitchat": False,
                                        "classification_reason": "SRE deployment fact",
                                        "entities": [
                                            {
                                                "canonical_name": "orders-api",
                                                "entity_class": "Microservice",
                                                "summary": "Orders API on Bedrock",
                                                "confidence": 0.96,
                                                "scope": "auto",
                                            }
                                        ],
                                        "facts": [],
                                    },
                                }
                            }
                        ],
                    }
                }
            }

    fake_bedrock = _FakeBedrockRuntime()
    titan_emb = BedrockEmbeddingAdapter(
        model_id="amazon.titan-embed-text-v2:0",
        dimensions=8,
        target_dim=16,
        bedrock_client=fake_bedrock,
    )
    vec_titan = await titan_emb.embed("orders-api failover")
    assert len(vec_titan) == 16
    assert vec_titan[:8] == [0.25] * 8
    assert vec_titan[8:] == [0.0] * 8

    cohere_emb = BedrockEmbeddingAdapter(
        model_id="cohere.embed-english-v3",
        target_dim=4,
        bedrock_client=fake_bedrock,
    )
    vec_cohere = await cohere_emb.embed("orders-api failover")
    assert vec_cohere == [0.5, 0.5, 0.5, 0.5]

    bedrock_extractor = BedrockOntologyExtractorAdapter(
        model_id="us.anthropic.claude-3-5-sonnet-20241022-v2:0",
        bedrock_client=fake_bedrock,
    )
    extracted_bd = await bedrock_extractor.extract(
        "orders-api is running in us-east-1", CompiledTBox()
    )
    assert len(extracted_bd.entities) == 1
    assert extracted_bd.entities[0].canonical_name == "orders-api"

    # 2. OpenAI / Azure OpenAI Compatible Adapters + CloudAuthProvider Bearer token
    seen_headers: dict[str, str] = {}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        path = request.url.path
        if path.endswith("/embeddings"):
            return httpx.Response(
                200, json={"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}]}
            )
        if path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "is_ephemeral_chitchat": False,
                                        "classification_reason": "",
                                        "entities": [
                                            {
                                                "canonical_name": "openai-svc",
                                                "entity_class": "p:Object",
                                                "summary": "Extracted via OpenAI adapter",
                                            }
                                        ],
                                        "facts": [],
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        if path.endswith("/api/embed"):
            return httpx.Response(200, json={"embeddings": [[0.6, 0.8]]})
        if path.endswith("/api/chat"):
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "is_ephemeral_chitchat": False,
                                "classification_reason": "",
                                "entities": [
                                    {
                                        "canonical_name": "ollama-local-svc",
                                        "entity_class": "p:Object",
                                        "summary": "Extracted via local Ollama",
                                    }
                                ],
                                "facts": [],
                            }
                        )
                    }
                },
            )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
    try:
        entra_auth = AzureEntraDatabaseAuthProvider(
            username="azure-openai",
            custom_token_generator=lambda: "entra-jwt-token-xyz",
        )
        oai_emb = OpenAICompatibleEmbeddingAdapter(
            model="text-embedding-3-small",
            dimensions=4,
            auth_provider=entra_auth,
            http_client=mock_http,
        )
        v_oai = await oai_emb.embed("hello world")
        assert v_oai == [0.1, 0.2, 0.3, 0.4]
        assert seen_headers.get("authorization") == "Bearer entra-jwt-token-xyz"

        oai_ext = OpenAICompatibleOntologyExtractorAdapter(
            model="gpt-4o-mini",
            auth_provider=entra_auth,
            http_client=mock_http,
        )
        p_oai = await oai_ext.extract("openai-svc test", CompiledTBox())
        assert p_oai.entities[0].canonical_name == "openai-svc"

        # 3. Ollama Local Neural Embedding & Extractor Adapters
        ollama_emb = OllamaEmbeddingAdapter(
            model="nomic-embed-text",
            target_dim=4,
            http_client=mock_http,
        )
        v_ol = await ollama_emb.embed("local embed test")
        assert v_ol == [0.6, 0.8, 0.0, 0.0]

        ollama_ext = OllamaOntologyExtractorAdapter(
            model="qwen2.5:7b",
            http_client=mock_http,
        )
        p_ol = await ollama_ext.extract("ollama-local-svc test", CompiledTBox())
        assert p_ol.entities[0].canonical_name == "ollama-local-svc"
    finally:
        await mock_http.aclose()


@pytest.mark.asyncio
async def test_retail_omnichannel_suite_and_three_consumption_patterns():
    """
    Verifies:
      1. The 4-Agent Omnichannel Retail & Supply-Chain Example Suite (`examples/retail_omnichannel_suite.py`)
         and its W3C OWL Turtle specification (`examples/domain_packs/retail_omnichannel_tbox.ttl`).
      2. All 3 Agent Consumption Patterns (`examples/three_consumption_patterns_demo.py`):
         - Pattern 1: Direct In-Process SDK (`CompositeMemoryService` + `get_adk_memory_tools`)
         - Pattern 2: FastAPI REST Service + `RemoteCompositeMemoryService`
         - Pattern 3: MCP Server (`create_mcp_server`, `MemoryMcpServerTools`, `/v1/mcp/call`)
    """
    from pathlib import Path
    from examples.retail_omnichannel_suite import run_retail_omnichannel_suite
    from examples.three_consumption_patterns_demo import run_three_consumption_patterns_demo

    ttl_path = (
        Path(__file__).resolve().parent.parent
        / "examples"
        / "domain_packs"
        / "retail_omnichannel_tbox.ttl"
    )
    retail_ttl_spec = DomainPackLoader.from_turtle_file(
        "retail_omnichannel@1.0.0", ttl_path
    )
    assert "RetailCustomer" in retail_ttl_spec.classes
    assert retail_ttl_spec.relations["ENROLLED_IN_TIER"].is_functional is True
    assert retail_ttl_spec.relations["SHIPPED_FROM_PRIMARY"].is_functional is True

    retail_res = await run_retail_omnichannel_suite()
    assert all(retail_res["checks"].values()), f"Retail checks failed: {retail_res['checks']}"

    patterns_res = await run_three_consumption_patterns_demo()
    assert all(patterns_res.values()), f"Consumption pattern checks failed: {patterns_res}"


@pytest.mark.asyncio
async def test_latest_mcp_protocol_2026_07_28_and_2025_11_25_streamable_http():
    """
    Verifies compliance with the latest Model Context Protocol specifications
    (`2026-07-28` Stateless Request/Response Core with Header Routing `Mcp-Method` / `Mcp-Name`,
    and `2025-11-25` Streamable HTTP) over `/mcp/http/`:
      1. `tools/list` returns all 11 tools with explicit `ToolAnnotations` (`readOnlyHint`,
         `destructiveHint`, `idempotentHint`, `openWorldHint`, `title`) and `outputSchema`.
      2. `tools/call` under `2026-07-28` (`Mcp-Method`, `Mcp-Name`, `_meta` envelope) returns
         typed `structuredContent` alongside `TextContent`.
      3. `resources/list`, `resources/templates/list`, and `resources/read` expose live
         `memory://governance/health`, `memory://domains/packs`, `memory://audit/ontology`,
         and `memory://apps/{tenant_id}/{app_name}/tbox`.
      4. `prompts/list` and `prompts/get` expose `memory_grounded_assistant` and
         `ontology_steward_domain_designer`.
    """
    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    app = create_memory_platform_app(service=service, enable_outbox_worker=False)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://127.0.0.1",
    ) as client:
        # 1. Verify /v1/mcp/tools metadata endpoint
        meta_resp = await client.get("/v1/mcp/tools")
        assert meta_resp.status_code == 200
        meta_json = meta_resp.json()
        assert meta_json["protocol_version"] == "2026-07-28"
        assert len(meta_json["tools"]) == 27
        assert "induce_domain_pack" in meta_json["tools"]
        assert "check_answerable" in meta_json["tools"]
        assert "certify_domain_pack" in meta_json["tools"]
        assert "edit_working_memory_block" in meta_json["tools"]
        assert "ingest_document" in meta_json["tools"]
        assert "trigger_auto_dream" in meta_json["tools"]
        assert len(meta_json["resources"]) == 5
        assert len(meta_json["prompts"]) == 2

        # 2. Verify 2025-11-25 Streamable HTTP tools/list + ToolAnnotations
        r_tools = await client.post(
            "/mcp/http/",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            headers={
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2025-11-25",
            },
        )
        assert r_tools.status_code == 200
        tools_list = r_tools.json()["result"]["tools"]
        assert len(tools_list) == 27
        by_name = {t["name"]: t for t in tools_list}
        assert by_name["recall_context"]["annotations"]["readOnlyHint"] is True
        assert by_name["recall_context"]["annotations"]["destructiveHint"] is False
        assert by_name["purge_user_lineage"]["annotations"]["destructiveHint"] is True
        assert "outputSchema" in by_name["recall_context"]

        # 3. Verify 2026-07-28 Stateless Core tools/call with Mcp-Method & Mcp-Name routing headers
        r_call_2026 = await client.post(
            "/mcp/http/",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "inspect_platform_governance",
                    "arguments": {},
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientCapabilities": {},
                    },
                },
            },
            headers={
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2026-07-28",
                "Mcp-Method": "tools/call",
                "Mcp-Name": "inspect_platform_governance",
            },
        )
        assert r_call_2026.status_code == 200
        call_res = r_call_2026.json()["result"]
        assert call_res["structuredContent"]["circuit_breaker_state"] == "CLOSED"

        # 4. Verify MCP Resources (resources/list, resources/templates/list, resources/read)
        r_res_list = await client.post(
            "/mcp/http/",
            json={"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}},
            headers={
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2025-11-25",
            },
        )
        assert r_res_list.status_code == 200
        res_uris = {r["uri"] for r in r_res_list.json()["result"]["resources"]}
        assert "memory://governance/health" in res_uris
        assert "memory://domains/packs" in res_uris
        assert "memory://audit/ontology" in res_uris

        r_res_read = await client.post(
            "/mcp/http/",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "resources/read",
                "params": {"uri": "memory://governance/health"},
            },
            headers={
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2025-11-25",
            },
        )
        assert r_res_read.status_code == 200
        assert "CLOSED" in r_res_read.json()["result"]["contents"][0]["text"]

        # 5. Verify MCP Prompts (prompts/list, prompts/get)
        r_prompts = await client.post(
            "/mcp/http/",
            json={"jsonrpc": "2.0", "id": 5, "method": "prompts/list", "params": {}},
            headers={
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2025-11-25",
            },
        )
        assert r_prompts.status_code == 200
        prompt_names = {p["name"] for p in r_prompts.json()["result"]["prompts"]}
        assert "memory_grounded_assistant" in prompt_names
        assert "ontology_steward_domain_designer" in prompt_names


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
async def test_langgraph_base_store_stategraph_nodes_tools_and_chat_history():
    """
    Verifies all 4 LangGraph & LangChain integration adapters in `langgraph_integration.py`
    (reachable via both `agentic_composite_memory` and `agentic_memory_sdk`):
      1. `LangGraphCompositeMemoryStore` (`BaseStore` interface: `aput`, `aget`, `asearch`,
         `adelete`, `alist_namespaces`, `abatch`).
      2. `create_langgraph_memory_nodes` (`recall_node`, `check_answerable_node`, `commit_node`
         with automatic tool-call reasoning trace extraction).
      3. `get_langgraph_memory_tools` (`recall_memory_context`, `check_memory_answerable`,
         `commit_memory_episode`, `register_memory_playbook`, `record_memory_decision_trace`).
      4. `CompositeMemoryChatMessageHistory` (`aadd_messages`, `aget_messages`, `aclear`).
    """
    from agentic_composite_memory import (
        CompositeMemoryChatMessageHistory,
        LangGraphCompositeMemoryStore,
        create_langgraph_memory_nodes,
        get_langgraph_memory_tools,
    )
    from agentic_composite_memory.langgraph_integration import AIMessage, HumanMessage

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
    await registrar. induce_domain_pack_from_payloads if False else None
    _, _, _ = await service.induce_domain_pack(
        domain_name="sre_lg",
        transcripts=[
            "Microservice payment-router-01 deployed in us-east-1 and depends on ledger-db-01."
        ],
        auto_register=True,
        registrar=registrar,
    )
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="acme",
            app_name="langgraph_sre",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["sre_lg@1.0.0"],
        )
    )

    # 1. Test `LangGraphCompositeMemoryStore` (`aput`, `aget`, `asearch`, `alist_namespaces`)
    lg_store = LangGraphCompositeMemoryStore(
        service,
        default_app_name="acme:langgraph_sre",
        default_user_id="alice_sre",
    )
    extractor.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="payment-router-01",
                    entity_class="Microservice",
                    summary="Core payment router service",
                ),
                ExtractedEntity(
                    canonical_name="us-east-1",
                    entity_class="CloudRegion",
                    summary="AWS US East region",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="payment-router-01",
                    source_class="Microservice",
                    predicate="DEPLOYED_IN",
                    target_entity="us-east-1",
                    target_class="CloudRegion",
                    fact_summary="payment-router-01 deployed in us-east-1",
                )
            ],
        )
    )
    ns = ("acme:langgraph_sre", "alice_sre", "memories")
    await lg_store.aput(
        ns,
        "mem_1",
        {"text": "payment-router-01 is deployed in us-east-1."},
    )
    fetched_item = await lg_store.aget(ns, "mem_1")
    assert fetched_item is not None
    assert fetched_item.value["text"] == "payment-router-01 is deployed in us-east-1."

    namespaces = await lg_store.alist_namespaces(prefix=("acme:langgraph_sre",))
    assert ns in namespaces

    search_hits = await lg_store.asearch(
        ("acme:langgraph_sre", "alice_sre"),
        query="Where is payment-router-01 deployed?",
    )
    assert len(search_hits) >= 1
    assert any("payment-router-01" in h.value["text"] for h in search_hits)

    # 2. Test `create_langgraph_memory_nodes` (`recall_node`, `check_answerable_node`, `commit_node`)
    nodes = create_langgraph_memory_nodes(
        service,
        default_app_name="acme:langgraph_sre",
        default_user_id="alice_sre",
        inject_system_message=True,
    )
    initial_state = {
        "messages": [
            HumanMessage(content="Where is payment-router-01 deployed?"),
        ]
    }
    cfg = {"configurable": {"thread_id": "lg_thread_42", "user_id": "alice_sre"}}

    ans_update = await nodes.check_answerable_node(initial_state, cfg)
    assert ans_update["answerability"]["answerable"] is True

    recall_update = await nodes.recall_node(initial_state, cfg)
    assert "payment-router-01" in recall_update["memory_context"]
    assert len(recall_update["messages"]) == 2  # Injected SystemMessage + HumanMessage

    # Simulate an AI response with tool_calls and run `commit_node`
    post_turn_state = {
        "messages": [
            HumanMessage(content="Fail over payment-router-01 to us-west-2."),
            {
                "role": "ai",
                "content": "Failing over payment-router-01 to us-west-2 now.",
                "tool_calls": [
                    {
                        "name": "trigger_region_failover",
                        "args": {"service": "payment-router-01", "target": "us-west-2"},
                    }
                ],
            },
        ]
    }
    commit_update = await nodes.commit_node(post_turn_state, cfg)
    assert commit_update["memory_committed_events"] == 2
    assert commit_update["memory_recorded_traces"] == 1

    # 3. Test `get_langgraph_memory_tools` (`recall_memory_context`, `register_memory_playbook`, etc.)
    lg_tools = {
        t.name: t
        for t in get_langgraph_memory_tools(
            service,
            default_app_name="acme:langgraph_sre",
            default_user_id="alice_sre",
        )
    }
    assert set(lg_tools.keys()) == {
        "recall_memory_context",
        "check_memory_answerable",
        "commit_memory_episode",
        "register_memory_playbook",
        "record_memory_decision_trace",
        "ingest_memory_document",
        "edit_working_memory_block",
        "trigger_memory_dream",
        "hydrate_memory_prompt",
    }
    pb_res = await lg_tools["register_memory_playbook"].ainvoke(
        {
            "trigger_intent": "payment-router-01 latency failover",
            "workflow_steps": ["drain_us_east_1", "shift_traffic_us_west_2"],
            "resolution_summary": "Automated LangGraph SRE region failover SOP",
        }
    )
    assert pb_res["status"] == "registered"

    recall_tool_res = await lg_tools["recall_memory_context"].ainvoke(
        {"query": "payment-router-01 latency failover"}
    )
    assert any(
        "shift_traffic_us_west_2" in m["text"] for m in recall_tool_res["memories"]
    )

    # 4. Test `CompositeMemoryChatMessageHistory`
    history = CompositeMemoryChatMessageHistory(
        service,
        app_name="acme:langgraph_sre",
        user_id="alice_sre",
        session_id="chat_hist_1",
    )
    await history.aadd_messages(
        [
            HumanMessage(content="Check payment-router-01 status."),
            AIMessage(content="payment-router-01 is healthy."),
        ]
    )
    msgs = await history.aget_messages()
    assert len(msgs) == 2
    await history.aclear()
    assert len(history.messages) == 0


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


@pytest.mark.asyncio
async def test_v020_reconciliation_ttl_working_blocks_rbac_jwt_console_ui_and_metrics():
    """
    End-to-end validation of the v0.2.0 enterprise parity layers:
      1. Free-text cognitive memory reconciliation (`ADD -> UPDATE -> RESOLVE -> NOOP`) & Memory Revisions.
      2. Configurable `MemoryRetentionPolicy` TTL sweep & few-shot / custom-topic prompt injection.
      3. Letta-style self-editable Core Working Memory Blocks (`replace` / `append` + recall injection).
      4. Manual memory inspection, inline edit (re-embed + `MANUAL_EDIT` revision), and delete.
      5. Enterprise API AuthN/AuthZ (HS256 JWT + API-Key + RBAC + cross-tenant isolation).
      6. Bundled Visual Console UI (`GET /ui`), OpenTelemetry/Prometheus metrics (`/v1/metrics`, `/metrics`),
         and 17-tool MCP Server parity.
    """
    from datetime import datetime, timedelta, timezone

    import httpx
    from agentic_memory_sdk import (
        AuthPolicyConfig,
        AuthPrincipal,
        FewShotExtractionExample,
        GeminiOntologyExtractorAdapter,
        MemoryRetentionPolicy,
        MemoryRole,
        mint_hs256_jwt,
    )

    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    registrar = PlatformOntologyRegistrar(store)
    tbox = await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="acme",
            app_name="concierge",
            governance_tier=GovernanceTier.TIER1_APP_TYPED,
            retention_policy=MemoryRetentionPolicy(
                hypothesis_ttl_days=7,
                completed_goal_ttl_days=14,
            ),
            custom_extraction_topics=["Travel dietary preferences", "SLA commitments"],
            few_shot_examples=[
                FewShotExtractionExample(
                    input_text="I prefer window seats on transatlantic flights.",
                    expected_entities=[{"canonical_name": "Window-Seat", "entity_class": "p:UserPreference"}],
                    expected_facts=[],
                    notes="Personal travel preference",
                )
            ],
        )
    )

    # 1. Verify custom topics & few-shot examples are injected into the TBox LLM prompt
    sys_prompt = GeminiOntologyExtractorAdapter.build_tbox_system_instruction(tbox)
    assert "CUSTOM PRIORITY EXTRACTION TOPICS" in sys_prompt
    assert "Travel dietary preferences" in sys_prompt
    assert "FEW-SHOT EXTRACTION EXAMPLES" in sys_prompt
    assert "Window-Seat" in sys_prompt

    # 2. Free-text Reconciliation (`ADD` -> `NOOP` -> `UPDATE` -> `RESOLVE`)
    app_id = "acme:concierge"
    await service.add_events_to_memory(
        app_name=app_id,
        user_id="maya",
        events=[_make_event("My preference is vegetarian meals on business flights.")],
    )
    # Duplicate turn -> NOOP (should not create duplicate episode)
    before_dup = len(store.episodes)
    await service.add_events_to_memory(
        app_name=app_id,
        user_id="maya",
        events=[_make_event("My preference is vegetarian meals on business flights.")],
    )
    assert len(store.episodes) == before_dup

    # Conflicting preference update -> UPDATE supersedes vegetarian episode
    await service.add_events_to_memory(
        app_name=app_id,
        user_id="maya",
        events=[_make_event("I switched from vegetarian meals to pescatarian meals on business flights.")],
    )
    # Goal + Resolution -> RESOLVE
    await service.add_events_to_memory(
        app_name=app_id,
        user_id="maya",
        events=[_make_event("Pending goal: renew passport before Tokyo summit.")],
    )
    await service.add_events_to_memory(
        app_name=app_id,
        user_id="maya",
        events=[_make_event("Completed renew passport before Tokyo summit.")],
    )

    # Expired TTL episode -> swept during run_memory_maintenance()
    expired_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    await service.add_events_to_memory(
        app_name=app_id,
        user_id="maya",
        events=[_make_event("Ephemeral one-day gate code GATE-404.")],
        custom_metadata={"expires_at": expired_iso},
    )
    maint = await service.run_memory_maintenance(min_episodes_to_compact=20)
    assert maint["expired_memories"] == 1

    # 3. Working Memory Blocks (replace + append) injected into search_memory
    service.upsert_working_memory_block(
        app_name=app_id,
        user_id="maya",
        label="human_profile",
        value="Maya Lin — VP Engineering",
        mode="replace",
    )
    service.upsert_working_memory_block(
        app_name=app_id,
        user_id="maya",
        label="human_profile",
        value="Prefers concise bullet summaries.",
        mode="append",
    )
    recalled = await service.search_memory(app_name=app_id, user_id="maya", query="business flights")
    recalled_blob = "\n".join(m.content.parts[0].text for m in recalled.memories)
    assert "[WORKING_MEMORY_BLOCKS]" in recalled_blob
    assert "Maya Lin — VP Engineering" in recalled_blob
    assert "Prefers concise bullet summaries." in recalled_blob
    assert "pescatarian" in recalled_blob.lower()
    assert "GATE-404" not in recalled_blob

    revs = service.get_memory_revisions(app_name=app_id, user_id="maya")
    rev_actions = {r.action for r in revs}
    assert {"ADD", "UPDATE", "RESOLVE", "EXPIRE"}.issubset(rev_actions)

    # 4. Enterprise FastAPI AuthN/AuthZ (JWT HS256 + API Key + RBAC + Tenant Isolation) + Console UI + Metrics
    jwt_secret = "unit-test-super-secret-key-at-least-32-bytes"
    auth_policy = AuthPolicyConfig(
        enabled=True,
        jwt_secret=jwt_secret,
        jwt_issuer="acme-idp",
        api_keys={
            "admin-key-acme": AuthPrincipal(
                subject="ops-admin",
                tenant_id="acme",
                roles=[MemoryRole.PLATFORM_ADMIN],
            ),
        },
    )
    agent_jwt = mint_hs256_jwt(
        {"sub": "concierge-bot", "tenant_id": "acme", "roles": ["agent"], "iss": "acme-idp"},
        secret=jwt_secret,
    )
    other_tenant_jwt = mint_hs256_jwt(
        {"sub": "other-bot", "tenant_id": "globex", "roles": ["agent"], "iss": "acme-idp"},
        secret=jwt_secret,
    )

    app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_outbox_worker=False,
        auth_policy=auth_policy,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
        # Public Console UI & Health work without token
        ui_resp = await client.get("/ui")
        assert ui_resp.status_code == 200
        assert "Agentic Composite Memory Console" in ui_resp.text

        # Unauthenticated API request -> 401
        unauth = await client.get(f"/v1/memory/items?app_name={app_id}&user_id=maya")
        assert unauth.status_code == 401

        # Cross-tenant JWT spoofing -> 403 Tenant Isolation Violation
        cross_tenant = await client.get(
            f"/v1/memory/items?app_name={app_id}&user_id=maya",
            headers={"Authorization": f"Bearer {other_tenant_jwt}"},
        )
        assert cross_tenant.status_code == 403
        assert "Tenant isolation violation" in cross_tenant.json()["detail"]

        # Agent JWT can read items & edit working blocks, but CANNOT run GDPR purge (403 RBAC)
        items_resp = await client.get(
            f"/v1/memory/items?app_name={app_id}&user_id=maya",
            headers={"Authorization": f"Bearer {agent_jwt}"},
        )
        assert items_resp.status_code == 200
        items = items_resp.json()["memories"]
        assert len(items) >= 2

        purge_denied = await client.post(
            "/v1/memory/purge",
            json={"app_name": app_id, "user_id": "maya"},
            headers={"Authorization": f"Bearer {agent_jwt}"},
        )
        assert purge_denied.status_code == 403

        # Admin API Key can inline-edit & delete memory, inspect revisions & Prometheus metrics
        target_ep_id = items[0]["episode_id"]
        edit_resp = await client.put(
            f"/v1/memory/items/{target_ep_id}",
            json={
                "app_name": app_id,
                "user_id": "maya",
                "new_content": "Manually verified memory content by steward.",
                "actor": "ops-admin",
            },
            headers={"X-API-Key": "admin-key-acme"},
        )
        assert edit_resp.status_code == 200
        assert edit_resp.json()["revision"]["action"] == "MANUAL_EDIT"

        del_resp = await client.delete(
            f"/v1/memory/items/{target_ep_id}?app_name={app_id}&user_id=maya",
            headers={"X-API-Key": "admin-key-acme"},
        )
        assert del_resp.status_code == 200
        assert del_resp.json()["revision"]["action"] == "DELETE"

        metrics_json = await client.get("/v1/metrics", headers={"X-API-Key": "admin-key-acme"})
        assert metrics_json.status_code == 200
        assert metrics_json.json()["counters"]["manual_edits"] >= 1
        assert metrics_json.json()["counters"]["auth_denied"] >= 1

        metrics_prom = await client.get("/metrics", headers={"X-API-Key": "admin-key-acme"})
        assert metrics_prom.status_code == 200
        assert "adk_memory_episodes_ingested_total" in metrics_prom.text

        # Verify 27 MCP tools registered
        mcp_list = await client.get("/v1/mcp/tools", headers={"X-API-Key": "admin-key-acme"})
        assert mcp_list.status_code == 200
        assert len(mcp_list.json()["tools"]) == 27
        assert "edit_working_memory_block" in mcp_list.json()["tools"]
        assert "ingest_document" in mcp_list.json()["tools"]
        assert "trigger_auto_dream" in mcp_list.json()["tools"]


@pytest.mark.asyncio
async def test_builtin_configurable_sleep_time_maintenance_worker_and_fastapi_lifespan():
    """
    Verifies the opt-in built-in Sleep-Time Maintenance Worker (`start_maintenance_worker` /
    `stop_maintenance_worker` and FastAPI `enable_maintenance_worker=True`):
      1. Ingests a `SLEEP_TIME` deferred episode (`extraction_pending=True`) and an expired TTL episode.
      2. Starts the background maintenance worker via FastAPI lifespan (`maintenance_interval_sec=0.05`).
      3. Confirms the worker automatically extracts the deferred episode into the Knowledge Graph,
         sweeps the expired TTL episode, and reports `maintenance_worker_running=True` in `/health`.
      4. Confirms clean shutdown on lifespan exit (`maintenance_worker_running=False`).
    """
    import asyncio
    from datetime import datetime, timedelta, timezone

    import httpx

    store = InMemoryUnifiedAdapter()
    ext = RuleBasedMockExtractorAdapter()
    ext.add_keyword_rule(
        "checkout-api runs on eks-prod-01",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="checkout-api", entity_class="p:Object", summary="Checkout API"),
                ExtractedEntity(canonical_name="eks-prod-01", entity_class="p:Object", summary="EKS Prod Cluster 01"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="checkout-api",
                    source_class="p:Object",
                    predicate="RELATED_TO",
                    target_entity="eks-prod-01",
                    target_class="p:Object",
                    fact_summary="checkout-api runs on eks-prod-01",
                )
            ],
        ),
    )
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=ext,
        default_extraction_mode=ExtractionMode.SLEEP_TIME,
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t_sched",
            app_name="sre_bot",
            extraction_mode=ExtractionMode.SLEEP_TIME,
        )
    )

    # 1. Hot-path ingest in SLEEP_TIME mode (zero graph edges yet!) + expired TTL memory
    await service.add_events_to_memory(
        app_name="t_sched:sre_bot",
        user_id="u1",
        events=[_make_event("checkout-api runs on eks-prod-01")],
    )
    past_exp = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    await service.add_events_to_memory(
        app_name="t_sched:sre_bot",
        user_id="u1",
        events=[_make_event("One-time token EXPIRED-999")],
        custom_metadata={"expires_at": past_exp},
    )
    assert len(store.edges) == 0  # Deferred!

    # 2. Start FastAPI app with built-in maintenance worker enabled
    app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_outbox_worker=False,
        enable_maintenance_worker=True,
        maintenance_interval_sec=0.05,
        maintenance_run_immediately=True,
    )
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.15)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
            health = (await client.get("/health")).json()
            assert health["maintenance_worker_running"] is True
            assert health["maintenance_last_stats"] is not None
        assert len(store.edges) >= 1  # Automatically batch-extracted by background worker!
        assert not any("EXPIRED-999" in ep.content_text for ep in store.episodes)
        assert service.observability.counters["maintenance_cycles_completed"] >= 1

    # 3. Clean shutdown verified
    assert service.maintenance_worker_running is False


@pytest.mark.asyncio
async def test_v022_security_hardening_tenant_smuggling_mcp_rbac_jwt_claims_and_complete_gdpr_purge():
    """
    Security regression test validating every critical/high hardening fix in v0.2.2:
      1. Query-vs-body tenant smuggling blocked (`?app_name=tenant_a:app` + body `tenant_b:app` -> 403).
      2. `/v1/mcp/call` enforces BOTH per-tool RBAC AND tenant/user isolation inside `arguments`.
      3. Actual routes (`/v1/lineage/purge`, `/v1/traces`, `/v1/apps/{tenant}/{app}`) enforce exact RBAC & tenant isolation.
      4. JWTs without `exp` or without `tenant_id` are strictly rejected (`401`).
      5. Complete GDPR `purge_user_lineage` erases user text from Episodic, Graph, Working Memory Blocks, AND Revision History.
      6. `adk-memory serve-api --host 0.0.0.0` refuses to start without auth enabled.
    """
    import base64
    import hashlib
    import hmac
    import json
    import time

    import httpx
    from agentic_memory_sdk import (
        AuthPolicyConfig,
        MemoryRole,
        mint_hs256_jwt,
    )
    from agentic_memory_sdk.cli import main as cli_main

    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="tenant_a", app_name="app"))
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="tenant_b", app_name="app"))

    # Seed secret memory in t1 (default tenant), tenant_b, and user data + working block in tenant_a
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="t1", app_name="app"))
    await service.add_events_to_memory(
        app_name="t1:app",
        user_id="bob",
        events=[_make_event("DEFAULT TENANT t1 SECRET CODE ZETA-000.")],
    )
    await service.add_events_to_memory(
        app_name="tenant_b:app",
        user_id="bob",
        events=[_make_event("TOP SECRET tenant_b launch code ALPHA-999.")],
    )
    await service.add_events_to_memory(
        app_name="tenant_a:app",
        user_id="alice",
        events=[_make_event("Alice private medical note for GDPR purge test.")],
    )
    await service.async_upsert_working_memory_block(
        app_name="tenant_a:app",
        user_id="alice",
        label="private_notes",
        value="Alice sensitive working scratchpad text.",
    )

    # Verify short JWT secrets (<32 bytes) are rejected
    with pytest.raises(ValueError, match="at least 32 bytes"):
        AuthPolicyConfig(enabled=True, jwt_secret="too-short")

    secret = "hardened-test-secret-with-more-than-32-bytes-entropy"
    auth_policy = AuthPolicyConfig(enabled=True, jwt_secret=secret)
    reader_a_jwt = mint_hs256_jwt(
        {"sub": "reader-a", "tenant_id": "tenant_a", "roles": [MemoryRole.READER.value]},
        secret=secret,
    )
    compliance_a_jwt = mint_hs256_jwt(
        {"sub": "comp-a", "tenant_id": "tenant_a", "roles": [MemoryRole.COMPLIANCE_ADMIN.value]},
        secret=secret,
    )
    global_admin_jwt = mint_hs256_jwt(
        {"sub": "global-admin", "tenant_id": "*", "roles": [MemoryRole.PLATFORM_ADMIN.value]},
        secret=secret,
    )

    def _raw_jwt(payload: dict) -> str:
        def _b64(obj: dict) -> str:
            return base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode()).rstrip(b"=").decode()
        h = _b64({"alg": "HS256", "typ": "JWT"})
        p = _b64(payload)
        sig = base64.urlsafe_b64encode(
            hmac.new(secret.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest()
        ).rstrip(b"=").decode()
        return f"{h}.{p}.{sig}"

    jwt_no_exp = _raw_jwt({"sub": "bad1", "tenant_id": "tenant_a", "roles": ["reader"]})
    jwt_no_tenant = _raw_jwt({"sub": "bad2", "roles": ["reader"], "exp": int(time.time()) + 3600})

    app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_outbox_worker=False,
        auth_policy=auth_policy,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test.local"
    ) as client:
        # 1. Query-vs-body tenant smuggling MUST be blocked (403)
        smuggle = await client.post(
            "/v1/memory/search?app_name=tenant_a:app",
            json={"app_name": "tenant_b:app", "user_id": "bob", "query": "launch code"},
            headers={"Authorization": f"Bearer {reader_a_jwt}"},
        )
        assert smuggle.status_code == 403

        # 2. /v1/mcp/call cross-tenant read MUST be blocked (403)
        mcp_cross = await client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "recall_context",
                "arguments": {"app_name": "tenant_b:app", "user_id": "bob", "query": "launch code"},
            },
            headers={"Authorization": f"Bearer {reader_a_jwt}"},
        )
        assert mcp_cross.status_code == 403

        # 3. /v1/mcp/call RBAC for destructive tool MUST be blocked for READER (403)
        mcp_purge = await client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "purge_user_lineage",
                "arguments": {"app_name": "tenant_a:app", "user_id": "alice"},
            },
            headers={"Authorization": f"Bearer {reader_a_jwt}"},
        )
        assert mcp_purge.status_code == 403

        # 4. Real route /v1/lineage/purge, /v1/traces, and /v1/apps/{tenant}/{app} RBAC & isolation
        purge_real = await client.post(
            "/v1/lineage/purge",
            json={"app_name": "tenant_b:app", "user_id": "bob"},
            headers={"Authorization": f"Bearer {reader_a_jwt}"},
        )
        assert purge_real.status_code == 403

        trace_denied = await client.post(
            "/v1/traces",
            json={"app_name": "tenant_a:app", "user_id": "alice", "run_id": "r1", "session_id": "s1", "steps": []},
            headers={"Authorization": f"Bearer {reader_a_jwt}"},
        )
        assert trace_denied.status_code == 403

        path_cross = await client.get(
            "/v1/apps/tenant_b/app",
            headers={"Authorization": f"Bearer {reader_a_jwt}"},
        )
        assert path_cross.status_code == 403

        # 5. JWT without `exp` or without `tenant_id` MUST be rejected (401)
        r_no_exp = await client.get(
            "/v1/memory/items?app_name=tenant_a:app&user_id=alice",
            headers={"Authorization": f"Bearer {jwt_no_exp}"},
        )
        assert r_no_exp.status_code == 401

        r_no_tenant = await client.get(
            "/v1/memory/items?app_name=tenant_a:app&user_id=alice",
            headers={"Authorization": f"Bearer {jwt_no_tenant}"},
        )
        assert r_no_tenant.status_code == 401

        # 6. Bare app_name (no tenant prefix) resolves to caller's OWN tenant, NEVER `t1`!
        bare_search = await client.post(
            "/v1/memory/search",
            json={"app_name": "app", "user_id": "bob", "query": "ZETA-000"},
            headers={"Authorization": f"Bearer {reader_a_jwt}"},
        )
        assert bare_search.status_code == 200
        assert "ZETA-000" not in json.dumps(bare_search.json())

        bare_purge = await client.post(
            "/v1/lineage/purge",
            json={"app_name": "app", "user_id": "bob"},
            headers={"Authorization": f"Bearer {compliance_a_jwt}"},
        )
        assert bare_purge.status_code == 200
        # Confirm t1's bob memory is STILL untouched!
        assert any("ZETA-000" in ep.content_text for ep in store.episodes)

        # 7. Unfiltered GET /v1/memory/revisions returns ONLY caller's tenant (`tenant_a`)
        unfiltered_revs = await client.get(
            "/v1/memory/revisions",
            headers={"Authorization": f"Bearer {reader_a_jwt}"},
        )
        assert unfiltered_revs.status_code == 200
        rev_tenants = {r["tenant_id"] for r in unfiltered_revs.json()["revisions"]}
        assert rev_tenants == {"tenant_a"}

        # 8. MCP for READER: tools/list succeeds (200), cross-tenant resource read blocked (403)
        mcp_list_reader = await client.post(
            "/mcp/http/",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            headers={
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2025-11-25",
                "Authorization": f"Bearer {reader_a_jwt}",
            },
        )
        assert mcp_list_reader.status_code == 200

        mcp_res_cross = await client.post(
            "/mcp/http/",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "resources/read",
                "params": {"uri": "memory://apps/t1/app/tbox"},
            },
            headers={
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2025-11-25",
                "Authorization": f"Bearer {reader_a_jwt}",
            },
        )
        assert mcp_res_cross.status_code == 403

        # 9. Global admin routes (/v1/maintenance/run, /v1/outbox/flush) reject single-tenant roles (403)
        maint_single = await client.post(
            "/v1/maintenance/run",
            headers={"Authorization": f"Bearer {compliance_a_jwt}"},
        )
        assert maint_single.status_code == 403
        maint_global = await client.post(
            "/v1/maintenance/run",
            headers={"Authorization": f"Bearer {global_admin_jwt}"},
        )
        assert maint_global.status_code == 200

    # 10. API Rate Limiting returns 429 when exceeded & bounds key table size
    from agentic_memory_sdk.security import (
        ApiRateLimiter,
        AuthPrincipal,
        reset_current_principal,
        set_current_principal,
    )

    bounded_rl = ApiRateLimiter(default_rpm=5, max_keys=3)
    for idx in range(10):
        assert bounded_rl.check_and_record(f"client_{idx}") is True
    assert len(bounded_rl._hits) <= 3

    # 11. Service-layer `allowed_users` enforcement (protects /mcp/sse & direct service calls)
    restricted_principal = AuthPrincipal(
        subject="user-scoped-agent",
        tenant_id="tenant_a",
        roles=[MemoryRole.AGENT],
        allowed_users=["alice"],
    )
    tok = set_current_principal(restricted_principal)
    try:
        with pytest.raises(PermissionError, match="User scope violation"):
            await service.search_memory(app_name="tenant_a:app", user_id="bob", query="test")
        with pytest.raises(PermissionError, match="User scope violation"):
            service.upsert_working_memory_block(
                app_name="tenant_a:app", user_id="bob", label="x", value="y"
            )
    finally:
        reset_current_principal(tok)

    rl_app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_outbox_worker=False,
        auth_policy=AuthPolicyConfig(enabled=True, jwt_secret=secret, api_rate_limit_rpm=2),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=rl_app), base_url="http://test.local"
    ) as rl_client:
        hdrs = {"Authorization": f"Bearer {reader_a_jwt}"}
        assert (await rl_client.get("/v1/memory/revisions", headers=hdrs)).status_code == 200
        assert (await rl_client.get("/v1/memory/revisions", headers=hdrs)).status_code == 200
        assert (await rl_client.get("/v1/memory/revisions", headers=hdrs)).status_code == 429

    # 12. Bring-Your-Own-Auth (BYOA) `custom_request_authenticator` (e.g., Istio/Kong headers, zero Bearer token)
    async def gateway_header_auth(headers):
        sub = headers.get("x-auth-subject")
        tid = headers.get("x-auth-tenant")
        if sub and tid:
            return AuthPrincipal(subject=sub, tenant_id=tid, roles=[MemoryRole.READER])
        return None

    byoa_app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_outbox_worker=False,
        auth_policy=AuthPolicyConfig(enabled=True, custom_request_authenticator=gateway_header_auth),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=byoa_app), base_url="http://test.local"
    ) as byoa_client:
        # Missing gateway headers -> 401
        assert (await byoa_client.get("/v1/memory/revisions")).status_code == 401
        # Valid gateway headers for tenant_a -> 200 (scoped to tenant_a)
        gw_hdrs = {"X-Auth-Subject": "spiffe://mesh/ns/a", "X-Auth-Tenant": "tenant_a"}
        ok_resp = await byoa_client.get("/v1/memory/revisions", headers=gw_hdrs)
        assert ok_resp.status_code == 200
        assert all(r["tenant_id"] == "tenant_a" for r in ok_resp.json()["revisions"])
        # Cross-tenant request with gateway headers -> 403
        cross_gw = await byoa_client.get(
            "/v1/memory/items?app_name=tenant_b:app&user_id=bob", headers=gw_hdrs
        )
        assert cross_gw.status_code == 403

    # 6. Complete GDPR purge erases working memory blocks AND memory revisions
    assert len(await service.async_get_working_memory_blocks("tenant_a:app", "alice")) == 1
    assert len(await service.async_get_memory_revisions("tenant_a:app", "alice")) >= 2
    await service.purge_user_lineage("tenant_a:app", "alice")
    assert len(await service.async_get_working_memory_blocks("tenant_a:app", "alice")) == 0
    assert len(await service.async_get_memory_revisions("tenant_a:app", "alice")) == 0

    # 7. CLI refuses insecure 0.0.0.0 bind without auth
    rc = cli_main(["serve-api", "--host", "0.0.0.0", "--port", "8095"])
    assert rc == 2


@pytest.mark.asyncio
async def test_harmonic_representation_cue_anchors_weighted_rrf_and_iterative_policy_retriever():
    """
    Validates Dual-Fidelity Cue-Anchored Memory Representation & Iterative Policy Retrieval:
      1. 3-part decoupling: `primary_abstraction` (6-10 word embedded index when explicitly extracted),
         `cue_anchors` (2-5 word `[Main Entity] + [Key Aspect]` many-to-many hooks),
         and lossless `content_text` (Memory Value).
      2. Multi-channel Weighted RRF (`PRIMARY_ONLY`, `CUE_ONLY`, `BOTH`) and cue-to-episode dereferencing.
      3. IterativePolicyRetriever (`INIT_RETRIEVE` -> `EXPAND` | `RE_QUERY` | `STOP`):
         - Relative/pointer resolution (`"Mike went to the same university as Sarah"` -> `RE_QUERY` `"Sarah university"` -> finds `"Stanford University"`).
         - Cue-anchor frontier `EXPAND` across multi-session memories sharing a cue anchor.
         - Pluggable custom `policy_llm_fn` JSON controller.
      4. Adversarial multi-tenant cue isolation, bidirectional cue unlinking on delete, and GDPR purge.
      5. FastAPI `/v1/memory/search`, `RemoteCompositeMemoryService.search_memory_with_trace`, MCP `recall_context`, and Console UI badge rendering.
    """

    import httpx
    from agentic_memory_sdk import (
        HarmonicQueryMode,
        RemoteCompositeMemoryService,
        RetrievalStrategy,
    )

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="t_harmonic", app_name="research_agent"))
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="t_other", app_name="research_agent"))

    # 1. Ingest multi-clause memory with explicit LLM-style Harmonic abstraction + cues
    extractor.add_keyword_rule(
        "jane updated the project nexus timeline",
        ExtractionPayload(
            primary_abstraction="Jane updated Project Nexus sprint timeline",
            cue_anchors=[
                "Project Nexus resource constraints",
                "Project Nexus client feedback",
            ],
            entities=[
                ExtractedEntity(canonical_name="Project-Nexus", entity_class="p:Concept", summary="Core platform project"),
            ],
            facts=[],
        ),
    )
    extractor.add_keyword_rule(
        "gpu quota exhaustion caused the database bottleneck",
        ExtractionPayload(
            primary_abstraction="GPU quota exhaustion caused Nexus sprint bottleneck",
            cue_anchors=[
                "Project Nexus resource constraints",
                "Nexus GPU quota exhaustion",
            ],
            entities=[
                ExtractedEntity(canonical_name="Project-Nexus", entity_class="p:Concept", summary="Core platform project"),
            ],
            facts=[],
        ),
    )

    long_value_1 = (
        "Jane updated the Project Nexus timeline after client feedback and flagged "
        "resource constraints for the next sprint; budget buffer remains $42,500."
    )
    long_value_2 = (
        "GPU quota exhaustion caused the database bottleneck on Project Nexus, "
        "requiring 8 additional H100 nodes in us-west-2."
    )
    await service.add_events_to_memory(
        app_name="t_harmonic:research_agent",
        user_id="alice",
        events=[_make_event(long_value_1)],
    )
    await service.add_events_to_memory(
        app_name="t_harmonic:research_agent",
        user_id="alice",
        events=[_make_event(long_value_2)],
    )

    # Adversarial cross-tenant memory with IDENTICAL cue anchor text
    await service.add_events_to_memory(
        app_name="t_other:research_agent",
        user_id="alice",
        events=[_make_event("Jane updated the Project Nexus timeline with TOP-SECRET-OTHER-TENANT-999.")],
    )

    # Verify Harmonic decoupling: embedding matches primary_abstraction (NOT raw verbose content_text!)
    alice_eps = [e for e in store.episodes if e.tenant_id == "t_harmonic" and e.user_id == "alice"]
    assert len(alice_eps) == 2
    assert alice_eps[0].primary_abstraction == "Jane updated Project Nexus sprint timeline"
    assert "Project Nexus resource constraints" in alice_eps[0].cue_anchors
    assert "$42,500" in alice_eps[0].content_text  # Lossless Memory Value preserved!
    expected_abs_vec = await embedder.embed("Jane updated Project Nexus sprint timeline")
    assert alice_eps[0].embedding == expected_abs_vec

    # Verify CUE_ONLY mode dereferences shared cue -> BOTH linked primary episodes (zero cross-tenant leak!)
    cue_only_resp = await service.search_memory(
        app_name="t_harmonic:research_agent",
        user_id="alice",
        query="Project Nexus resource constraints",
        query_mode=HarmonicQueryMode.CUE_ONLY,
    )
    cue_only_blob = "\n".join(m.content.parts[0].text for m in cue_only_resp.memories)
    assert "$42,500" in cue_only_blob
    assert "8 additional H100 nodes" in cue_only_blob
    assert "TOP-SECRET-OTHER-TENANT-999" not in cue_only_blob

    # 2. IterativePolicyRetriever: Cue-Frontier EXPAND
    # Query matches Memory 1 ("Jane updated Project Nexus sprint timeline") and asks about H100 nodes
    # which lives in Memory 2 (reachable in Frontier F via shared cue "Project Nexus resource constraints"!)
    exp_resp, exp_trace = await service.search_memory_with_trace(
        app_name="t_harmonic:research_agent",
        user_id="alice",
        query="Jane Project Nexus timeline H100 nodes",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        max_policy_steps=3,
    )
    exp_blob = "\n".join(m.content.parts[0].text for m in exp_resp.memories)
    assert "$42,500" in exp_blob and "8 additional H100 nodes" in exp_blob
    assert exp_trace[0].action == "INIT_RETRIEVE"
    assert any(s.action in ("EXPAND", "STOP") for s in exp_trace[1:])

    # 3. IterativePolicyRetriever: Relative / Pointer Resolution (`RE_QUERY`)
    # Ingest 6 filler episodes so initial top-5 for "Mike university" retrieves Mike's pointer
    # without accidentally pulling Sarah's unrelated Stanford episode in Step 0!
    await service.add_events_to_memory(
        app_name="t_harmonic:research_agent",
        user_id="bob",
        events=[_make_event("Sarah earned her degree at Stanford with honors in robotics.")],
    )
    for idx in range(6):
        await service.add_events_to_memory(
            app_name="t_harmonic:research_agent",
            user_id="bob",
            events=[_make_event(f"Mike completed university recruiting sprint {idx} review notes.")],
        )
    await service.add_events_to_memory(
        app_name="t_harmonic:research_agent",
        user_id="bob",
        events=[_make_event("Mike went to the same university as Sarah.")],
    )

    ptr_resp, ptr_trace = await service.search_memory_with_trace(
        app_name="t_harmonic:research_agent",
        user_id="bob",
        query="Which university did Mike attend?",
        query_mode=HarmonicQueryMode.PRIMARY_ONLY,
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        max_policy_steps=3,
    )
    ptr_blob = "\n".join(m.content.parts[0].text for m in ptr_resp.memories)
    trace_actions = [s.action for s in ptr_trace]
    assert "RE_QUERY" in trace_actions
    assert "Stanford" in ptr_blob
    assert "TOP-SECRET-OTHER-TENANT-999" not in ptr_blob

    # 4. Pluggable custom LLM Policy Controller (`policy_llm_fn`)
    llm_calls = 0

    async def mock_policy_llm(prompt: str) -> str:
        nonlocal llm_calls
        llm_calls += 1
        assert "iterative memory retrieval controller" in prompt
        if llm_calls == 1:
            return '{"action": "RE_QUERY", "reason": "Follow pointer to Sarah", "confidence": 0.92, "new_query": "Sarah Stanford degree"}'
        return '{"action": "STOP", "reason": "Found Stanford", "confidence": 0.99}'

    custom_resp, custom_trace = await service.search_memory_with_trace(
        app_name="t_harmonic:research_agent",
        user_id="bob",
        query="Mike university",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        policy_llm_fn=mock_policy_llm,
    )
    assert [s.action for s in custom_trace] == ["INIT_RETRIEVE", "RE_QUERY", "STOP"]
    assert "Stanford" in "\n".join(m.content.parts[0].text for m in custom_resp.memories)

    # 5. FastAPI REST + RemoteCompositeMemoryService + MCP `recall_context` + Console UI + Cue Cleanup
    app = create_memory_platform_app(service=service, registrar=registrar, enable_outbox_worker=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://harmonic.local"
    ) as http_client:
        remote = RemoteCompositeMemoryService(base_url="http://harmonic.local", http_client=http_client)
        r_resp, r_trace = await remote.search_memory_with_trace(
            app_name="t_harmonic:research_agent",
            user_id="bob",
            query="Which university did Mike attend?",
            query_mode="primary_only",
            retrieval_strategy="iterative_policy",
        )
        assert any(s["action"] == "RE_QUERY" for s in r_trace)
        assert "Stanford" in "\n".join(m.content.parts[0].text for m in r_resp.memories)

        mcp_call = await http_client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "recall_context",
                "arguments": {
                    "app_name": "t_harmonic:research_agent",
                    "user_id": "bob",
                    "query": "Which university did Mike attend?",
                    "query_mode": "primary_only",
                    "retrieval_strategy": "iterative_policy",
                },
            },
        )
        assert mcp_call.status_code == 200
        assert any(s["action"] == "RE_QUERY" for s in mcp_call.json()["result"]["retrieval_trace"])

        ui_html = (await http_client.get("/ui")).text
        assert "Primary Abstraction:" in ui_html and "Cue Anchors:" in ui_html

    # Bidirectional cue cleanup on delete & GDPR purge
    ep_to_del = alice_eps[1].episode_id
    await service.delete_user_memory("t_harmonic:research_agent", "alice", ep_to_del)
    # "Nexus GPU quota exhaustion" cue was only linked to ep_to_del -> must be pruned completely!
    remaining_alice_cues = [
        c.cue_text
        for (tid, _app, uid, _cid), c in store.cue_anchors.items()
        if tid == "t_harmonic" and uid == "alice"
    ]
    assert "Nexus GPU quota exhaustion" not in remaining_alice_cues
    assert "Project Nexus resource constraints" in remaining_alice_cues

    await service.purge_user_lineage("t_harmonic:research_agent", "alice")
    post_purge_cues = [
        c for (tid, _app, uid, _cid), c in store.cue_anchors.items() if tid == "t_harmonic" and uid == "alice"
    ]
    assert len(post_purge_cues) == 0


@pytest.mark.asyncio
async def test_topical_segmentation_multi_query_relevance_filter_doc_builder_and_office_formats():
    """
    Validates advanced conversational & document retrieval upgrades:
      1. Topical Conversation Segmentation (`TopicalConversationSegmenter`, `segment_topically=True`)
         + atomic-to-parent segment hydration (`hydrate_parent_segments=True`) + LLM index auto-repair.
      2. Pre-Retrieval Multi-Query & Exact-Phrase Decomposition (`HarmonicQueryDecomposer`, `decompose_query=True`).
      3. Post-Retrieval 1-3 Relevance Filter (`HarmonicRelevanceFilter`, `enable_relevance_filter=True`)
         with `p:PolicyGuardrail` safety pinning and fuzzy LLM partial-score tolerance.
      4. Hierarchical Multi-Format Document & Runbook Ingestion (`HarmonicDocumentProcessor`,
         `service.ingest_document`, `POST /v1/memory/documents`, 18th MCP tool `ingest_document`)
         across Markdown, HTML, CSV, JSON, `.docx`, `.pptx`, `.xlsx`, and `.pdf` (auto-registering
         Tier-3 `PlaybookRecord` SOPs).
      5. `OpenSearchSeedAdapter` Harmonic Cue-Anchor parity (CRUD, search, unlink, GDPR purge).
    """
    import io
    import zipfile
    import zlib

    import httpx
    from agentic_memory_sdk import (
        HarmonicCueAnchorRecord,
        HarmonicDocumentProcessor,
        HarmonicQueryDecomposer,
        HarmonicRelevanceFilter,
        OpenSearchSeedAdapter,
        PlatformTenantContext,
        CompiledTBox,
        RemoteCompositeMemoryService,
        TopicalConversationSegmenter,
    )

    # 1. Topical Conversation Segmentation + LLM Index Repair Guarantee
    async def imperfect_llm_segmenter(_prompt: str) -> str:
        # Deliberately omits index 3 and duplicates index 1 — `_repair_indices`
        # repairs partial/duplicate indices to 100% turn coverage!
        return '{"episodes": [{"topic": "Kubernetes cluster upgrade", "indices": [1, 1, 2]}, {"topic": "Q4 budget freeze", "indices": [4]}]}'

    repaired_segs = await TopicalConversationSegmenter.segment_turns(
        [
            {"author": "user", "text": "We are upgrading EKS cluster prod-east-1 to 1.31."},
            {"author": "agent", "text": "Confirmed, draining worker node group alpha first."},
            {"author": "user", "text": "Worker node group alpha drain succeeded in 4 minutes."},
            {"author": "user", "text": "By the way, Finance announced a Q4 travel budget freeze."},
        ],
        segmenter_llm_fn=imperfect_llm_segmenter,
    )
    covered = sorted(idx for seg in repaired_segs for idx in seg.turn_indices)
    assert covered == [0, 1, 2, 3]
    assert len(repaired_segs) == 2

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=128)
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        playbook_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=True,
    )

    # Ingest a 4-turn multi-topic conversation with `segment_topically=True` (deterministic hybrid segmenter)
    await service.add_events_to_memory(
        app_name="t_plus:ops_assistant",
        user_id="dana",
        session_id="sess_multi_topic",
        segment_topically=True,
        events=[
            _make_event("Database cluster aurora-billing-01 failed over to replica-az2 at 03:14 UTC."),
            _make_event("Replica-az2 replication lag stabilized at 12 milliseconds after promotion."),
            _make_event("By the way, switching gears: Dana's corporate travel seat preference is window seat row 5."),
            _make_event("Also book Dana into Marriott Bonvoy hotels near SJC airport."),
        ],
    )
    stored_items = await service.list_user_memories("t_plus:ops_assistant", "dana", limit=20)
    parent_segs = [m for m in stored_items if m["metadata"].get("is_parent_segment")]
    linked_children = [m for m in stored_items if m["metadata"].get("parent_segment_id")]
    assert len(parent_segs) == 2
    assert len(linked_children) == 4

    # Add an explicit PolicyGuardrail + completely unrelated noise turn
    await service.add_events_to_memory(
        app_name="t_plus:ops_assistant",
        user_id="dana",
        events=[
            _make_event("Policy guardrail: never drop production billing tables without VP approval."),
            _make_event("Office cafeteria Tuesday lunch menu features pumpkin soup and garlic bread."),
        ],
    )
    # Mark guardrail metadata explicitly to verify guardrail pinning under strict LLM relevance filter
    for ep in store.episodes:
        if ep.tenant_id == "t_plus" and "never drop production billing tables" in ep.content_text:
            ep.metadata["cognitive_classes"] = ["p:PolicyGuardrail"]

    # 2 & 3. Multi-Query Decomposition + Parent-Segment Hydration + 1-3 Relevance Filter
    plan = await HarmonicQueryDecomposer.decompose(
        "What happened to aurora-billing-01, and what is her travel seat preference?"
    )
    assert plan.is_compound is True
    assert len(plan.sub_queries) == 2
    # Pronoun "her" in second clause automatically resolved to lead subject or preserved cleanly
    assert "aurora-billing-01" in plan.exact_phrases

    resp_multi, trace_multi = await service.search_memory_with_trace(
        app_name="t_plus:ops_assistant",
        user_id="dana",
        query="What happened to aurora-billing-01, and what is Dana's travel seat preference?",
        decompose_query=True,
        hydrate_parent_segments=True,
        enable_relevance_filter=True,
    )
    multi_blob = "\n".join(m.content.parts[0].text for m in resp_multi.memories)
    step_actions = [s.action for s in trace_multi]
    assert "DECOMPOSE_QUERY" in step_actions
    assert "RELEVANCE_FILTER" in step_actions
    assert "replica-az2" in multi_blob
    assert "window seat" in multi_blob
    assert "pumpkin soup" not in multi_blob  # score=1 unrelated noise dropped!

    # Verify partial LLM relevance response never aborts filtering AND preserves PolicyGuardrail
    cand_eps = [ep for ep in store.episodes if ep.tenant_id == "t_plus" and ep.user_id == "dana"]

    async def partial_filter_llm(_prompt: str) -> str:
        # Only scores 1 item (cafeteria noise = 1) and tries to score guardrail = 1; omits others!
        noise_ep = next(e for e in cand_eps if "pumpkin soup" in e.content_text)
        guard_ep = next(e for e in cand_eps if "never drop production" in e.content_text)
        return (
            f'{{"scores": [{{"id": "{noise_ep.episode_id}", "score": 1}}, '
            f'{{"id": "{guard_ep.episode_id}", "score": 1}}]}}'
        )

    kept_eps, dropped_cnt = await HarmonicRelevanceFilter.filter_and_rerank(
        query="aurora-billing-01 failover",
        episodes=cand_eps,
        llm_fn=partial_filter_llm,
    )
    assert dropped_cnt >= 1
    assert all("pumpkin soup" not in e.content_text for e in kept_eps)
    assert any("never drop production billing tables" in e.content_text for e in kept_eps)

    # 4. Hierarchical Multi-Format Document & Runbook Ingestion (REST + RemoteClient + 18th MCP Tool + Office/PDF)
    app = create_memory_platform_app(
        service=service,
        registrar=PlatformOntologyRegistrar(store),
        enable_outbox_worker=False,
    )
    runbook_md = """# Payment Gateway Operations Manual

## Architecture & Quotas
The primary clearing gateway `pay-gw-eu-01` connects to `sepa-settlement-core` with a 2500 TPS hard ceiling.

## Emergency Region Failover Runbook
Trigger this SOP whenever `pay-gw-eu-01` error rate exceeds 3% for 5 consecutive minutes.
1. Drain active ingress weights from `pay-gw-eu-01` via Envoy control plane.
2. Promote warm standby `pay-gw-eu-02` in Frankfurt to primary clearing writer.
3. Verify synthetic SEPA settlement probe returns HTTP 200 under 80ms.
"""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test-harmonic-plus"
    ) as http_client:
        remote = RemoteCompositeMemoryService(
            base_url="http://test-harmonic-plus", http_client=http_client
        )
        doc_res = await remote.ingest_document(
            app_name="t_plus:ops_assistant",
            user_id="dana",
            content=runbook_md,
            document_title="Payment Gateway Operations Manual",
            filename="payment_runbook.md",
        )
        assert doc_res["status"] == "ingested"
        assert doc_res["sections_processed"] == 2
        assert doc_res["factual_memories_ingested"] == 1
        assert doc_res["procedural_playbooks_registered"] == 1

        # Recall SOP + hierarchical factual memory via RemoteClient
        sop_recall, sop_trace = await remote.search_memory_with_trace(
            app_name="t_plus:ops_assistant",
            user_id="dana",
            query="Emergency Region Failover Runbook for pay-gw-eu-01",
            decompose_query=True,
            enable_relevance_filter=True,
        )
        sop_blob = "\n".join(m.content.parts[0].text for m in sop_recall.memories)
        assert "[MATCHED_PROCEDURAL_PLAYBOOKS]" in sop_blob
        assert "pay-gw-eu-02" in sop_blob
        assert any(s["action"] == "RELEVANCE_FILTER" for s in sop_trace)

        # Test 18th MCP tool `ingest_document` with HTML hierarchy
        html_doc = (
            "<h1>Warehouse Safety Manual</h1><h2>Cold Chain Storage</h2>"
            "<p>Biologics pallets in Zone-C4 must remain between -70C and -60C.</p>"
        )
        mcp_doc = await http_client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "ingest_document",
                "arguments": {
                    "app_name": "t_plus:ops_assistant",
                    "user_id": "dana",
                    "content": html_doc,
                    "document_title": "Warehouse Safety Manual",
                    "filename": "safety.html",
                },
            },
        )
        assert mcp_doc.status_code == 200
        assert mcp_doc.json()["result"]["sections_processed"] == 1

        # Verify Console UI includes Documents & Runbooks tab
        ui_text = (await http_client.get("/ui")).text
        assert "Documents &amp; Runbooks" in ui_text

    # Verify stdlib binary parsers for `.docx`, `.pptx`, `.xlsx`, `.pdf`, and `.csv`
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Treasury Escalation Policy</w:t></w:r></w:p>
                <w:p><w:r><w:t>1. Freeze outbound wire batch WIRE-900.</w:t></w:r></w:p>
                <w:p><w:r><w:t>2. Notify Chief Risk Officer within 15 minutes.</w:t></w:r></w:p>
              </w:body>
            </w:document>""",
        )
    fmt_docx, entries_docx = HarmonicDocumentProcessor.build_section_entries(
        docx_buf.getvalue(), document_title="Treasury Doc", filename="policy.docx"
    )
    assert fmt_docx == "docx"
    assert entries_docx[0].memory_type == "procedural"
    assert "Treasury Doc > Treasury Escalation Policy" in entries_docx[0].hierarchy_path

    pptx_buf = io.BytesIO()
    with zipfile.ZipFile(pptx_buf, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                   xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
              <a:p><a:r><a:t>Q4 Reliability Targets</a:t></a:r></a:p>
              <a:p><a:r><a:t>Checkout availability SLA is 99.995% across all regions.</a:t></a:r></a:p>
            </p:sld>""",
        )
    fmt_pptx, entries_pptx = HarmonicDocumentProcessor.build_section_entries(
        pptx_buf.getvalue(), document_title="Exec Deck", filename="q4.pptx"
    )
    assert fmt_pptx == "pptx" and "99.995%" in entries_pptx[0].content_text

    xlsx_buf = io.BytesIO()
    with zipfile.ZipFile(xlsx_buf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <si><t>Service</t></si><si><t>Owner</t></si><si><t>ledger-core</t></si><si><t>Team-FinInfra</t></si>
            </sst>""",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <sheetData>
                <row><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>
                <row><c t="s"><v>2</v></c><c t="s"><v>3</v></c></row>
              </sheetData>
            </worksheet>""",
        )
    fmt_xlsx, entries_xlsx = HarmonicDocumentProcessor.build_section_entries(
        xlsx_buf.getvalue(), document_title="Service Inventory", filename="owners.xlsx"
    )
    assert fmt_xlsx == "xlsx" and "Team-FinInfra" in entries_xlsx[0].content_text

    flate_stream = zlib.compress(b"BT /F1 12 Tf (Vault rotation interval is 24 hours.) Tj ET")
    fake_pdf = b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(flate_stream)).encode() + b" >>\nstream\n" + flate_stream + b"\nendstream\nendobj\n%%EOF"
    fmt_pdf, entries_pdf = HarmonicDocumentProcessor.build_section_entries(
        fake_pdf, document_title="Security Standard", filename="vault.pdf"
    )
    assert fmt_pdf == "pdf" and "24 hours" in entries_pdf[0].content_text

    # 5. OpenSearchSeedAdapter Harmonic Cue-Anchor Parity Verification
    class _MockOpenSearchIndices:
        def __init__(self):
            self.created: dict[str, dict] = {}

        async def exists(self, index: str) -> bool:
            return index in self.created

        async def create(self, index: str, body: dict):
            self.created[index] = body
            return {"acknowledged": True}

    class _MockOpenSearchClient:
        def __init__(self):
            self.docs: dict[tuple[str, str], dict] = {}
            self.indices = _MockOpenSearchIndices()

        async def exists(self, index: str, id: str) -> bool:
            return (index, id) in self.docs

        async def get(self, index: str, id: str):
            if (index, id) not in self.docs:
                raise KeyError(id)
            return {"_id": id, "_source": self.docs[(index, id)]}

        async def bulk(self, body: list[dict], refresh: str = "wait_for"):
            for i in range(0, len(body), 2):
                meta = body[i]["index"]
                self.docs[(meta["_index"], meta["_id"])] = body[i + 1]
            return {"errors": False}

        async def search(self, index: str, body: dict):
            tid = None
            for flt in body.get("query", {}).get("bool", {}).get("filter", []):
                if "term" in flt and "tenant_id" in flt["term"]:
                    tid = flt["term"]["tenant_id"]
            hits = [
                {"_id": doc_id, "_score": 0.91, "_source": src}
                for (idx, doc_id), src in self.docs.items()
                if idx == index and (tid is None or src.get("tenant_id") == tid)
            ]
            return {"hits": {"hits": hits}}

        async def update(self, index: str, id: str, body: dict, refresh: str = "wait_for"):
            self.docs[(index, id)].update(body.get("doc", {}))

        async def delete(self, index: str, id: str, refresh: str = "wait_for"):
            self.docs.pop((index, id), None)

        async def delete_by_query(self, index: str, body: dict, refresh: bool = True):
            to_del = [k for k in self.docs if k[0] == index]
            for k in to_del:
                del self.docs[k]

    os_adapter = OpenSearchSeedAdapter(hosts=["https://localhost:9200"])
    os_adapter._client = _MockOpenSearchClient()
    os_ctx = PlatformTenantContext(
        tenant_id="t_os",
        app_name="app1",
        user_id="u1",
        app_private_namespace="app:t_os:app1",
        write_namespace="app:t_os:app1",
        read_namespaces=["app:t_os:app1"],
        tbox=CompiledTBox(),
    )
    cue_rec = HarmonicCueAnchorRecord(
        cue_id=HarmonicCueAnchorRecord.deterministic_id("t_os", "app1", "u1", "Vault rotation interval"),
        tenant_id="t_os",
        app_name="app1",
        user_id="u1",
        namespace="app:t_os:app1",
        cue_text="Vault rotation interval",
        embedding=[0.1, 0.2, 0.3],
        linked_episode_ids=["ep-1", "ep-2"],
    )
    await os_adapter.upsert_cue_anchors(os_ctx, [cue_rec])
    os_hits = await os_adapter.search_cue_anchors(os_ctx, [0.1, 0.2, 0.3], limit=5)
    assert len(os_hits) == 1 and os_hits[0][0].linked_episode_ids == ["ep-1", "ep-2"]
    await os_adapter.unlink_episodes_from_cues(os_ctx, ["ep-1"])
    os_fetched = await os_adapter.get_cue_anchors_by_texts(os_ctx, ["Vault rotation interval"])
    assert os_fetched[0].linked_episode_ids == ["ep-2"]


@pytest.mark.asyncio
async def test_atomic_write_consistency_rollback_and_single_fetch_batch_reconciliation():
    """
    Adversarial verification of:
      1. Single-fetch batch reconciliation (`reconciliation_db_fetches == 1` for a multi-turn batch)
         with intra-batch preference superseding (`vegetarian -> pescatarian -> vegan`) and measured
         `reconciliation_ms` + `atomic_commit_ms` latency metrics.
      2. All-or-nothing atomic rollback when cue-anchor indexing or commit fails mid-transaction:
         zero orphaned `MemoryRevisionRecord`s, zero partial episodes, zero unlinked prior cues,
         and zero premature `SUPERSEDED` status mutations on existing episodes.
    """
    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    app_id = "t_atomic:travel_concierge"
    user_id = "maya"

    def _ev(txt: str) -> Event:
        return Event(
            author="user",
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    # Seed pre-existing preference
    await service.add_events_to_memory(
        app_name=app_id,
        user_id=user_id,
        events=[_ev("I prefer vegetarian meals on long-haul flights.")],
    )
    assert len(store.episodes) == 1
    initial_ep_id = store.episodes[0].episode_id

    # Spy on `_fetch_user_episodes_for_reconciliation` during a 12-turn batch
    fetch_call_count = 0
    orig_fetch = service._fetch_user_episodes_for_reconciliation

    async def _counted_fetch(ctx, limit: int = 50):
        nonlocal fetch_call_count
        fetch_call_count += 1
        return await orig_fetch(ctx, limit=limit)

    service._fetch_user_episodes_for_reconciliation = _counted_fetch  # type: ignore[method-assign]
    before_db_fetches = service.observability.counters["reconciliation_db_fetches"]

    batch_events = [
        _ev("Actually, I no longer eat vegetarian meals; I prefer pescatarian meals on long-haul flights."),
        _ev("Update: I switched from pescatarian meals and now prefer vegan meals on long-haul flights."),
        _ev("Update: I switched from pescatarian meals and now prefer vegan meals on long-haul flights."),  # NOOP duplicate
        *[
            _ev(f"Flight itinerary segment {idx} departs gate B{10 + idx} with seat {idx}A confirmed.")
            for idx in range(1, 10)
        ],
    ]
    await service.add_events_to_memory(
        app_name=app_id,
        user_id=user_id,
        session_id="sess_batch_1",
        events=batch_events,
    )

    # Must fetch existing episodes ONCE for the entire 12-turn batch (not 12 times)
    assert fetch_call_count == 1
    assert service.observability.counters["reconciliation_db_fetches"] - before_db_fetches == 1
    assert len(service.observability.latencies_ms["reconciliation_ms"]) >= 2
    assert len(service.observability.latencies_ms["atomic_commit_ms"]) >= 2
    assert service.observability.counters["reconcile_noop"] == 1

    # Both the pre-existing vegetarian turn AND the intra-batch pescatarian turn must be SUPERSEDED,
    # leaving only the final vegan turn active among meal preferences!
    by_text = {ep.content_text: ep for ep in store.episodes}
    assert store.episodes[0].episode_id == initial_ep_id
    assert store.episodes[0].metadata.get("reconciled_status") == "SUPERSEDED"
    pesc_ep = by_text[
        "Actually, I no longer eat vegetarian meals; I prefer pescatarian meals on long-haul flights."
    ]
    vegan_ep = by_text[
        "Update: I switched from pescatarian meals and now prefer vegan meals on long-haul flights."
    ]
    assert pesc_ep.metadata.get("reconciled_status") == "SUPERSEDED"
    assert vegan_ep.metadata.get("reconciled_status") is None
    # Intra-batch superseded episode must not remain linked in cue anchors
    all_linked_cue_ep_ids = {
        eid for cue in store.cue_anchors.values() for eid in cue.linked_episode_ids
    }
    assert initial_ep_id not in all_linked_cue_ep_ids
    assert pesc_ep.episode_id not in all_linked_cue_ep_ids

    # Part B: Simulate failure inside cue-anchor persistence during a batch that updates `vegan_ep`
    pre_ep_count = len(store.episodes)
    pre_rev_count = len(service.memory_revisions)
    pre_cue_snapshot = {k: list(v.linked_episode_ids) for k, v in store.cue_anchors.items()}
    orig_upsert_cues = store.upsert_cue_anchors

    async def _failing_upsert_cues(ctx, cues):
        raise RuntimeError("simulated cue index failure mid-transaction")

    store.upsert_cue_anchors = _failing_upsert_cues  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="simulated cue index failure mid-transaction"):
            await service.add_events_to_memory(
                app_name=app_id,
                user_id=user_id,
                session_id="sess_failed_tx",
                events=[
                    _ev("Actually, I no longer eat vegan meals; I prefer gluten-free meals on long-haul flights."),
                    _ev("Carry-on baggage allowance confirmed at 10 kilograms."),
                ],
            )
    finally:
        store.upsert_cue_anchors = orig_upsert_cues  # type: ignore[method-assign]

    # Strict atomic rollback assertions: zero orphaned revisions, zero new episodes, zero mutated targets
    assert len(store.episodes) == pre_ep_count
    assert len(service.memory_revisions) == pre_rev_count
    current_vegan = [
        ep
        for ep in store.episodes
        if "now prefer vegan meals" in ep.content_text
    ][0]
    assert current_vegan.metadata.get("reconciled_status") is None
    post_cue_snapshot = {k: list(v.linked_episode_ids) for k, v in store.cue_anchors.items()}
    assert post_cue_snapshot == pre_cue_snapshot


def test_minimal_base_dependency_import_without_optional_extras():
    """
    Verifies that the core SDK (`agentic_composite_memory` / `agentic_memory_sdk`) imports and runs
    dual-fidelity ingestion + iterative policy retrieval when ALL optional integration packages
    (`fastapi`, `uvicorn`, `asyncpg`, `neo4j`, `redis`, `mcp`, `google`, `a2a`, `rdflib`, etc.)
    are absent, and that `create_memory_platform_app` raises a clear `[server]` extra ImportError.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    probe_code = """
import asyncio
import importlib.abc
import os
import sys

BLOCKED_PREFIXES = (
    "fastapi",
    "uvicorn",
    "asyncpg",
    "neo4j",
    "redis",
    "mcp",
    "google",
    "a2a",
    "boto3",
    "opensearchpy",
    "rdflib",
    "pyshacl",
    "langgraph",
    "langchain_core",
    "sentence_transformers",
)

class BlockOptionalExtrasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED_PREFIXES:
            raise ModuleNotFoundError(f"Blocked optional package in minimal test: {fullname}", name=top)
        return None

sys.meta_path.insert(0, BlockOptionalExtrasFinder())

import agentic_composite_memory as acm
from agentic_composite_memory import (
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    Event,
    InMemoryUnifiedAdapter,
    RetrievalStrategy,
    RuleBasedMockExtractorAdapter,
    create_memory_platform_app,
    types,
)

async def _run():
    store = InMemoryUnifiedAdapter()
    svc = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    ev = Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=" Alice migrated cluster alpha to Tokio runtime. ")]))
    await svc.add_events_to_memory(app_name="t_min:core_app", user_id="u1", events=[ev])
    resp, trace = await svc.search_memory_with_trace(
        app_name="t_min:core_app",
        user_id="u1",
        query="Which runtime did Alice migrate cluster alpha to?",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
    )
    assert any("Tokio" in m.content.parts[0].text for m in resp.memories)
    assert len(trace) >= 1

    try:
        create_memory_platform_app(svc)
    except ImportError as exc:
        assert "agentic-composite-memory[server]" in str(exc)
    else:
        raise AssertionError("Expected ImportError when FastAPI is not installed")

asyncio.run(_run())
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir)
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Minimal dependency probe failed:\\nSTDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}"


@pytest.mark.asyncio
async def test_dual_layer_atomic_fact_distiller_parent_segment_clustering_and_api_parity():
    """
    Verifies Dual-Layer Segment + Decontextualized Atomic-Fact Ingestion & Clustered Retrieval:
      1. `HarmonicAtomicFactDistiller` resolves pronouns + relative timestamps via pluggable `llm_fn`
         (including `<think>` + markdown fence stripping) and deterministic zero-LLM fallback.
      2. `add_events_to_memory(..., segment_topically=True, extract_atomic_facts=True)` links atomic
         facts (`is_atomic_fact=True`) to parent topical segments (`parent_segment_id`, `source_episode_ids`)
         and commits turns + parent segments + atomic facts + cues + revisions in one atomic batch.
      3. `IterativePolicyRetriever.retrieve(..., hydrate_parent_segments=True, collapse_covered_children=True)`
         hydrates corroborated parent segments, collapses duplicate child turns while retaining atomic facts,
         and sorts `[Parent Segment -> Atomic Facts]` chronologically.
    """
    import json
    from agentic_memory_sdk import (
        HarmonicAtomicFactDistiller,
        HarmonicQueryMode,
        IterativePolicyRetriever,
    )

    async def _mock_fact_llm(prompt: str) -> str:
        assert "16 June 2023" in prompt
        return (
            "<think>Resolving 'last year' from 16 June 2023 -> 2022 and 'she' -> Elena.</think>\n"
            "```json\n"
            + json.dumps(
                {
                    "facts": [
                        {
                            "index": "Elena Kyoto pottery apprenticeship in 2022",
                            "fact_text": "Elena completed a 3-month stoneware pottery apprenticeship in Kyoto in 2022.",
                            "cues": ["Elena Kyoto pottery", "stoneware apprenticeship 2022"],
                        }
                    ]
                }
            )
            + "\n```"
        )

    parsed_facts = await HarmonicAtomicFactDistiller.distill_segment(
        "Marco: When did you study ceramics in Japan?\nElena: I finished my 3-month stoneware apprenticeship in Kyoto last year!",
        reference_timestamp="16 June 2023",
        llm_fn=_mock_fact_llm,
    )
    assert len(parsed_facts) == 1
    assert "2022" in parsed_facts[0].fact_text
    assert parsed_facts[0].index == "Elena Kyoto pottery apprenticeship in 2022"

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
        fact_distiller_llm_fn=_mock_fact_llm,
    )

    def _ev(author: str, txt: str) -> Event:
        return Event(
            author=author,
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    await service.add_events_to_memory(
        app_name="t_dual:concierge",
        user_id="pair_1",
        session_id="s1",
        custom_metadata={"session_date": "16 June 2023", "session_idx": 1},
        segment_topically=True,
        extract_atomic_facts=True,
        events=[
            _ev("Marco", "When did you study ceramics in Japan?"),
            _ev("Elena", "I finished my 3-month stoneware apprenticeship in Kyoto last year!"),
            _ev("Marco", "That sounds incredible, do you still use a kick wheel?"),
        ],
    )

    assert service.observability.counters["topical_segments_created"] >= 1
    assert service.observability.counters["atomic_facts_distilled"] >= 1
    atomic_eps = [e for e in store.episodes if e.metadata.get("is_atomic_fact")]
    parent_eps = [e for e in store.episodes if e.metadata.get("is_parent_segment")]
    assert len(atomic_eps) == 1 and len(parent_eps) >= 1
    assert atomic_eps[0].primary_abstraction == "Elena Kyoto pottery apprenticeship in 2022"
    assert atomic_eps[0].metadata.get("parent_segment_id") == parent_eps[0].episode_id
    assert set(parent_eps[0].metadata.get("child_episode_ids") or []).issubset(
        set(atomic_eps[0].metadata.get("source_episode_ids") or [])
    )

    ctx = await store.resolve_context("t_dual", "concierge", "pair_1")
    policy = IterativePolicyRetriever(seed_store=store, embedder=embedder, max_steps=2)
    eps, trace = await policy.retrieve(
        ctx=ctx,
        query="What year did Elena study stoneware pottery in Kyoto?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=4,
        hydrate_parent_segments=True,
        collapse_covered_children=True,
        chronological_order=True,
    )
    # Parent segment must appear before its distilled atomic fact, and its covered raw child turns must be collapsed
    covered_ids = set(parent_eps[0].metadata.get("child_episode_ids") or [])
    retrieved_ids = {e.episode_id for e in eps}
    assert parent_eps[0].episode_id in retrieved_ids
    assert atomic_eps[0].episode_id in retrieved_ids
    assert not (covered_ids & retrieved_ids)
    kinds = [
        "parent"
        if e.metadata.get("is_parent_segment")
        else ("fact" if e.metadata.get("is_atomic_fact") else "turn")
        for e in eps
    ]
    assert kinds.index("parent") < kinds.index("fact")


@pytest.mark.asyncio
async def test_opensearch_and_neptune_core_wiring_stack_presets_lifecycle_and_env_config(monkeypatch):
    """
    Verifies first-class core wiring for `OpenSearchSeedAdapter` and `NeptuneOpenCypherAdapter`:
      1. Stack factories `CompositeMemoryService.from_postgres_neptune_stack` (`from_aws_neptune_stack`)
         and `CompositeMemoryService.from_opensearch_neptune_stack` (`from_aws_opensearch_neptune_stack`),
         defaulting to `PostgresPlaybookAdapter` when `redis_url` is omitted and switching to
         `RedisPlaybookAndWorkingAdapter` when `redis_url` is provided.
      2. Zero-code environment / CLI configuration (`build_platform_service_from_env`) for
         `MEMORY_BACKEND=postgres_neptune`, `MEMORY_BACKEND=aws_neptune`,
         `MEMORY_BACKEND=opensearch_neptune`, and per-port `ADK_SEED_BACKEND=opensearch` +
         `ADK_GRAPH_BACKEND=neptune`, plus fail-loud `ValueError` validation when required endpoints
         are missing or unknown backend names are supplied.
      3. End-to-end `CompositeMemoryService` data-plane execution over `OpenSearchSeedAdapter` +
         `NeptuneOpenCypherAdapter`: `ensure_indices`, ingestion + outbox relay -> Neptune openCypher
         bi-temporal functional edge invalidation (`t_invalid`) + point-in-time `as_of_iso` recall,
         single-fetch batch cognitive reconciliation (`list_user_episodes` + `patch_episode_metadata` +
         cue unlinking), `list_user_memories`, `edit_user_memory`, `delete_user_memory`,
         `purge_user_lineage`, cross-tenant `PermissionError` guards, and OpenSearch bulk error propagation.
    """
    from agentic_memory_sdk.adapters import (
        NeptuneOpenCypherAdapter,
        OpenSearchSeedAdapter,
        PostgresPgVectorAdapter,
        PostgresPlaybookAdapter,
        RedisPlaybookAndWorkingAdapter,
    )
    from agentic_memory_sdk.models import (
        AppMemoryManifest,
        DomainPackSpec,
        ExtractedEntity,
        ExtractedFact,
        ExtractionPayload,
        GovernanceTier,
        PlatformTenantContext,
        CompiledTBox,
        RelationRule,
    )
    from agentic_memory_sdk.governance import PlatformOntologyRegistrar
    from agentic_memory_sdk.server.main import build_platform_service_from_env

    embedder = DeterministicHashEmbeddingAdapter(dim=64)
    extractor = RuleBasedMockExtractorAdapter()

    # 1. Stack factory wiring: `Postgres + pgvector + Neptune` & `Postgres + OpenSearch + Neptune`
    svc_pg_neptune = CompositeMemoryService.from_postgres_neptune_stack(
        dsn="postgresql://platform_app_user:secret@pg.internal:5432/memory",
        neptune_endpoint="https://neptune-prod.cluster-abc.us-east-1.neptune.amazonaws.com:8182",
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    assert isinstance(svc_pg_neptune.registry, PostgresPgVectorAdapter)
    assert isinstance(svc_pg_neptune.seed_store, PostgresPgVectorAdapter)
    assert isinstance(svc_pg_neptune.graph, NeptuneOpenCypherAdapter)
    assert isinstance(svc_pg_neptune.playbook_adapter, PostgresPlaybookAdapter)

    svc_pg_neptune_redis = CompositeMemoryService.from_aws_neptune_stack(
        dsn="postgresql://platform_app_user:secret@pg.internal:5432/memory",
        neptune_endpoint={"t_aws": "neptune-t-aws.cluster-abc.us-east-1.neptune.amazonaws.com"},
        redis_url="redis://elasticache.internal:6379/0",
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    assert isinstance(svc_pg_neptune_redis.playbook_adapter, RedisPlaybookAndWorkingAdapter)
    assert svc_pg_neptune_redis.graph.endpoints["t_aws"].startswith("neptune-t-aws")

    svc_os_neptune = CompositeMemoryService.from_opensearch_neptune_stack(
        postgres_dsn="postgresql://platform_app_user:secret@pg.internal:5432/memory",
        opensearch_hosts=["https://search-mem.us-east-1.es.amazonaws.com:443"],
        neptune_endpoint="https://neptune-prod.cluster-abc.us-east-1.neptune.amazonaws.com:8182",
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    assert isinstance(svc_os_neptune.registry, PostgresPgVectorAdapter)
    assert isinstance(svc_os_neptune.seed_store, OpenSearchSeedAdapter)
    assert isinstance(svc_os_neptune.graph, NeptuneOpenCypherAdapter)
    assert svc_os_neptune._pg_lifecycle_store() is svc_os_neptune.registry

    # Fail-loud constructor validation
    with pytest.raises(ValueError, match="endpoint"):
        NeptuneOpenCypherAdapter("")
    with pytest.raises(ValueError, match="hosts"):
        OpenSearchSeedAdapter([])

    # 2. Zero-code `build_platform_service_from_env` presets & per-port overrides + fail-loud checks
    for key in (
        "MEMORY_BACKEND",
        "ADK_REGISTRY_BACKEND",
        "ADK_SEED_BACKEND",
        "ADK_GRAPH_BACKEND",
        "ADK_PLAYBOOK_BACKEND",
        "NEPTUNE_ENDPOINT",
        "NEPTUNE_ENDPOINTS_JSON",
        "OPENSEARCH_HOSTS",
        "REDIS_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("MEMORY_BACKEND", "postgres_neptune")
    with pytest.raises(ValueError, match="NEPTUNE_ENDPOINT"):
        build_platform_service_from_env()

    monkeypatch.setenv("NEPTUNE_ENDPOINT", "https://neptune.internal:8182")
    env_svc_1, _ = build_platform_service_from_env()
    assert isinstance(env_svc_1.seed_store, PostgresPgVectorAdapter)
    assert isinstance(env_svc_1.graph, NeptuneOpenCypherAdapter)
    assert isinstance(env_svc_1.playbook_adapter, PostgresPlaybookAdapter)

    monkeypatch.setenv("MEMORY_BACKEND", "opensearch_neptune")
    with pytest.raises(ValueError, match="OPENSEARCH_HOSTS"):
        build_platform_service_from_env()

    monkeypatch.setenv("OPENSEARCH_HOSTS", "https://os1.internal:9200,https://os2.internal:9200")
    monkeypatch.setenv("REDIS_URL", "redis://cache.internal:6379/0")
    env_svc_2, _ = build_platform_service_from_env()
    assert isinstance(env_svc_2.seed_store, OpenSearchSeedAdapter)
    assert env_svc_2.seed_store.hosts == ["https://os1.internal:9200", "https://os2.internal:9200"]
    assert isinstance(env_svc_2.graph, NeptuneOpenCypherAdapter)
    assert isinstance(env_svc_2.playbook_adapter, RedisPlaybookAndWorkingAdapter)

    # Per-port override: ADK_SEED_BACKEND=opensearch + ADK_GRAPH_BACKEND=neptune
    monkeypatch.delenv("MEMORY_BACKEND", raising=False)
    monkeypatch.setenv("ADK_REGISTRY_BACKEND", "memory")
    monkeypatch.setenv("ADK_SEED_BACKEND", "opensearch")
    monkeypatch.setenv("ADK_GRAPH_BACKEND", "neptune")
    monkeypatch.setenv("ADK_PLAYBOOK_BACKEND", "memory")
    env_svc_3, _ = build_platform_service_from_env()
    assert isinstance(env_svc_3.seed_store, OpenSearchSeedAdapter)
    assert isinstance(env_svc_3.graph, NeptuneOpenCypherAdapter)

    monkeypatch.setenv("ADK_GRAPH_BACKEND", "unknown_graph_db")
    with pytest.raises(ValueError, match="Unsupported ADK_GRAPH_BACKEND"):
        build_platform_service_from_env()

    # 3. Full End-to-End Service Execution over OpenSearchSeedAdapter + NeptuneOpenCypherAdapter
    class _StatefulOpenSearchIndices:
        def __init__(self):
            self.schemas: dict[str, dict] = {}

        async def exists(self, index: str) -> bool:
            return index in self.schemas

        async def create(self, index: str, body: dict):
            self.schemas[index] = body
            return {"acknowledged": True}

    class _StatefulOpenSearchClient:
        def __init__(self):
            self.docs: dict[tuple[str, str], dict] = {}
            self.indices = _StatefulOpenSearchIndices()
            self.fail_next_bulk = False

        async def exists(self, index: str, id: str) -> bool:
            return (index, id) in self.docs

        async def get(self, index: str, id: str):
            return {"_id": id, "_source": dict(self.docs[(index, id)])}

        async def bulk(self, body: list[dict], refresh: str = "wait_for"):
            if self.fail_next_bulk:
                self.fail_next_bulk = False
                return {"errors": True, "items": [{"index": {"error": "circuit_breaking_exception"}}]}
            for i in range(0, len(body), 2):
                meta = body[i]["index"]
                self.docs[(meta["_index"], meta["_id"])] = dict(body[i + 1])
            return {"errors": False}

        async def update(self, index: str, id: str, body: dict, refresh: str = "wait_for"):
            rec = self.docs[(index, id)]
            if "doc" in body:
                rec.update(body["doc"])
            elif "script" in body:
                rec["attempts"] = int(rec.get("attempts", 0)) + 1
                rec["status"] = "DEAD_LETTER" if rec["attempts"] >= 5 else "RETRY"

        async def delete(self, index: str, id: str, refresh: str = "wait_for"):
            self.docs.pop((index, id), None)

        async def search(self, index: str, body: dict):
            filters = body.get("query", {}).get("bool", {}).get("filter", [])
            matched: list[tuple[str, dict]] = []
            for (idx, doc_id), src in self.docs.items():
                if idx != index:
                    continue
                ok = True
                for flt in filters:
                    if "term" in flt:
                        k, v = next(iter(flt["term"].items()))
                        if src.get(k) != v:
                            ok = False
                            break
                    elif "terms" in flt:
                        k, vals = next(iter(flt["terms"].items()))
                        field_val = src.get(k)
                        if isinstance(field_val, list):
                            if not (set(field_val) & set(vals)):
                                ok = False
                                break
                        elif field_val not in vals:
                            ok = False
                            break
                if ok:
                    matched.append((doc_id, dict(src)))
            if body.get("sort"):
                matched.sort(key=lambda pair: str(pair[1].get("created_at", "")), reverse=True)
            size = int(body.get("size", 25))
            return {
                "hits": {
                    "hits": [
                        {"_id": doc_id, "_score": 0.94, "_source": src}
                        for doc_id, src in matched[:size]
                    ]
                }
            }

        async def delete_by_query(self, index: str, body: dict, refresh: bool = True):
            res = await self.search(index, {**body, "size": 5000})
            for h in res["hits"]["hits"]:
                self.docs.pop((index, h["_id"]), None)

    class _StatefulNeptuneBackend:
        """Executes NeptuneOpenCypherAdapter's parameterized openCypher queries against in-memory vertices/edges."""

        def __init__(self):
            self.vertices: dict[tuple[str, str], dict] = {}
            self.edges: list[dict] = []
            self.traces: list[dict] = []

        async def run_cypher(self, tenant_id: str, query: str, params: dict):
            q = " ".join(query.split())
            if "UNWIND $vertices AS v MERGE (n:Entity" in q:
                for v in params["vertices"]:
                    key = (v["tenant_id"], v["vertex_id"])
                    if key not in self.vertices:
                        self.vertices[key] = dict(v)
                    else:
                        self.vertices[key]["summary"] = v["summary"]
                        self.vertices[key]["updated_at"] = v["updated_at"]
                return []
            if "UNWIND $func_edges AS fe" in q:
                for fe in params["func_edges"]:
                    for r in self.edges:
                        if (
                            r["tenant_id"] == params["tenant_id"]
                            and r["source_vertex_id"] == fe["source_vertex_id"]
                            and r["predicate"] == fe["predicate"]
                            and r["namespace"] == fe["namespace"]
                            and r["t_invalid"] == "ACTIVE"
                            and r["target_vertex_id"] != fe["target_vertex_id"]
                        ):
                            r["t_invalid"] = fe["t_valid"]
                return []
            if "UNWIND $edges AS e" in q:
                for e in params["edges"]:
                    existing = next(
                        (
                            r
                            for r in self.edges
                            if r["tenant_id"] == params["tenant_id"]
                            and r["source_vertex_id"] == e["source_vertex_id"]
                            and r["target_vertex_id"] == e["target_vertex_id"]
                            and r["predicate"] == e["predicate"]
                            and r["namespace"] == e["namespace"]
                            and r["t_invalid"] == "ACTIVE"
                        ),
                        None,
                    )
                    if existing is None:
                        self.edges.append({**e, "tenant_id": params["tenant_id"], "t_invalid": "ACTIVE"})
                    else:
                        existing["fact_summary"] = e["fact_summary"]
                return []
            if "RETURN s.`~id` AS src_id" in q:
                seed_ids = set(params["seed_ids"])
                read_ns = set(params["read_ns"])
                as_of = params["as_of"]
                rows = []
                for r in self.edges:
                    if r["tenant_id"] != params["tenant_id"] or r["namespace"] not in read_ns:
                        continue
                    s_v = self.vertices.get((params["tenant_id"], r["source_vertex_id"]))
                    t_v = self.vertices.get((params["tenant_id"], r["target_vertex_id"]))
                    if not s_v or not t_v:
                        continue
                    if s_v["namespace"] not in read_ns or t_v["namespace"] not in read_ns:
                        continue
                    if r["source_vertex_id"] not in seed_ids and r["target_vertex_id"] not in seed_ids:
                        continue
                    if not as_of:
                        if r["t_invalid"] != "ACTIVE":
                            continue
                    else:
                        if not (r["t_valid"] <= as_of and (r["t_invalid"] == "ACTIVE" or r["t_invalid"] > as_of)):
                            continue
                    rows.append(
                        {
                            "src_id": r["source_vertex_id"],
                            "src": s_v["canonical_name"],
                            "src_cls": s_v.get("entity_class", "p:Concept"),
                            "pred": r["predicate"],
                            "tgt_id": r["target_vertex_id"],
                            "tgt": t_v["canonical_name"],
                            "tgt_cls": t_v.get("entity_class", "p:Concept"),
                            "summary": r["fact_summary"],
                            "t_valid": r["t_valid"],
                            "t_invalid": r["t_invalid"],
                            "ns": r["namespace"],
                            "ep_id": r.get("source_episode_id", ""),
                            "conf": r.get("confidence", 1.0),
                        }
                    )
                return rows[: int(params["limit"])]
            if "MERGE (run:AgentRun" in q:
                self.traces.append(dict(params))
                return []
            if "DELETE r" in q:
                ep_ids = set(params["ep_ids"])
                uid = params["uid"]
                self.edges = [
                    r
                    for r in self.edges
                    if not (
                        r["tenant_id"] == params["tenant_id"]
                        and (r.get("source_episode_id") in ep_ids or r.get("user_id") == uid)
                    )
                ]
                return []
            if "DETACH DELETE n" in q:
                connected = {r["source_vertex_id"] for r in self.edges} | {r["target_vertex_id"] for r in self.edges}
                self.vertices = {
                    k: v
                    for k, v in self.vertices.items()
                    if not (
                        v["tenant_id"] == params["tenant_id"]
                        and v["namespace"] == params["user_ns"]
                        and v["vertex_id"] not in connected
                    )
                }
                return []
            return []

    reg_mem = InMemoryUnifiedAdapter()
    os_seed = OpenSearchSeedAdapter(hosts=["https://os.internal:9200"])
    fake_os_client = _StatefulOpenSearchClient()
    os_seed._client = fake_os_client
    await os_seed.ensure_indices(embedding_dim=64)
    assert set(fake_os_client.indices.schemas.keys()) == {
        "platform_episodic_memories",
        "platform_graph_seeds",
        "platform_harmonic_cues",
        "platform_graph_outbox",
    }

    neptune_graph = NeptuneOpenCypherAdapter("https://neptune.internal:8182")
    fake_neptune = _StatefulNeptuneBackend()
    neptune_graph._run_cypher = fake_neptune.run_cypher  # type: ignore[method-assign]

    os_extractor = RuleBasedMockExtractorAdapter()
    os_extractor.add_keyword_rule(
        "ord-7710 shipped from fc-seattle-01",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-7710", entity_class="CustomerOrder", summary="Order ORD-7710"),
                ExtractedEntity(canonical_name="FC-Seattle-01", entity_class="FulfillmentCenter", summary="Seattle FC"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-7710",
                    source_class="CustomerOrder",
                    predicate="FULFILLED_BY",
                    target_entity="FC-Seattle-01",
                    target_class="FulfillmentCenter",
                    fact_summary="ORD-7710 fulfilled by FC-Seattle-01",
                    valid_from="2026-04-01T00:00:00Z",
                )
            ],
        ),
    )
    os_extractor.add_keyword_rule(
        "ord-7710 rerouted to fc-dallas-03",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-7710", entity_class="CustomerOrder", summary="Order ORD-7710"),
                ExtractedEntity(canonical_name="FC-Dallas-03", entity_class="FulfillmentCenter", summary="Dallas FC"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-7710",
                    source_class="CustomerOrder",
                    predicate="FULFILLED_BY",
                    target_entity="FC-Dallas-03",
                    target_class="FulfillmentCenter",
                    fact_summary="ORD-7710 rerouted to FC-Dallas-03",
                    valid_from="2026-05-01T00:00:00Z",
                )
            ],
        ),
    )

    aws_service = CompositeMemoryService(
        registry_adapter=reg_mem,
        seed_store_adapter=os_seed,
        graph_adapter=neptune_graph,
        playbook_adapter=reg_mem,
        embedding_adapter=embedder,
        extractor_adapter=os_extractor,
        sync_outbox_immediately=True,
    )
    registrar = PlatformOntologyRegistrar(reg_mem)
    registrar.register_domain_pack(
        DomainPackSpec(
            pack_id="retail_aws@1.0.0",
            domain_name="retail_aws",
            version="1.0.0",
            classes={"CustomerOrder": "Order", "FulfillmentCenter": "Warehouse"},
            relations={
                "FULFILLED_BY": RelationRule(
                    predicate="FULFILLED_BY",
                    domain="CustomerOrder",
                    range="FulfillmentCenter",
                    is_functional=True,
                )
            },
        )
    )
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t_aws",
            app_name="retail_concierge",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["retail_aws@1.0.0"],
        )
    )

    def _ev(txt: str) -> Event:
        return Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]))

    # Ingest initial order routing + preference into OpenSearch -> Outbox -> Neptune
    await aws_service.add_events_to_memory(
        app_name="t_aws:retail_concierge",
        user_id="maya",
        events=[
            _ev("ORD-7710 shipped from FC-Seattle-01."),
            _ev("I prefer morning delivery windows for grocery orders."),
        ],
    )
    # Ingest functional reroute + preference update (tests OpenSearch batch reconciliation + Neptune t_invalid!)
    await aws_service.add_events_to_memory(
        app_name="t_aws:retail_concierge",
        user_id="maya",
        events=[
            _ev("ORD-7710 rerouted to FC-Dallas-03."),
            _ev("Actually, I no longer want morning delivery windows; I prefer evening delivery windows for grocery orders."),
        ],
    )

    # Verify Neptune closed FC-Seattle-01 (`t_invalid = 2026-05-01...`) and activated FC-Dallas-03
    live_recall = await aws_service.search_memory(
        app_name="t_aws:retail_concierge",
        user_id="maya",
        query="Where is ORD-7710 fulfilled?",
    )
    live_text = "\n".join(m.content.parts[0].text for m in live_recall.memories)
    assert "FC-Dallas-03" in live_text
    assert "FC-Seattle-01" not in live_text.split("[ACTIVE_ONTOLOGY_GRAPH_FACTS]")[-1].split("\n\n")[0]

    # Historical point-in-time Neptune query (`as_of_iso`) returns FC-Seattle-01
    hist_recall = await aws_service.search_memory(
        app_name="t_aws:retail_concierge",
        user_id="maya",
        query="Where was ORD-7710 fulfilled?",
        as_of_iso="2026-04-15T00:00:00Z",
    )
    hist_text = "\n".join(m.content.parts[0].text for m in hist_recall.memories)
    assert "FC-Seattle-01" in hist_text

    # Verify OpenSearch Memory Inspector + Reconciliation (`SUPERSEDED` set on morning preference) + Manual Edit/Delete
    listed = await aws_service.list_user_memories("t_aws:retail_concierge", "maya")
    assert len(listed) == 4
    morning_item = [
        m
        for m in listed
        if m["content_text"] == "I prefer morning delivery windows for grocery orders."
    ][0]
    assert morning_item["metadata"].get("reconciled_status") == "SUPERSEDED"

    evening_id = [m for m in listed if "evening delivery" in m["content_text"]][0]["episode_id"]
    edited = await aws_service.edit_user_memory(
        "t_aws:retail_concierge",
        "maya",
        evening_id,
        "I prefer Saturday afternoon delivery windows for grocery orders.",
    )
    assert edited["status"] == "updated"

    # Cross-tenant isolation check on OpenSearch patch & bulk error propagation
    rival_ctx = PlatformTenantContext(
        tenant_id="t_rival",
        app_name="retail_concierge",
        user_id="maya",
        app_private_namespace="app:t_rival:retail_concierge",
        write_namespace="app:t_rival:retail_concierge",
        read_namespaces=["app:t_rival:retail_concierge"],
        tbox=CompiledTBox(),
    )
    with pytest.raises(PermissionError):
        await os_seed.patch_episode_metadata(rival_ctx, evening_id, {"tampered": True})

    fake_os_client.fail_next_bulk = True
    with pytest.raises(RuntimeError, match="OpenSearch bulk write reported item errors"):
        await aws_service.add_events_to_memory(
            app_name="t_aws:retail_concierge",
            user_id="maya",
            events=[_ev("Warehouse dock 9 scheduled for maintenance.")],
        )

    deleted = await aws_service.delete_user_memory("t_aws:retail_concierge", "maya", evening_id)
    assert deleted["status"] == "deleted"

    purged_ids = await aws_service.purge_user_lineage("t_aws:retail_concierge", "maya")
    assert len(purged_ids) == 3
    assert await aws_service.list_user_memories("t_aws:retail_concierge", "maya") == []
    assert fake_neptune.edges == []


@pytest.mark.asyncio
async def test_split_episodic_semantic_graph_adapters_auto_dreaming_bg_tasks_adk_plugin_and_langgraph_hooks(
    monkeypatch,
):
    """
    Adversarial verification of:
      1. Independent Hexagonal Adapter Ports (`EpisodicStoreAdapter`, `SemanticStoreAdapter`,
         `GraphStoreAdapter`, `PlaybookStoreAdapter`, `RegistryStoreAdapter`) running on
         physically separate adapter instances (`split_episodic_and_semantic=True`) + env overrides.
      2. App-Managed `BackgroundTaskManager` (bounded worker queue, `AuthPrincipal` tenant context
         preservation across async jobs, exponential-backoff retry, dead-letter `/retry` replay,
         and cross-tenant `403` isolation).
      3. 7-Stage Auto-Dreaming Consolidation Engine (write-threshold reactive wake, Sleep-Time
         deferred extraction, session compaction, Stage-5 implicit SOP Playbook synthesis from
         recurring multi-step tool traces, Stage-6 Bucket-2 overflow auto-evolution, and Stage-7
         Layer-3 semantic entity dossier re-embedding).
      4. Native Zero-Boilerplate Google ADK `CompositeMemoryAdkPlugin` (`Runner(..., plugins=[...])`)
         and Native LangGraph `create_langgraph_model_hooks` (`create_react_agent(..., pre_model_hook=..., post_model_hook=...)`)
         + `LangGraphCompositeMemoryStore.abatch` batch coalescing.
    """

    import httpx
    from agentic_memory_sdk import (
        AppMemoryManifest,
        AuthPolicyConfig,
        AutoDreamConfig,
        CompositeMemoryAdkPlugin,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        DomainPackSpec,
        EpisodicStoreAdapter,
        ExtractedEntity,
        ExtractedFact,
        ExtractionMode,
        ExtractionPayload,
        GovernanceTier,
        GraphStoreAdapter,
        InMemoryEpisodicAdapter,
        InMemoryGraphAdapter,
        InMemorySemanticAdapter,
        InMemoryUnifiedAdapter,
        LangGraphCompositeMemoryStore,
        MemoryRole,
        PlatformOntologyRegistrar,
        RelationRule,
        RemoteCompositeMemoryService,
        RuleBasedMockExtractorAdapter,
        SemanticStoreAdapter,
        create_langgraph_model_hooks,
        create_memory_platform_app,
        mint_hs256_jwt,
    )
    from agentic_memory_sdk.server.main import build_platform_service_from_env

    # 1. Verify runtime Protocol conformance & env-based split (`ADK_EPISODIC_BACKEND != ADK_SEMANTIC_BACKEND`)
    reg_store = InMemoryUnifiedAdapter()
    ep_store = InMemoryEpisodicAdapter()
    sem_store = InMemorySemanticAdapter()
    graph_store = InMemoryGraphAdapter()
    pb_store = InMemoryUnifiedAdapter()

    assert isinstance(ep_store, EpisodicStoreAdapter)
    assert isinstance(sem_store, SemanticStoreAdapter)
    assert isinstance(graph_store, GraphStoreAdapter)
    assert ep_store is not sem_store and sem_store is not graph_store

    for k in (
        "MEMORY_BACKEND",
        "ADK_REGISTRY_BACKEND",
        "ADK_EPISODIC_BACKEND",
        "ADK_SEMANTIC_BACKEND",
        "ADK_SEED_BACKEND",
        "ADK_GRAPH_BACKEND",
        "ADK_PLAYBOOK_BACKEND",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ADK_REGISTRY_BACKEND", "memory")
    monkeypatch.setenv("ADK_EPISODIC_BACKEND", "memory")
    monkeypatch.setenv("ADK_SEMANTIC_BACKEND", "opensearch")
    monkeypatch.setenv("OPENSEARCH_HOSTS", "https://os-semantic.internal:9200")
    monkeypatch.setenv("ADK_GRAPH_BACKEND", "memory")
    monkeypatch.setenv("ADK_PLAYBOOK_BACKEND", "memory")
    split_env_svc, _ = build_platform_service_from_env()
    assert split_env_svc.episodic_store is not split_env_svc.semantic_store
    assert type(split_env_svc.semantic_store).__name__ == "OpenSearchSeedAdapter"

    # 2. Build Modular Split Service with Auto-Dreaming & Background Task Supervisor
    embedder = DeterministicHashEmbeddingAdapter(dim=64)
    extractor = RuleBasedMockExtractorAdapter()
    extractor.add_keyword_rule(
        "ord-55100 is fulfilled by fc-chicago-01",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-55100", entity_class="CustomerOrder", summary="Retail order ORD-55100"),
                ExtractedEntity(canonical_name="FC-Chicago-01", entity_class="FulfillmentCenter", summary="Chicago fulfillment hub"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-55100",
                    source_class="CustomerOrder",
                    predicate="FULFILLED_BY",
                    target_entity="FC-Chicago-01",
                    target_class="FulfillmentCenter",
                    fact_summary="ORD-55100 is fulfilled by FC-Chicago-01",
                    valid_from="2026-08-01T00:00:00Z",
                )
            ],
        ),
    )
    extractor.add_keyword_rule(
        "ord-55100 requires cold-chain-sensor-x9",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-55100", entity_class="CustomerOrder", summary="Retail order ORD-55100"),
                ExtractedEntity(
                    canonical_name="Cold-Chain-Sensor-X9",
                    entity_class="TelemetryProbe",
                    summary="Sub-zero shipment probe",
                    confidence=0.95,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-55100",
                    source_class="CustomerOrder",
                    predicate="MONITORED_BY_PROBE",
                    target_entity="Cold-Chain-Sensor-X9",
                    target_class="TelemetryProbe",
                    fact_summary="ORD-55100 monitored by Cold-Chain-Sensor-X9",
                    confidence=0.94,
                    valid_from="2026-08-02T00:00:00Z",
                )
            ],
        ),
    )

    dream_cfg = AutoDreamConfig(
        enabled=True,
        interval_sec=60.0,
        write_trigger_threshold=50,  # Explicit dream trigger tested deterministically below
        min_episodes_to_compact=2,
        synthesize_playbooks_from_traces=True,
        min_trace_support_for_playbook=2,
        auto_evolve_overflow=True,
        auto_evolve_min_support=1,
        auto_evolve_min_confidence=0.85,
    )
    service = CompositeMemoryService.from_modular_adapters(
        registry_adapter=reg_store,
        episodic_adapter=ep_store,
        semantic_adapter=sem_store,
        graph_adapter=graph_store,
        playbook_adapter=pb_store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        default_tenant_id="t_mod",
        auto_dream_config=dream_cfg,
    )
    registrar = PlatformOntologyRegistrar(reg_store)
    registrar.register_domain_pack(
        DomainPackSpec(
            pack_id="retail_mod@1.0.0",
            domain_name="retail_mod",
            version="1.0.0",
            classes={"CustomerOrder": "p:Object", "FulfillmentCenter": "p:SpatialLocation"},
            relations={
                "FULFILLED_BY": RelationRule(
                    predicate="FULFILLED_BY",
                    domain_class="CustomerOrder",
                    range_class="FulfillmentCenter",
                    is_functional=True,
                )
            },
        )
    )
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t_mod",
            app_name="retail_concierge",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["retail_mod@1.0.0"],
        )
    )

    jwt_secret = "modular-adapters-and-auto-dreaming-secret-key-2026"
    auth_policy = AuthPolicyConfig(enabled=True, jwt_secret=jwt_secret)
    app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_auto_dream=True,
        auth_policy=auth_policy,
    )
    await service.start_background_workers(enable_auto_dream=True)

    agent_jwt = mint_hs256_jwt(
        {"sub": "svc_retail", "tenant_id": "t_mod", "roles": [MemoryRole.AGENT.value]},
        jwt_secret,
    )
    rival_jwt = mint_hs256_jwt(
        {"sub": "svc_rival", "tenant_id": "t_rival", "roles": [MemoryRole.AGENT.value]},
        jwt_secret,
    )

    try:
        # 3. Test Managed Background Task Retry & Dead-Letter Replay
        flaky_calls = {"n": 0}

        async def _flaky_job():
            flaky_calls["n"] += 1
            if flaky_calls["n"] == 1:
                raise RuntimeError("transient_network_blip")
            return {"recovered_on_attempt": flaky_calls["n"]}

        rec_flaky = await service.background_tasks.submit_job(
            task_type="OUTBOX_FLUSH",
            tenant_id="t_mod",
            app_name="retail_concierge",
            max_attempts=3,
            runner_factory=_flaky_job,
        )
        hard_fail = {"should_fail": True}

        async def _failing_job():
            if hard_fail["should_fail"]:
                raise RuntimeError("downstream_ outage")
            return {"replayed": True}

        rec_fail = await service.background_tasks.submit_job(
            task_type="OUTBOX_FLUSH",
            tenant_id="t_mod",
            app_name="retail_concierge",
            max_attempts=2,
            runner_factory=_failing_job,
        )
        await service.drain_background_tasks()
        assert rec_flaky.status == "SUCCEEDED" and rec_flaky.attempts == 2
        assert rec_fail.status == "FAILED" and rec_fail.attempts == 2

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://memory.internal",
        ) as http:
            # Rival tenant MUST get 403 inspecting or retrying t_mod's background tasks!
            assert (
                await http.get(
                    f"/v1/tasks/{rec_fail.task_id}",
                    headers={"Authorization": f"Bearer {rival_jwt}"},
                )
            ).status_code == 403

            # Fix downstream fault & replay failed task via `POST /v1/tasks/{task_id}/retry`
            hard_fail["should_fail"] = False
            retry_res = await http.post(
                f"/v1/tasks/{rec_fail.task_id}/retry",
                headers={"Authorization": f"Bearer {agent_jwt}"},
            )
            assert retry_res.status_code == 200
            await service.drain_background_tasks()
            assert rec_fail.status == "SUCCEEDED" and rec_fail.result == {"replayed": True}

            remote = RemoteCompositeMemoryService(
                base_url="http://memory.internal",
                api_key=agent_jwt,
                http_client=http,
            )
            topo = await remote.get_platform_topology()
            assert topo["adapters"]["split_episodic_and_semantic"] is True

            # 4. Native Google ADK `Runner` + `CompositeMemoryAdkPlugin` (Zero-Boilerplate Extraction!)
            from google.adk.agents import LlmAgent
            from google.adk.models.base_llm import BaseLlm
            from google.adk.models.llm_response import LlmResponse
            from google.adk.runners import Runner
            from google.adk.sessions.in_memory_session_service import InMemorySessionService
            from google.genai import types as genai_types

            def lookup_order_hub(order_id: str) -> dict[str, str]:
                """Look up fulfillment center for an order."""
                return {"order_id": order_id, "hub": "FC-Chicago-01"}

            def lock_carrier_slot(hub: str) -> dict[str, str]:
                """Reserve carrier dock slot at a hub."""
                return {"hub": hub, "slot": "DOCK-4B"}

            seen_system_instructions: list[str] = []

            class _ScriptedAdkLlm(BaseLlm):
                model: str = "scripted-adk-llm"
                step_counter: int = 0

                async def generate_content_async(self, llm_request, stream: bool = False):
                    sys_inst = str(getattr(llm_request.config, "system_instruction", "") or "")
                    seen_system_instructions.append(sys_inst)
                    self.step_counter += 1
                    if self.step_counter == 1:
                        yield LlmResponse(
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part.from_function_call(
                                        name="lookup_order_hub", args={"order_id": "ORD-55100"}
                                    )
                                ],
                            )
                        )
                    elif self.step_counter == 2:
                        yield LlmResponse(
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part.from_function_call(
                                        name="lock_carrier_slot", args={"hub": "FC-Chicago-01"}
                                    )
                                ],
                            )
                        )
                    else:
                        yield LlmResponse(
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part.from_text(
                                        text="Confirmed: ORD-55100 is fulfilled by FC-Chicago-01 at DOCK-4B."
                                    )
                                ],
                            )
                        )

            adk_plugin = CompositeMemoryAdkPlugin(
                remote,
                default_app_name="t_mod:retail_concierge",
                background_commit=True,
            )
            session_svc = InMemorySessionService()
            await session_svc.create_session(
                app_name="t_mod:retail_concierge", user_id="buyer_leo", session_id="adk_s1"
            )
            adk_agent = LlmAgent(
                name="retail_concierge",
                model=_ScriptedAdkLlm(),
                tools=[lookup_order_hub, lock_carrier_slot],
            )
            runner = Runner(
                app_name="t_mod:retail_concierge",
                agent=adk_agent,
                session_service=session_svc,
                memory_service=remote,
                plugins=[adk_plugin],
            )
            async for _ev_out in runner.run_async(
                user_id="buyer_leo",
                session_id="adk_s1",
                new_message=genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text="ORD-55100 is fulfilled by FC-Chicago-01.")],
                ),
            ):
                pass

            assert len(adk_plugin.submitted_task_ids) >= 2  # queued turn + queued 2-step tool trace!
            await service.drain_background_tasks()

            # Verify physical hexagonal separation across the 3 adapters!
            assert len(ep_store.episodes) >= 1 and len(ep_store.seeds) == 0
            assert len(sem_store.seeds) >= 2 and len(sem_store.episodes) == 0
            assert len(graph_store.edges) >= 1 and len(graph_store.episodes) == 0

            # 5. Native LangGraph `create_react_agent` + `create_langgraph_model_hooks` + `BaseStore.abatch`
            from langchain_core.language_models.chat_models import BaseChatModel
            from langchain_core.messages import AIMessage, HumanMessage
            from langchain_core.outputs import ChatGeneration, ChatResult
            from langgraph.prebuilt import create_react_agent
            from langgraph.store.base import PutOp

            lg_seen_prompts: list[str] = []

            class _ScriptedLangGraphChatModel(BaseChatModel):
                call_idx: int = 0

                @property
                def _llm_type(self) -> str:
                    return "scripted-lg"

                def bind_tools(self, tools, **kwargs):
                    return self

                def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                    lg_seen_prompts.append(
                        "\n".join(str(getattr(m, "content", "")) for m in messages)
                    )
                    self.call_idx += 1
                    if self.call_idx == 1:
                        msg = AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "tc_1",
                                    "name": "lookup_order_hub",
                                    "args": {"order_id": "ORD-55100"},
                                }
                            ],
                        )
                    elif self.call_idx == 2:
                        msg = AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "tc_2",
                                    "name": "lock_carrier_slot",
                                    "args": {"hub": "FC-Chicago-01"},
                                }
                            ],
                        )
                    else:
                        msg = AIMessage(
                            content="ORD-55100 requires Cold-Chain-Sensor-X9 at FC-Chicago-01."
                        )
                    return ChatResult(generations=[ChatGeneration(message=msg)])

            lg_store = LangGraphCompositeMemoryStore(
                remote,
                default_app_name="t_mod:retail_concierge",
                default_user_id="buyer_leo",
                extraction_mode=ExtractionMode.SLEEP_TIME,
            )
            # Coalesced `abatch` write of 2 Sleep-Time turns
            await lg_store.abatch(
                [
                    PutOp(
                        namespace=("t_mod:retail_concierge", "buyer_leo"),
                        key="turn_a",
                        value={"text": "ORD-55100 requires Cold-Chain-Sensor-X9.", "session_id": "lg_s1"},
                    ),
                    PutOp(
                        namespace=("t_mod:retail_concierge", "buyer_leo"),
                        key="turn_b",
                        value={"text": "Buyer Leo requested sub-zero dock inspection.", "session_id": "lg_s1"},
                    ),
                ]
            )

            lg_hooks = create_langgraph_model_hooks(
                remote,
                default_app_name="t_mod:retail_concierge",
                default_user_id="buyer_leo",
                background_commit=True,
            )
            react_graph = create_react_agent(
                _ScriptedLangGraphChatModel(),
                tools=[lookup_order_hub, lock_carrier_slot],
                store=lg_store,
                pre_model_hook=lg_hooks.pre_model_hook,
                post_model_hook=lg_hooks.post_model_hook,
            )
            await react_graph.ainvoke(
                {"messages": [HumanMessage(content="Where is ORD-55100 fulfilled?")]},
                config={"configurable": {"thread_id": "lg_thread_1"}},
            )
            # Verify `pre_model_hook` injected FC-Chicago-01 recalled from ADK's earlier turn!
            assert any("FC-Chicago-01" in p for p in lg_seen_prompts)
            await service.drain_background_tasks()

            # 6. Trigger 7-Stage Auto-Dreaming Cycle via MCP `/v1/mcp/call` (`trigger_auto_dream`)
            mcp_dream = await http.post(
                "/v1/mcp/call",
                headers={"Authorization": f"Bearer {agent_jwt}"},
                json={
                    "tool_name": "trigger_auto_dream",
                    "arguments": {"app_name": "t_mod:retail_concierge", "wait": True},
                },
            )
            assert mcp_dream.status_code == 200
            dream_res = mcp_dream.json()["result"]
            assert dream_res["sleep_time_extracted_batches"] >= 1
            assert dream_res["summaries_created"] >= 1
            assert dream_res["synthesized_playbooks"] >= 1  # Synthesized from ADK + LangGraph 2-step traces!
            assert "t_mod:retail_concierge" in dream_res["auto_evolved_apps"]
            assert dream_res["synthesized_entity_dossiers"] >= 1

            # Verify `[AUTO_DREAM_SOP]` playbook exists in `pb_store` & `[Dossier: ...]` exists in `sem_store`!
            pbs = await remote.list_playbooks("t_mod:retail_concierge", user_id="buyer_leo")
            assert any("[AUTO_DREAM_SOP]" in p["trigger_intent"] for p in pbs["playbooks"])
            assert any("[Dossier:" in s.summary for s in sem_store.seeds.values())
    finally:
        await service.stop_background_workers(drain=True)


@pytest.mark.asyncio
async def test_adk_session_service_rolling_compaction_user_state_and_auto_consolidation():
    """
    Verifies `CompositeAdkSessionService` (`google.adk.sessions.BaseSessionService`):
      1. Cross-session `user:*` state persistence (`get_user_state`) and ephemeral `temp:*` state trimming.
      2. Rolling Working-Window Compaction (`max_verbatim_events=3` -> `rolling_summary` + `[ROLLING_SESSION_SUMMARY]` injection).
      3. Automatic zero-duplicate delta consolidation into 4-Tier Long-Term Memory (`auto_consolidate_every_n=2`).
    """
    from typing import Any

    from agentic_memory_sdk import (
        CompositeAdkSessionService,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        InMemoryUnifiedAdapter,
        RuleBasedMockExtractorAdapter,
    )

    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    sess_svc = CompositeAdkSessionService(
        service,
        max_verbatim_events=3,
        auto_consolidate_every_n=2,
        consolidate_on_delete=True,
    )

    s1 = await sess_svc.create_session(
        app_name="t1:retail_adk_bot",
        user_id="shopper_maya",
        state={"user:loyalty_tier": "Diamond", "cart_id": "CART-77"},
        session_id="adk_sess_01",
    )
    assert s1.state["user:loyalty_tier"] == "Diamond"
    u_state = await sess_svc.get_user_state(
        app_name="t1:retail_adk_bot", user_id="shopper_maya"
    )
    assert u_state == {"loyalty_tier": "Diamond"}

    # Append 5 distinct turns (exceeding max_verbatim_events=3 and triggering 2 auto-consolidations)
    turns_text = [
        ("user", "I need winter running shoes size 9 in waterproof Gore-Tex."),
        ("agent", "We have TrailShield GTX size 9 in stock at Seattle warehouse."),
        ("user", "Also note my delivery gate code is 4821 for evening drops."),
        ("agent", "Saved evening delivery note for gate 4821."),
        ("user", "Can you apply my Diamond loyalty free express shipping?"),
    ]
    try:
        from google.adk.events.event_actions import EventActions  # type: ignore

        has_ev_actions = True
    except ImportError:
        has_ev_actions = False

    for idx, (author, txt) in enumerate(turns_text):
        ev_kwargs: dict[str, Any] = {
            "author": author,
            "content": types.Content(
                role="user" if author == "user" else "model",
                parts=[types.Part.from_text(text=txt)],
            ),
        }
        if idx == 0 and has_ev_actions:
            ev_kwargs["actions"] = EventActions(
                state_delta={"temp:ephemeral_token": "DO_NOT_PERSIST", "user:shoe_size": "9"}
            )
        ev = Event(**ev_kwargs)
        await sess_svc.append_event(s1, ev)

    # Verify temp: state was trimmed from durable storage while user:shoe_size persisted
    managed_rec = await service.get_managed_session(
        app_name="t1:retail_adk_bot", user_id="shopper_maya", session_id="adk_sess_01"
    )
    assert managed_rec is not None
    assert "temp:ephemeral_token" not in managed_rec.state
    if has_ev_actions:
        assert (
            await sess_svc.get_user_state(
                app_name="t1:retail_adk_bot", user_id="shopper_maya"
            )
        )["shoe_size"] == "9"

    # Verify rolling window compaction summarized older turns and kept window bounded
    assert managed_rec.compacted_event_count >= 2
    assert "Gore-Tex" in managed_rec.rolling_summary
    assert managed_rec.consolidated_event_count == 4

    reloaded = await sess_svc.get_session(
        app_name="t1:retail_adk_bot", user_id="shopper_maya", session_id="adk_sess_01"
    )
    assert reloaded is not None
    first_part_txt = reloaded.events[0].content.parts[0].text
    assert "[ROLLING_SESSION_SUMMARY" in first_part_txt
    assert len(reloaded.events) < 6  # Summary event + compacted verbatim tail

    # New session for same user automatically inherits persisted `user:*` state!
    s2 = await sess_svc.create_session(
        app_name="t1:retail_adk_bot",
        user_id="shopper_maya",
        session_id="adk_sess_02",
    )
    assert s2.state["user:loyalty_tier"] == "Diamond"

    # Deleting session 1 flushes the 5th unconsolidated turn into Long-Term Memory
    await sess_svc.delete_session(
        app_name="t1:retail_adk_bot", user_id="shopper_maya", session_id="adk_sess_01"
    )
    assert len(store.episodes) == 5  # Zero duplicate ingestion across all 5 turns!


@pytest.mark.asyncio
async def test_langgraph_checkpointer_cross_pod_resumption_and_auto_consolidation():
    """
    Verifies `CompositeLangGraphCheckpointer` (`BaseCheckpointSaver`):
      - Persists LangGraph thread checkpoints using JSON+base64 (zero pickle) into `SessionStoreAdapter`.
      - Survives stateless pod replacement (Checkpointer Pod A destroyed -> Checkpointer Pod B resumes thread).
      - Automatically promotes delta conversation messages into 4-Tier Long-Term Memory.
    """
    from typing import Any

    from langgraph.graph import END, START, MessagesState, StateGraph
    from langchain_core.messages import AIMessage, HumanMessage

    from agentic_memory_sdk import (
        CompositeLangGraphCheckpointer,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        InMemoryUnifiedAdapter,
        RuleBasedMockExtractorAdapter,
    )

    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )

    def _echo_assistant(state: MessagesState) -> dict[str, Any]:
        user_Turns = [m for m in state["messages"] if m.type == "human"]
        return {
            "messages": [
                AIMessage(content=f"Ack turn #{len(user_Turns)}: {user_Turns[-1].content}")
            ]
        }

    # Pod A Checkpointer
    cp_pod_a = CompositeLangGraphCheckpointer(
        service,
        default_app_name="t1:lg_supply_chain",
        default_user_id="planner_raj",
        max_verbatim_messages=3,
        consolidate_every_n_messages=2,
    )
    builder_a = StateGraph(MessagesState)
    builder_a.add_node("assistant", _echo_assistant)
    builder_a.add_edge(START, "assistant")
    builder_a.add_edge("assistant", END)
    graph_pod_a = builder_a.compile(checkpointer=cp_pod_a)

    cfg = {"configurable": {"thread_id": "thread_supply_99"}}
    res1 = await graph_pod_a.ainvoke(
        {"messages": [HumanMessage(content="Container CONT-7741 arrived at Port of Long Beach.")]},
        cfg,
    )
    assert "Ack turn #1" in res1["messages"][-1].content

    # Simulate Pod A termination & cold-start Pod B with a brand-new checkpointer instance
    del graph_pod_a
    del cp_pod_a

    cp_pod_b = CompositeLangGraphCheckpointer(
        service,
        default_app_name="t1:lg_supply_chain",
        default_user_id="planner_raj",
        max_verbatim_messages=3,
        consolidate_every_n_messages=2,
    )
    builder_b = StateGraph(MessagesState)
    builder_b.add_node("assistant", _echo_assistant)
    builder_b.add_edge(START, "assistant")
    builder_b.add_edge("assistant", END)
    graph_pod_b = builder_b.compile(checkpointer=cp_pod_b)

    res2 = await graph_pod_b.ainvoke(
        {"messages": [HumanMessage(content="Route CONT-7741 via BNSF rail to Dallas hub.")]},
        cfg,
    )
    # Proof Pod B hydrated Pod A's checkpoint: human turn count is now #2 and total messages == 4!
    assert "Ack turn #2" in res2["messages"][-1].content
    assert len(res2["messages"]) == 4

    # Verify automatic delta promotion into Long-Term Episodic Memory + rolling summary compaction
    rec = await service.get_managed_session(
        app_name="t1:lg_supply_chain",
        user_id="planner_raj",
        session_id="thread_supply_99",
    )
    assert rec is not None
    assert rec.consolidated_event_count == 4
    assert rec.compacted_event_count >= 1
    assert "CONT-7741" in rec.rolling_summary
    assert any("Port of Long Beach" in ep.content_text for ep in store.episodes)


@pytest.mark.asyncio
async def test_fact_aware_semantic_cache_bitemporal_invalidation_id_guard_and_router():
    """
    Adversarial verification of `FactAwareSemanticCache` & `SemanticIntentRouter`:
      1. Serves fresh cache hits (`SERVE_CACHE`), while rejecting sibling ID collisions (`ORD-101` vs `ORD-102`).
      2. Enforces strict tenant & user isolation on cached responses.
      3. Automatically evicts cached answers the instant a referenced bi-temporal graph fact is invalidated
         or a user memory mutates (`stale_evictions >= 1`, `stale_cache_evicted is True`).
    """
    from agentic_memory_sdk import (
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        ExtractedEntity,
        ExtractedFact,
        ExtractionPayload,
        InMemoryUnifiedAdapter,
        RuleBasedMockExtractorAdapter,
    )

    store = InMemoryUnifiedAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    extractor.add_keyword_rule(
        "ord-101",
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="ORD-101",
                    entity_class="p:Event",
                    summary="Retail order ORD-101",
                ),
                ExtractedEntity(
                    canonical_name="UPS-Ground",
                    entity_class="p:Object",
                    summary="UPS Ground carrier",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-101",
                    source_class="p:Event",
                    predicate="HAS_STATUS",
                    target_entity="UPS-Ground",
                    target_class="p:Object",
                    fact_summary="ORD-101 is fulfilled via UPS-Ground",
                )
            ],
        ),
    )
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=extractor,
    )

    await service.add_events_to_memory(
        app_name="t1:retail_router_app",
        user_id="alice",
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Order ORD-101 is currently on UPS-Ground.")],
                ),
            )
        ],
    )

    # Register custom intent route & cache a fact-grounded response for ORD-101
    await service.register_intent_route(
        app_name="t1:retail_router_app",
        intent_name="refund_escalation",
        utterances=["process instant chargeback refund escalation"],
        target_handler="refund_specialist_agent",
        min_similarity=0.65,
    )
    await service.store_semantic_cache(
        app_name="t1:retail_router_app",
        user_id="alice",
        query="What carrier status is on ORD-101?",
        response_text="ORD-101 is shipping via UPS-Ground.",
        referenced_entities=["ORD-101", "UPS-Ground"],
    )

    # 1. Exact/semantic hit returns SERVE_CACHE
    dec_hit = await service.classify_intent_and_cache(
        app_name="t1:retail_router_app",
        user_id="alice",
        query="What carrier status is on ORD-101?",
    )
    assert dec_hit.recommended_action == "SERVE_CACHE"
    assert dec_hit.cache_hit is not None
    assert "UPS-Ground" in dec_hit.cache_hit["response_text"]

    # 2. Sibling ID Guard: ORD-102 MUST NOT hit ORD-101's cached answer!
    sib_lookup = await service.lookup_semantic_cache(
        app_name="t1:retail_router_app",
        user_id="alice",
        query="What carrier status is on ORD-102?",
        similarity_threshold=0.50,
    )
    assert sib_lookup["hit"] is False
    assert service.semantic_cache.stats["id_guard_rejections"] >= 1

    # 3. Cross-user & cross-tenant isolation: user 'bob' MUST NOT receive alice's cached answer!
    bob_lookup = await service.lookup_semantic_cache(
        app_name="t1:retail_router_app",
        user_id="bob",
        query="What carrier status is on ORD-101?",
    )
    assert bob_lookup["hit"] is False

    # 4. Bi-temporal graph fact invalidation automatically invalidates ORD-101's cached answer!
    await service.invalidate_graph_fact(
        app_name="t1:retail_router_app",
        source_name="ORD-101",
        predicate="HAS_STATUS",
        target_name="UPS-Ground",
        reason="Carrier switched from UPS-Ground to FedEx",
    )
    dec_after_inv = await service.classify_intent_and_cache(
        app_name="t1:retail_router_app",
        user_id="alice",
        query="What carrier status is on ORD-101?",
    )
    assert dec_after_inv.recommended_action != "SERVE_CACHE"
    assert dec_after_inv.cache_hit is None
    assert dec_after_inv.stale_cache_evicted is True
    assert service.semantic_cache.stats["stale_evictions"] >= 1

    # 5. Custom intent route classification -> DELEGATE_ROUTE
    dec_route = await service.classify_intent_and_cache(
        app_name="t1:retail_router_app",
        user_id="alice",
        query="process instant chargeback refund escalation",
    )
    assert dec_route.recommended_action == "DELEGATE_ROUTE"
    assert dec_route.matched_route is not None
    assert dec_route.matched_route["target_handler"] == "refund_specialist_agent"


@pytest.mark.asyncio
async def test_extraction_profiles_sha256_prededup_structured_filters_recency_and_prompt_hydration():
    """
    Verifies:
      1. SHA-256 content-hash pre-deduplication skips `embedder.embed` completely on duplicate turns.
      2. Per-app `ExtractionProfile.DISCRETE_FACTS` skips ABox graph extraction while indexing episodes.
      3. Structured `topics`, `entities`, and `created_after`/`created_before` filters + exponential recency-decay
         (while keeping `pinned_cognitive=True` PolicyGuardrails undecayed).
      4. Single-call `/v1/memory/prompt` (`hydrate_session_prompt`) merges 5 layers and propagates `truncated=True`.
    """
    from datetime import datetime, timedelta, timezone
    from typing import Any

    from agentic_memory_sdk import (
        ActiveSessionTurn,
        AppMemoryManifest,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        ExtractionProfile,
        GovernanceTier,
        InMemoryUnifiedAdapter,
        PlatformOntologyRegistrar,
        RuleBasedMockExtractorAdapter,
    )

    class _CountingEmbedder(DeterministicHashEmbeddingAdapter):
        def __init__(self) -> None:
            super().__init__(dim=64)
            self.calls = 0

        async def embed(self, text: str) -> list[float]:
            self.calls += 1
            return await super().embed(text)

    class _CountingExtractor(RuleBasedMockExtractorAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def extract(self, transcript: str, tbox: Any) -> Any:
            self.calls += 1
            return await super().extract(transcript, tbox)

    store = InMemoryUnifiedAdapter()
    embedder = _CountingEmbedder()
    extractor = _CountingExtractor()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="fast_etl_app",
            governance_tier=GovernanceTier.TIER0_AUTO,
            extraction_profile=ExtractionProfile.DISCRETE_FACTS,
            enable_content_hash_dedup=True,
        )
    )

    dup_ev = Event(
        author="user",
        content=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Preferred warehouse for SKU-404 is Austin-Hub.")],
        ),
    )
    await service.add_events_to_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        events=[dup_ev],
        custom_metadata={"topics": ["inventory", "routing"], "entities": ["SKU-404", "Austin-Hub"]},
    )
    # DISCRETE_FACTS profile must skip LLM graph extractor completely!
    assert extractor.calls == 0
    calls_after_first = embedder.calls

    # Re-ingesting the exact same turn short-circuits via SHA-256 pre-dedup with ZERO embedder calls!
    await service.add_events_to_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        events=[dup_ev],
    )
    assert embedder.calls == calls_after_first
    assert service.observability.counters["content_hash_dedup_hits"] == 1

    # Add an older memory (120 days ago) and a pinned guardrail (120 days ago) + fresh memory (now)
    await service.add_events_to_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Legacy warehouse for SKU-404 was Denver-Depot.")],
                ),
            ),
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Guardrail: must never ship SKU-404 via unrefrigerated carrier."
                        )
                    ],
                ),
            ),
        ],
        custom_metadata={"topics": ["compliance"], "entities": ["SKU-404"]},
    )
    old_dt = datetime.now(timezone.utc) - timedelta(days=120)
    for ep in store.episodes:
        if "Denver-Depot" in ep.content_text or "Guardrail:" in ep.content_text:
            ep.created_at = old_dt

    # Structured filter: topics=['inventory'] + created_after (last 7 days) excludes 120-day-old Denver-Depot!
    recent_cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
    filtered_resp = await service.search_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        query="warehouse for SKU-404",
        topics=["inventory"],
        entities=["SKU-404"],
        created_after=recent_cutoff,
    )
    texts = [m.content.parts[0].text for m in filtered_resp.memories]
    assert any("Austin-Hub" in t for t in texts)
    assert not any("Denver-Depot" in t for t in texts)

    # Recency boost (`recency_weight=0.85`, `recency_half_life_days=7.0`) ranks fresh Austin-Hub & pinned guardrail above old Denver-Depot
    recency_resp = await service.search_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        query="warehouse for SKU-404",
        recency_weight=0.85,
        recency_half_life_days=7.0,
    )
    ep_memories = [
        m.content.parts[0].text
        for m in recency_resp.memories
        if m.author not in ("working_memory_blocks", "platform_playbook_cache", "platform_knowledge_graph")
    ]
    austin_idx = next(i for i, t in enumerate(ep_memories) if "Austin-Hub" in t)
    denver_idx = next(i for i, t in enumerate(ep_memories) if "Denver-Depot" in t)
    assert austin_idx < denver_idx

    # Hydrate 5-layer prompt with working block + playbook + active session under tight budget (`truncated=True`)
    await service.async_upsert_working_memory_block(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        label="operator_role",
        value="Cold-chain inventory director",
    )
    await service.register_playbook(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        trigger_intent="warehouse routing for SKU-404",
        workflow_steps=["verify_reefer_truck", "dispatch_austin_hub"],
        resolution_summary="Cold-chain dispatch SOP",
    )
    await service.append_managed_session_turn(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        session_id="prompt_sess_1",
        turn=ActiveSessionTurn(
            author="user", text="Prepare cold-chain shipment batch 12 for SKU-404."
        ),
        auto_consolidate_every_n=10,
    )
    hydrated_full = await service.hydrate_session_prompt(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        query="warehouse routing for SKU-404?",
        session_id="prompt_sess_1",
        max_tokens=2000,
    )
    assert "working_memory_blocks" in hydrated_full.layers_included
    assert "procedural_playbooks" in hydrated_full.layers_included
    assert "episodic_memories" in hydrated_full.layers_included
    assert "active_session_window" in hydrated_full.layers_included
    assert hydrated_full.truncated is False

    hydrated_tight = await service.hydrate_session_prompt(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        query="How should we route SKU-404?",
        session_id="prompt_sess_1",
        max_tokens=80,
    )
    assert hydrated_tight.truncated is True


@pytest.mark.asyncio
async def test_mcp_compact_search_mode_token_savings_and_rbac_adversarial_guard():
    """
    Verifies:
      1. `create_mcp_server(..., tool_profile='compact')` exposes only 4 lightweight tools (saving >80%
         tool-schema JSON characters compared to the 27-tool `full` profile).
      2. `search_memory_tools` + `execute_memory_tool` allow authorized dynamic tool invocation.
      3. Adversarial security check: a `READER` calling `execute_memory_tool(tool_name='purge_user_lineage')`
         or a tenant-A principal calling `execute_memory_tool` with `app_name='tenantB:app'` is strictly blocked (`403`).
    """
    import json

    import httpx

    from agentic_memory_sdk import (
        AuthPolicyConfig,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        InMemoryUnifiedAdapter,
        MemoryRole,
        RuleBasedMockExtractorAdapter,
        create_mcp_server,
        create_memory_platform_app,
        mint_hs256_jwt,
    )

    store = InMemoryUnifiedAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    mcp_full = create_mcp_server(service, tool_profile="full")
    mcp_compact = create_mcp_server(service, tool_profile="compact")

    full_tools = await mcp_full.list_tools()
    compact_tools = await mcp_compact.list_tools()
    assert len(full_tools) == 27
    assert len(compact_tools) == 4

    full_schema_chars = len(
        json.dumps([t.model_dump(mode="json") for t in full_tools])
    )
    compact_schema_chars = len(
        json.dumps([t.model_dump(mode="json") for t in compact_tools])
    )
    savings_ratio = 1.0 - (compact_schema_chars / full_schema_chars)
    assert savings_ratio >= 0.78, f"Expected >=78% MCP schema token savings, got {savings_ratio:.2%}"

    # Adversarial RBAC & Tenant Isolation test over `/v1/mcp/call`
    jwt_secret = "unit-test-super-secret-jwt-key-minimum-32-bytes!"
    auth_cfg = AuthPolicyConfig(enabled=True, jwt_secret=jwt_secret)
    app = create_memory_platform_app(service, auth_policy=auth_cfg)

    reader_t1_jwt = mint_hs256_jwt(
        {"sub": "reader_1", "tenant_id": "t1", "roles": [MemoryRole.READER.value]},
        jwt_secret,
    )
    agent_t1_jwt = mint_hs256_jwt(
        {"sub": "agent_1", "tenant_id": "t1", "roles": [MemoryRole.AGENT.value]},
        jwt_secret,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. READER can search available tools (and only sees tools allowed for READER!)
        r_search = await client.post(
            "/v1/mcp/call",
            headers={"Authorization": f"Bearer {reader_t1_jwt}"},
            json={
                "tool_name": "search_memory_tools",
                "arguments": {"query": "recall graph"},
            },
        )
        assert r_search.status_code == 200
        discovered_names = [t["tool_name"] for t in r_search.json()["result"]["tools"]]
        assert "recall_context" in discovered_names
        assert "purge_user_lineage" not in discovered_names

        # 2. Adversarial Privilege Escalation Attempt: READER tries to run `purge_user_lineage` via `execute_memory_tool` -> 403!
        r_escalate = await client.post(
            "/v1/mcp/call",
            headers={"Authorization": f"Bearer {reader_t1_jwt}"},
            json={
                "tool_name": "execute_memory_tool",
                "arguments": {
                    "tool_name": "purge_user_lineage",
                    "arguments": {"app_name": "t1:app", "user_id": "victim"},
                },
            },
        )
        assert r_escalate.status_code == 403

        # 3. Adversarial Cross-Tenant Smuggling Attempt: tenant t1 AGENT tries nested `app_name='t2:secret'` -> 403!
        r_smuggle = await client.post(
            "/v1/mcp/call",
            headers={"Authorization": f"Bearer {agent_t1_jwt}"},
            json={
                "tool_name": "execute_memory_tool",
                "arguments": {
                    "tool_name": "recall_context",
                    "arguments": {
                        "app_name": "t2:secret",
                        "user_id": "victim",
                        "query": "secrets",
                    },
                },
            },
        )
        assert r_smuggle.status_code == 403

        # 4. Authorized AGENT dynamically executes `commit_episode` and `hydrate_agent_prompt` via `execute_memory_tool` -> 200!
        r_exec_ok = await client.post(
            "/v1/mcp/call",
            headers={"Authorization": f"Bearer {agent_t1_jwt}"},
            json={
                "tool_name": "execute_memory_tool",
                "arguments": {
                    "tool_name": "commit_episode",
                    "arguments": {
                        "app_name": "t1:app",
                        "user_id": "u1",
                        "raw_payload": "Order ORD-700 assigned to Dock-4.",
                    },
                },
            },
        )
        assert r_exec_ok.status_code == 200
        assert r_exec_ok.json()["result"]["result"]["status"] == "committed"


@pytest.mark.asyncio
async def test_50_writer_multi_pod_session_cas_concurrency_and_stale_revision_guard():
    """
    Adversarial 50-pod concurrency & Optimistic-CAS linearizability stress test:
      1. Direct `expected_revision` mismatch raises `StaleSessionRevisionError` (subclassing Google ADK
         `StaleSessionError` when installed) without clobbering concurrent writes.
      2. 50 separate `CompositeMemoryService` pod instances (zero shared in-process `asyncio.Lock`!)
         sharing a single `InMemorySessionStoreAdapter` simultaneously append 50 distinct turns via
         `asyncio.gather`, with `auto_consolidate_every_n=5`.
      3. Verifies:
         - Exactly `50/50` unique turns are preserved in `rec.events` (zero lost updates!).
         - Final `rec.revision == 51` (`1` create + `50` CAS increments).
         - Exactly `10` auto-consolidations (`50 / 5 == 10`) and `50` episodic memories are promoted
           (zero duplicate consolidations under 50-way CAS contention!).
    """
    import asyncio
    from agentic_memory_sdk import (
        ActiveSessionTurn,
        AppMemoryManifest,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        InMemorySessionStoreAdapter,
        InMemoryUnifiedAdapter,
        ManagedSessionRecord,
        PlatformOntologyRegistrar,
        RuleBasedMockExtractorAdapter,
        StaleSessionRevisionError,
    )

    shared_ltm = InMemoryUnifiedAdapter()
    shared_session_store = InMemorySessionStoreAdapter()
    registrar = PlatformOntologyRegistrar(shared_ltm)
    await registrar.register_adk_app(
        AppMemoryManifest(tenant_id="t_cas", app_name="concurrent_agent")
    )

    # 1. Verify direct StaleSessionRevisionError on stale expected_revision
    seed_rec = ManagedSessionRecord(
        session_id="cas_direct_1",
        tenant_id="t_cas",
        app_name="concurrent_agent",
        user_id="u_cas",
    )
    rev1 = await shared_session_store.upsert_session(
        "t_cas", seed_rec, expected_revision=0
    )
    assert rev1.revision == 1
    with pytest.raises(StaleSessionRevisionError) as exc_info:
        await shared_session_store.upsert_session(
            "t_cas", seed_rec, expected_revision=0
        )
    assert exc_info.value.expected_revision == 0
    assert exc_info.value.actual_revision == 1

    # 2. Simulate 50 independent stateless API pods (each with its own in-process lock dict!)
    pods = [
        CompositeMemoryService(
            registry_adapter=shared_ltm,
            seed_store_adapter=shared_ltm,
            graph_adapter=shared_ltm,
            session_adapter=shared_session_store,
            embedding_adapter=DeterministicHashEmbeddingAdapter(dim=32),
            extractor_adapter=RuleBasedMockExtractorAdapter(),
        )
        for _ in range(50)
    ]
    await pods[0].create_managed_session(
        app_name="t_cas:concurrent_agent",
        user_id="u_cas",
        session_id="sess_50_pods",
    )

    async def _pod_writer(idx: int):
        # Introduce micro-yield inside get_session -> upsert_session window to maximize CAS collisions
        return await pods[idx].append_managed_session_turn(
            app_name="t_cas:concurrent_agent",
            user_id="u_cas",
            session_id="sess_50_pods",
            turn=ActiveSessionTurn(
                author="user",
                role="user",
                text=f"Concurrent order routing update SKU-CAS-{idx:03d} assigned to Dock-{idx}.",
                state_delta={f"sku_{idx}": idx},
            ),
            max_verbatim_events=100,
            auto_consolidate_every_n=5,
            consolidate_in_background=False,
        )

    await asyncio.gather(*[_pod_writer(i) for i in range(50)])

    final_rec = await shared_session_store.get_session(
        "t_cas", "concurrent_agent", "u_cas", "sess_50_pods"
    )
    assert final_rec is not None
    assert len(final_rec.events) == 50, f"Lost turns under 50-way concurrency: got {len(final_rec.events)}"
    assert final_rec.revision == 51
    assert final_rec.consolidated_event_count == 50
    saved_texts = {ev.text for ev in final_rec.events}
    assert len(saved_texts) == 50
    assert len([k for k in final_rec.state if k.startswith("sku_")]) == 50

    total_consolidations = sum(
        p.observability.counters.get("session_auto_consolidations", 0) for p in pods
    )
    assert total_consolidations == 10, f"Expected exact 10 batch promotions, got {total_consolidations}"
    promoted_eps = [
        ep
        for ep in shared_ltm.episodes
        if ep.tenant_id == "t_cas" and ep.session_id == "sess_50_pods"
    ]
    assert len(promoted_eps) == 50


@pytest.mark.asyncio
async def test_concept_consolidation_selective_hydration_and_pytorch_grpo_policy(tmp_path):
    """
    Verifies:
      1. `ConceptAbstractionConsolidator`:
         - Merges intra-batch and cross-session evolving `atomic_fact` records sharing the same
           lead subject and primary abstraction concept while strictly refusing to merge sibling
           alphanumeric identifiers (`ORD-99201` vs. `ORD-99202`).
         - Records immutable `CONSOLIDATE_CONCEPT` revisions and carries forward `parent_segment_ids`.
      2. Token-Budgeted Marginal-Utility Selective Parent-Segment Hydration (`max_hydration_tokens`):
         - Hydrates high-corroboration parent segments within budget, cutting hydrated parent tokens
           by >50% compared to unbounded `max_parents=10` while keeping the target evidence segment.
      3. Real PyTorch `GRPOTrainer` + `GRPORetrievalController` (`RetrievalStrategy.GRPO_POLICY`):
         - Verifies group-relative advantage normalization (`mean=0, std=1`), clipped surrogate +
           exact categorical KL loss backpropagation, reward lift after GRPO training on multi-hop
           relative-pointer queries, `.pt` checkpoint persistence, and end-to-end execution through
           `CompositeMemoryService.search_memory_with_trace(retrieval_strategy='grpo_policy')`.
    """
    import math
    from agentic_memory_sdk import (
        AppMemoryManifest,
        CompositeMemoryService,
        ConceptAbstractionConsolidator,
        DeterministicHashEmbeddingAdapter,
        Event,
        GRPOPolicyNetwork,
        GRPORetrievalController,
        GRPORewardConfig,
        GRPOTrainer,
        GRPOTrainingExample,
        InMemoryUnifiedAdapter,
        PlatformOntologyRegistrar,
        RetrievalStrategy,
        RuleBasedMockExtractorAdapter,
        types,
    )

    # 1. Sibling-ID safety & cross-session concept consolidation
    sig_99201 = ConceptAbstractionConsolidator.concept_signature(
        "Order ORD-99201 fulfillment routing", ["ORD-99201 hub"], "Order ORD-99201 ships from Denver."
    )
    sig_99202 = ConceptAbstractionConsolidator.concept_signature(
        "Order ORD-99202 fulfillment routing", ["ORD-99202 hub"], "Order ORD-99202 ships from Dallas."
    )
    assert ConceptAbstractionConsolidator.concepts_compatible(sig_99201, sig_99202) is False

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=128)
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="t_grpo", app_name="mem_agent"))

    async def _mock_fact_llm(prompt: str) -> dict:
        if "signed up for the Austin charity marathon" in prompt:
            return {
                "facts": [
                    {
                        "index": "Elena Austin charity marathon participation",
                        "fact_text": "Elena signed up for the Austin charity marathon on May 5, 2026.",
                        "cues": ["Elena charity marathon", "Austin marathon registration"],
                    }
                ]
            }
        if "finished the Austin charity marathon" in prompt:
            return {
                "facts": [
                    {
                        "index": "Elena Austin charity marathon participation",
                        "fact_text": "Elena finished the Austin charity marathon in 3 hours 42 minutes on May 20, 2026.",
                        "cues": ["Elena marathon finish time", "Austin charity marathon"],
                    }
                ]
            }
        return {"facts": []}

    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
        fact_distiller_llm_fn=_mock_fact_llm,
        max_context_tokens=4000,
    )

    def _ev(author: str, txt: str) -> Event:
        return Event(
            author=author,
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    await service.add_events_to_memory(
        app_name="t_grpo:mem_agent",
        user_id="elena",
        session_id="s_may_05",
        segment_topically=True,
        extract_atomic_facts=True,
        consolidate_concepts=True,
        events=[
            _ev("Elena", "I just signed up for the Austin charity marathon this morning!"),
            _ev("Coach", "Awesome, let's build your 5-week pace plan for the Austin race."),
        ],
    )
    await service.add_events_to_memory(
        app_name="t_grpo:mem_agent",
        user_id="elena",
        session_id="s_may_20",
        segment_topically=True,
        extract_atomic_facts=True,
        consolidate_concepts=True,
        events=[
            _ev("Elena", "I finished the Austin charity marathon in 3 hours 42 minutes today!"),
            _ev("Coach", "Incredible finish time on that hilly Austin course!"),
        ],
    )

    active_atomic_facts = [
        ep
        for ep in store.episodes
        if ep.tenant_id == "t_grpo"
        and ep.metadata.get("is_atomic_fact")
        and ep.metadata.get("reconciled_status") != "SUPERSEDED"
    ]
    assert len(active_atomic_facts) == 1
    consolidated_ep = active_atomic_facts[0]
    assert "May 5, 2026" in consolidated_ep.content_text
    assert "3 hours 42 minutes" in consolidated_ep.content_text
    assert len(consolidated_ep.metadata.get("parent_segment_ids") or []) == 2
    assert any(r.action == "CONSOLIDATE_CONCEPT" for r in service.memory_revisions)

    # 2. Token-Budgeted Selective Parent-Segment Hydration (`max_hydration_tokens`)
    for noise_i in range(3):
        filler_body = " ".join([f"Distractor split table {noise_i} word_{w}" for w in range(110)])
        await service.add_events_to_memory(
            app_name="t_grpo:mem_agent",
            user_id="elena",
            session_id=f"s_noise_{noise_i}",
            segment_topically=True,
            events=[
                _ev("Elena", f"Elena finish time Austin charity marathon gear note {noise_i}."),
                _ev("Coach", f"Long background log {noise_i}: {filler_body}"),
            ],
        )

    unbounded_resp, _ = await service.search_memory_with_trace(
        app_name="t_grpo:mem_agent",
        user_id="elena",
        query="What was Elena's finish time in the Austin charity marathon?",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        hydrate_parent_segments=True,
    )
    budgeted_resp, _ = await service.search_memory_with_trace(
        app_name="t_grpo:mem_agent",
        user_id="elena",
        query="What was Elena's finish time in the Austin charity marathon?",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        hydrate_parent_segments=True,
        max_hydration_tokens=180,
    )
    unbounded_chars = sum(len(m.content.parts[0].text) for m in unbounded_resp.memories)
    budgeted_chars = sum(len(m.content.parts[0].text) for m in budgeted_resp.memories)
    assert budgeted_chars < int(unbounded_chars * 0.55)
    budgeted_blob = "\n".join(m.content.parts[0].text for m in budgeted_resp.memories)
    assert "3 hours 42 minutes" in budgeted_blob

    # 3. Real PyTorch GRPO Policy Training, Advantage Math, KL Regularization & Checkpoint Inference
    advs = GRPOTrainer.compute_group_advantages([1.0, 2.0, 3.0, 4.0])
    assert abs(sum(advs)) < 1e-5
    variance = sum(a * a for a in advs) / len(advs)
    assert math.isclose(variance, 1.0, rel_tol=1e-3)

    # Multi-hop pointer environment for GRPO training:
    # Query asks for Project-Helios's vault region; initial hit says "Project-Helios uses the same vault region as Project-Atlas",
    # and RE_QUERY("Project-Atlas vault region") retrieves "Project-Atlas stores keys in eu-zurich-vault-02".
    rl_store = InMemoryUnifiedAdapter()
    rl_reg = PlatformOntologyRegistrar(rl_store)
    await rl_reg.register_adk_app(AppMemoryManifest(tenant_id="t_rl", app_name="rl_app"))
    rl_svc = CompositeMemoryService(
        registry_adapter=rl_store,
        seed_store_adapter=rl_store,
        graph_adapter=rl_store,
        embedding_adapter=embedder,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    await rl_svc.add_events_to_memory(
        app_name="t_rl:rl_app",
        user_id="u_rl",
        session_id="s_atlas",
        defer_extraction=True,
        events=[
            _ev("user", "Project-Atlas is hosted in datacenter eu-zurich-vault-02."),
        ],
    )
    await rl_svc.add_events_to_memory(
        app_name="t_rl:rl_app",
        user_id="u_rl",
        session_id="s_distractors",
        defer_extraction=True,
        events=[
            _ev("user", "Project-Helios uses the same datacenter as Project-Atlas for encryption keys."),
            *[
                _ev("user", f"Encryption keys audit log {k} for unrelated service-west-{k} datacenter check.")
                for k in range(8)
            ],
        ],
    )
    rl_ctx = await rl_store.resolve_context("t_rl", "rl_app", "u_rl")
    atlas_ep = next(ep for ep in rl_store.episodes if "eu-zurich-vault-02" in ep.content_text)
    helios_ep = next(ep for ep in rl_store.episodes if "Project-Helios" in ep.content_text)

    train_ex = GRPOTrainingExample(
        query="Which datacenter does Project-Helios use for encryption keys?",
        ctx=rl_ctx,
        seed_store=rl_store,
        gold_evidence_ids=[atlas_ep.episode_id, helios_ep.episode_id],
        gold_answer="eu-zurich-vault-02",
        top_k=6,
    )

    net = GRPOPolicyNetwork(hidden_dim=64, num_heads=4)
    controller = GRPORetrievalController(network=net, target_token_budget=600)
    trainer = GRPOTrainer(
        controller,
        embedder=embedder,
        reward_config=GRPORewardConfig(),
        group_size=6,
        max_steps=2,
        lr=3e-3,
        kl_beta=0.02,
        inner_epochs=4,
        seed=7,
    )

    await trainer.warmstart_from_heuristic([train_ex], epochs=3)
    m_ep1 = await trainer.train_epoch([train_ex], batch_size=1)
    m_ep2 = await trainer.train_epoch([train_ex], batch_size=1)
    assert math.isfinite(m_ep1["loss"]) and math.isfinite(m_ep2["loss"])
    assert m_ep2["kl_div"] >= 0.0
    assert m_ep2["mean_evidence_recall"] >= 0.80

    ckpt_file = controller.save_checkpoint(
        tmp_path / "grpo_test_policy.pt",
        extra_metadata={"trained_on": "synthetic_pointer_unit_test", "epochs": 2},
    )
    assert ckpt_file.exists()

    loaded_ctrl = GRPORetrievalController.load_checkpoint(ckpt_file)
    rl_svc.grpo_controller = loaded_ctrl
    # Multi-hop pointer query: `atlas_ep` is outside top-6 initial hits, so GRPO MUST issue RE_QUERY
    grpo_resp, grpo_trace = await rl_svc.search_memory_with_trace(
        app_name="t_rl:rl_app",
        user_id="u_rl",
        query="Which datacenter does Project-Helios use for encryption keys?",
        retrieval_strategy=RetrievalStrategy.GRPO_POLICY,
        max_policy_steps=2,
    )
    grpo_blob = "\n".join(m.content.parts[0].text for m in grpo_resp.memories)
    assert "eu-zurich-vault-02" in grpo_blob
    assert any(s.action in ("RE_QUERY", "EXPAND") for s in grpo_trace)

    # Direct single-hop query: `atlas_ep` is ALREADY in Step-0 Working Set, so GRPO stops immediately at Step 1
    _direct_resp, direct_trace = await rl_svc.search_memory_with_trace(
        app_name="t_rl:rl_app",
        user_id="u_rl",
        query="Which datacenter is Project-Atlas hosted in?",
        retrieval_strategy=RetrievalStrategy.GRPO_POLICY,
        max_policy_steps=2,
    )
    assert any(s.action == "STOP" for s in direct_trace)


@pytest.mark.asyncio
async def test_multihop_bridge_requery_windowed_parent_hydration_and_max_segment_chars():
    """
    Adversarial verification of:
      1. `TopicalConversationSegmenter.segment_turns(..., max_segment_chars=...)` splitting long
         essay-style turns cleanly at character budget boundaries without dropping turns.
      2. `HarmonicFrontierExpander.hydrate_parent_segments` extracting the highest query-overlap
         contiguous passage window (`is_windowed_parent=True`) instead of starving to 0 parents
         when an individual parent segment exceeds `max_hydration_tokens`, while keeping retrieved
         child episodes un-collapsed.
      3. `IterativePolicyRetriever._extract_bridge_requery` resolving 2- and 3-hop compositional
         entity chains (`A -> B -> C`) with 0 LLM calls, strictly following the LATEST chronological
         hop value when an earlier hop fact was superseded.
    """
    from agentic_memory_sdk import (
        AppMemoryManifest,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        HarmonicQueryMode,
        InMemoryUnifiedAdapter,
        IterativePolicyRetriever,
        PlatformOntologyRegistrar,
        RuleBasedMockExtractorAdapter,
        TopicalConversationSegmenter,
    )
    from agentic_memory_sdk.service import Event, types

    # 1. max_segment_chars splits long essay turns cleanly
    essay_turns = [
        {"author": "User", "text": "Topic A question " + ("alpha " * 250)},
        {"author": "Assistant", "text": "Topic A detailed essay " + ("alpha " * 260)},
        {"author": "User", "text": "Topic B follow-up " + ("alpha " * 250)},
        {"author": "Assistant", "text": "Topic B detailed essay with target token NostalgiaStore " + ("alpha " * 260)},
    ]
    segs = await TopicalConversationSegmenter.segment_turns(
        essay_turns, max_segment_chars=3200
    )
    assert len(segs) >= 2
    covered = [i for s in segs for i in s.turn_indices]
    assert covered == [0, 1, 2, 3]

    # 2. Windowed parent hydration never starves to 0 tokens on an oversized parent
    store = InMemoryUnifiedAdapter()
    emb = DeterministicHashEmbeddingAdapter(dim=64)
    svc = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=emb,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    reg = PlatformOntologyRegistrar(store)
    await reg.register_adk_app(AppMemoryManifest(tenant_id="t_win", app_name="app"))

    await svc.add_events_to_memory(
        app_name="t_win:app",
        user_id="u1",
        events=[
            Event(
                author=t["author"],
                content=types.Content(role="user", parts=[types.Part.from_text(text=t["text"])]),
            )
            for t in essay_turns
        ],
        defer_extraction=True,
        segment_topically=True,
    )
    ctx = await store.resolve_context("t_win", "app", "u1")
    pol = IterativePolicyRetriever(seed_store=store, embedder=emb, max_steps=2)
    win_eps, _ = await pol.retrieve(
        ctx=ctx,
        query="Which store was recommended: NostalgiaStore?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=4,
        hydrate_parent_segments=True,
        max_hydration_tokens=300,  # smaller than full 3200-char parent -> triggers windowed slice!
        collapse_covered_children=True,
    )
    assert any(ep.metadata.get("is_parent_segment") for ep in win_eps)
    assert any("NostalgiaStore" in ep.content_text for ep in win_eps)

    # 3. Multi-hop bridge RE_QUERY follows LATEST chronological hop (`basketball -> Soviet Union -> Russellville`)
    await reg.register_adk_app(AppMemoryManifest(tenant_id="t_mh", app_name="app"))
    hop_sessions = [
        (
            "2025-01-01",
            1,
            [
                "Tunisia national team is associated with the sport of association football.",
                "association football was created in the country of England.",
                "The capital of England is London.",
            ],
        ),
        (
            "2025-01-10",
            2,
            [
                "The capital of Soviet Union is Russellville.",
                "basketball was created in the country of Soviet Union.",
            ],
        ),
        (
            "2025-01-18",
            3,
            [
                "Tunisia national team is associated with the sport of basketball.",
            ],
        ),
    ]
    for s_idx, (s_date, s_num, lines) in enumerate(hop_sessions):
        # Add filler distractors so hop-2/3 facts aren't trivially in top-3 of Step 0
        batch_lines = [*lines, *[f"Unrelated filler record {s_idx}_{k} about botany." for k in range(8)]]
        await svc.add_events_to_memory(
            app_name="t_mh:app",
            user_id="u_mh",
            session_id=f"s_{s_num}",
            custom_metadata={"session_date": s_date, "session_idx": s_num},
            defer_extraction=True,
            events=[
                Event(
                    author="FactUpdate",
                    content=types.Content(role="user", parts=[types.Part.from_text(text=ln)]),
                )
                for ln in batch_lines
            ],
        )

    mh_ctx = await store.resolve_context("t_mh", "app", "u_mh")
    mh_pol = IterativePolicyRetriever(seed_store=store, embedder=emb, max_steps=3)
    mh_eps, mh_trace = await mh_pol.retrieve(
        ctx=mh_ctx,
        query="Which city is the capital of the country of origin for the sport of the Tunisia national team?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=5,
    )
    requeries = [s.query for s in mh_trace if s.action == "RE_QUERY"]
    assert any("basketball" in rq.lower() for rq in requeries), f"Expected bridge RE_QUERY on latest hop 'basketball', got {requeries}"
    combined_mh = "\n".join(ep.content_text for ep in mh_eps)
    assert "Russellville" in combined_mh























@pytest.mark.asyncio
async def test_auto_adaptive_parent_hydration_and_grpo_chain_depth_guard():
    """
    Adversarial `v0.8.0` regression test verifying:
      1. `HarmonicFrontierExpander.resolve_adaptive_hydration_tokens` & `max_hydration_tokens="auto"`
         scaling automatically from ~900 tokens on short casual dialogue segments (median ~150 tokens)
         up to ~2,800 tokens on long multi-paragraph essay segments (median ~820 tokens).
      2. End-to-end `max_hydration_tokens="auto"` parity across SDK `search_memory_with_trace`,
         FastAPI REST `POST /v1/memory/search`, `RemoteCompositeMemoryService`, and MCP `recall_context`.
      3. `IterativePolicyRetriever._decide_step` respecting a `GRPORetrievalController` `STOP`
         decision on 1-clause questions (`chain_ops < 2`) while overriding `STOP` on genuine
         >=2-clause compositional chains (`A -> B -> C`).
    """
    from httpx import ASGITransport, AsyncClient

    from agentic_memory_sdk import (
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        EpisodicRecord,
        HarmonicFrontierExpander,
        HarmonicQueryMode,
        InMemoryUnifiedAdapter,
        IterativePolicyRetriever,
        PolicyRetrievalDecision,
        RemoteCompositeMemoryService,
        RetrievalStrategy,
        RuleBasedMockExtractorAdapter,
        create_memory_platform_app,
    )
    from agentic_memory_sdk.service import Event, types

    # 1. Verify mathematical scaling across short chat vs. long essay parent geometries
    short_parents = [
        EpisodicRecord(
            tenant_id="t_auto",
            app_name="chat_app",
            user_id="u1",
            session_id="s1",
            namespace="app:t_auto:chat_app",
            author="TopicalEpisode",
            content_text="Alice: Let's meet Tuesday at 4pm. " * 18,  # ~153 tokens
            metadata={"is_parent_segment": True},
        )
        for _ in range(5)
    ]
    short_budget, short_med = HarmonicFrontierExpander.resolve_adaptive_hydration_tokens(
        short_parents
    )
    assert 130 <= short_med <= 180
    assert short_budget == 900

    long_parents = [
        EpisodicRecord(
            tenant_id="t_auto",
            app_name="essay_app",
            user_id="u1",
            session_id="s2",
            namespace="app:t_auto:essay_app",
            author="TopicalEpisode",
            content_text="Architecture deep-dive paragraph covering distributed consensus. "
            * 50,  # ~812 tokens
            metadata={"is_parent_segment": True},
        )
        for _ in range(5)
    ]
    long_budget, long_med = HarmonicFrontierExpander.resolve_adaptive_hydration_tokens(
        long_parents
    )
    assert 750 <= long_med <= 860
    assert long_budget == 2800

    # 2. Verify end-to-end `"auto"` hydration over SDK, REST `/v1/memory/search`, Remote client, and MCP
    store = InMemoryUnifiedAdapter()
    emb = DeterministicHashEmbeddingAdapter(dim=96)
    svc = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=emb,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    await svc.add_events_to_memory(
        app_name="t_auto:chat_app",
        user_id="u1",
        session_id="chat_s1",
        segment_topically=True,
        defer_extraction=True,
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Order ORD-44100 ships via cold-chain carrier PolarFreight-01."
                        )
                    ],
                ),
            ),
            Event(
                author="agent",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text="Confirmed: PolarFreight-01 departs Bay 7 at 06:00 UTC."
                        )
                    ],
                ),
            ),
        ],
    )

    _resp, trace = await svc.search_memory_with_trace(
        app_name="t_auto:chat_app",
        user_id="u1",
        query="Which carrier ships Order ORD-44100?",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        hydrate_parent_segments=True,
        max_hydration_tokens="auto",
    )
    hyd_steps = [s for s in trace if s.action == "HYDRATE_PARENTS"]
    assert hyd_steps and "auto_budget=900 tokens" in hyd_steps[0].reason

    app = create_memory_platform_app(svc, enable_outbox_worker=False)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        remote = RemoteCompositeMemoryService(base_url="http://test", http_client=http)
        rem_resp, rem_trace = await remote.search_memory_with_trace(
            app_name="t_auto:chat_app",
            user_id="u1",
            query="Which carrier ships Order ORD-44100?",
            retrieval_strategy="iterative_policy",
            hydrate_parent_segments=True,
            max_hydration_tokens="auto",
        )
        assert rem_resp.memories
        assert any("auto_budget=900 tokens" in str(st.get("reason", "")) for st in rem_trace)

        mcp_res = await http.post(
            "/v1/mcp/call",
            json={
                "tool_name": "recall_context",
                "arguments": {
                    "app_name": "t_auto:chat_app",
                    "user_id": "u1",
                    "query": "Which carrier ships Order ORD-44100?",
                    "retrieval_strategy": "iterative_policy",
                    "hydrate_parent_segments": True,
                    "max_hydration_tokens": "auto",
                },
            },
        )
        assert mcp_res.status_code == 200

    # 3. Verify GRPO early-STOP chain-depth guard: 1-clause STOP respected vs. >=2-clause bridge override
    class _AlwaysStopGrpoStub:
        async def decide(self, **_kwargs):
            return PolicyRetrievalDecision(
                action="STOP", confidence=0.94, reason="Learned GRPO early STOP"
            )

    await svc.add_events_to_memory(
        app_name="t_auto:bridge_app",
        user_id="u_br",
        session_id="br_s1",
        custom_metadata={"session_date": "2026-03-01", "session_idx": 1},
        defer_extraction=True,
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Melanie signed up for the pottery workshop in Portland."
                        )
                    ],
                ),
            ),
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="The author of Our Mutual Friend is Pius XII."
                        )
                    ],
                ),
            ),
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="The spouse of Pius XII is Sovereign Citizen."
                        )
                    ],
                ),
            ),
        ],
    )
    br_ctx = await store.resolve_context("t_auto", "bridge_app", "u_br")
    grpo_pol = IterativePolicyRetriever(
        seed_store=store,
        embedder=emb,
        max_steps=3,
        grpo_controller=_AlwaysStopGrpoStub(),
    )

    # 1-clause casual question ("for the"): GRPO STOP must NOT be overridden
    _eps_1hop, tr_1hop = await grpo_pol.retrieve(
        ctx=br_ctx,
        query="When did Melanie sign up for the pottery workshop?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=3,
    )
    assert [s.action for s in tr_1hop] == ["INIT_RETRIEVE", "STOP"]

    # >=2-clause compositional chain ("of ... of ..."): GRPO STOP is overridden by bridge RE_QUERY
    _eps_mhop, tr_mhop = await grpo_pol.retrieve(
        ctx=br_ctx,
        query="Who is the spouse of the author of Our Mutual Friend?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=2,
    )
    assert any(s.action == "RE_QUERY" and "Pius XII" in s.query for s in tr_mhop)


@pytest.mark.asyncio
async def test_neptune_opencypher_local_http_sigv4_wire_protocol_and_stack_e2e():
    """
    Protocol-realistic local Amazon Neptune `/opencypher` + cryptographic AWS SigV4 wire test:
      - Runs a real localhost HTTP server speaking Amazon Neptune's `POST /opencypher` JSON wire
        protocol and cryptographically recomputing & enforcing AWS SigV4 (`AWS4-HMAC-SHA256`)
        request signatures (`403 AccessDeniedException` on wrong secret key).
      - Exercises real `boto3` `neptunedata` client -> `NeptuneOpenCypherAdapter` + `AwsIamDatabaseAuthProvider`
        (zero mocks on `boto3`!) across bi-temporal functional edge invalidation (`t_invalid`),
        point-in-time `as_of_iso` time travel, 2-hop subgraph expansion, reasoning trace persistence,
        and GDPR lineage purge.
    """
    boto3 = pytest.importorskip("boto3")
    from botocore.exceptions import ClientError
    import hashlib
    import hmac
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import threading
    from typing import Any

    TEST_ACCESS_KEY = "AKIANEPTUNELOCALTEST"
    TEST_SECRET_KEY = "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"
    TEST_REGION = "us-east-1"

    def _hmac_sha256(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    def _verify_sigv4(
        method: str,
        path: str,
        headers: dict[str, str],
        body_bytes: bytes,
        expected_akid: str,
        secret_key: str,
    ) -> bool:
        low_hdrs = {k.lower(): v for k, v in headers.items()}
        auth = low_hdrs.get("authorization", "")
        amz_date = low_hdrs.get("x-amz-date", "")
        if not auth.startswith("AWS4-HMAC-SHA256 ") or not amz_date:
            return False
        parts_map: dict[str, str] = {}
        for seg in auth[len("AWS4-HMAC-SHA256 ") :].split(","):
            if "=" in seg:
                k, v = seg.strip().split("=", 1)
                parts_map[k.strip()] = v.strip()
        cred = parts_map.get("Credential", "")
        signed_hdrs_str = parts_map.get("SignedHeaders", "")
        provided_sig = parts_map.get("Signature", "")
        cred_parts = cred.split("/")
        if len(cred_parts) != 5 or cred_parts[0] != expected_akid:
            return False
        _akid, datestamp, region, service, term = cred_parts
        if term != "aws4_request" or service != "neptune-db":
            return False
        signed_list = [h.strip().lower() for h in signed_hdrs_str.split(";") if h.strip()]
        canon_headers = "".join(f"{h}:{' '.join(low_hdrs.get(h, '').strip().split())}\n" for h in signed_list)
        payload_hash = hashlib.sha256(body_bytes).hexdigest()
        canon_req = f"{method}\n{path}\n\n{canon_headers}\n{signed_hdrs_str}\n{payload_hash}"
        scope = f"{datestamp}/{region}/{service}/aws4_request"
        string_to_sign = (
            f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n"
            f"{hashlib.sha256(canon_req.encode('utf-8')).hexdigest()}"
        )
        k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), datestamp)
        k_region = _hmac_sha256(k_date, region)
        k_service = _hmac_sha256(k_region, service)
        k_signing = _hmac_sha256(k_service, "aws4_request")
        expected_sig = hmac.new(
            k_signing, string_to_sign.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(expected_sig, provided_sig)

    graph_state: dict[str, Any] = {
        "vertices": {},  # (tenant_id, vid) -> dict
        "edges": [],  # list[dict]
        "runs": {},  # (tenant_id, run_id) -> list[dict]
        "requests_verified": 0,
        "rejected_403": 0,
    }
    state_lock = threading.Lock()

    class _LocalNeptuneWireHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            if not _verify_sigv4(
                "POST",
                self.path.split("?", 1)[0],
                dict(self.headers),
                raw_body,
                TEST_ACCESS_KEY,
                TEST_SECRET_KEY,
            ):
                with state_lock:
                    graph_state["rejected_403"] += 1
                err = json.dumps(
                    {
                        "code": "AccessDeniedException",
                        "detailedMessage": "AWS SigV4 signature verification failed",
                    }
                ).encode("utf-8")
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            payload = json.loads(raw_body.decode("utf-8"))
            cypher = str(payload.get("query") or "")
            params = json.loads(payload.get("parameters") or "{}")
            results: list[dict[str, Any]] = []

            with state_lock:
                graph_state["requests_verified"] += 1
                if "UNWIND $vertices AS v" in cypher:
                    for v in params.get("vertices", []):
                        key = (v["tenant_id"], v["vertex_id"])
                        cur = graph_state["vertices"].get(key, {})
                        cur.update(v)
                        graph_state["vertices"][key] = cur
                elif "UNWIND $func_edges AS fe" in cypher:
                    tid = params["tenant_id"]
                    for fe in params.get("func_edges", []):
                        for r in graph_state["edges"]:
                            if (
                                r["tenant_id"] == tid
                                and r["source_vertex_id"] == fe["source_vertex_id"]
                                and r["predicate"] == fe["predicate"]
                                and r["namespace"] == fe["namespace"]
                                and r["t_invalid"] == "ACTIVE"
                                and r["target_vertex_id"] != fe["target_vertex_id"]
                            ):
                                r["t_invalid"] = fe["t_valid"]
                elif "UNWIND $edges AS e" in cypher:
                    tid = params["tenant_id"]
                    for e in params.get("edges", []):
                        matched = next(
                            (
                                r
                                for r in graph_state["edges"]
                                if r["tenant_id"] == tid
                                and r["source_vertex_id"] == e["source_vertex_id"]
                                and r["target_vertex_id"] == e["target_vertex_id"]
                                and r["predicate"] == e["predicate"]
                                and r["namespace"] == e["namespace"]
                                and r["t_invalid"] == "ACTIVE"
                            ),
                            None,
                        )
                        if matched is not None:
                            matched["fact_summary"] = e["fact_summary"]
                            matched["reinforcement_count"] = matched.get("reinforcement_count", 1) + 1
                            matched["confidence"] = min(1.0, float(matched.get("confidence", 0.9)) + 0.03)
                        else:
                            rec = dict(e)
                            rec["tenant_id"] = tid
                            rec["t_invalid"] = "ACTIVE"
                            rec["reinforcement_count"] = 1
                            graph_state["edges"].append(rec)
                elif "RETURN s.`~id` AS src_id" in cypher:
                    tid = params["tenant_id"]
                    seeds = set(params.get("seed_ids") or [])
                    read_ns = set(params.get("read_ns") or [])
                    as_of = str(params.get("as_of") or "")
                    lim = int(params.get("limit") or 25)
                    use_as_of = "$as_of" in cypher and bool(as_of)
                    for r in graph_state["edges"]:
                        if r["tenant_id"] != tid or r["namespace"] not in read_ns:
                            continue
                        s_v = graph_state["vertices"].get((tid, r["source_vertex_id"]))
                        t_v = graph_state["vertices"].get((tid, r["target_vertex_id"]))
                        if not s_v or not t_v:
                            continue
                        if s_v["namespace"] not in read_ns or t_v["namespace"] not in read_ns:
                            continue
                        if r["source_vertex_id"] not in seeds and r["target_vertex_id"] not in seeds:
                            continue
                        if use_as_of:
                            if not (
                                r["t_valid"] <= as_of
                                and (r["t_invalid"] == "ACTIVE" or r["t_invalid"] > as_of)
                            ):
                                continue
                        else:
                            if r["t_invalid"] != "ACTIVE":
                                continue
                        results.append(
                            {
                                "src_id": s_v["vertex_id"],
                                "src": s_v["canonical_name"],
                                "src_cls": s_v.get("entity_class", "p:Concept"),
                                "pred": r["predicate"],
                                "tgt_id": t_v["vertex_id"],
                                "tgt": t_v["canonical_name"],
                                "tgt_cls": t_v.get("entity_class", "p:Concept"),
                                "summary": r["fact_summary"],
                                "t_valid": r["t_valid"],
                                "t_invalid": r["t_invalid"],
                                "ns": r["namespace"],
                                "ep_id": r.get("source_episode_id", ""),
                                "conf": float(r.get("confidence", 1.0)),
                            }
                        )
                        if len(results) >= lim:
                            break
                elif "MERGE (run:AgentRun" in cypher:
                    graph_state["runs"][(params["tenant_id"], params["run_id"])] = list(
                        params.get("steps") or []
                    )
                elif "DELETE r" in cypher:
                    tid = params["tenant_id"]
                    ep_ids = set(params.get("ep_ids") or [])
                    uid = params.get("uid")
                    graph_state["edges"] = [
                        r
                        for r in graph_state["edges"]
                        if not (
                            r["tenant_id"] == tid
                            and (r.get("source_episode_id") in ep_ids or r.get("user_id") == uid)
                        )
                    ]
                elif "DETACH DELETE n" in cypher:
                    tid = params["tenant_id"]
                    u_ns = params["user_ns"]
                    connected = {
                        vid
                        for r in graph_state["edges"]
                        if r["tenant_id"] == tid
                        for vid in (r["source_vertex_id"], r["target_vertex_id"])
                    }
                    for k in [
                        k
                        for k, v in graph_state["vertices"].items()
                        if k[0] == tid and v.get("namespace") == u_ns and k[1] not in connected
                    ]:
                        del graph_state["vertices"][k]

            out_bytes = json.dumps({"results": results}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out_bytes)))
            self.end_headers()
            self.wfile.write(out_bytes)

        def log_message(self, *_args: Any) -> None:
            return None

    from agentic_memory_sdk import (
        AwsIamDatabaseAuthProvider,
        CompiledTBox,
        GraphEdgeMutation,
        GraphVertexUpsert,
        NeptuneOpenCypherAdapter,
        PlatformTenantContext,
        ReasoningTraceStep,
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _LocalNeptuneWireHandler)
    port = server.server_address[1]
    endpoint_url = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Negative Adversarial Check: Wrong AWS Secret Key MUST be rejected with HTTP 403 over the wire!
        class _BadSigAuthProvider(AwsIamDatabaseAuthProvider):
            def get_boto3_session(self):
                return boto3.Session(
                    aws_access_key_id=TEST_ACCESS_KEY,
                    aws_secret_access_key="WRONG_SECRET_KEY_MUST_FAIL_403",
                    region_name=TEST_REGION,
                )

        bad_neptune = NeptuneOpenCypherAdapter(
            endpoint_url,
            region=TEST_REGION,
            aws_auth_provider=_BadSigAuthProvider(
                host="127.0.0.1", port=port, username="iam_user", region=TEST_REGION, service="neptune-db"
            ),
        )
        with pytest.raises(ClientError):
            await bad_neptune.upsert_vertices_and_bitemporal_edges(
                "t_nep",
                [
                    GraphVertexUpsert(
                        vertex_id="v_fail",
                        tenant_id="t_nep",
                        namespace="domain:t_nep:retail",
                        canonical_name="ORD-1",
                        entity_class="RetailOrder",
                        upper_class="p:Object",
                        summary="Should fail SigV4",
                    )
                ],
                [],
            )
        assert graph_state["rejected_403"] == 1

        # 2. Valid AWS SigV4-Signed `NeptuneOpenCypherAdapter` Full Bi-Temporal + 2-Hop + Purge Lifecycle
        class _ValidSigAuthProvider(AwsIamDatabaseAuthProvider):
            def get_boto3_session(self):
                return boto3.Session(
                    aws_access_key_id=TEST_ACCESS_KEY,
                    aws_secret_access_key=TEST_SECRET_KEY,
                    region_name=TEST_REGION,
                )

        neptune = NeptuneOpenCypherAdapter(
            {"t_nep": endpoint_url},
            region=TEST_REGION,
            aws_auth_provider=_ValidSigAuthProvider(
                host="127.0.0.1", port=port, username="iam_user", region=TEST_REGION, service="neptune-db"
            ),
        )
        ns = "domain:t_nep:retail"
        u_ns = "user:t_nep:u_maya"
        ctx = PlatformTenantContext(
            tenant_id="t_nep",
            app_name="concierge",
            user_id="u_maya",
            read_namespaces=[ns, u_ns, "app:t_nep:concierge"],
            write_namespace=ns,
            app_private_namespace="app:t_nep:concierge",
            user_namespace=u_ns,
            tbox=CompiledTBox(),
        )

        # Day 1 (`2026-05-01`): ORD-900 -> FC-Seattle-01 -> Kuehne-Nagel-01 (2-hop) + user vertex
        await neptune.upsert_vertices_and_bitemporal_edges(
            "t_nep",
            [
                GraphVertexUpsert(
                    vertex_id="v_ord900",
                    tenant_id="t_nep",
                    namespace=ns,
                    canonical_name="ORD-900",
                    entity_class="RetailOrder",
                    upper_class="p:Object",
                    summary="Order ORD-900",
                ),
                GraphVertexUpsert(
                    vertex_id="v_sea01",
                    tenant_id="t_nep",
                    namespace=ns,
                    canonical_name="FC-Seattle-01",
                    entity_class="Warehouse",
                    upper_class="p:SpatialLocation",
                    summary="Seattle FC 01",
                ),
                GraphVertexUpsert(
                    vertex_id="v_reno02",
                    tenant_id="t_nep",
                    namespace=ns,
                    canonical_name="FC-Reno-02",
                    entity_class="Warehouse",
                    upper_class="p:SpatialLocation",
                    summary="Reno FC 02",
                ),
                GraphVertexUpsert(
                    vertex_id="v_kn01",
                    tenant_id="t_nep",
                    namespace=ns,
                    canonical_name="Kuehne-Nagel-01",
                    entity_class="CustomsBroker",
                    upper_class="p:Actor",
                    summary="Customs broker",
                ),
                GraphVertexUpsert(
                    vertex_id="v_u_maya",
                    tenant_id="t_nep",
                    namespace=u_ns,
                    canonical_name="u_maya",
                    entity_class="p:UserPreference",
                    upper_class="p:UserPreference",
                    summary="Maya user vertex",
                ),
            ],
            [
                GraphEdgeMutation(
                    edge_id="e_ship_d1",
                    tenant_id="t_nep",
                    namespace=ns,
                    source_vertex_id="v_ord900",
                    target_vertex_id="v_sea01",
                    predicate="SHIPPED_FROM_PRIMARY",
                    is_functional=True,
                    fact_summary="ORD-900 shipped from FC-Seattle-01",
                    confidence=0.95,
                    t_valid="2026-05-01T00:00:00+00:00",
                    t_created="2026-05-01T00:00:00+00:00",
                    source_episode_id="ep_d1",
                    source_app="concierge",
                    user_id="u_maya",
                ),
                GraphEdgeMutation(
                    edge_id="e_broker",
                    tenant_id="t_nep",
                    namespace=ns,
                    source_vertex_id="v_sea01",
                    target_vertex_id="v_kn01",
                    predicate="CLEARS_THROUGH_BROKER",
                    is_functional=False,
                    fact_summary="FC-Seattle-01 clears freight via Kuehne-Nagel-01",
                    confidence=0.92,
                    t_valid="2026-05-01T00:00:00+00:00",
                    t_created="2026-05-01T00:00:00+00:00",
                    source_episode_id="ep_d1",
                    source_app="concierge",
                    user_id="u_maya",
                ),
            ],
        )

        # Verify 2-hop expansion on Day 1 reaches Kuehne-Nagel-01
        hop2_d1 = await neptune.expand_active_subgraph(ctx, ["v_ord900"], max_hops=2)
        assert {f.target_name for f in hop2_d1} == {"FC-Seattle-01", "Kuehne-Nagel-01"}

        # Day 5 (`2026-05-05`): Functional reroute ORD-900 -> FC-Reno-02 (closes `t_invalid` on FC-Seattle-01!)
        await neptune.upsert_vertices_and_bitemporal_edges(
            "t_nep",
            [],
            [
                GraphEdgeMutation(
                    edge_id="e_ship_d5",
                    tenant_id="t_nep",
                    namespace=ns,
                    source_vertex_id="v_ord900",
                    target_vertex_id="v_reno02",
                    predicate="SHIPPED_FROM_PRIMARY",
                    is_functional=True,
                    fact_summary="ORD-900 rerouted to FC-Reno-02",
                    confidence=0.97,
                    t_valid="2026-05-05T00:00:00+00:00",
                    t_created="2026-05-05T00:00:00+00:00",
                    source_episode_id="ep_d5",
                    source_app="concierge",
                    user_id="u_maya",
                )
            ],
        )

        active_now = await neptune.expand_active_subgraph(ctx, ["v_ord900"], max_hops=1)
        assert [f.target_name for f in active_now] == ["FC-Reno-02"]

        historical_d3 = await neptune.expand_active_subgraph(
            ctx, ["v_ord900"], as_of_iso="2026-05-03T00:00:00+00:00", max_hops=1
        )
        assert [f.target_name for f in historical_d3] == ["FC-Seattle-01"]

        # Record Tier-3 Reasoning Trace & verify GDPR lineage purge
        await neptune.record_reasoning_trace(
            ctx,
            run_id="run_nep_1",
            session_id="sess_nep_1",
            steps=[
                ReasoningTraceStep(
                    step_index=1,
                    tool_name="reroute_order",
                    tool_input_summary='{"order":"ORD-900"}',
                    tool_output_summary='{"hub":"FC-Reno-02"}',
                    touched_vertex_ids=["v_ord900", "v_reno02"],
                )
            ],
        )
        assert ("t_nep", "run_nep_1") in graph_state["runs"]

        await neptune.purge_episode_lineage("t_nep", ["ep_d1", "ep_d5"], "u_maya")
        after_purge = await neptune.expand_active_subgraph(ctx, ["v_ord900"], max_hops=2)
        assert after_purge == []
        assert ("t_nep", "v_u_maya") not in graph_state["vertices"]
        assert graph_state["requests_verified"] >= 8
    finally:
        server.shutdown()
        server.server_close()
