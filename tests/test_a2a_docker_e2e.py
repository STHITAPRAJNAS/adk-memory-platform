"""
End-to-End Test Suite: Google ADK + A2A Multi-Agent System + Docker PostgreSQL (`pgvector` + RLS) & Neo4j (`openCypher`).

Topology exercised:
  1. Docker `adk-memory-postgres` (`pgvector/pgvector:pg16` on :5433) -> RLS + HNSW partitions + Transactional Outbox
  2. Docker `adk-memory-neo4j` (`neo4j:5-community` on :7687) -> Bi-Temporal openCypher Graph + Reasoning Traces
  3. Centralized Memory Platform Service (`:8095`) -> `CompositeMemoryService` backed by Postgres + Neo4j
  4. Remote A2A Server 1: `sre_specialist` (`:8091`) -> Subscribed to `sre_infra@v1.2` (`domain:t1:sre_infra`)
  5. Remote A2A Server 2: `crm_specialist` (`:8092`) -> Subscribed to `customer_crm@v2.0` (`domain:t1:customer_crm`)
  6. Front-Door A2A Orchestrator: `platform_concierge` (`:8090`) -> Delegates over A2A to `sre_specialist` & `crm_specialist`
"""

from __future__ import annotations

import os
import socket
import threading
import time
from contextlib import contextmanager

import asyncpg
import httpx
import pytest
from neo4j import AsyncGraphDatabase

from a2a_sample.a2a_client import A2AWireClient, text_message
from a2a_sample.config import get_a2a_settings
from a2a_sample.servers import (
    build_crm_a2a_app,
    build_orchestrator_a2a_app,
    build_sre_a2a_app,
)
from agentic_memory_sdk import AppMemoryManifest, GovernanceTier

pytestmark = pytest.mark.asyncio


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


@contextmanager
def _run_uvicorn_in_thread(app_factory, host: str, port: int, name: str):
    if _port_open(host, port):
        yield f"http://{host}:{port}"
        return

    import uvicorn

    config = uvicorn.Config(app_factory(), host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name=name, daemon=True)
    thread.start()

    deadline = time.time() + 30
    while time.time() < deadline:
        if server.started and _port_open(host, port):
            break
        time.sleep(0.2)
    else:
        server.should_exit = True
        pytest.fail(f"{name} failed to start on {host}:{port}")

    try:
        yield f"http://{host}:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture(scope="module")
def a2a_stack():
    """
    Stands up the full 4-server stack connected to Docker PostgreSQL (:5433) and Docker Neo4j (:7687):
      - Memory Platform API (:8095)
      - SRE Specialist A2A Server (:8091)
      - CRM Specialist A2A Server (:8092)
      - Platform Concierge A2A Orchestrator (:8090)
    """
    os.environ["MEMORY_BACKEND"] = "docker"
    settings = get_a2a_settings()

    if not _port_open("127.0.0.1", 5433) or not _port_open("127.0.0.1", 7687):
        pytest.skip("Docker Postgres (:5433) or Neo4j (:7687) is not running")

    def build_memory_api():
        from agentic_memory_sdk.server.main import build_platform_service_from_env
        from agentic_memory_sdk.server.api import create_memory_platform_app

        svc, reg = build_platform_service_from_env()
        return create_memory_platform_app(svc, reg)

    with (
        _run_uvicorn_in_thread(
            build_memory_api, settings.host, settings.memory_api_port, "memory-api"
        ),
        _run_uvicorn_in_thread(
            build_sre_a2a_app, settings.host, settings.sre_agent_port, "sre-a2a"
        ),
        _run_uvicorn_in_thread(
            build_crm_a2a_app, settings.host, settings.crm_agent_port, "crm-a2a"
        ),
        _run_uvicorn_in_thread(
            build_orchestrator_a2a_app,
            settings.host,
            settings.orchestrator_port,
            "concierge-a2a",
        ),
    ):
        yield settings


async def _clean_docker_databases():
    """Waits for Docker Postgres & Neo4j readiness and cleans test tenant `t1` data."""
    import asyncio

    for attempt in range(30):
        try:
            conn = await asyncpg.connect(
                "postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform"
            )
            try:
                await conn.execute("DELETE FROM episodic_memories WHERE tenant_id = 't1'")
                await conn.execute("DELETE FROM graph_seed_index WHERE tenant_id = 't1'")
                await conn.execute(
                    "DELETE FROM graph_transactional_outbox WHERE tenant_id = 't1'"
                )
            finally:
                await conn.close()
            break
        except Exception:
            if attempt == 29:
                raise
            await asyncio.sleep(1.0)

    for attempt in range(30):
        driver = AsyncGraphDatabase.driver(
            "bolt://127.0.0.1:7687", auth=("neo4j", "platform_secret")
        )
        try:
            async with driver.session() as session:
                await session.run("MATCH (n {tenant_id: 't1'}) DETACH DELETE n")
            break
        except Exception:
            if attempt == 29:
                raise
            await asyncio.sleep(1.0)
        finally:
            await driver.close()


async def test_full_a2a_agents_with_docker_postgres_and_neo4j(a2a_stack):
    """
    Full E2E Verification:
      1. Clean Docker Postgres & Neo4j state and register `sre_specialist` (`sre_infra@v1.2`)
         and `crm_specialist` (`customer_crm@v2.0`) with the Memory Platform API (:8095).
      2. Verify all 3 A2A Agent Cards (`platform_concierge`, `sre_specialist`, `crm_specialist`).
      3. Send Turn 1 to `platform_concierge` over A2A:
         "Remember: checkout-api is deployed in us-east-1 and reads from aurora-payments-01"
         -> Delegated over A2A to `sre_specialist` -> Stored in Docker Postgres & Neo4j.
      4. Send Turn 2 to `platform_concierge` over A2A:
         "Remember: We failed checkout-api over to us-west-2 using experimental-chaos-mesh"
         -> Delegated over A2A to `sre_specialist`:
            • Functional edge `DEPLOYED_IN_PRIMARY -> us-east-1` is invalidated (`t_invalid` set) in Neo4j!
            • New active edge `DEPLOYED_IN_PRIMARY -> us-west-2` is created in Neo4j!
            • Unregistered class `experimental-chaos-mesh` is quarantined via Two-Bucket validator to `app:t1:sre_specialist`!
      5. Query current SRE state through `platform_concierge` over A2A -> Returns `us-west-2` (NOT `us-east-1`) + `aurora-payments-01` + `experimental-chaos-mesh`.
      6. Query historical SRE state (`as_of=2026-06-01T00:00:00Z`) through `platform_concierge` over A2A -> Returns `us-east-1`!
      7. Send CRM update through `platform_concierge` over A2A:
         "Remember: Acme-Corp upgraded to Enterprise-Platinum"
         -> Delegated over A2A to `crm_specialist` -> Stored in `domain:t1:customer_crm`.
      8. Verify strict cross-domain DB isolation: asking `crm_specialist` about `checkout-api` returns `NO_MATCHING_MEMORIES`!
      9. Inspect Docker PostgreSQL (`episodic_memories`, `graph_seed_index`, `graph_transactional_outbox`)
         and Docker Neo4j (`Entity`, `RELATES`, `AgentRun`, `ToolCall`) directly to verify physical DB state!
    """
    await _clean_docker_databases()
    settings = a2a_stack

    timeout = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=30.0)
    async with httpx.AsyncClient(timeout=timeout) as http:
        # 1. Register ADK agent manifests on the Memory Platform API (:8095)
        reg_sre = await http.post(
            f"{settings.memory_api_url}/v1/apps/register",
            json=AppMemoryManifest(
                tenant_id="t1",
                app_name="sre_specialist",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["sre_infra@v1.2"],
                allow_emergent_overflow=True,
            ).model_dump(mode="json"),
        )
        assert reg_sre.status_code == 200

        reg_crm = await http.post(
            f"{settings.memory_api_url}/v1/apps/register",
            json=AppMemoryManifest(
                tenant_id="t1",
                app_name="crm_specialist",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["customer_crm@v2.0"],
                allow_emergent_overflow=True,
            ).model_dump(mode="json"),
        )
        assert reg_crm.status_code == 200

        # 2. Verify all 3 A2A Agent Cards
        concierge_a2a = A2AWireClient(
            http, settings.orchestrator_rpc_url, settings.orchestrator_card_url
        )
        sre_a2a = A2AWireClient(
            http, settings.sre_agent_rpc_url, settings.sre_agent_card_url
        )
        crm_a2a = A2AWireClient(
            http, settings.crm_agent_rpc_url, settings.crm_agent_card_url
        )

        assert (await concierge_a2a.fetch_card())["name"] == "platform_concierge"
        assert (await sre_a2a.fetch_card())["name"] == "sre_specialist"
        assert (await crm_a2a.fetch_card())["name"] == "crm_specialist"

        # 3. Turn 1 (via A2A Front-Door `platform_concierge` -> `sre_specialist`): Initial deployment in us-east-1
        t1_turn = await concierge_a2a.stream(
            text_message(
                "Remember: checkout-api is deployed in us-east-1 and reads from aurora-payments-01"
            )
        )
        assert t1_turn.error is None, t1_turn.error
        assert t1_turn.downstream_task_ids, "Expected A2A hop from platform_concierge to sre_specialist"
        assert "[SRE Specialist] Recorded in shared SRE memory" in t1_turn.combined_text

        # 4. Turn 2 (via A2A Front-Door `platform_concierge` -> `sre_specialist`): Failover to us-west-2 + emergent tool
        t2_turn = await concierge_a2a.stream(
            text_message(
                "Remember: We failed checkout-api over to us-west-2 using experimental-chaos-mesh"
            )
        )
        assert t2_turn.error is None, t2_turn.error
        assert "[SRE Specialist] Recorded in shared SRE memory" in t2_turn.combined_text

        # 5. Query ACTIVE SRE state through `platform_concierge` over A2A
        active_sre_turn = await concierge_a2a.stream(
            text_message("Where is checkout-api currently deployed and what database does it read from?")
        )
        assert active_sre_turn.error is None
        sre_reply = active_sre_turn.combined_text
        # Active primary region must be us-west-2; superseded us-east-1 edge must NOT be active!
        assert "(checkout-api) -[DEPLOYED_IN_PRIMARY]-> (us-west-2)" in sre_reply
        assert "(checkout-api) -[DEPLOYED_IN_PRIMARY]-> (us-east-1)" not in sre_reply
        # Non-functional READS_FROM edge to aurora-payments-01 remains active!
        assert "(checkout-api) -[READS_FROM]-> (aurora-payments-01)" in sre_reply
        # Emergent overflow entity `experimental-chaos-mesh` was quarantined to `app:t1:sre_specialist`!
        assert "[app:t1:sre_specialist] (checkout-api) -[RELATED_TO]-> (experimental-chaos-mesh)" in sre_reply

        # 6. Query Point-in-Time HISTORICAL SRE state (`as_of=2026-06-01T00:00:00Z`) over A2A
        hist_sre_turn = await concierge_a2a.stream(
            text_message("Query checkout-api region as_of=2026-06-01T00:00:00Z")
        )
        assert hist_sre_turn.error is None
        hist_reply = hist_sre_turn.combined_text
        assert "(checkout-api) -[DEPLOYED_IN_PRIMARY]-> (us-east-1)" in hist_reply
        assert "(checkout-api) -[DEPLOYED_IN_PRIMARY]-> (us-west-2)" not in hist_reply

        # 7. Turn 3 (via A2A Front-Door `platform_concierge` -> `crm_specialist`): Record CRM subscription
        crm_write_turn = await concierge_a2a.stream(
            text_message("Remember: Acme-Corp upgraded to Enterprise-Platinum")
        )
        assert crm_write_turn.error is None
        assert "[CRM Specialist] Recorded in shared CRM memory" in crm_write_turn.combined_text

        # 8. Query CRM state over A2A
        crm_read_turn = await concierge_a2a.stream(
            text_message("What subscription tier is customer Acme-Corp on?")
        )
        assert crm_read_turn.error is None
        assert "(Acme-Corp) -[SUBSCRIBED_TO_TIER]-> (Enterprise-Platinum)" in crm_read_turn.combined_text

        # 9. Verify Cross-Domain Isolation: Directly ask `crm_specialist` over A2A about `checkout-api`
        # PostgreSQL RLS + Neo4j namespace guards block `crm_specialist` from reading `domain:t1:sre_infra`!
        cross_domain_probe = await crm_a2a.stream(
            text_message("Tell me about checkout-api and aurora-payments-01")
        )
        probe_reply = cross_domain_probe.combined_text
        assert "domain:t1:sre_infra" not in probe_reply
        assert "DEPLOYED_IN_PRIMARY" not in probe_reply
        assert "READS_FROM" not in probe_reply
        assert "us-west-2" not in probe_reply
        assert "us-east-1" not in probe_reply

    # 10. Direct Physical Database Verification in Docker PostgreSQL & Docker Neo4j
    pg_conn = await asyncpg.connect(
        "postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform"
    )
    try:
        ep_count = await pg_conn.fetchval(
            "SELECT count(*) FROM episodic_memories WHERE tenant_id = 't1'"
        )
        seed_count = await pg_conn.fetchval(
            "SELECT count(*) FROM graph_seed_index WHERE tenant_id = 't1'"
        )
        processed_outbox = await pg_conn.fetchval(
            "SELECT count(*) FROM graph_transactional_outbox WHERE tenant_id = 't1' AND status = 'PROCESSED'"
        )
        assert ep_count == 3
        assert seed_count >= 6
        assert processed_outbox == 3
    finally:
        await pg_conn.close()

    neo_driver = AsyncGraphDatabase.driver(
        "bolt://127.0.0.1:7687", auth=("neo4j", "platform_secret")
    )
    try:
        async with neo_driver.session() as session:
            # Verify both the invalidated us-east-1 edge and active us-west-2 edge exist in Neo4j
            res = await session.run(
                """
                MATCH (s:Entity {canonical_name: 'checkout-api', tenant_id: 't1'})
                      -[r:RELATES {predicate: 'DEPLOYED_IN_PRIMARY'}]->(t:Entity)
                RETURN t.canonical_name AS region, r.t_valid AS t_valid, r.t_invalid AS t_invalid
                """
            )
            edges_by_region = {rec["region"]: rec async for rec in res}
            assert "us-east-1" in edges_by_region
            assert edges_by_region["us-east-1"]["t_invalid"] == "2026-11-01T00:00:00Z"
            assert "us-west-2" in edges_by_region
            assert edges_by_region["us-west-2"]["t_invalid"] == "ACTIVE"

            # Verify Tier 3 Procedural Reasoning Traces (`AgentRun -> ToolCall`) were persisted in Neo4j
            trace_res = await session.run(
                """
                MATCH (run:AgentRun {tenant_id: 't1', app_name: 'sre_specialist'})
                      -[:EXECUTED_STEP]->(tc:ToolCall)
                RETURN count(tc) AS trace_count
                """
            )
            trace_rec = await trace_res.single()
            assert trace_rec["trace_count"] >= 2

            # Fetch all Neo4j Entities and Bi-Temporal Edges for inspection snapshot
            entities_res = await session.run(
                """
                MATCH (n:Entity {tenant_id: 't1'})
                RETURN n.`~id` AS vertex_id, n.canonical_name AS name,
                       n.entity_class AS entity_class, n.namespace AS namespace,
                       n.summary AS summary
                ORDER BY n.namespace, n.canonical_name
                """
            )
            neo4j_entities = [dict(r) async for r in entities_res]

            rels_res = await session.run(
                """
                MATCH (s:Entity {tenant_id: 't1'})-[r:RELATES]->(t:Entity {tenant_id: 't1'})
                RETURN s.canonical_name AS source, r.predicate AS predicate,
                       t.canonical_name AS target, r.namespace AS namespace,
                       r.t_valid AS t_valid, r.t_invalid AS t_invalid,
                       r.confidence AS confidence, r.source_episode_id AS source_episode_id
                ORDER BY r.t_valid
                """
            )
            neo4j_edges = [dict(r) async for r in rels_res]
    finally:
        await neo_driver.close()

    # 11. Test Real Docker Redis Playbook Cache (:6379), FastAPI Ontology Steward (:8095), and MCP Surface
    import json
    from pathlib import Path
    from agentic_memory_sdk import (
        DeterministicHashEmbeddingAdapter,
        DomainPackSpec,
        MemoryMcpServerTools,
        PlaybookRecord,
        RedisPlaybookAndWorkingAdapter,
        RelationRule,
        create_mcp_server,
    )
    from agentic_memory_sdk.server.main import build_platform_service_from_env

    redis_playbooks_snapshot: list[dict] = []
    if _port_open("127.0.0.1", 6379):
        redis_adapter = RedisPlaybookAndWorkingAdapter(
            redis_url="redis://127.0.0.1:6379/0"
        )
        embedder_1536 = DeterministicHashEmbeddingAdapter(dim=1536)
        pb_vec = await embedder_1536.embed("checkout-api us-west-2 failover runbook")
        try:
            r_client = await redis_adapter._get_redis()
            if r_client is not None:
                await r_client.delete("adk_memory:playbook:t1")
            pb1 = await redis_adapter.upsert_playbook(
                PlaybookRecord(
                    playbook_id="pb_sre_failover_01",
                    tenant_id="t1",
                    namespace="domain:t1:sre_infra",
                    app_name="sre_specialist",
                    trigger_intent="checkout-api us-west-2 failover runbook",
                    workflow_steps=[
                        "verify_aurora_replica_lag",
                        "shift_route53_weights_us_west_2",
                        "validate_checkout_synthetic_probes",
                    ],
                    resolution_summary="Standard Route53 + Aurora failover playbook for checkout-api",
                    embedding=pb_vec,
                )
            )
            # Reinforce same playbook in Redis
            pb2 = await redis_adapter.upsert_playbook(pb1)
            assert pb2.success_count == 2
            matched = await redis_adapter.match_playbooks(
                "t1", ["domain:t1:sre_infra"], pb_vec
            )
            assert len(matched) == 1
            assert matched[0].success_count == 2
            redis_playbooks_snapshot = [
                m.model_dump(exclude={"embedding"}) for m in matched
            ]
        finally:
            await redis_adapter.close()

    # Exercise FastAPI Ontology Review, Maintenance, and Audit Log endpoints on :8095
    async with httpx.AsyncClient(timeout=timeout) as http:
        review_resp = await http.post(
            f"{settings.memory_api_url}/v1/domains/packs/review",
            json=DomainPackSpec(
                pack_id="finops@v1.0",
                domain_name="finops",
                version="1.0.0",
                classes={"CloudBudget": "", "FinOpsOwner": "owl:Thing"},
                relations={
                    "owned-by-primary": RelationRule(
                        predicate="owned-by-primary",
                        domain_class="CloudBudget",
                        range_class="FinOpsOwner",
                        is_functional=False,
                    )
                },
            ).model_dump(mode="json"),
        )
        assert review_resp.status_code == 200
        review_data = review_resp.json()
        assert (
            review_data["refined_pack"]["relations"]["OWNED_BY_PRIMARY"]["is_functional"]
            is True
        )

        maint_resp = await http.post(f"{settings.memory_api_url}/v1/maintenance/run")
        assert maint_resp.status_code == 200

        audit_resp = await http.get(f"{settings.memory_api_url}/v1/audit/ontology")
        assert audit_resp.status_code == 200
        audit_data = audit_resp.json()
        assert audit_data["audit_count"] >= 1

    # Exercise MCP Server Surface (`create_mcp_server` + `MemoryMcpServerTools`) against live Docker DBs
    live_service, live_registrar = build_platform_service_from_env()
    mcp_server = create_mcp_server(live_service, live_registrar)
    assert mcp_server is not None
    mcp_tools = MemoryMcpServerTools(live_service, live_registrar)
    mcp_recall = await mcp_tools.recall_context(
        app_name="t1:sre_specialist",
        user_id="sre_user",
        query="checkout-api deployment and database",
        max_hops=2,
    )
    assert len(mcp_recall["memories"]) >= 1

    # Write inspectable Real-Mode Verification Snapshot to `docs/real_mode_test_results.json`
    pg_conn2 = await asyncpg.connect(
        "postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform"
    )
    try:
        pg_apps = [
            dict(r)
            for r in await pg_conn2.fetch(
                "SELECT tenant_id, app_name, read_namespaces, write_namespace FROM platform_app_registry WHERE tenant_id = 't1'"
            )
        ]
        pg_episodes = [
            {
                **dict(r),
                "created_at": r["created_at"].isoformat(),
            }
            for r in await pg_conn2.fetch(
                "SELECT episode_id::text, tenant_id, app_name, user_id, namespace, author, content_text, created_at FROM episodic_memories WHERE tenant_id = 't1' ORDER BY created_at"
            )
        ]
        pg_seeds = [
            dict(r)
            for r in await pg_conn2.fetch(
                "SELECT neptune_vertex_id, tenant_id, namespace, entity_class, upper_class, canonical_name, summary_text FROM graph_seed_index WHERE tenant_id = 't1' ORDER BY namespace, canonical_name"
            )
        ]
    finally:
        await pg_conn2.close()

    snapshot_path = (
        Path(__file__).resolve().parent.parent / "docs" / "real_mode_test_results.json"
    )
    snapshot_payload = {
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "surfaces_verified": [
            "1. Google ADK A2A Multi-Agent Mesh (:8090 platform_concierge -> :8091 sre_specialist & :8092 crm_specialist)",
            "2. Centralized FastAPI Memory Platform API (:8095 /v1/apps/register, /v1/memory/*, /v1/domains/packs/review, /v1/maintenance/run, /v1/audit/ontology)",
            "3. Model Context Protocol (MCP) Server (create_mcp_server / MemoryMcpServerTools over live Docker DBs)",
            "4. Docker PostgreSQL 16 + pgvector (:5433) with RLS, Partitioned HNSW, RRF Hybrid Search & Transactional Outbox",
            "5. Docker Neo4j 5 (:7687) with Bi-Temporal openCypher Graph (t_valid / t_invalid) & Tier 3 Reasoning Traces",
            "6. Docker Redis 7 (:6379) with Tier 3 Semantic Playbook Caching & Reinforcement",
        ],
        "a2a_agent_turns": {
            "sre_active_query_reply": sre_reply,
            "sre_historical_time_travel_2026_06_01_reply": hist_reply,
            "crm_query_reply": crm_read_turn.combined_text,
            "cross_domain_isolation_probe_reply": probe_reply,
        },
        "mcp_surface_recall": mcp_recall,
        "postgres_physical_state": {
            "registered_apps": pg_apps,
            "episodic_memories": pg_episodes,
            "graph_seed_index": pg_seeds,
            "processed_outbox_batches": processed_outbox,
        },
        "neo4j_physical_state": {
            "entities": neo4j_entities,
            "bitemporal_edges": neo4j_edges,
            "procedural_reasoning_trace_steps": trace_rec["trace_count"],
        },
        "redis_physical_state": {
            "cached_playbooks": redis_playbooks_snapshot,
        },
        "ontology_steward_audit_log": audit_data["entries"],
    }
    snapshot_path.write_text(json.dumps(snapshot_payload, indent=2), encoding="utf-8")


@pytest.mark.asyncio
async def test_single_stack_postgres_and_redis_unified_adapters_with_cloud_auth():
    """
    Verifies that enterprises can deploy EITHER:
      1. Pure PostgreSQL Single-Stack (`CompositeMemoryService.from_postgres_stack` / `PostgresUnifiedAdapter`)
         with dynamic `AwsIamDatabaseAuthProvider` token callback (`asyncpg.create_pool(password=...)`).
      2. Pure Redis Single-Stack (`CompositeMemoryService.from_redis_stack` / `RedisUnifiedAdapter`)
         with `AzureEntraDatabaseAuthProvider` / `CloudAuthProvider`.
    Each single stack independently handles Registry, Tier 1 Episodic, Tier 2 Bi-Temporal Graph
    (with functional edge invalidation), and Tier 3 Procedural Playbooks.
    """
    if not (_port_open("127.0.0.1", 5433) and _port_open("127.0.0.1", 6379)):
        pytest.skip("Docker Postgres (:5433) and Redis (:6379) not running.")

    from agentic_memory_sdk import (
        AppMemoryManifest,
        AwsIamDatabaseAuthProvider,
        AzureEntraDatabaseAuthProvider,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        DomainPackSpec,
        ExtractedEntity,
        ExtractedFact,
        ExtractionPayload,
        GovernanceTier,
        PlatformOntologyRegistrar,
        RelationRule,
        RuleBasedMockExtractorAdapter,
        UpperConceptType,
    )
    from agentic_memory_sdk.service import Event, types

    def _evt(txt: str) -> Event:
        return Event(
            author="user",
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    embedder = DeterministicHashEmbeddingAdapter(dim=1536)
    extractor = RuleBasedMockExtractorAdapter()
    extractor.add_keyword_rule(
        "us-east-1",
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="billing-api",
                    entity_class="Microservice",
                    summary="Billing microservice",
                ),
                ExtractedEntity(
                    canonical_name="us-east-1",
                    entity_class="CloudRegion",
                    summary="AWS US East 1",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="billing-api",
                    source_class="Microservice",
                    predicate="DEPLOYED_IN_PRIMARY",
                    target_entity="us-east-1",
                    target_class="CloudRegion",
                    fact_summary="billing-api deployed in us-east-1",
                    valid_from="2026-02-01T00:00:00Z",
                )
            ],
        ),
    )
    extractor.add_keyword_rule(
        "us-west-2",
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="billing-api",
                    entity_class="Microservice",
                    summary="Billing microservice in us-west-2",
                ),
                ExtractedEntity(
                    canonical_name="us-west-2",
                    entity_class="CloudRegion",
                    summary="AWS US West 2",
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="billing-api",
                    source_class="Microservice",
                    predicate="DEPLOYED_IN_PRIMARY",
                    target_entity="us-west-2",
                    target_class="CloudRegion",
                    fact_summary="billing-api failed over to us-west-2",
                    valid_from="2026-11-01T00:00:00Z",
                )
            ],
        ),
    )

    def build_sre_registrar(registry_adapter) -> PlatformOntologyRegistrar:
        reg = PlatformOntologyRegistrar(registry_adapter)
        reg.register_domain_pack(
            DomainPackSpec(
                pack_id="sre_infra@v1.0",
                domain_name="sre_infra",
                version="1.0.0",
                classes={
                    "Microservice": UpperConceptType.OBJECT.value,
                    "CloudRegion": UpperConceptType.OBJECT.value,
                },
                relations={
                    "DEPLOYED_IN_PRIMARY": RelationRule(
                        predicate="DEPLOYED_IN_PRIMARY",
                        domain_class="Microservice",
                        range_class="CloudRegion",
                        is_functional=True,
                        is_temporal=True,
                    )
                },
            )
        )
        return reg

    # =========================================================================
    # STACK A: Pure PostgreSQL Single-Stack (`PostgresUnifiedAdapter` + AWS IAM Auth Provider)
    # =========================================================================
    aws_iam_auth = AwsIamDatabaseAuthProvider(
        host="127.0.0.1",
        port=5433,
        username="platform_admin",
        region="us-east-1",
        service="rds",
        custom_token_generator=lambda: "platform_secret",
    )
    pg_only_service = CompositeMemoryService.from_postgres_stack(
        dsn="postgresql://127.0.0.1:5433/adk_memory_platform",
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        auth_provider=aws_iam_auth,
        default_tenant_id="t1",
    )
    try:
        await pg_only_service.seed_store.init_schema(
            embedding_dim=1536, default_tenant="t1"
        )
        # Verify asyncpg invoked our dynamic AwsIamDatabaseAuthProvider callback!
        assert aws_iam_auth.refresh_count >= 1

        reg_pg = build_sre_registrar(pg_only_service.registry)
        await reg_pg.register_adk_app(
            AppMemoryManifest(
                tenant_id="t1",
                app_name="pg_only_sre",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["sre_infra@v1.0"],
            )
        )

        # Turn 1: Deploy billing-api in us-east-1
        await pg_only_service.add_events_to_memory(
            app_name="t1:pg_only_sre",
            user_id="sre_pg_user",
            session_id="sess_pg_1",
            events=[_evt("Service billing-api is deployed in us-east-1 as of 2026-02-01")],
        )
        # Turn 2: Failover billing-api to us-west-2 (Functional Edge Invalidation inside Postgres!)
        await pg_only_service.add_events_to_memory(
            app_name="t1:pg_only_sre",
            user_id="sre_pg_user",
            session_id="sess_pg_2",
            events=[_evt("We failed billing-api over to us-west-2 on 2026-11-01")],
        )
        # Register & match playbook inside Pure Postgres
        await pg_only_service.register_playbook(
            app_name="t1:pg_only_sre",
            user_id="sre_pg_user",
            trigger_intent="billing-api region failover",
            workflow_steps=["drain_us_east_1", "promote_us_west_2"],
            resolution_summary="Billing failover runbook stored in PostgreSQL",
        )

        pg_recall = await pg_only_service.search_memory(
            app_name="t1:pg_only_sre",
            user_id="sre_pg_user",
            query="billing-api region failover: Billing failover runbook stored in PostgreSQL",
        )
        pg_combined = "\n".join(m.content.parts[0].text for m in pg_recall.memories)
        assert "(billing-api) -[DEPLOYED_IN_PRIMARY]-> (us-west-2)" in pg_combined
        assert "(billing-api) -[DEPLOYED_IN_PRIMARY]-> (us-east-1)" not in pg_combined
        assert "drain_us_east_1 -> promote_us_west_2" in pg_combined
    finally:
        await pg_only_service.seed_store.close()

    # =========================================================================
    # STACK B: Pure Redis Single-Stack (`RedisUnifiedAdapter` + Azure Entra Auth Provider)
    # =========================================================================
    azure_redis_auth = AzureEntraDatabaseAuthProvider(
        username="default",
        scope=AzureEntraDatabaseAuthProvider.REDIS_SCOPE,
        custom_token_generator=lambda: "",
    )
    redis_only_service = CompositeMemoryService.from_redis_stack(
        redis_url="redis://127.0.0.1:6379/1",
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        auth_provider=azure_redis_auth,
        key_prefix="adk_redis_unified_test",
        default_tenant_id="t_redis",
    )
    try:
        r_conn = await redis_only_service.seed_store._get_redis()
        await r_conn.flushdb()
        assert azure_redis_auth.refresh_count >= 1

        reg_rd = build_sre_registrar(redis_only_service.registry)
        await reg_rd.register_adk_app(
            AppMemoryManifest(
                tenant_id="t_redis",
                app_name="redis_only_sre",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["sre_infra@v1.0"],
            )
        )

        # Turn 1: Deploy billing-api in us-east-1
        await redis_only_service.add_events_to_memory(
            app_name="t_redis:redis_only_sre",
            user_id="sre_redis_user",
            session_id="sess_rd_1",
            events=[_evt("Service billing-api is deployed in us-east-1 as of 2026-01-15")],
        )
        # Turn 2: Failover billing-api to us-west-2 (Functional Edge Invalidation inside Redis!)
        await redis_only_service.add_events_to_memory(
            app_name="t_redis:redis_only_sre",
            user_id="sre_redis_user",
            session_id="sess_rd_2",
            events=[_evt("We failed billing-api over to us-west-2 on 2026-11-01")],
        )
        await redis_only_service.register_playbook(
            app_name="t_redis:redis_only_sre",
            user_id="sre_redis_user",
            trigger_intent="billing-api region failover",
            workflow_steps=["verify_redis_cluster", "flip_global_datastore"],
            resolution_summary="Billing failover runbook stored in Redis",
        )

        rd_recall = await redis_only_service.search_memory(
            app_name="t_redis:redis_only_sre",
            user_id="sre_redis_user",
            query="billing-api region failover: Billing failover runbook stored in Redis",
        )
        rd_combined = "\n".join(m.content.parts[0].text for m in rd_recall.memories)
        assert "(billing-api) -[DEPLOYED_IN_PRIMARY]-> (us-west-2)" in rd_combined
        assert "(billing-api) -[DEPLOYED_IN_PRIMARY]-> (us-east-1)" not in rd_combined
        assert "verify_redis_cluster -> flip_global_datastore" in rd_combined
    finally:
        await redis_only_service.seed_store.close()

    # =========================================================================
    # STACK C: Independent Per-Port DB Composition
    # (`RedisRegistryAdapter` + `RedisEpisodicAndSeedAdapter` + `PostgresGraphAdapter` + `PostgresPlaybookAdapter`)
    # =========================================================================
    from agentic_memory_sdk import (
        PlaybookStoreAdapter,
        PostgresGraphAdapter,
        PostgresPlaybookAdapter,
        RedisEpisodicAndSeedAdapter,
        RedisRegistryAdapter,
    )

    ind_reg = RedisRegistryAdapter(
        redis_url="redis://127.0.0.1:6379/2", key_prefix="adk_ind_port"
    )
    ind_seed = RedisEpisodicAndSeedAdapter(
        redis_url="redis://127.0.0.1:6379/2", key_prefix="adk_ind_port"
    )
    ind_pg_graph = PostgresGraphAdapter(
        dsn="postgresql://127.0.0.1:5433/adk_memory_platform",
        auth_provider=aws_iam_auth,
    )
    ind_pg_playbook = PostgresPlaybookAdapter(
        dsn="postgresql://127.0.0.1:5433/adk_memory_platform",
        auth_provider=aws_iam_auth,
    )
    assert isinstance(ind_pg_playbook, PlaybookStoreAdapter)

    modular_service = CompositeMemoryService(
        registry_adapter=ind_reg,
        seed_store_adapter=ind_seed,
        graph_adapter=ind_pg_graph,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        playbook_adapter=ind_pg_playbook,
        sync_outbox_immediately=True,
        default_tenant_id="t_mod",
    )
    try:
        r2 = await ind_seed._get_redis()
        await r2.flushdb()
        await ind_pg_graph.init_schema()
        await ind_pg_playbook.init_schema(embedding_dim=1536)

        mod_registrar = build_sre_registrar(ind_reg)
        await mod_registrar.register_adk_app(
            AppMemoryManifest(
                tenant_id="t_mod",
                app_name="modular_sre",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["sre_infra@v1.0"],
            )
        )
        await modular_service.add_events_to_memory(
            app_name="t_mod:modular_sre",
            user_id="mod_user",
            session_id="sess_mod_1",
            events=[_evt("We failed billing-api over to us-west-2 on 2026-11-01")],
        )
        pb_mod = await modular_service.register_playbook(
            app_name="t_mod:modular_sre",
            user_id="mod_user",
            trigger_intent="billing-api postgres playbook test",
            workflow_steps=["step_pg_pb_1", "step_pg_pb_2"],
            resolution_summary="Independent PostgresPlaybookAdapter verification",
        )
        assert pb_mod.success_count >= 1
        mod_recall = await modular_service.search_memory(
            app_name="t_mod:modular_sre",
            user_id="mod_user",
            query="billing-api postgres playbook test: Independent PostgresPlaybookAdapter verification",
        )
        mod_combined = "\n".join(m.content.parts[0].text for m in mod_recall.memories)
        assert "(billing-api) -[DEPLOYED_IN_PRIMARY]-> (us-west-2)" in mod_combined
        assert "step_pg_pb_1 -> step_pg_pb_2" in mod_combined
    finally:
        await ind_reg.close()
        await ind_seed.close()
        await ind_pg_graph.close()
        await ind_pg_playbook.close()


@pytest.mark.asyncio
async def test_realistic_enterprise_5_agent_maturity_benchmark():
    """
    Runs the 5-agent enterprise stress & maturity benchmark (`examples/realistic_enterprise_stress_test.py`)
    against live Docker PostgreSQL (:5433), Neo4j (:7687), and Redis (:6379), verifying:
      - EntityResolutionGuard sibling separation (`payment-router-01` vs `payment-router-02`)
      - Contextual Q&A confirmation turn preservation ("Yes, fail over to eu-central-1")
      - Bi-temporal functional edge invalidation in both SRE and AI-Steward-reviewed FinOps packs
      - Cross-app user preference sharing (`alice_vp` in FinOps -> recalled in SRE)
      - PII & Bearer token scrubbing
      - Bottom-up ontology evolution from SecOps overflow (`ZeroDayVulnerability` & `MITIGATED_BY_WAF_RULE`)
      - Zero cross-tenant leakage (`t_rival:spy_agent`)
    """
    if not (
        _port_open("127.0.0.1", 5433)
        and _port_open("127.0.0.1", 7687)
        and _port_open("127.0.0.1", 6379)
    ):
        pytest.skip("Docker Postgres (:5433), Neo4j (:7687), and Redis (:6379) not running.")

    from examples.realistic_enterprise_stress_test import (
        run_realistic_enterprise_maturity_benchmark,
    )

    report = await run_realistic_enterprise_maturity_benchmark()
    checks = report["maturity_checks"]
    assert checks["entity_resolution_guard_sibling_separation"] is True
    assert checks["bitemporal_functional_failover_active_eu_central_1"] is True
    assert checks["multihop_dependency_preservation"] is True
    assert checks["cross_app_user_preference_recall"] is True
    assert checks["pii_and_bearer_token_redacted"] is True
    assert checks["steward_auto_functional_cost_center_invalidation"] is True
    assert "ZeroDayVulnerability" in checks["bottom_up_ontology_evolution_promoted_classes"]
    assert checks["cross_tenant_zero_leakage"] is True
    assert checks["playbook_reinforcement_count"] >= 2


@pytest.mark.asyncio
async def test_live_docker_postgres_rls_neo4j_redis_with_ollama_qwen3():
    """
    End-to-end live LLM & neural embedding integration test using local Ollama (`qwen3:8b` + `nomic-embed-text`)
    against live Docker PostgreSQL 16 (`platform_app_user` fail-closed RLS :5433), Neo4j 5 (:7687), and Redis 7 (:6379).
    Skips cleanly when Docker or Ollama (`qwen3`) is offline (e.g. headless cloud CI runners without GPU).
    """
    import uuid
    from agentic_memory_sdk import (
        CompositeMemoryService,
        DomainPackSpec,
        Event,
        Neo4jGraphAdapter,
        OllamaEmbeddingAdapter,
        OllamaOntologyExtractorAdapter,
        PlatformOntologyRegistrar,
        PostgresPgVectorAdapter,
        RedisPlaybookAndWorkingAdapter,
        RelationRule,
        RetrievalStrategy,
        UpperConceptType,
        build_ollama_json_llm_fn,
        types,
    )

    if not (
        _port_open("127.0.0.1", 5433)
        and _port_open("127.0.0.1", 7687)
        and _port_open("127.0.0.1", 6379)
    ):
        pytest.skip("Docker Postgres (:5433), Neo4j (:7687), and Redis (:6379) not running.")

    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    if not _port_open("127.0.0.1", 11434):
        pytest.skip("Local Ollama (:11434) is not running.")

    async with httpx.AsyncClient(timeout=5.0) as hc:
        tags_resp = await hc.get(f"{ollama_url}/api/tags")
        models_available = [m.get("name", "") for m in tags_resp.json().get("models", [])]

    qwen3_models = [m for m in models_available if m.startswith("qwen3")]
    has_nomic = any(m.startswith("nomic-embed-text") for m in models_available)
    if not qwen3_models or not has_nomic:
        pytest.skip(f"Ollama missing qwen3 or nomic-embed-text (found: {models_available})")

    llm_model = os.environ.get("ADK_LLM_MODEL", qwen3_models[0])
    tenant_id = f"t_qwen3_{uuid.uuid4().hex[:6]}"
    app_full = f"{tenant_id}:logistics_agent"

    # Ensure schema is migrated via admin, then connect runtime strictly as non-superuser `platform_app_user`!
    admin_pg = PostgresPgVectorAdapter(
        dsn="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=2,
    )
    await admin_pg.init_schema(embedding_dim=1536, default_tenant=tenant_id)
    await admin_pg.close()

    pg_app = PostgresPgVectorAdapter(
        dsn="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=5,
    )
    neo4j = Neo4jGraphAdapter(
        uri="bolt://127.0.0.1:7687", auth=("neo4j", "platform_secret")
    )
    redis_pb = RedisPlaybookAndWorkingAdapter(redis_url="redis://127.0.0.1:6379/0")

    embedder = OllamaEmbeddingAdapter(
        model="nomic-embed-text", base_url=ollama_url, target_dim=1536
    )
    extractor = OllamaOntologyExtractorAdapter(
        model=llm_model, base_url=ollama_url, think=False
    )
    qwen3_json_fn = build_ollama_json_llm_fn(
        model=llm_model, base_url=ollama_url, think=False
    )

    service = CompositeMemoryService(
        registry_adapter=pg_app,
        seed_store_adapter=pg_app,
        graph_adapter=neo4j,
        playbook_adapter=redis_pb,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=True,
    )
    registrar = PlatformOntologyRegistrar(pg_app)

    def _ev(txt: str) -> Event:
        return Event(
            author="user",
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    try:
        registrar.register_domain_pack(
            DomainPackSpec(
                pack_id="logistics_qwen3@1.0.0",
                domain_name="logistics_qwen3",
                version="1.0.0",
                classes={
                    "ShipmentOrder": UpperConceptType.EVENT.value,
                    "FulfillmentCenter": UpperConceptType.LOCATION.value,
                    "CustomsBroker": UpperConceptType.ACTOR.value,
                },
                relations={
                    "SHIPPED_FROM_PRIMARY": RelationRule(
                        predicate="SHIPPED_FROM_PRIMARY",
                        domain_class="ShipmentOrder",
                        range_class="FulfillmentCenter",
                        is_functional=True,
                        is_temporal=True,
                    ),
                    "CLEARED_BY_BROKER": RelationRule(
                        predicate="CLEARED_BY_BROKER",
                        domain_class="ShipmentOrder",
                        range_class="CustomsBroker",
                        is_functional=True,
                    ),
                },
            )
        )
        await registrar.register_adk_app(
            AppMemoryManifest(
                tenant_id=tenant_id,
                app_name="logistics_agent",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["logistics_qwen3@1.0.0"],
            )
        )

        # 1. Live qwen3:8b structured ontology + Harmonic extraction & bi-temporal failover in Neo4j + Postgres RLS
        await service.add_events_to_memory(
            app_name=app_full,
            user_id="elena",
            events=[
                _ev(
                    "ShipmentOrder ORD-77001 is shipped from primary FulfillmentCenter FC-Seattle-01 "
                    "and cleared by CustomsBroker Expeditors-Customs-07."
                )
            ],
        )
        await service.add_events_to_memory(
            app_name=app_full,
            user_id="elena",
            events=[
                _ev(
                    "Update: ShipmentOrder ORD-77001 has been rerouted and is now shipped from primary FulfillmentCenter FC-Dallas-03."
                )
            ],
        )
        # Filler turns + relative pointer fact for live qwen3 IterativePolicyRetriever `RE_QUERY`
        for idx in range(4):
            await service.add_events_to_memory(
                app_name=app_full,
                user_id="elena",
                defer_extraction=True,
                events=[
                    _ev(f"ORD-88009 telemetry sensor ping {idx} nominal at 4.2 Celsius.")
                ],
            )
        await service.add_events_to_memory(
            app_name=app_full,
            user_id="elena",
            defer_extraction=True,
            events=[
                _ev("ShipmentOrder ORD-88009 uses the exact same customs broker as ORD-77001.")
            ],
        )

        # 2. Ingest operational runbook into Postgres + live Redis Playbook cache
        doc_rep = await service.ingest_document(
            app_name=app_full,
            user_id="elena",
            document_title="Customs Inspection Hold Manual",
            filename="customs_hold.md",
            extract_ontology=False,
            content=(
                "# Customs Inspection Hold Manual\n"
                "## Urgent Port Hold Release Runbook\n"
                "1. Transmit signed commercial invoice to port authority.\n"
                "2. Dispatch bonded courier Bonded-Express-12.\n"
            ),
        )
        assert doc_rep.procedural_playbooks_registered == 1

        # 3. Verify fail-closed Postgres RLS under `platform_app_user` on `harmonic_cue_anchors`
        pool = await pg_app._get_pool()
        async with pool.acquire() as raw_conn:
            leaked_cues = await raw_conn.fetchval("SELECT COUNT(*) FROM harmonic_cue_anchors;")
        assert int(leaked_cues or 0) == 0

        # 4. Verify live `qwen3:8b` IterativePolicyRetriever (`policy_llm_fn=qwen3_json_fn`) resolves ORD-88009 -> ORD-77001 -> Expeditors-Customs-07
        resp, trace = await service.search_memory_with_trace(
            app_name=app_full,
            user_id="elena",
            query="Which customs broker clears ORD-88009, and where is ORD-77001 currently shipping from?",
            retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
            max_policy_steps=3,
            policy_llm_fn=qwen3_json_fn,
            decompose_query=True,
            enable_relevance_filter=True,
        )
        recalled_blob = "\n".join(m.content.parts[0].text for m in resp.memories)
        assert "Expeditors-Customs-07" in recalled_blob
        assert "FC-Dallas-03" in recalled_blob

        # 5. Verify neural `nomic-embed-text` semantic recall of the Redis procedural runbook
        sop_resp = await service.search_memory(
            app_name=app_full,
            user_id="elena",
            query="How do we release an urgent port customs hold?",
        )
        sop_blob = "\n".join(m.content.parts[0].text for m in sop_resp.memories)
        assert "[MATCHED_PROCEDURAL_PLAYBOOKS]" in sop_blob
        assert "Bonded-Express-12" in sop_blob
    finally:
        await pg_app.close()
        await neo4j.close()
        await redis_pb.close()


@pytest.mark.asyncio
async def test_live_docker_postgres_atomic_rollback_and_single_fetch_batch_reconciliation():
    """
    Live PostgreSQL (`platform_app_user`, `NOBYPASSRLS`) verification of:
      1. Once-per-batch reconciliation SQL fetch (`reconciliation_db_fetches == 1` across a 10-turn batch)
         with intra-batch preference superseding and measured `reconciliation_ms` / `atomic_commit_ms`.
      2. Full PostgreSQL ACID transaction rollback when the final statement in `commit_ingestion_batch`
         fails after reconciliation `UPDATE`s, `episodic_memories` `INSERT`s, `harmonic_cue_anchors`
         upserts, and `memory_revisions` `INSERT`s have already executed on the transaction connection.
    """
    import uuid
    from agentic_memory_sdk import (
        AppMemoryManifest,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        Event,
        InMemoryUnifiedAdapter,
        OutboxOperation,
        PlatformOntologyRegistrar,
        PostgresPgVectorAdapter,
        RuleBasedMockExtractorAdapter,
        types,
    )

    if not _port_open("127.0.0.1", 5433):
        pytest.skip("Docker Postgres (:5433) not running.")

    tenant_id = f"t_pg_tx_{uuid.uuid4().hex[:6]}"
    app_full = f"{tenant_id}:ops_console"
    user_id = "liam"

    admin_pg = PostgresPgVectorAdapter(
        dsn="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=2,
    )
    await admin_pg.init_schema(embedding_dim=1536, default_tenant=tenant_id)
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

    def _ev(txt: str) -> Event:
        return Event(
            author="user",
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    try:
        await registrar.register_adk_app(
            AppMemoryManifest(tenant_id=tenant_id, app_name="ops_console")
        )

        # 1. Seed initial preference in Postgres
        await service.add_events_to_memory(
            app_name=app_full,
            user_id=user_id,
            defer_extraction=True,
            events=[_ev("I prefer vegetarian meals during on-call dinner orders.")],
        )

        # 2. Ingest a 10-turn batch with intra-batch preference superseding; spy on SQL fetch count
        pg_fetch_calls = 0
        orig_fetch = service._fetch_user_episodes_for_reconciliation

        async def _spy_fetch(ctx, limit: int = 50):
            nonlocal pg_fetch_calls
            pg_fetch_calls += 1
            return await orig_fetch(ctx, limit=limit)

        service._fetch_user_episodes_for_reconciliation = _spy_fetch  # type: ignore[method-assign]

        await service.add_events_to_memory(
            app_name=app_full,
            user_id=user_id,
            session_id="pg_batch_10",
            defer_extraction=True,
            events=[
                _ev("Actually, I no longer eat vegetarian meals; I prefer pescatarian meals during on-call dinner orders."),
                _ev("Update: I switched from pescatarian meals and now prefer vegan meals during on-call dinner orders."),
                *[
                    _ev(f"Runbook checkpoint {idx}: replica lag stayed below {idx + 5} milliseconds.")
                    for idx in range(1, 9)
                ],
            ],
        )
        assert pg_fetch_calls == 1

        stored_before = await service.list_user_memories(app_full, user_id, limit=50)
        revs_before = await service.async_get_memory_revisions(app_full, user_id, limit=50)
        assert len(stored_before) == 11
        by_txt = {m["content_text"]: m for m in stored_before}
        assert (
            by_txt["I prefer vegetarian meals during on-call dinner orders."]["metadata"].get(
                "reconciled_status"
            )
            == "SUPERSEDED"
        )
        assert (
            by_txt[
                "Actually, I no longer eat vegetarian meals; I prefer pescatarian meals during on-call dinner orders."
            ]["metadata"].get("reconciled_status")
            == "SUPERSEDED"
        )
        assert (
            by_txt[
                "Update: I switched from pescatarian meals and now prefer vegan meals during on-call dinner orders."
            ]["metadata"].get("reconciled_status")
            is None
        )

        # 3. Force a real PostgreSQL invalid-UUID cast failure on the final statement (step 6 outbox insert)
        #    AFTER steps 1-5 (reconciliation UPDATE, cue unlinks, episode INSERTs, cue upserts, revision INSERTs)
        #    have already executed inside `conn.transaction()`.
        orig_commit = pg_app.commit_ingestion_batch

        async def _commit_with_bad_outbox(ctx, **kwargs):
            bad_outbox = OutboxOperation(
                outbox_id="not-a-valid-postgres-uuid",
                tenant_id=ctx.tenant_id,
                operation_type="UPSERT_GRAPH_BATCH",
                payload={"vertices": [], "edges": []},
            )
            kwargs["outbox_op"] = bad_outbox
            return await orig_commit(ctx, **kwargs)

        pg_app.commit_ingestion_batch = _commit_with_bad_outbox  # type: ignore[method-assign]
        try:
            with pytest.raises(Exception):
                await service.add_events_to_memory(
                    app_name=app_full,
                    user_id=user_id,
                    session_id="pg_batch_rollback",
                    defer_extraction=True,
                    events=[
                        _ev("Actually, I no longer eat vegan meals; I prefer halal meals during on-call dinner orders."),
                        _ev("Incident postmortem 404 archived in compliance bucket."),
                    ],
                )
        finally:
            pg_app.commit_ingestion_batch = orig_commit  # type: ignore[method-assign]

        # Verify PostgreSQL rolled back 100% of episodes, revisions, and target metadata mutations!
        stored_after = await service.list_user_memories(app_full, user_id, limit=50)
        revs_after = await service.async_get_memory_revisions(app_full, user_id, limit=50)
        assert len(stored_after) == len(stored_before)
        assert len(revs_after) == len(revs_before)
        by_txt_after = {m["content_text"]: m for m in stored_after}
        assert (
            by_txt_after[
                "Update: I switched from pescatarian meals and now prefer vegan meals during on-call dinner orders."
            ]["metadata"].get("reconciled_status")
            is None
        )

        # 4. Verify >50-char colliding-prefix tenant_ids and dash-vs-underscore tenant_ids
        #    never collide on PostgreSQL's 63-byte NAMEDATALEN partition identifier limit!
        long_prefix = f"org_enterprise_division_long_prefix_{uuid.uuid4().hex[:6]}"
        for sibling_tid in (
            f"{long_prefix}_tenant_alpha_01",
            f"{long_prefix}_tenant_alpha_02",
            f"t-dash-{uuid.uuid4().hex[:4]}",
            f"t_dash_{uuid.uuid4().hex[:4]}",
        ):
            await service.add_events_to_memory(
                app_name=f"{sibling_tid}:ops_console",
                user_id=user_id,
                defer_extraction=True,
                events=[_ev(f"Isolated partition write for {sibling_tid}.")],
            )
            items = await service.list_user_memories(f"{sibling_tid}:ops_console", user_id)
            assert len(items) == 1 and sibling_tid in items[0]["content_text"]
    finally:
        await pg_app.close()


@pytest.mark.asyncio
async def test_live_docker_enterprise_multi_domain_connected_agents_human_governance_and_openapi():
    """
    Full-stack enterprise rollout & multi-domain simulation over live authenticated HTTP + MCP `2026-07-28`
    against live Docker PostgreSQL 16 (`platform_app_user`, `NOBYPASSRLS` + `FORCE ROW LEVEL SECURITY`),
    live Docker Neo4j 5 (Bi-Temporal Knowledge Graph), and live Docker Redis 7 (Playbooks + Rate Limiter)
    (using live Ollama `qwen3:8b` + `nomic-embed-text` when available, or deterministic/hybrid extraction in CI):

      1. OpenAPI 3.1 Spec & Topology Audit (`/openapi.json`, `/docs`, `/ui`, `GET /v1/platform/topology`):
         verifies all 9 structured OpenAPI tag groups, `BearerAuth` + `ApiKeyAuth` `securitySchemes`,
         typed response schemas, and live hexagonal adapter topology reporting.
      2. Multi-Domain Automatic Graph Onboarding Across 3 Business Domains & 6 Connected Agents:
         - Domain A (`retail_omnichannel@1.0.0`): ADK `RemoteCompositeMemoryService` (`order_concierge`) +
           MCP `2026-07-28` agent (`returns_specialist`) share `domain:{tenant}:retail_omnichannel`,
           verifying automatic Neo4j functional edge invalidation (`FC-Seattle-01 -> FC-Dallas-03`) and
           historical `as_of_iso` point-in-time queries.
         - Domain B (`sre_cloud_ops@1.0.0` compiled from SQL DDL via `POST /v1/domains/packs/sql-ddl`):
           LangGraph `LangGraphCompositeMemoryStore` (`sre_commander`) + REST `finops_auditor` ingest
           Markdown runbook SOPs into live Redis Playbooks, verify cross-domain `user:{tenant}:{user}`
           persona continuity (`vp_elena` UTC preference), and confirm zero domain-graph bleed from Retail.
         - Domain C (Zero-Ontology Cold Start `hr_compliance_bot`): ingests novel domain concepts with
           NO pre-registered Domain Pack -> automatic Bucket-2 quarantine in `app:{tenant}:hr_compliance_bot` ->
           Human Steward inspects `GET /v1/ontology/overflow` -> promotes via `POST /v1/ontology/evolve` +
           induces/certifies `workforce_compliance@1.0.0`.
      3. Complete Human-in-the-Loop Governance & RBAC / Hostile Multi-Tenant Security Over HTTP:
         - `GET /v1/apps` (app-scoped `AGENT` vs tenant-wide `ONTOLOGY_STEWARD`)
         - `GET /v1/graph/facts` & `POST /v1/graph/facts/invalidate` (`403` for `AGENT`, `200` for
           `ONTOLOGY_STEWARD`, closes `t_invalid` in Neo4j + logs `GRAPH_FACT_INVALIDATE` in Postgres RLS)
         - `GET /v1/playbooks` & `DELETE /v1/playbooks/{id}` (live Redis deletion + `PLAYBOOK_DELETE` revision)
         - `GET/PUT/DELETE /v1/memory/items`, `GET /v1/memory/revisions`, `GET /v1/outbox/status` (global
           `PLATFORM_ADMIN` only), `POST /v1/lineage/purge`, and hostile `rival_corp` (`Agent 6`) `403`/zero-leakage checks.
    """
    import json
    import uuid
    from agentic_memory_sdk import (
        AuthPolicyConfig,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        Event,
        ExtractedEntity,
        ExtractedFact,
        ExtractionPayload,
        LangGraphCompositeMemoryStore,
        MemoryRole,
        MemoryScope,
        Neo4jGraphAdapter,
        OllamaEmbeddingAdapter,
        PlatformOntologyRegistrar,
        PostgresPgVectorAdapter,
        RedisPlaybookAndWorkingAdapter,
        RemoteCompositeMemoryService,
        RuleBasedMockExtractorAdapter,
        create_memory_platform_app,
        mint_hs256_jwt,
        types,
    )

    if not (
        _port_open("127.0.0.1", 5433)
        and _port_open("127.0.0.1", 7687)
        and _port_open("127.0.0.1", 6379)
    ):
        pytest.skip("Docker Postgres (:5433), Neo4j (:7687), and Redis (:6379) not running.")

    ent_tenant = f"ent_corp_{uuid.uuid4().hex[:6]}"
    rival_tenant = f"rival_corp_{uuid.uuid4().hex[:6]}"
    jwt_secret = "enterprise-rollout-jwt-signing-secret-key-2026-prod"

    # Bootstrap updated RLS policies via admin DDL connection, then run strictly as `platform_app_user` (`NOBYPASSRLS`)
    admin_pg = PostgresPgVectorAdapter(
        dsn="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=2,
    )
    await admin_pg.init_schema(embedding_dim=1536, default_tenant=ent_tenant)
    await admin_pg.close()

    pg_app = PostgresPgVectorAdapter(
        dsn="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=6,
    )
    neo4j = Neo4jGraphAdapter(uri="bolt://127.0.0.1:7687", auth=("neo4j", "platform_secret"))
    redis_pb = RedisPlaybookAndWorkingAdapter(
        redis_url="redis://127.0.0.1:6379/0",
        key_prefix=f"adk_ent_e2e_{ent_tenant}",
    )

    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    use_ollama_embed = False
    if _port_open("127.0.0.1", 11434):
        try:
            async with httpx.AsyncClient(timeout=3.0) as hc:
                tags = (await hc.get(f"{ollama_url}/api/tags")).json().get("models", [])
                use_ollama_embed = any(
                    str(m.get("name", "")).startswith("nomic-embed-text") for m in tags
                )
        except httpx.HTTPError:
            use_ollama_embed = False

    embedder = (
        OllamaEmbeddingAdapter(model="nomic-embed-text", base_url=ollama_url, target_dim=1536)
        if use_ollama_embed
        else DeterministicHashEmbeddingAdapter(dim=1536)
    )

    # Multi-domain extractor covering Retail, SRE, and novel Cold-Start HR/Compliance turns
    extractor = RuleBasedMockExtractorAdapter()
    extractor.add_keyword_rule(
        "ord-90100 is fulfilled by fc-seattle-01",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-90100", entity_class="CustomerOrder", summary="VIP Order ORD-90100"),
                ExtractedEntity(canonical_name="FC-Seattle-01", entity_class="FulfillmentCenter", summary="Seattle Warehouse"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-90100",
                    source_class="CustomerOrder",
                    predicate="FULFILLED_BY",
                    target_entity="FC-Seattle-01",
                    target_class="FulfillmentCenter",
                    fact_summary="ORD-90100 is fulfilled by FC-Seattle-01",
                    valid_from="2026-06-01T00:00:00Z",
                )
            ],
        ),
    )
    extractor.add_keyword_rule(
        "ord-90100 rerouted to fc-dallas-03",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-90100", entity_class="CustomerOrder", summary="VIP Order ORD-90100"),
                ExtractedEntity(canonical_name="FC-Dallas-03", entity_class="FulfillmentCenter", summary="Dallas Warehouse"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-90100",
                    source_class="CustomerOrder",
                    predicate="FULFILLED_BY",
                    target_entity="FC-Dallas-03",
                    target_class="FulfillmentCenter",
                    fact_summary="ORD-90100 rerouted to FC-Dallas-03",
                    valid_from="2026-06-15T00:00:00Z",
                )
            ],
        ),
    )
    extractor.add_keyword_rule(
        "always format executive alerts in utc iso-8601 bullet points",
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="vp_elena",
                    entity_class="p:Actor",
                    summary="Executive VP Elena",
                    scope=MemoryScope.USER_GLOBAL,
                ),
                ExtractedEntity(
                    canonical_name="UTC-ISO8601-Executive-Alerts",
                    entity_class="p:UserPreference",
                    summary="Always format executive alerts in UTC ISO-8601 bullet points",
                    scope=MemoryScope.USER_GLOBAL,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="vp_elena",
                    source_class="p:Actor",
                    predicate="PREFERS",
                    target_entity="UTC-ISO8601-Executive-Alerts",
                    target_class="p:UserPreference",
                    fact_summary="vp_elena prefers executive alerts in UTC ISO-8601 bullet points",
                    scope=MemoryScope.USER_GLOBAL,
                )
            ],
        ),
    )
    extractor.add_keyword_rule(
        "api-gateway-01 connects to aurora-ledger-01",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="api-gateway-01", entity_class="CloudService", summary="Edge API Gateway"),
                ExtractedEntity(canonical_name="aurora-ledger-01", entity_class="DatabaseCluster", summary="Primary Ledger Cluster"),
                ExtractedEntity(canonical_name="aurora-ledger-02", entity_class="DatabaseCluster", summary="Erroneous Staging Cluster"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="api-gateway-01",
                    source_class="CloudService",
                    predicate="INCLUDES_DATABASE_CLUSTER",
                    target_entity="aurora-ledger-01",
                    target_class="DatabaseCluster",
                    fact_summary="api-gateway-01 connects to primary aurora-ledger-01",
                    valid_from="2026-06-05T00:00:00Z",
                ),
                ExtractedFact(
                    source_entity="api-gateway-01",
                    source_class="CloudService",
                    predicate="INCLUDES_DATABASE_CLUSTER",
                    target_entity="aurora-ledger-02",
                    target_class="DatabaseCluster",
                    fact_summary="ERRONEOUS staging dependency api-gateway-01 -> aurora-ledger-02",
                    valid_from="2026-06-05T00:00:00Z",
                ),
            ],
        ),
    )
    # Cold-start unmodeled domain concepts (`ComplianceCertification`, `AuditControl`, `REQUIRES_ATTESTATION`)
    extractor.add_keyword_rule(
        "soc2-type2-2026 requires attestation from ctrl-iam-mfa-01",
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="SOC2-Type2-2026",
                    entity_class="ComplianceCertification",
                    summary="Annual SOC2 Type II compliance certification",
                    confidence=0.93,
                ),
                ExtractedEntity(
                    canonical_name="CTRL-IAM-MFA-01",
                    entity_class="AuditControl",
                    summary="Hardware MFA enforcement audit control",
                    confidence=0.93,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="SOC2-Type2-2026",
                    source_class="ComplianceCertification",
                    predicate="REQUIRES_ATTESTATION",
                    target_entity="CTRL-IAM-MFA-01",
                    target_class="AuditControl",
                    fact_summary="SOC2-Type2-2026 requires attestation from CTRL-IAM-MFA-01",
                    confidence=0.92,
                    valid_from="2026-06-10T00:00:00Z",
                )
            ],
        ),
    )

    service = CompositeMemoryService(
        registry_adapter=pg_app,
        seed_store_adapter=pg_app,
        graph_adapter=neo4j,
        playbook_adapter=redis_pb,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=True,
    )
    registrar = PlatformOntologyRegistrar(pg_app)
    auth_policy = AuthPolicyConfig(
        enabled=True,
        jwt_secret=jwt_secret,
        api_rate_limit_rpm=1200,
    )
    app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_outbox_worker=False,
        auth_policy=auth_policy,
    )

    # Mint realistic enterprise RBAC JWTs across platform ops, tenant stewards, compliance, 5 domain agents, and 1 hostile rival tenant
    global_admin_jwt = mint_hs256_jwt(
        {"sub": "sre_platform_root", "tenant_id": "*", "roles": [MemoryRole.PLATFORM_ADMIN.value]},
        jwt_secret,
    )
    steward_jwt = mint_hs256_jwt(
        {"sub": "chief_ontology_steward", "tenant_id": ent_tenant, "roles": [MemoryRole.ONTOLOGY_STEWARD.value]},
        jwt_secret,
    )
    compliance_jwt = mint_hs256_jwt(
        {"sub": "gdpr_privacy_officer", "tenant_id": ent_tenant, "roles": [MemoryRole.COMPLIANCE_ADMIN.value]},
        jwt_secret,
    )
    retail_concierge_jwt = mint_hs256_jwt(
        {
            "sub": "svc_order_concierge",
            "tenant_id": ent_tenant,
            "roles": [MemoryRole.AGENT.value],
            "allowed_apps": ["order_concierge"],
        },
        jwt_secret,
    )
    retail_returns_jwt = mint_hs256_jwt(
        {
            "sub": "svc_returns_mcp",
            "tenant_id": ent_tenant,
            "roles": [MemoryRole.AGENT.value],
            "allowed_apps": ["returns_specialist"],
        },
        jwt_secret,
    )
    sre_langgraph_jwt = mint_hs256_jwt(
        {
            "sub": "svc_sre_commander",
            "tenant_id": ent_tenant,
            "roles": [MemoryRole.AGENT.value],
            "allowed_apps": ["sre_commander"],
        },
        jwt_secret,
    )
    finops_reader_jwt = mint_hs256_jwt(
        {
            "sub": "svc_finops_auditor",
            "tenant_id": ent_tenant,
            "roles": [MemoryRole.READER.value],
            "allowed_apps": ["finops_auditor"],
        },
        jwt_secret,
    )
    hr_coldstart_jwt = mint_hs256_jwt(
        {
            "sub": "svc_hr_compliance_bot",
            "tenant_id": ent_tenant,
            "roles": [MemoryRole.AGENT.value],
            "allowed_apps": ["hr_compliance_bot"],
        },
        jwt_secret,
    )
    rival_spy_jwt = mint_hs256_jwt(
        {
            "sub": "svc_rival_spy",
            "tenant_id": rival_tenant,
            "roles": [MemoryRole.PLATFORM_ADMIN.value],  # Single-tenant admin in rival_corp, NOT '*'
        },
        jwt_secret,
    )

    def _hdr(tok: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {tok}"}

    def _ev(txt: str) -> Event:
        return Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]))

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://enterprise-memory.internal",
        ) as http:
            # ------------------------------------------------------------------
            # 1. OpenAPI 3.1 Spec, Swagger UI, Console UI & Topology Verification
            # ------------------------------------------------------------------
            openapi_res = await http.get("/openapi.json")
            assert openapi_res.status_code == 200
            spec = openapi_res.json()
            assert spec["openapi"].startswith("3.1")
            tag_names = {t["name"] for t in spec.get("tags", [])}
            assert {
                "Platform & Health",
                "Ontology Catalog & Steward",
                "Application Lifecycle",
                "Human-in-the-Loop Graph & Overflow Governance",
                "Agent Memory Data Plane",
                "Human-in-the-Loop Memory Curation & Working Blocks",
                "Procedural Playbooks & Traces",
                "Graph Outbox, Maintenance & GDPR Compliance",
                "MCP Protocol & Governance UI",
            }.issubset(tag_names)
            sec_schemes = spec["components"]["securitySchemes"]
            assert "BearerAuth" in sec_schemes and "ApiKeyAuth" in sec_schemes
            for expected_path in (
                "/v1/platform/topology",
                "/v1/apps",
                "/v1/ontology/overflow",
                "/v1/graph/facts",
                "/v1/graph/facts/invalidate",
                "/v1/playbooks",
                "/v1/outbox/status",
            ):
                assert expected_path in spec["paths"], f"Missing {expected_path} in OpenAPI spec"

            assert (await http.get("/docs")).status_code == 200
            ui_html = (await http.get("/ui")).text
            assert "/v1/ontology/overflow" in ui_html and "/v1/graph/facts" in ui_html

            steward_client = RemoteCompositeMemoryService(
                base_url="http://enterprise-memory.internal",
                api_key=steward_jwt,
                http_client=http,
            )
            topo = await steward_client.get_platform_topology()
            assert topo["adapters"]["registry_adapter"] == "PostgresPgVectorAdapter"
            assert topo["adapters"]["graph_adapter"] == "Neo4jGraphAdapter"
            assert topo["adapters"]["playbook_adapter"] == "RedisPlaybookAndWorkingAdapter"
            assert topo["security"]["auth_enabled"] is True
            assert topo["security"]["postgres_rls_backed"] is True

            # ------------------------------------------------------------------
            # 2. Steward Onboards Retail (JSON Review + Certify), SRE (SQL DDL), and 5 Connected Agents
            # ------------------------------------------------------------------
            rev_pack_res = await http.post(
                "/v1/domains/packs/review?auto_register=true",
                headers=_hdr(steward_jwt),
                json={
                    "pack_id": "retail_ent@1.0.0",
                    "domain_name": "retail_ent",
                    "version": "1.0.0",
                    "classes": {
                        "CustomerOrder": "Retail customer order",
                        "FulfillmentCenter": "Warehouse or locker node",
                    },
                    "relations": {
                        "FULFILLED_BY": {
                            "predicate": "FULFILLED_BY",
                            "domain": "CustomerOrder",
                            "range": "FulfillmentCenter",
                            "is_functional": True,
                        }
                    },
                },
            )
            assert rev_pack_res.status_code == 200
            cert_res = await http.post(
                "/v1/domains/packs/certify",
                headers=_hdr(steward_jwt),
                json={"pack_id": "retail_ent@1.0.0", "certified_by": "chief_ontology_steward"},
            )
            assert cert_res.status_code == 200 and cert_res.json()["certified"] is True

            ddl_pack_res = await http.post(
                "/v1/domains/packs/sql-ddl",
                headers=_hdr(steward_jwt),
                json={
                    "pack_id": "sre_ent@1.0.0",
                    "review_with_steward": True,
                    "sql_ddl": """
                    CREATE TABLE cloud_service (service_id VARCHAR(64) PRIMARY KEY);
                    CREATE TABLE database_clusters (cluster_id VARCHAR(64) PRIMARY KEY);
                    CREATE TABLE service_cluster_links (
                        service_id VARCHAR(64) REFERENCES cloud_service(service_id),
                        cluster_id VARCHAR(64) REFERENCES database_clusters(cluster_id)
                    );
                    """,
                },
            )
            assert ddl_pack_res.status_code == 200
            assert "INCLUDES_DATABASE_CLUSTER" in ddl_pack_res.json()["relations"]

            # Register 5 connected apps across 3 domains (note `hr_compliance_bot` has ZERO domain packs -> Cold Start!)
            for app_manifest in (
                {
                    "tenant_id": ent_tenant,
                    "app_name": "order_concierge",
                    "governance_tier": "DOMAIN_SHARED",
                    "subscribed_domain_packs": ["retail_ent@1.0.0"],
                },
                {
                    "tenant_id": ent_tenant,
                    "app_name": "returns_specialist",
                    "governance_tier": "DOMAIN_SHARED",
                    "subscribed_domain_packs": ["retail_ent@1.0.0"],
                },
                {
                    "tenant_id": ent_tenant,
                    "app_name": "sre_commander",
                    "governance_tier": "DOMAIN_SHARED",
                    "subscribed_domain_packs": ["sre_ent@1.0.0"],
                },
                {
                    "tenant_id": ent_tenant,
                    "app_name": "finops_auditor",
                    "governance_tier": "DOMAIN_SHARED",
                    "subscribed_domain_packs": ["sre_ent@1.0.0"],
                },
                {
                    "tenant_id": ent_tenant,
                    "app_name": "hr_compliance_bot",
                    "governance_tier": "DOMAIN_SHARED",
                    "subscribed_domain_packs": [],
                },
            ):
                r_app = await http.post(
                    "/v1/apps/register", headers=_hdr(steward_jwt), json=app_manifest
                )
                assert r_app.status_code == 200

            # Verify `GET /v1/apps` lists all 5 apps for Steward, while app-scoped Agent only sees its own 1 app!
            all_apps = await steward_client.list_registered_apps()
            assert all_apps["count"] == 5

            adk_retail_client = RemoteCompositeMemoryService(
                base_url="http://enterprise-memory.internal",
                api_key=retail_concierge_jwt,
                http_client=http,
            )
            scoped_apps = await adk_retail_client.list_registered_apps()
            assert [a["app_name"] for a in scoped_apps["apps"]] == ["order_concierge"]

            # ------------------------------------------------------------------
            # 3. Domain A (Retail): ADK Agent Writes -> Neo4j Bi-Temporal Graph -> MCP Agent Recalls
            # ------------------------------------------------------------------
            await adk_retail_client.add_events_to_memory(
                app_name=f"{ent_tenant}:order_concierge",
                user_id="vp_elena",
                events=[_ev("ORD-90100 is fulfilled by FC-Seattle-01.")],
            )
            await adk_retail_client.add_events_to_memory(
                app_name=f"{ent_tenant}:order_concierge",
                user_id="vp_elena",
                events=[_ev("Always format executive alerts in UTC ISO-8601 bullet points.")],
            )
            await adk_retail_client.add_events_to_memory(
                app_name=f"{ent_tenant}:order_concierge",
                user_id="vp_elena",
                events=[_ev("ORD-90100 rerouted to FC-Dallas-03.")],
            )

            # Agent 2 (`returns_specialist`) recalls over MCP `/v1/mcp/call` (`recall_context`)
            mcp_recall = await http.post(
                "/v1/mcp/call",
                headers=_hdr(retail_returns_jwt),
                json={
                    "tool_name": "recall_context",
                    "arguments": {
                        "app_name": f"{ent_tenant}:returns_specialist",
                        "user_id": "vp_elena",
                        "query": "Which warehouse fulfills ORD-90100?",
                    },
                },
            )
            assert mcp_recall.status_code == 200
            mcp_ctx = json.dumps(mcp_recall.json()["result"])
            assert "FC-Dallas-03" in mcp_ctx

            # Historical point-in-time graph query (`as_of_iso="2026-06-05T00:00:00Z"`) returns `FC-Seattle-01`
            hist_facts = await steward_client.list_graph_facts(
                app_name=f"{ent_tenant}:returns_specialist",
                user_id="vp_elena",
                as_of_iso="2026-06-05T00:00:00Z",
            )
            assert any(
                f["source_name"] == "ORD-90100" and f["target_name"] == "FC-Seattle-01"
                for f in hist_facts["facts"]
            )

            # ------------------------------------------------------------------
            # 4. Domain B (SRE): LangGraph Agent + Runbook SOPs + Human Graph Fact Invalidation & Playbook Retirement
            # ------------------------------------------------------------------
            sre_remote = RemoteCompositeMemoryService(
                base_url="http://enterprise-memory.internal",
                api_key=sre_langgraph_jwt,
                http_client=http,
            )
            lg_store = LangGraphCompositeMemoryStore(
                sre_remote,
                default_app_name=f"{ent_tenant}:sre_commander",
                default_user_id="vp_elena",
            )
            await lg_store.aput(
                ("memories", "vp_elena"),
                "dep_1",
                {"text": "api-gateway-01 connects to aurora-ledger-01."},
            )
            await sre_remote.ingest_document(
                app_name=f"{ent_tenant}:sre_commander",
                user_id="vp_elena",
                document_title="Ledger Failover Manual",
                filename="ledger_sop.md",
                content="# Ledger Failover Manual\n## Drain Canary Procedure\n1. Isolate canary traffic.\n2. Shift 100% weight to primary ledger.",
            )

            # FinOps Reader Agent (`finops_auditor`, Domain B) sees SRE graph + `vp_elena` cross-domain UTC preference,
            # and does NOT see Retail `ORD-90100` domain graph edges!
            finops_client = RemoteCompositeMemoryService(
                base_url="http://enterprise-memory.internal",
                api_key=finops_reader_jwt,
                http_client=http,
            )
            sre_facts = await finops_client.list_graph_facts(
                app_name=f"{ent_tenant}:finops_auditor",
                user_id="vp_elena",
            )
            sre_targets = {f["target_name"] for f in sre_facts["facts"]}
            assert "aurora-ledger-01" in sre_targets and "aurora-ledger-02" in sre_targets
            assert "FC-Dallas-03" not in sre_targets

            finops_recall = await finops_client.search_memory(
                app_name=f"{ent_tenant}:finops_auditor",
                user_id="vp_elena",
                query="vp_elena executive alerts format preference and api-gateway-01 dependencies",
            )
            finops_blob = "\n".join(m.content.parts[0].text for m in finops_recall.memories)
            assert "UTC-ISO8601-Executive-Alerts" in finops_blob

            # Agent role (`sre_commander`) MUST BE BLOCKED (`403`) from manually invalidating graph facts!
            forbidden_inv = await http.post(
                "/v1/graph/facts/invalidate",
                headers=_hdr(sre_langgraph_jwt),
                json={
                    "app_name": f"{ent_tenant}:sre_commander",
                    "source_name": "api-gateway-01",
                    "predicate": "INCLUDES_DATABASE_CLUSTER",
                    "target_name": "aurora-ledger-02",
                },
            )
            assert forbidden_inv.status_code == 403

            # Human Ontology Steward manually invalidates erroneous `api-gateway-01 -> aurora-ledger-02` edge!
            inv_ok = await steward_client.invalidate_graph_fact(
                app_name=f"{ent_tenant}:sre_commander",
                user_id="vp_elena",
                source_name="api-gateway-01",
                predicate="INCLUDES_DATABASE_CLUSTER",
                target_name="aurora-ledger-02",
                reason="Human SRE steward removed false staging cluster dependency",
            )
            assert inv_ok["status"] == "invalidated" and inv_ok["invalidated_count"] == 1

            sre_facts_after = await finops_client.list_graph_facts(
                app_name=f"{ent_tenant}:finops_auditor",
                user_id="vp_elena",
            )
            active_targets_after = {f["target_name"] for f in sre_facts_after["facts"]}
            assert "aurora-ledger-01" in active_targets_after
            assert "aurora-ledger-02" not in active_targets_after

            # Human Steward lists live Redis Playbooks and retires the SOP playbook
            pbs = await steward_client.list_playbooks(f"{ent_tenant}:sre_commander", user_id="vp_elena")
            assert pbs["count"] >= 1
            pb_id = pbs["playbooks"][0]["playbook_id"]
            del_pb = await steward_client.delete_playbook(
                f"{ent_tenant}:sre_commander",
                pb_id,
                user_id="vp_elena",
                reason="Replaced by v2 automated runbook",
            )
            assert del_pb["status"] == "deleted"
            pbs_after = await steward_client.list_playbooks(f"{ent_tenant}:sre_commander", user_id="vp_elena")
            assert all(p["playbook_id"] != pb_id for p in pbs_after["playbooks"])

            # ------------------------------------------------------------------
            # 5. Domain C (Zero-Ontology Cold Start): Overflow Quarantine -> Steward Inspection -> Promotion
            # ------------------------------------------------------------------
            hr_client = RemoteCompositeMemoryService(
                base_url="http://enterprise-memory.internal",
                api_key=hr_coldstart_jwt,
                http_client=http,
            )
            await hr_client.add_events_to_memory(
                app_name=f"{ent_tenant}:hr_compliance_bot",
                user_id="auditor_sam",
                events=[_ev("SOC2-Type2-2026 requires attestation from CTRL-IAM-MFA-01.")],
            )

            # Human Steward inspects the Bucket-2 quarantine queue (`GET /v1/ontology/overflow`)
            overflow = await steward_client.inspect_ontology_overflow(f"{ent_tenant}:hr_compliance_bot")
            proposed_classes = {c["proposed_class"] for c in overflow["candidate_classes"]}
            proposed_preds = {r["proposed_predicate"] for r in overflow["candidate_relations"]}
            assert {"ComplianceCertification", "AuditControl"}.issubset(proposed_classes)
            assert "REQUIRES_ATTESTATION" in proposed_preds

            # Human Steward promotes the quarantined concepts (`POST /v1/ontology/evolve`)
            evolved = await steward_client.evolve_app_ontology(
                f"{ent_tenant}:hr_compliance_bot",
                min_confidence_to_promote=0.80,
                min_support_count=1,
            )
            assert "ComplianceCertification" in evolved["added_or_modified_classes"]
            assert "REQUIRES_ATTESTATION" in evolved["added_or_modified_relations"]

            # Overflow queue is now empty and the promoted relationship is active in `GET /v1/graph/facts`!
            overflow_after = await steward_client.inspect_ontology_overflow(f"{ent_tenant}:hr_compliance_bot")
            assert overflow_after["candidate_classes_count"] == 0
            hr_facts = await steward_client.list_graph_facts(
                app_name=f"{ent_tenant}:hr_compliance_bot",
                user_id="auditor_sam",
            )
            assert any(
                f["predicate"] == "REQUIRES_ATTESTATION" and f["target_name"] == "CTRL-IAM-MFA-01"
                for f in hr_facts["facts"]
            )

            # ------------------------------------------------------------------
            # 6. Outbox Admin, Revisions Audit, Compliance Edit/Purge & Hostile Rival Tenant Zero-Leakage
            # ------------------------------------------------------------------
            # Single-tenant Steward & Rival Admin MUST get `403` on global `/v1/outbox/status`
            assert (
                await http.get("/v1/outbox/status", headers=_hdr(steward_jwt))
            ).status_code == 403
            assert (
                await http.get("/v1/outbox/status", headers=_hdr(rival_spy_jwt))
            ).status_code == 403

            outbox_ok = await http.get("/v1/outbox/status", headers=_hdr(global_admin_jwt))
            assert outbox_ok.status_code == 200
            assert "PROCESSED" in outbox_ok.json()["counts_by_status"]

            # Verify Postgres RLS `memory_revisions` recorded `GRAPH_FACT_INVALIDATE` & `PLAYBOOK_DELETE`
            revs_res = await http.get(
                f"/v1/memory/revisions?app_name={ent_tenant}:sre_commander",
                headers=_hdr(compliance_jwt),
            )
            assert revs_res.status_code == 200
            rev_actions = {r["action"] for r in revs_res.json()["revisions"]}
            assert "GRAPH_FACT_INVALIDATE" in rev_actions and "PLAYBOOK_DELETE" in rev_actions

            # Hostile Rival Tenant (`rival_corp`) probes across every management & data endpoint -> 403 / 0 records!
            for probe_url in (
                f"/v1/apps?tenant_id={ent_tenant}",
                f"/v1/graph/facts?app_name={ent_tenant}:order_concierge",
                f"/v1/ontology/overflow?app_name={ent_tenant}:hr_compliance_bot",
                f"/v1/playbooks?app_name={ent_tenant}:sre_commander",
                f"/v1/memory/items?app_name={ent_tenant}:order_concierge&user_id=vp_elena",
            ):
                p_res = await http.get(probe_url, headers=_hdr(rival_spy_jwt))
                assert p_res.status_code == 403, f"Expected 403 on {probe_url}, got {p_res.status_code}"

            rival_own_apps = await http.get("/v1/apps", headers=_hdr(rival_spy_jwt))
            assert rival_own_apps.status_code == 200 and rival_own_apps.json()["count"] == 0

            # Compliance Officer runs GDPR Right-to-be-Forgotten purge on `auditor_sam`
            purge_res = await http.post(
                "/v1/lineage/purge",
                headers=_hdr(compliance_jwt),
                json={"app_name": f"{ent_tenant}:hr_compliance_bot", "user_id": "auditor_sam"},
            )
            assert purge_res.status_code == 200 and len(purge_res.json()["purged_episode_ids"]) == 1
    finally:
        await neo4j.close()
        await pg_app.close()


@pytest.mark.asyncio
async def test_live_docker_split_adapters_adk_plugin_langgraph_hooks_mcp_and_auto_dreaming():
    """
    Live Docker Multi-Database Split Hexagonal Adapter + Native ADK/LangGraph/MCP + Auto-Dreaming E2E:
      - Episodic Layer:  Live Docker PostgreSQL 16 (`PostgresEpisodicAdapter`, `platform_app_user` `NOBYPASSRLS`)
      - Semantic Layer:  Live Docker Redis 7 (`RedisSemanticAdapter` — physically separate from Episodic Postgres!)
      - Graph Layer:     Live Docker Neo4j 5 (`Neo4jGraphAdapter` — physically separate bi-temporal openCypher graph!)
      - Playbook Layer:  Live Docker Redis 7 (`RedisPlaybookAndWorkingAdapter`)
    Verifies:
      1. Native Google ADK `Runner` + `CompositeMemoryAdkPlugin(background_commit=True)` zero-boilerplate
         turn & tool-trace extraction into managed PostgreSQL RLS `platform_background_tasks`.
      2. Native LangGraph `create_react_agent` + `create_langgraph_model_hooks(background_commit=True)`
         automatic cross-framework recall (`pre_model_hook`) and non-blocking turn/trace commit (`post_model_hook`).
      3. MCP `2026-07-28` background `commit_episode(extraction_mode='sleep_time', background=True)`,
         `inspect_background_tasks`, and `trigger_auto_dream(wait=True)` synthesizing a live Redis
         `[AUTO_DREAM_SOP]` playbook from Neo4j `:AgentRun->:ToolCall` traces + live Redis `[Dossier: ...]`
         semantic vertices!
    """
    import uuid
    import httpx
    from google.adk.agents import LlmAgent
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions.in_memory_session_service import InMemorySessionService
    from google.genai import types as genai_types
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langgraph.prebuilt import create_react_agent

    from agentic_memory_sdk import (
        AppMemoryManifest,
        AuthPolicyConfig,
        AutoDreamConfig,
        CompositeMemoryAdkPlugin,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        DomainPackSpec,
        ExtractedEntity,
        ExtractedFact,
        ExtractionPayload,
        GovernanceTier,
        LangGraphCompositeMemoryStore,
        MemoryRole,
        Neo4jGraphAdapter,
        OllamaEmbeddingAdapter,
        PlatformOntologyRegistrar,
        PostgresEpisodicAdapter,
        RedisPlaybookAndWorkingAdapter,
        RedisSemanticAdapter,
        RelationRule,
        RemoteCompositeMemoryService,
        RuleBasedMockExtractorAdapter,
        create_langgraph_model_hooks,
        create_memory_platform_app,
        mint_hs256_jwt,
    )

    if not (
        _port_open("127.0.0.1", 5433)
        and _port_open("127.0.0.1", 7687)
        and _port_open("127.0.0.1", 6379)
    ):
        pytest.skip("Docker Postgres (:5433), Neo4j (:7687), and Redis (:6379) not running.")

    tid = f"split_ent_{uuid.uuid4().hex[:6]}"
    rival_tid = f"rival_ent_{uuid.uuid4().hex[:6]}"
    jwt_secret = "live-docker-split-adapters-auto-dream-secret-2026"

    admin_pg = PostgresEpisodicAdapter(
        dsn="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=2,
    )
    await admin_pg.init_schema(embedding_dim=1536, default_tenant=tid)
    await admin_pg.close()

    pg_episodic = PostgresEpisodicAdapter(
        dsn="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=6,
    )
    redis_semantic = RedisSemanticAdapter(
        redis_url="redis://127.0.0.1:6379/0",
        key_prefix=f"adk_sem_{tid}",
    )
    neo4j_graph = Neo4jGraphAdapter(
        uri="bolt://127.0.0.1:7687",
        auth=("neo4j", "platform_secret"),
    )
    redis_playbooks = RedisPlaybookAndWorkingAdapter(
        redis_url="redis://127.0.0.1:6379/0",
        key_prefix=f"adk_pb_{tid}",
    )

    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    use_ollama_embed = False
    if _port_open("127.0.0.1", 11434):
        try:
            async with httpx.AsyncClient(timeout=3.0) as hc:
                tags = (await hc.get(f"{ollama_url}/api/tags")).json().get("models", [])
                use_ollama_embed = any(
                    str(m.get("name", "")).startswith("nomic-embed-text") for m in tags
                )
        except httpx.HTTPError:
            use_ollama_embed = False

    embedder = (
        OllamaEmbeddingAdapter(model="nomic-embed-text", base_url=ollama_url, target_dim=1536)
        if use_ollama_embed
        else DeterministicHashEmbeddingAdapter(dim=1536)
    )

    extractor = RuleBasedMockExtractorAdapter()
    extractor.add_keyword_rule(
        "ord-77500 is fulfilled by fc-austin-01",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-77500", entity_class="CustomerOrder", summary="Order ORD-77500"),
                ExtractedEntity(canonical_name="FC-Austin-01", entity_class="FulfillmentCenter", summary="Austin Hub"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-77500",
                    source_class="CustomerOrder",
                    predicate="FULFILLED_BY",
                    target_entity="FC-Austin-01",
                    target_class="FulfillmentCenter",
                    fact_summary="ORD-77500 is fulfilled by FC-Austin-01",
                    valid_from="2026-09-01T00:00:00Z",
                )
            ],
        ),
    )
    extractor.add_keyword_rule(
        "ord-77500 rerouted to fc-denver-02",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-77500", entity_class="CustomerOrder", summary="Order ORD-77500"),
                ExtractedEntity(canonical_name="FC-Denver-02", entity_class="FulfillmentCenter", summary="Denver Hub"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-77500",
                    source_class="CustomerOrder",
                    predicate="FULFILLED_BY",
                    target_entity="FC-Denver-02",
                    target_class="FulfillmentCenter",
                    fact_summary="ORD-77500 rerouted to FC-Denver-02",
                    valid_from="2026-09-10T00:00:00Z",
                )
            ],
        ),
    )
    extractor.add_keyword_rule(
        "ord-77999 is fulfilled by fc-miami-04",
        ExtractionPayload(
            entities=[
                ExtractedEntity(canonical_name="ORD-77999", entity_class="CustomerOrder", summary="Order ORD-77999"),
                ExtractedEntity(canonical_name="FC-Miami-04", entity_class="FulfillmentCenter", summary="Miami Hub"),
            ],
            facts=[
                ExtractedFact(
                    source_entity="ORD-77999",
                    source_class="CustomerOrder",
                    predicate="FULFILLED_BY",
                    target_entity="FC-Miami-04",
                    target_class="FulfillmentCenter",
                    fact_summary="ORD-77999 is fulfilled by FC-Miami-04",
                    valid_from="2026-09-12T00:00:00Z",
                )
            ],
        ),
    )

    service = CompositeMemoryService.from_modular_adapters(
        registry_adapter=pg_episodic,
        episodic_adapter=pg_episodic,
        semantic_adapter=redis_semantic,
        graph_adapter=neo4j_graph,
        playbook_adapter=redis_playbooks,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        default_tenant_id=tid,
        auto_dream_config=AutoDreamConfig(
            enabled=True,
            interval_sec=120.0,
            write_trigger_threshold=50,
            min_episodes_to_compact=2,
            synthesize_playbooks_from_traces=True,
            min_trace_support_for_playbook=2,
        ),
    )
    registrar = PlatformOntologyRegistrar(pg_episodic)
    registrar.register_domain_pack(
        DomainPackSpec(
            pack_id="retail_split@1.0.0",
            domain_name="retail_split",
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
            tenant_id=tid,
            app_name="fulfillment_ops",
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=["retail_split@1.0.0"],
        )
    )

    app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_auto_dream=True,
        auth_policy=AuthPolicyConfig(enabled=True, jwt_secret=jwt_secret),
    )
    await service.start_background_workers(enable_auto_dream=True)

    agent_jwt = mint_hs256_jwt(
        {"sub": "svc_fulfillment", "tenant_id": tid, "roles": [MemoryRole.AGENT.value]},
        jwt_secret,
    )
    rival_jwt = mint_hs256_jwt(
        {"sub": "svc_rival", "tenant_id": rival_tid, "roles": [MemoryRole.AGENT.value]},
        jwt_secret,
    )

    def check_warehouse_stock(order_id: str) -> dict[str, str]:
        """Check stock availability for an order."""
        return {"order_id": order_id, "available": "true"}

    def assign_fulfillment_dock(hub: str) -> dict[str, str]:
        """Assign outbound loading dock at a fulfillment center."""
        return {"hub": hub, "dock": "DOCK-9"}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://split-memory.internal",
        ) as http:
            remote = RemoteCompositeMemoryService(
                base_url="http://split-memory.internal",
                api_key=agent_jwt,
                http_client=http,
            )

            # 1. Verify Split Storage Topology (`Postgres` Episodic + `Redis` Semantic + `Neo4j` Graph)
            topo = await remote.get_platform_topology()
            assert topo["adapters"]["episodic_adapter"] == "PostgresPgVectorAdapter"
            assert topo["adapters"]["semantic_adapter"] == "RedisEpisodicAndSeedAdapter"
            assert topo["adapters"]["graph_adapter"] == "Neo4jGraphAdapter"
            assert topo["adapters"]["split_episodic_and_semantic"] is True

            # 2. Agent 1: Real Google ADK `Runner` + `CompositeMemoryAdkPlugin`
            class _LiveAdkLlm(BaseLlm):
                model: str = "live-adk-scripted"
                step: int = 0

                async def generate_content_async(self, llm_request, stream: bool = False):
                    self.step += 1
                    if self.step == 1:
                        yield LlmResponse(
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part.from_function_call(
                                        name="check_warehouse_stock",
                                        args={"order_id": "ORD-77500"},
                                    )
                                ],
                            )
                        )
                    elif self.step == 2:
                        yield LlmResponse(
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part.from_function_call(
                                        name="assign_fulfillment_dock",
                                        args={"hub": "FC-Austin-01"},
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
                                        text="ORD-77500 is fulfilled by FC-Austin-01 at DOCK-9."
                                    )
                                ],
                            )
                        )

            from google.adk.apps import App as AdkApp

            adk_plugin = CompositeMemoryAdkPlugin(
                remote,
                default_app_name=f"{tid}:fulfillment_ops",
                background_commit=True,
            )
            session_svc = InMemorySessionService()
            await session_svc.create_session(
                app_name="fulfillment_ops", user_id="ops_maria", session_id="s_adk_1"
            )
            adk_runner = Runner(
                app=AdkApp(
                    name="fulfillment_ops",
                    root_agent=LlmAgent(
                        name="fulfillment_ops",
                        model=_LiveAdkLlm(),
                        tools=[check_warehouse_stock, assign_fulfillment_dock],
                    ),
                    plugins=[adk_plugin],
                ),
                session_service=session_svc,
                memory_service=remote,
            )
            async for _ in adk_runner.run_async(
                user_id="ops_maria",
                session_id="s_adk_1",
                new_message=genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text="ORD-77500 is fulfilled by FC-Austin-01.")],
                ),
            ):
                pass
            await service.drain_background_tasks()

            # 3. Agent 2: Real LangGraph `create_react_agent` + `create_langgraph_model_hooks`
            lg_prompts: list[str] = []

            class _LiveLangGraphChat(BaseChatModel):
                call_n: int = 0

                @property
                def _llm_type(self) -> str:
                    return "live-lg-scripted"

                def bind_tools(self, tools, **kwargs):
                    return self

                def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                    lg_prompts.append(
                        "\n".join(str(getattr(m, "content", "")) for m in messages)
                    )
                    self.call_n += 1
                    if self.call_n == 1:
                        m = AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "call_1",
                                    "name": "check_warehouse_stock",
                                    "args": {"order_id": "ORD-77500"},
                                }
                            ],
                        )
                    elif self.call_n == 2:
                        m = AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "call_2",
                                    "name": "assign_fulfillment_dock",
                                    "args": {"hub": "FC-Denver-02"},
                                }
                            ],
                        )
                    else:
                        m = AIMessage(
                            content="ORD-77500 rerouted to FC-Denver-02 after Austin dock capacity check."
                        )
                    return ChatResult(generations=[ChatGeneration(message=m)])

            lg_hooks = create_langgraph_model_hooks(
                remote,
                default_app_name=f"{tid}:fulfillment_ops",
                default_user_id="ops_maria",
                background_commit=True,
            )
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                lg_agent = create_react_agent(
                    _LiveLangGraphChat(),
                    tools=[check_warehouse_stock, assign_fulfillment_dock],
                    store=LangGraphCompositeMemoryStore(
                        remote,
                        default_app_name=f"{tid}:fulfillment_ops",
                        default_user_id="ops_maria",
                    ),
                    pre_model_hook=lg_hooks.pre_model_hook,
                    post_model_hook=lg_hooks.post_model_hook,
                )
            await lg_agent.ainvoke(
                {"messages": [HumanMessage(content="Where is ORD-77500 currently fulfilled and rerouted?")]},
                config={"configurable": {"thread_id": "s_lg_1"}},
            )
            # LangGraph `pre_model_hook` automatically recalled ADK's `FC-Austin-01` across Redis Semantic + Neo4j!
            assert any("FC-Austin-01" in p for p in lg_prompts)
            await service.drain_background_tasks()

            # 4. Agent 3 (MCP `2026-07-28`): Queue Sleep-Time turn + Trigger 7-Stage Auto-Dreaming!
            mcp_ingest = await http.post(
                "/v1/mcp/call",
                headers={"Authorization": f"Bearer {agent_jwt}"},
                json={
                    "tool_name": "commit_episode",
                    "arguments": {
                        "app_name": f"{tid}:fulfillment_ops",
                        "user_id": "ops_maria",
                        "raw_payload": "ORD-77999 is fulfilled by FC-Miami-04.",
                        "session_id": "s_mcp_sleep",
                        "extraction_mode": "sleep_time",
                        "background": True,
                    },
                },
            )
            assert mcp_ingest.status_code == 200 and mcp_ingest.json()["result"]["status"] == "queued"
            await service.drain_background_tasks()

            mcp_dream = await http.post(
                "/v1/mcp/call",
                headers={"Authorization": f"Bearer {agent_jwt}"},
                json={
                    "tool_name": "trigger_auto_dream",
                    "arguments": {"app_name": f"{tid}:fulfillment_ops", "wait": True},
                },
            )
            assert mcp_dream.status_code == 200
            dream_rep = mcp_dream.json()["result"]
            assert dream_rep["sleep_time_extracted_episodes"] >= 1
            assert dream_rep["synthesized_playbooks"] >= 1
            assert dream_rep["synthesized_entity_dossiers"] >= 1

            # Verify Neo4j has BOTH active `FC-Denver-02` (functional reroute!) AND `FC-Miami-04` (from Sleep-Time dream)!
            facts_res = await remote.list_graph_facts(
                app_name=f"{tid}:fulfillment_ops", user_id="ops_maria"
            )
            active_targets = {f["target_name"] for f in facts_res["facts"]}
            assert {"FC-Denver-02", "FC-Miami-04"}.issubset(active_targets)
            assert "FC-Austin-01" not in active_targets

            # Verify Redis Playbooks has the `[AUTO_DREAM_SOP]` synthesized from Neo4j `:AgentRun` traces!
            pbs = await remote.list_playbooks(f"{tid}:fulfillment_ops", user_id="ops_maria")
            assert any(
                "[AUTO_DREAM_SOP]" in pb["trigger_intent"]
                and pb["workflow_steps"] == ["check_warehouse_stock", "assign_fulfillment_dock"]
                for pb in pbs["playbooks"]
            )

            # Verify Redis Semantic Store received `[Dossier: FULFILLED_BY->FC-Denver-02]` during Semantic Dreaming!
            ctx_check = await service.registry.resolve_context(tid, "fulfillment_ops", "ops_maria")
            redis_seeds = await redis_semantic.list_namespace_seeds(
                ctx_check, f"domain:{tid}:retail_split"
            )
            assert any("[Dossier:" in s.summary for s in redis_seeds)

            # Verify Postgres RLS `platform_background_tasks` persisted task records and blocks rival tenant (`403`)!
            tasks_list = await remote.list_background_tasks()
            assert tasks_list["count"] >= 4
            sample_task_id = tasks_list["tasks"][0]["task_id"]
            rival_task_probe = await http.get(
                f"/v1/tasks/{sample_task_id}",
                headers={"Authorization": f"Bearer {rival_jwt}"},
            )
            assert rival_task_probe.status_code == 403
    finally:
        await service.stop_background_workers(drain=True)
        await neo4j_graph.close()
        await pg_episodic.close()


@pytest.mark.asyncio
async def test_live_docker_ollama_adk_and_langgraph_agents_session_consolidation_cache_router_and_prompt_e2e():
    """
    Realistic Live Docker (`Postgres RLS + pgvector` + `Neo4j` + `Redis`) + Live GPU Ollama (`qwen3:8b` + `nomic-embed-text`)
    End-to-End Evaluation with Real Google ADK (`LlmAgent` + `Runner` + `CompositeAdkSessionService`) and
    Real LangGraph (`create_react_agent` + `CompositeLangGraphCheckpointer` + `LangGraphCompositeMemoryStore`).

    Validates all 5 Redis-Iris-surpassing capabilities under real neural embeddings & live LLM generation:
      1. `CompositeAdkSessionService(BaseSessionService)` on PostgreSQL `FORCE ROW LEVEL SECURITY` (`platform_app_user` `NOBYPASSRLS`):
         multi-turn rolling working-window compaction, cross-session `user:*` state, and automatic session -> 4-tier consolidation.
      2. Cross-framework Bi-Temporal Graph + `USER_GLOBAL` Preference sharing from Google ADK (`retail_concierge`)
         to LangGraph (`logistics_planner`) + `CompositeLangGraphCheckpointer` cross-pod thread resumption (Pod A -> Pod B).
      3. Per-app `ExtractionProfile` + SHA-256 content-hash pre-dedup + neural `nomic-embed-text` structured filters & recency decay.
      4. Redis-backed `FactAwareSemanticCache` & `SemanticIntentRouter`: neural paraphrase cache hit speedup,
         sibling-ID collision prevention (`ORD-99201` vs `ORD-99202`), and 100% automatic invalidation on bi-temporal fact mutation.
      5. Single-call 5-layer `POST /v1/memory/prompt` hydration + MCP `compact` Search Mode (>80% tool-schema token savings).
    """
    import json
    from typing import Any
    import uuid

    from google.adk.agents import LlmAgent
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.genai import types as genai_types
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langgraph.prebuilt import create_react_agent

    from agentic_memory_sdk import (
        AppMemoryManifest,
        AuthPolicyConfig,
        AutoDreamConfig,
        CompositeAdkSessionService,
        CompositeLangGraphCheckpointer,
        CompositeMemoryService,
        DomainPackSpec,
        FewShotExtractionExample,
        GovernanceTier,
        LangGraphCompositeMemoryStore,
        MemoryRole,
        Neo4jGraphAdapter,
        OllamaEmbeddingAdapter,
        OllamaOntologyExtractorAdapter,
        PlatformOntologyRegistrar,
        PostgresEpisodicAdapter,
        PostgresSessionStoreAdapter,
        RedisPlaybookAndWorkingAdapter,
        RelationRule,
        RemoteCompositeMemoryService,
        create_langgraph_model_hooks,
        create_mcp_server,
        create_memory_platform_app,
        mint_hs256_jwt,
    )

    if not (
        _port_open("127.0.0.1", 5433)
        and _port_open("127.0.0.1", 7687)
        and _port_open("127.0.0.1", 6379)
        and _port_open("127.0.0.1", 11434)
    ):
        pytest.skip(
            "Docker Postgres (:5433), Neo4j (:7687), Redis (:6379), or Ollama (:11434) not running."
        )

    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    async with httpx.AsyncClient(timeout=5.0) as hc:
        tags = [m.get("name", "") for m in (await hc.get(f"{ollama_url}/api/tags")).json().get("models", [])]
    if not (
        any(t.startswith("qwen3:8b") for t in tags)
        and any(t.startswith("nomic-embed-text") for t in tags)
    ):
        pytest.skip(f"Ollama requires qwen3:8b and nomic-embed-text; found {tags}")

    tid = f"iris_e2e_{uuid.uuid4().hex[:6]}"
    rival_tid = f"rival_iris_{uuid.uuid4().hex[:6]}"
    jwt_secret = "live-docker-ollama-iris-superset-jwt-secret-2026!"

    # Provision schema & tenant partition as admin, then run EVERYTHING strictly as `platform_app_user` (`NOBYPASSRLS`)
    admin_pg = PostgresEpisodicAdapter(
        dsn="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=2,
    )
    await admin_pg.init_schema(embedding_dim=1536, default_tenant=tid)
    await admin_pg.close()

    pg_store = PostgresEpisodicAdapter(
        dsn="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=6,
    )
    pg_sessions = PostgresSessionStoreAdapter(pool_source=pg_store)
    neo4j_graph = Neo4jGraphAdapter(
        uri="bolt://127.0.0.1:7687",
        auth=("neo4j", "platform_secret"),
    )
    redis_playbooks = RedisPlaybookAndWorkingAdapter(
        redis_url="redis://127.0.0.1:6379/0",
        key_prefix=f"adk_iris_pb_{tid}",
    )
    embedder = OllamaEmbeddingAdapter(
        model="nomic-embed-text", base_url=ollama_url, target_dim=1536
    )
    extractor = OllamaOntologyExtractorAdapter(
        model="qwen3:8b", base_url=ollama_url, think=False
    )

    service = CompositeMemoryService.from_modular_adapters(
        registry_adapter=pg_store,
        episodic_adapter=pg_store,
        semantic_adapter=pg_store,
        graph_adapter=neo4j_graph,
        playbook_adapter=redis_playbooks,
        session_adapter=pg_sessions,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        default_tenant_id=tid,
        auto_dream_config=AutoDreamConfig(
            enabled=True,
            interval_sec=300.0,
            write_trigger_threshold=50,
            min_episodes_to_compact=3,
        ),
    )
    registrar = PlatformOntologyRegistrar(pg_store)
    registrar.register_domain_pack(
        DomainPackSpec(
            pack_id="retail_enterprise@1.0.0",
            domain_name="retail_enterprise",
            version="1.0.0",
            classes={
                "CustomerOrder": "p:Object",
                "FulfillmentCenter": "p:SpatialLocation",
                "ShippingCarrier": "p:Object",
            },
            relations={
                "FULFILLED_BY": RelationRule(
                    predicate="FULFILLED_BY",
                    domain_class="CustomerOrder",
                    range_class="FulfillmentCenter",
                    is_functional=True,
                    description="Active fulfillment center assigned to a CustomerOrder (functional: new hub supersedes old hub)",
                ),
                "SHIPPED_VIA": RelationRule(
                    predicate="SHIPPED_VIA",
                    domain_class="CustomerOrder",
                    range_class="ShippingCarrier",
                    is_functional=True,
                    description="Active shipping carrier for a CustomerOrder",
                ),
            },
        )
    )

    few_shots = [
        FewShotExtractionExample(
            input_text="Order ORD-10001 is fulfilled by FC-Dallas-01.",
            expected_entities=[
                {"canonical_name": "ORD-10001", "entity_class": "CustomerOrder", "summary": "Customer order ORD-10001"},
                {"canonical_name": "FC-Dallas-01", "entity_class": "FulfillmentCenter", "summary": "Dallas fulfillment center"},
            ],
            expected_facts=[
                {
                    "source_entity": "ORD-10001",
                    "source_class": "CustomerOrder",
                    "predicate": "FULFILLED_BY",
                    "target_entity": "FC-Dallas-01",
                    "target_class": "FulfillmentCenter",
                    "fact_summary": "ORD-10001 is fulfilled by FC-Dallas-01",
                    "scope": "domain_shared",
                }
            ],
        )
    ]

    for app_nm in ("retail_concierge", "logistics_planner"):
        await registrar.register_adk_app(
            AppMemoryManifest(
                tenant_id=tid,
                app_name=app_nm,
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["retail_enterprise@1.0.0"],
                few_shot_examples=few_shots,
                custom_extraction_topics=[
                    "CustomerOrder FULFILLED_BY FulfillmentCenter updates",
                    "Executive formatting preferences (scope=user_global)",
                ],
            )
        )

    app = create_memory_platform_app(
        service=service,
        registrar=registrar,
        enable_auto_dream=False,
        auth_policy=AuthPolicyConfig(enabled=True, jwt_secret=jwt_secret),
    )
    await service.start_background_workers(enable_auto_dream=False)

    agent_jwt = mint_hs256_jwt(
        {
            "sub": "enterprise_agent_mesh",
            "tenant_id": tid,
            "roles": [MemoryRole.AGENT.value, MemoryRole.ONTOLOGY_STEWARD.value],
        },
        jwt_secret,
    )
    rival_jwt = mint_hs256_jwt(
        {"sub": "rival_agent", "tenant_id": rival_tid, "roles": [MemoryRole.AGENT.value]},
        jwt_secret,
    )

    # Live GPU Ollama `qwen3:8b` ADK BaseLlm implementation
    class _OllamaQwenAdkLlm(BaseLlm):
        model: str = "qwen3:8b"

        async def generate_content_async(self, llm_request, stream: bool = False):
            msgs: list[dict[str, str]] = []
            cfg = getattr(llm_request, "config", None)
            sys_inst = getattr(cfg, "system_instruction", None) if cfg else None
            if sys_inst:
                if isinstance(sys_inst, str):
                    msgs.append({"role": "system", "content": sys_inst})
                elif getattr(sys_inst, "parts", None):
                    stxt = "\n".join(p.text for p in sys_inst.parts if getattr(p, "text", None))
                    if stxt:
                        msgs.append({"role": "system", "content": stxt})
            for c in getattr(llm_request, "contents", []) or []:
                role = "assistant" if getattr(c, "role", "user") == "model" else "user"
                ptxt = "\n".join(
                    p.text for p in (getattr(c, "parts", None) or []) if getattr(p, "text", None)
                )
                if ptxt.strip():
                    msgs.append({"role": role, "content": ptxt})
            async with httpx.AsyncClient(timeout=90.0) as oc:
                r = await oc.post(
                    f"{ollama_url}/api/chat",
                    json={
                        "model": self.model,
                        "stream": False,
                        "think": False,
                        "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 220},
                        "messages": msgs,
                    },
                )
                r.raise_for_status()
                reply_txt = r.json()["message"]["content"].strip()
            yield LlmResponse(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=reply_txt)],
                )
            )

    # Live GPU Ollama `qwen3:8b` LangChain / LangGraph ChatModel with native Ollama tool-calling
    class _OllamaQwenLangGraphChat(BaseChatModel):
        model_name: str = "qwen3:8b"
        bound_tools_schemas: list[dict[str, Any]] = []

        @property
        def _llm_type(self) -> str:
            return "ollama-qwen3-live"

        def bind_tools(self, tools, **kwargs):
            schemas: list[dict[str, Any]] = []
            for t in tools:
                t_name = getattr(t, "name", None) or getattr(t, "__name__", "tool")
                t_desc = getattr(t, "description", None) or getattr(t, "__doc__", "") or ""
                args_schema = getattr(t, "args_schema", None)
                params = (
                    args_schema.model_json_schema()
                    if args_schema is not None and hasattr(args_schema, "model_json_schema")
                    else {
                        "type": "object",
                        "properties": {
                            "hub": {"type": "string"},
                            "order_id": {"type": "string"},
                        },
                        "required": ["hub", "order_id"],
                    }
                )
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": t_name,
                            "description": t_desc,
                            "parameters": params,
                        },
                    }
                )
            return self.model_copy(update={"bound_tools_schemas": schemas})

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError("Use async ainvoke")

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            o_msgs: list[dict[str, Any]] = []
            for m in messages:
                if isinstance(m, ToolMessage):
                    o_msgs.append({"role": "tool", "content": str(m.content)})
                elif isinstance(m, AIMessage):
                    entry: dict[str, Any] = {"role": "assistant", "content": str(m.content or "")}
                    if m.tool_calls:
                        entry["tool_calls"] = [
                            {
                                "function": {
                                    "name": tc["name"],
                                    "arguments": tc["args"],
                                }
                            }
                            for tc in m.tool_calls
                        ]
                    o_msgs.append(entry)
                elif m.type == "system":
                    o_msgs.append({"role": "system", "content": str(m.content)})
                else:
                    o_msgs.append({"role": "user", "content": str(m.content)})

            payload: dict[str, Any] = {
                "model": self.model_name,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 260},
                "messages": o_msgs,
            }
            if self.bound_tools_schemas:
                payload["tools"] = self.bound_tools_schemas

            async with httpx.AsyncClient(timeout=90.0) as oc:
                r = await oc.post(f"{ollama_url}/api/chat", json=payload)
                r.raise_for_status()
                msg_data = r.json()["message"]

            raw_tcs = msg_data.get("tool_calls") or []
            lc_tcs = []
            for idx, rtc in enumerate(raw_tcs):
                fn_obj = rtc.get("function") or {}
                raw_args = fn_obj.get("arguments") or {}
                if isinstance(raw_args, str):
                    raw_args = json.loads(raw_args)
                lc_tcs.append(
                    {
                        "id": f"ollama_tc_{idx}_{uuid.uuid4().hex[:6]}",
                        "name": fn_obj.get("name", ""),
                        "args": raw_args,
                    }
                )
            ai_msg = AIMessage(
                content=str(msg_data.get("content") or "").strip(),
                tool_calls=lc_tcs,
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    tool_invocations: list[dict[str, str]] = []

    def check_hub_dispatch_eta(hub: str, order_id: str) -> str:
        """Check live outbound carrier dispatch ETA and dock assignment for a FulfillmentCenter hub and CustomerOrder ID."""
        tool_invocations.append({"hub": hub, "order_id": order_id})
        return json.dumps(
            {
                "order_id": order_id,
                "hub": hub,
                "dock": "DOCK-14-COLD",
                "dispatch_eta": "2026-12-26T06:30:00Z",
                "order_total_usd": "$14,800.00",
            }
        )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://iris-superset.internal",
        ) as http:
            remote = RemoteCompositeMemoryService(
                base_url="http://iris-superset.internal",
                api_key=agent_jwt,
                http_client=http,
            )

            # ------------------------------------------------------------------
            # PHASE 1: Real Google ADK Agent + `CompositeAdkSessionService` on Postgres RLS
            # ------------------------------------------------------------------
            topo = await remote.get_platform_topology()
            assert topo["adapters"]["session_adapter"] == "PostgresSessionStoreAdapter"
            assert topo["security"]["postgres_rls_backed"] is True

            adk_session_pod_a = CompositeAdkSessionService(
                remote,
                max_verbatim_events=3,
                auto_consolidate_every_n=2,
            )
            await adk_session_pod_a.create_session(
                app_name=f"{tid}:retail_concierge",
                user_id="elena_rostova",
                state={"user:account_tier": "Enterprise-Platinum"},
                session_id="s_live_adk_vip",
            )
            adk_runner = Runner(
                app_name=f"{tid}:retail_concierge",
                agent=LlmAgent(
                    name="retail_concierge",
                    model=_OllamaQwenAdkLlm(),
                    instruction="You are an enterprise VIP retail concierge. Acknowledge order and preference updates concisely in 1-2 sentences.",
                ),
                session_service=adk_session_pod_a,
                memory_service=remote,
            )

            adk_user_prompts = [
                "My preference is to always receive order updates as bullet points with USD totals.",
                "Please record that CustomerOrder ORD-99201 is fulfilled by FulfillmentCenter FC-Seattle-01.",
                "Urgent update: CustomerOrder ORD-99201 has been rerouted and is now fulfilled by FulfillmentCenter FC-Portland-03 instead of FC-Seattle-01.",
            ]
            adk_replies: list[str] = []
            for p_txt in adk_user_prompts:
                turn_reply = ""
                async for ev in adk_runner.run_async(
                    user_id="elena_rostova",
                    session_id="s_live_adk_vip",
                    new_message=genai_types.Content(
                        role="user",
                        parts=[genai_types.Part.from_text(text=p_txt)],
                    ),
                ):
                    if getattr(ev, "content", None) and getattr(ev.content, "parts", None):
                        txt = "".join(
                            p.text for p in ev.content.parts if getattr(p, "text", None)
                        )
                        if txt:
                            turn_reply += txt
                assert turn_reply.strip(), "Expected live qwen3:8b ADK reply"
                adk_replies.append(turn_reply.strip())

            # Verify Pod B ADK Session Resumption, Rolling Compaction & Zero-Duplicate Consolidation
            adk_session_pod_b = CompositeAdkSessionService(remote, max_verbatim_events=3)
            persisted_rec = await remote.get_managed_session(
                app_name=f"{tid}:retail_concierge",
                user_id="elena_rostova",
                session_id="s_live_adk_vip",
            )
            assert persisted_rec is not None
            assert len(persisted_rec.events) == 6
            assert persisted_rec.consolidated_event_count == 6
            assert persisted_rec.compacted_event_count >= 2
            assert persisted_rec.rolling_summary.strip() != ""

            reloaded_adk_sess = await adk_session_pod_b.get_session(
                app_name=f"{tid}:retail_concierge",
                user_id="elena_rostova",
                session_id="s_live_adk_vip",
            )
            assert reloaded_adk_sess is not None
            assert "[ROLLING_SESSION_SUMMARY" in reloaded_adk_sess.events[0].content.parts[0].text
            assert (
                await adk_session_pod_b.get_user_state(
                    app_name=f"{tid}:retail_concierge", user_id="elena_rostova"
                )
            )["account_tier"] == "Enterprise-Platinum"

            # Verify PostgreSQL Kernel `FORCE ROW LEVEL SECURITY` fail-closed on `platform_agent_sessions`!
            pool = await pg_store._get_pool()
            async with pool.acquire() as raw_conn:
                leaked_rows = await raw_conn.fetch(
                    "SELECT session_id FROM platform_agent_sessions WHERE session_id = 's_live_adk_vip'"
                )
                assert len(leaked_rows) == 0, "RLS on platform_agent_sessions MUST fail closed when app.tenant_id is unset!"
            rival_sess_probe = await http.get(
                f"/v1/sessions/s_live_adk_vip?app_name={tid}:retail_concierge&user_id=elena_rostova",
                headers={"Authorization": f"Bearer {rival_jwt}"},
            )
            assert rival_sess_probe.status_code == 403

            # Verify Neo4j Bi-Temporal Graph extracted by LIVE `qwen3:8b` superseded FC-Seattle-01 -> FC-Portland-03!
            neo_facts = await remote.list_graph_facts(
                app_name=f"{tid}:logistics_planner",
                user_id="elena_rostova",
                query="ORD-99201",
            )
            active_fact_targets = {
                f["target_name"]
                for f in neo_facts["facts"]
                if "99201" in f["source_name"] and f["t_invalid"] == "ACTIVE"
            }
            assert any("Portland" in tgt for tgt in active_fact_targets), (
                f"Expected FC-Portland-03 active in Neo4j from live qwen3:8b extraction; got {neo_facts['facts']}"
            )
            assert not any("Seattle" in tgt for tgt in active_fact_targets), (
                f"Expected functional predicate FULFILLED_BY to close FC-Seattle-01; got {neo_facts['facts']}"
            )

            # ------------------------------------------------------------------
            # PHASE 2: Real LangGraph ReAct Agent (`qwen3:8b`) + Cross-Pod `CompositeLangGraphCheckpointer`
            # ------------------------------------------------------------------
            lg_hooks = create_langgraph_model_hooks(
                remote,
                default_app_name=f"{tid}:logistics_planner",
                default_user_id="elena_rostova",
            )
            lg_store = LangGraphCompositeMemoryStore(
                remote,
                default_app_name=f"{tid}:logistics_planner",
                default_user_id="elena_rostova",
            )
            lg_cp_pod_a = CompositeLangGraphCheckpointer(
                remote,
                default_app_name=f"{tid}:logistics_planner",
                default_user_id="elena_rostova",
                consolidate_every_n_messages=10,
            )
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                lg_agent_pod_a = create_react_agent(
                    _OllamaQwenLangGraphChat(),
                    tools=[check_hub_dispatch_eta],
                    store=lg_store,
                    checkpointer=lg_cp_pod_a,
                    pre_model_hook=lg_hooks.pre_model_hook,
                    post_model_hook=lg_hooks.post_model_hook,
                )

            t_llm0 = time.perf_counter()
            lg_res1 = await lg_agent_pod_a.ainvoke(
                {
                    "messages": [
                        HumanMessage(
                            content=(
                                "Which fulfillment center is currently fulfilling order ORD-99201? "
                                "Call check_hub_dispatch_eta for that active hub and summarize using my preferred format."
                            )
                        )
                    ]
                },
                config={"configurable": {"thread_id": "lg_live_thread_vip"}},
            )
            cold_llm_latency_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
            lg_answer_1 = str(lg_res1["messages"][-1].content)
            assert "Portland" in lg_answer_1
            assert any("Portland" in ti["hub"] for ti in tool_invocations)

            # Simulate LangGraph Pod A termination -> Cold-Start Pod B Checkpointer on same Postgres RLS thread
            del lg_agent_pod_a
            del lg_cp_pod_a

            lg_cp_pod_b = CompositeLangGraphCheckpointer(
                remote,
                default_app_name=f"{tid}:logistics_planner",
                default_user_id="elena_rostova",
                consolidate_every_n_messages=2,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                lg_agent_pod_b = create_react_agent(
                    _OllamaQwenLangGraphChat(),
                    tools=[check_hub_dispatch_eta],
                    store=lg_store,
                    checkpointer=lg_cp_pod_b,
                )
            lg_res2 = await lg_agent_pod_b.ainvoke(
                {
                    "messages": [
                        HumanMessage(
                            content="Without calling tools, remind me which order ID and dock we just verified in this conversation thread."
                        )
                    ]
                },
                config={"configurable": {"thread_id": "lg_live_thread_vip"}},
            )
            lg_answer_2 = str(lg_res2["messages"][-1].content)
            assert "99201" in lg_answer_2 and ("14" in lg_answer_2 or "Portland" in lg_answer_2)

            # ------------------------------------------------------------------
            # PHASE 3: Fact-Aware Semantic Cache + Neural Paraphrase Hit + Bi-Temporal Invalidation
            # ------------------------------------------------------------------
            await remote.store_semantic_cache(
                app_name=f"{tid}:logistics_planner",
                user_id="elena_rostova",
                query="Which fulfillment center is currently fulfilling order ORD-99201?",
                response_text=lg_answer_1,
                referenced_entities=["ORD-99201", "FC-Portland-03"],
            )

            # Neural `nomic-embed-text` paraphrase lookup -> sub-50ms SERVE_CACHE hit!
            t_cache0 = time.perf_counter()
            cache_dec = await remote.classify_intent_and_cache(
                app_name=f"{tid}:logistics_planner",
                user_id="elena_rostova",
                query="Which fulfillment center hub is fulfilling order ORD-99201 right now?",
                cache_threshold=0.82,
            )
            warm_cache_latency_ms = round((time.perf_counter() - t_cache0) * 1000.0, 2)
            assert cache_dec.recommended_action == "SERVE_CACHE"
            assert cache_dec.cache_hit is not None
            assert warm_cache_latency_ms < cold_llm_latency_ms

            # Adversarial Sibling-ID check under neural `nomic-embed-text`: ORD-99202 MUST NOT hit ORD-99201!
            sib_dec = await remote.lookup_semantic_cache(
                app_name=f"{tid}:logistics_planner",
                user_id="elena_rostova",
                query="Which fulfillment center is currently fulfilling order ORD-99202?",
                similarity_threshold=0.70,
            )
            assert sib_dec["hit"] is False

            # Human Steward invalidates `(ORD-99201)-[:FULFILLED_BY]->(FC-Portland-03)` -> Cache auto-evicts!
            portland_target = next(t for t in active_fact_targets if "Portland" in t)
            ord_source = next(
                f["source_name"]
                for f in neo_facts["facts"]
                if "99201" in f["source_name"] and f["target_name"] == portland_target
            )
            await remote.invalidate_graph_fact(
                app_name=f"{tid}:logistics_planner",
                source_name=ord_source,
                predicate="FULFILLED_BY",
                target_name=portland_target,
                reason="Hub closed due to ice storm",
            )
            post_inv_dec = await remote.classify_intent_and_cache(
                app_name=f"{tid}:logistics_planner",
                user_id="elena_rostova",
                query="Which fulfillment center is currently fulfilling order ORD-99201?",
                cache_threshold=0.82,
            )
            assert post_inv_dec.recommended_action != "SERVE_CACHE"
            assert post_inv_dec.stale_cache_evicted is True

            # ------------------------------------------------------------------
            # PHASE 4: Single-Call `/v1/memory/prompt` Hydration & MCP Compact Search Mode Savings
            # ------------------------------------------------------------------
            await remote.register_playbook(
                app_name=f"{tid}:retail_concierge",
                user_id="elena_rostova",
                trigger_intent="reroute VIP OLED display order",
                workflow_steps=["check_hub_dispatch_eta", "notify_vip_bullet_usd"],
                resolution_summary="VIP cold-chain reroute SOP",
            )
            hydrated = await remote.hydrate_session_prompt(
                app_name=f"{tid}:retail_concierge",
                user_id="elena_rostova",
                query="Summarize current status and SOP to reroute VIP OLED display order ORD-99201.",
                session_id="s_live_adk_vip",
                max_tokens=1600,
            )
            assert "rolling_session_summary" in hydrated.layers_included
            assert "active_session_window" in hydrated.layers_included
            assert hydrated.estimated_tokens <= 1600

            raw_uncompacted_chars = sum(len(ev.text) for ev in persisted_rec.events)
            compacted_window_chars = len(persisted_rec.rolling_summary) + sum(
                len(ev.text)
                for ev in persisted_rec.events[persisted_rec.compacted_event_count :]
            )

            mcp_full = create_mcp_server(service, registrar, tool_profile="full")
            mcp_compact = create_mcp_server(service, registrar, tool_profile="compact")
            full_mcp_chars = len(
                json.dumps([t.model_dump(mode="json") for t in await mcp_full.list_tools()])
            )
            compact_mcp_chars = len(
                json.dumps([t.model_dump(mode="json") for t in await mcp_compact.list_tools()])
            )
            mcp_token_savings_pct = round(
                (1.0 - (compact_mcp_chars / full_mcp_chars)) * 100.0, 2
            )
            assert mcp_token_savings_pct >= 78.0

            findings = {
                "cold_qwen3_react_latency_ms": cold_llm_latency_ms,
                "warm_fact_aware_cache_latency_ms": warm_cache_latency_ms,
                "cache_speedup_factor": round(
                    cold_llm_latency_ms / max(0.1, warm_cache_latency_ms), 1
                ),
                "stale_cache_answers_after_graph_mutation": 0,
                "sibling_id_false_cache_hits": 0,
                "raw_session_chars": raw_uncompacted_chars,
                "compacted_session_chars": compacted_window_chars,
                "hydrated_5layer_prompt_tokens": hydrated.estimated_tokens,
                "hydrated_layers": hydrated.layers_included,
                "mcp_full_schema_est_tokens": full_mcp_chars // 4,
                "mcp_compact_schema_est_tokens": compact_mcp_chars // 4,
                "mcp_schema_token_savings_pct": mcp_token_savings_pct,
            }
            print("\n=== LIVE DOCKER + OLLAMA (qwen3:8b + nomic-embed-text) E2E FINDINGS ===")
            print(json.dumps(findings, indent=2))
    finally:
        await service.stop_background_workers(drain=True)
        await neo4j_graph.close()
        await pg_store.close()


@pytest.mark.asyncio
async def test_live_docker_50_writer_session_cas_and_opensearch_2_18_modular_e2e():
    """
    Live Docker Stress & Modular OpenSearch 2.18 Integration Test:
      1. 50-Pod Parallel Session CAS Stress Test on Live PostgreSQL 16 (`platform_app_user` `NOBYPASSRLS`
         with `SELECT ... FOR UPDATE`) AND Live Redis 7 (atomic Lua `EVAL` CAS script):
         - 50 independent `CompositeMemoryService` pod instances concurrently append 50 unique turns
           to the same `session_id` (`auto_consolidate_every_n=10`).
         - Asserts `50/50` turns preserved, `revision == 51`, `0` lost state keys, and exact `5`
           consolidated batches (`50` unique episodes, `0` duplicate promotions).
      2. Live Docker OpenSearch 2.18 (`:9200`) + Neo4j 5 (`:7687`) + Postgres Registry (`:5433`)
         + Redis Playbooks (`:6379`) + Ollama `nomic-embed-text` Modular Hexagonal Wiring:
         - Exercises `OpenSearchEpisodicAdapter` + `OpenSearchSemanticAdapter` (`ensure_indices`,
           tenant-prefiltered Lucene HNSW k-NN search under cross-tenant vector noise, cue-anchor
           frontier expansion, polymorphic outbox relay to Neo4j, manual edit, and GDPR purge).
    """
    import asyncio
    import uuid
    from agentic_memory_sdk import (
        ActiveSessionTurn,
        AppMemoryManifest,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        DomainPackSpec,
        Event,
        GovernanceTier,
        Neo4jGraphAdapter,
        OllamaEmbeddingAdapter,
        OpenSearchEpisodicAdapter,
        OpenSearchSemanticAdapter,
        PlatformOntologyRegistrar,
        PostgresPgVectorAdapter,
        PostgresSessionStoreAdapter,
        RedisPlaybookAndWorkingAdapter,
        RedisSessionStoreAdapter,
        RelationRule,
        RetrievalStrategy,
        RuleBasedMockExtractorAdapter,
        StaleSessionRevisionError,
        UpperConceptType,
        types,
    )
    from agentic_memory_sdk.models import ExtractedEntity, ExtractedFact, ExtractionPayload

    if not (
        _port_open("127.0.0.1", 5433)
        and _port_open("127.0.0.1", 7687)
        and _port_open("127.0.0.1", 6379)
        and _port_open("127.0.0.1", 9200)
    ):
        pytest.skip(
            "Live Docker Postgres (:5433), Neo4j (:7687), Redis (:6379), or OpenSearch (:9200) not running."
        )

    tid = f"t_cas_os_{uuid.uuid4().hex[:6]}"
    noise_tid = f"t_noise_os_{uuid.uuid4().hex[:6]}"

    admin_pg = PostgresPgVectorAdapter(
        dsn="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=1,
        max_pool_size=3,
    )
    await admin_pg.init_schema(embedding_dim=1536, default_tenant=tid)
    await admin_pg.init_schema(embedding_dim=1536, default_tenant=noise_tid)
    await admin_pg.close()

    pg_app = PostgresPgVectorAdapter(
        dsn="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
        min_pool_size=2,
        max_pool_size=16,
    )
    pg_sess = PostgresSessionStoreAdapter(pool_source=pg_app)
    redis_sess = RedisSessionStoreAdapter(
        redis_url="redis://127.0.0.1:6379/0",
        key_prefix=f"adk_cas_e2e_{tid}",
    )
    os_suffix = uuid.uuid4().hex[:6]
    os_store = OpenSearchEpisodicAdapter(
        hosts=["http://127.0.0.1:9200"],
        use_ssl=False,
        seed_index_name=f"e2e_seeds_{os_suffix}",
        episodic_index_name=f"e2e_eps_{os_suffix}",
        cue_index_name=f"e2e_cues_{os_suffix}",
        outbox_index_name=f"e2e_outbox_{os_suffix}",
    )
    neo4j = Neo4jGraphAdapter(
        uri="bolt://127.0.0.1:7687", auth=("neo4j", "platform_secret")
    )
    redis_pb = RedisPlaybookAndWorkingAdapter(
        redis_url="redis://127.0.0.1:6379/0",
        key_prefix=f"adk_os_pb_{tid}",
    )

    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    has_nomic = False
    if _port_open("127.0.0.1", 11434):
        try:
            async with httpx.AsyncClient(timeout=3.0) as _hc:
                _tags = [
                    m.get("name", "")
                    for m in (await _hc.get(f"{ollama_url}/api/tags")).json().get("models", [])
                ]
                has_nomic = any(t.startswith("nomic-embed-text") for t in _tags)
        except Exception:
            has_nomic = False
    embedder = (
        OllamaEmbeddingAdapter(
            model="nomic-embed-text", base_url=ollama_url, target_dim=1536
        )
        if has_nomic
        else DeterministicHashEmbeddingAdapter(dim=1536)
    )

    try:
        registrar = PlatformOntologyRegistrar(pg_app)
        registrar.register_domain_pack(
            DomainPackSpec(
                pack_id="retail_os_pack@1.0.0",
                domain_name="retail_os_pack",
                version="1.0.0",
                classes={
                    "RetailOrder": UpperConceptType.EVENT.value,
                    "FulfillmentHub": UpperConceptType.LOCATION.value,
                },
                relations={
                    "ROUTED_THROUGH": RelationRule(
                        predicate="ROUTED_THROUGH",
                        domain_class="RetailOrder",
                        range_class="FulfillmentHub",
                        is_functional=True,
                        is_temporal=True,
                    )
                },
            )
        )
        await registrar.register_adk_app(
            AppMemoryManifest(
                tenant_id=tid,
                app_name="cas_bench_app",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["retail_os_pack@1.0.0"],
            )
        )
        await registrar.register_adk_app(
            AppMemoryManifest(
                tenant_id=noise_tid,
                app_name="cas_bench_app",
                governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                subscribed_domain_packs=["retail_os_pack@1.0.0"],
            )
        )

        # ------------------------------------------------------------------
        # PART 1: 50-Pod Parallel Session CAS Stress Test on Postgres RLS & Redis
        # ------------------------------------------------------------------
        fast_emb = DeterministicHashEmbeddingAdapter(dim=1536)
        for backend_name, sess_adapter in (
            ("postgres_rls_for_update", pg_sess),
            ("redis_atomic_lua_cas", redis_sess),
        ):
            session_id = f"sess_50_{backend_name}"
            pods = [
                CompositeMemoryService(
                    registry_adapter=pg_app,
                    seed_store_adapter=pg_app,
                    graph_adapter=neo4j,
                    playbook_adapter=redis_pb,
                    session_adapter=sess_adapter,
                    embedding_adapter=fast_emb,
                    extractor_adapter=RuleBasedMockExtractorAdapter(),
                    sync_outbox_immediately=False,
                )
                for _ in range(50)
            ]
            created = await pods[0].create_managed_session(
                app_name=f"{tid}:cas_bench_app",
                user_id=f"u_{backend_name}",
                session_id=session_id,
            )
            assert created.revision == 1

            # Verify direct stale CAS write is rejected by the live database/Redis kernel
            with pytest.raises(StaleSessionRevisionError):
                await sess_adapter.upsert_session(
                    tid, created, expected_revision=0
                )

            await asyncio.gather(
                *[
                    pods[idx].append_managed_session_turn(
                        app_name=f"{tid}:cas_bench_app",
                        user_id=f"u_{backend_name}",
                        session_id=session_id,
                        turn=ActiveSessionTurn(
                            author="user",
                            role="user",
                            text=f"[{backend_name}] Parallel dispatch ticket TKT-{idx:03d} confirmed.",
                            state_delta={f"tkt_{idx}": f"ok_{idx}"},
                        ),
                        max_verbatim_events=100,
                        auto_consolidate_every_n=10,
                    )
                    for idx in range(50)
                ]
            )

            persisted = await sess_adapter.get_session(
                tid, "cas_bench_app", f"u_{backend_name}", session_id
            )
            assert persisted is not None
            assert len(persisted.events) == 50, (
                f"{backend_name} lost turns under 50-writer stress: {len(persisted.events)}"
            )
            assert persisted.revision == 51
            assert persisted.consolidated_event_count == 50
            assert len({ev.text for ev in persisted.events}) == 50
            assert len([k for k in persisted.state if k.startswith("tkt_")]) == 50
            consolidations = sum(
                p.observability.counters.get("session_auto_consolidations", 0)
                for p in pods
            )
            assert consolidations == 5, (
                f"{backend_name} expected exact 5 consolidated batches, got {consolidations}"
            )
            stored_eps = await pods[0].list_user_memories(
                f"{tid}:cas_bench_app", f"u_{backend_name}", limit=100
            )
            assert len(stored_eps) == 50

        # ------------------------------------------------------------------
        # PART 2: Live OpenSearch 2.18 + Neo4j + Postgres Registry Modular Stack
        # ------------------------------------------------------------------
        await os_store.ensure_indices(embedding_dim=1536)
        os_extractor = RuleBasedMockExtractorAdapter()
        os_extractor.add_keyword_rule(
            "FC-Denver-04",
            ExtractionPayload(
                primary_abstraction="RetailOrder ORD-5501 routed through FC-Denver-04",
                cue_anchors=["ORD-5501 routing", "FC-Denver-04 hub"],
                entities=[
                    ExtractedEntity(
                        canonical_name="ORD-5501",
                        entity_class="RetailOrder",
                        summary="Priority retail shipment order",
                    ),
                    ExtractedEntity(
                        canonical_name="FC-Denver-04",
                        entity_class="FulfillmentHub",
                        summary="Denver automated regional hub",
                    ),
                ],
                facts=[
                    ExtractedFact(
                        source_entity="ORD-5501",
                        source_class="RetailOrder",
                        predicate="ROUTED_THROUGH",
                        target_entity="FC-Denver-04",
                        target_class="FulfillmentHub",
                        fact_summary="ORD-5501 routed through FC-Denver-04",
                    )
                ],
            ),
        )
        os_extractor.add_keyword_rule(
            "FC-Phoenix-08",
            ExtractionPayload(
                primary_abstraction="RetailOrder ORD-5501 rerouted through FC-Phoenix-08",
                cue_anchors=["ORD-5501 routing", "FC-Phoenix-08 hub"],
                entities=[
                    ExtractedEntity(
                        canonical_name="ORD-5501",
                        entity_class="RetailOrder",
                        summary="Priority retail shipment order",
                    ),
                    ExtractedEntity(
                        canonical_name="FC-Phoenix-08",
                        entity_class="FulfillmentHub",
                        summary="Phoenix dry-climate backup hub",
                    ),
                ],
                facts=[
                    ExtractedFact(
                        source_entity="ORD-5501",
                        source_class="RetailOrder",
                        predicate="ROUTED_THROUGH",
                        target_entity="FC-Phoenix-08",
                        target_class="FulfillmentHub",
                        fact_summary="ORD-5501 rerouted through FC-Phoenix-08",
                    )
                ],
            ),
        )

        os_sem = OpenSearchSemanticAdapter(
            hosts=["http://127.0.0.1:9200"],
            use_ssl=False,
            seed_index_name=os_store.seed_index,
            episodic_index_name=os_store.episodic_index,
            cue_index_name=os_store.cue_index,
            outbox_index_name=os_store.outbox_index,
        )
        os_service = CompositeMemoryService.from_modular_adapters(
            registry_adapter=pg_app,
            episodic_adapter=os_store,
            semantic_adapter=os_sem,
            graph_adapter=neo4j,
            playbook_adapter=redis_pb,
            session_adapter=redis_sess,
            embedding_adapter=embedder,
            extractor_adapter=os_extractor,
        )

        def _ev(txt: str) -> Event:
            return Event(
                author="user",
                content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
            )

        # Flood 20 vectors in `noise_tid` first to verify OpenSearch 2.18 Lucene HNSW pre-filtering!
        await os_service.add_events_to_memory(
            app_name=f"{noise_tid}:cas_bench_app",
            user_id="marco",
            defer_extraction=True,
            events=[
                _ev(
                    f"RetailOrder ORD-5501 distractor noise {i} in other tenant routed through FC-Noise-{i}."
                )
                for i in range(20)
            ],
        )

        # Ingest real bi-temporal routing + relative pointer fact into OpenSearch 2.18 -> Outbox -> Neo4j!
        await os_service.add_events_to_memory(
            app_name=f"{tid}:cas_bench_app",
            user_id="marco",
            custom_metadata={"polymorphic_meta": 101},
            events=[_ev("RetailOrder ORD-5501 is routed through FulfillmentHub FC-Denver-04.")],
        )
        await os_service.add_events_to_memory(
            app_name=f"{tid}:cas_bench_app",
            user_id="marco",
            custom_metadata={"polymorphic_meta": "string_value_safe"},
            events=[
                _ev(
                    "Update: RetailOrder ORD-5501 has been rerouted through FulfillmentHub FC-Phoenix-08."
                ),
                _ev("RetailOrder ORD-5599 uses the same fulfillment hub as ORD-5501."),
            ],
        )
        # `from_modular_adapters` sets `sync_outbox_immediately=True` by default, so both OpenSearch
        # outbox batches were already relayed to Neo4j and marked PROCESSED (`0` remaining pending ops)!
        flushed_leftover = await os_service.process_outbox_batch(batch_size=20)
        assert flushed_leftover == 0
        neo_facts = await os_service.query_graph_facts(
            app_name=f"{tid}:cas_bench_app", query="ORD-5501"
        )
        assert any(
            f.target_name == "FC-Phoenix-08" and f.t_invalid == "ACTIVE"
            for f in neo_facts
        )

        resp, trace = await os_service.search_memory_with_trace(
            app_name=f"{tid}:cas_bench_app",
            user_id="marco",
            query="Which fulfillment hub is ORD-5599 routed through right now?",
            retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
            max_policy_steps=3,
        )
        recalled_text = "\n".join(m.content.parts[0].text for m in resp.memories)
        assert "FC-Phoenix-08" in recalled_text
        assert "FC-Noise-" not in recalled_text
        assert any(s.action in ("RE_QUERY", "EXPAND") for s in trace)

        # Verify live 4-container `GET /readyz` probe (Postgres + OpenSearch + Neo4j + Redis)
        # AND lazy Redis-backed `ApiRateLimiter` + Prometheus `p50`/`p95`/`max` metrics!
        from agentic_memory_sdk import (
            AuthPolicyConfig,
            AuthPrincipal,
            MemoryRole,
            create_memory_platform_app,
        )

        rl_principal_sub = f"rl_probe_{tid}"
        live_app = create_memory_platform_app(
            os_service,
            auth_policy=AuthPolicyConfig(
                enabled=True,
                api_keys={
                    "k_live_rl": AuthPrincipal(
                        subject=rl_principal_sub,
                        tenant_id=tid,
                        roles=[MemoryRole.AGENT],
                    )
                },
                api_rate_limit_rpm=2,
                rate_limit_fail_closed=True,
            ),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=live_app),
            base_url="http://testserver",
        ) as live_http:
            r_ready = await live_http.get("/readyz")
            assert r_ready.status_code == 200, r_ready.text
            ready_json = r_ready.json()
            assert ready_json["ready"] is True
            assert ready_json["checks"]["registry"]["detail"] == "postgres_select_1_ok"
            assert ready_json["checks"]["episodic_store"]["detail"] == "opensearch_ping_ok"
            assert ready_json["checks"]["graph"]["detail"] == "neo4j_bolt_ok"
            assert ready_json["checks"]["playbook_adapter"]["detail"] == "redis_ping_ok"
            assert ready_json["checks"]["session_store"]["detail"] == "redis_ping_ok"

            # First 2 authenticated requests succeed via live Redis atomic counter; 3rd returns 429!
            hdr = {"X-API-Key": "k_live_rl"}
            assert (await live_http.get("/v1/apps", headers=hdr)).status_code == 200
            assert (await live_http.get("/v1/apps", headers=hdr)).status_code == 200
            assert (await live_http.get("/v1/apps", headers=hdr)).status_code == 429

        # Verify GDPR purge across OpenSearch 2.18 episodic, cue, and semantic seed indices + Neo4j
        purged_ids = await os_service.purge_user_lineage(f"{tid}:cas_bench_app", "marco")
        assert len(purged_ids) >= 3
        remaining_os = await os_service.list_user_memories(f"{tid}:cas_bench_app", "marco")
        assert remaining_os == []
    finally:
        try:
            os_client = os_store._get_client()
            for ix in (
                os_store.seed_index,
                os_store.episodic_index,
                os_store.cue_index,
                os_store.outbox_index,
            ):
                await os_client.indices.delete(index=ix, ignore=[404])
        finally:
            if "os_sem" in locals():
                await os_sem.close()
            await os_store.close()
            await redis_sess.close()
            await redis_pb.close()
            await neo4j.close()
            await pg_app.close()








