from __future__ import annotations


import pytest

from agentic_memory_sdk import (
    AppMemoryManifest,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    ExtractedEntity,
    ExtractedFact,
    ExtractionPayload,
    GovernanceTier,
    InMemoryUnifiedAdapter,
    PlatformOntologyRegistrar,
    RuleBasedMockExtractorAdapter,
)
from agentic_memory_sdk.service import Event, types


def _make_event(text: str, author: str = "user") -> Event:
    return Event(
        author=author,
        content=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
    )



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
                src = body["script"].get("source", "")
                params = body["script"].get("params", {})
                worker = params.get("worker")
                if rec.get("locked_by") is not None and worker is not None and rec.get("locked_by") != worker:
                    return
                if "ctx._source.status = 'PROCESSED'" in src:
                    rec["status"] = "PROCESSED"
                    rec["locked_until"] = None
                    rec["locked_by"] = None
                    rec["next_retry_at"] = None
                    rec["processed_at"] = params.get("now")
                else:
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

            from google.adk.apps import App as AdkApp

            adk_plugin = CompositeMemoryAdkPlugin(
                remote,
                default_app_name="t_mod:retail_concierge",
                background_commit=True,
            )
            session_svc = InMemorySessionService()
            await session_svc.create_session(
                app_name="retail_concierge", user_id="buyer_leo", session_id="adk_s1"
            )
            adk_agent = LlmAgent(
                name="retail_concierge",
                model=_ScriptedAdkLlm(),
                tools=[lookup_order_hub, lock_carrier_slot],
            )
            runner = Runner(
                app=AdkApp(
                    name="retail_concierge",
                    root_agent=adk_agent,
                    plugins=[adk_plugin],
                ),
                session_service=session_svc,
                memory_service=remote,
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
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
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


@pytest.mark.asyncio
async def test_tracked_sql_migrations_ordering_idempotency_and_checksum_tamper_guard(tmp_path):
    """
    Adversarial regression test verifying tracked, checksum-verified PostgreSQL SQL migrations:
      1. `PostgresPgVectorAdapter.discover_migrations` discovers bundled `001` and `002` migrations
         in strict numeric order (`platform_agent_sessions`, `platform_background_tasks` FORCE RLS).
      2. `run_migrations` records SHA-256 checksums inside `platform_schema_migrations`, skips
         already-applied migrations idempotently, and `get_migration_status` reports applied vs. pending.
      3. Adversarial guarantee: modifying an already-applied migration's SQL bytes raises a loud
         `RuntimeError` (`checksum mismatch`) instead of silently proceeding!
      4. `CompositeAdkSessionService(..., default_tenant_id=...)` qualifies bare ADK 2.x `App.name`
         identifiers cleanly for multi-tenant isolation while returning bare `session.app_name`.
    """
    from contextlib import asynccontextmanager

    from agentic_memory_sdk import (
        CompositeAdkSessionService,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        InMemoryUnifiedAdapter,
        PostgresPgVectorAdapter,
        RuleBasedMockExtractorAdapter,
    )

    # 1. Verify bundled wheel migrations (`001`..`006`) exist and are ordered
    bundled = PostgresPgVectorAdapter.discover_migrations()
    assert [v for v, _fn, _sql in bundled] == ["001", "002", "003", "004", "005", "006"]
    assert "FORCE ROW LEVEL SECURITY" in bundled[1][2]
    assert "SET search_path = public, pg_temp" in bundled[2][2]
    assert "platform_ontology_audit_log" in bundled[3][2]
    assert "idx_episodic_act_r_lifecycle" in bundled[4][2]

    # 2. Fake asyncpg pool testing ordered execution, case-insensitive VECTOR(1536), idempotency, status, and tamper failure
    mig_dir = tmp_path / "migs"
    mig_dir.mkdir()
    (mig_dir / "001_init.sql").write_text("CREATE TABLE t_a (v VECTOR(1536));", encoding="utf-8")
    (mig_dir / "002_add_sessions.sql").write_text("CREATE TABLE t_b (id TEXT PRIMARY KEY);", encoding="utf-8")

    ledger: dict[str, dict[str, object]] = {}
    executed_sql: list[str] = []

    class _FakeMigrationConn:
        @asynccontextmanager
        async def transaction(self):
            yield

        async def execute(self, sql: str, *args):
            if "INSERT INTO platform_schema_migrations" in sql:
                ver, fname, csum, dim = args
                ledger[str(ver)] = {
                    "version": str(ver),
                    "filename": str(fname),
                    "checksum_sha256": str(csum),
                    "embedding_dim": int(dim),
                    "applied_at": "2026-12-27T00:00:00+00:00",
                }
            elif not any(
                marker in sql
                for marker in (
                    "CREATE TABLE IF NOT EXISTS platform_schema_migrations",
                    "pg_advisory_lock",
                    "pg_advisory_unlock",
                    "SELECT set_config(",
                    "REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON platform_schema_migrations",
                )
            ):
                executed_sql.append(sql.strip())

        async def fetch(self, sql: str, *_args):
            if "FROM platform_schema_migrations" in sql:
                return [ledger[k] for k in sorted(ledger.keys())]
            return []

        async def fetchval(self, sql: str, *_args):
            if "to_regclass" in sql:
                return bool(ledger)
            return None

    class _FakeMigrationPool:
        @asynccontextmanager
        async def acquire(self):
            yield _FakeMigrationConn()

    pg = PostgresPgVectorAdapter(dsn="postgresql://localhost:5432/fake")
    pg._pool = _FakeMigrationPool()

    st_before = await pg.get_migration_status(embedding_dim=768, migrations_dir=mig_dir)
    assert [s["status"] for s in st_before] == ["pending", "pending"]

    rep1 = await pg.run_migrations(embedding_dim=768, migrations_dir=mig_dir)
    assert [r["status"] for r in rep1] == ["applied", "applied"]
    assert "vector(768)" in executed_sql[0]
    assert len(executed_sql) == 2

    # Second run is 100% idempotent (0 SQL statements re-executed)
    rep2 = await pg.run_migrations(embedding_dim=768, migrations_dir=mig_dir)
    assert [r["status"] for r in rep2] == ["already_applied", "already_applied"]
    assert len(executed_sql) == 2

    st_after = await pg.get_migration_status(embedding_dim=768, migrations_dir=mig_dir)
    assert [s["status"] for s in st_after] == ["applied", "applied"]

    # 3. Adversarial tamper check: altering `001_init.sql` MUST fail loudly!
    (mig_dir / "001_init.sql").write_text("DROP TABLE t_a; -- tampered!", encoding="utf-8")
    st_tampered = await pg.get_migration_status(embedding_dim=768, migrations_dir=mig_dir)
    assert st_tampered[0]["status"] == "checksum_mismatch"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        await pg.run_migrations(embedding_dim=768, migrations_dir=mig_dir)

    # 4. Verify `CompositeAdkSessionService(default_tenant_id=...)` multi-tenant ADK 2.x App.name scoping
    mem_store = InMemoryUnifiedAdapter()
    svc = CompositeMemoryService(
        registry_adapter=mem_store,
        seed_store_adapter=mem_store,
        graph_adapter=mem_store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    sess_t1 = CompositeAdkSessionService(svc, default_tenant_id="tenant_alpha")
    sess_t2 = CompositeAdkSessionService(svc, default_tenant_id="tenant_beta")
    created_alpha = await sess_t1.create_session(
        app_name="concierge_bot", user_id="u1", session_id="shared_sid"
    )
    assert created_alpha.app_name == "concierge_bot"
    # Tenant Beta MUST NOT see Tenant Alpha's session under the same bare `App.name`!
    assert (
        await sess_t2.get_session(
            app_name="concierge_bot", user_id="u1", session_id="shared_sid"
        )
        is None
    )
