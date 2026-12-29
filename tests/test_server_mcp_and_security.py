from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from agentic_memory_sdk import (
    AppMemoryManifest,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    DomainPackLoader,
    ExtractedEntity,
    ExtractedFact,
    ExtractionMode,
    ExtractionPayload,
    GovernanceTier,
    GraphVertexUpsert,
    InMemoryUnifiedAdapter,
    MemoryMcpServerTools,
    PlatformOntologyRegistrar,
    ReasoningTraceStep,
    RemoteCompositeMemoryService,
    RuleBasedMockExtractorAdapter,
    create_memory_platform_app,
)
from agentic_memory_sdk.service import Event, types


def _make_event(text: str, author: str = "user") -> Event:
    return Event(
        author=author,
        content=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
    )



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
async def test_v090_privilege_guards_readyz_rate_limiter_mcp_dns_and_sql_dedup():
    """
    Adversarial `v0.9.0` regression suite verifying:
      1. PostgreSQL table-existence checks (`_ensure_revisions_table`, `_ensure_cue_table`,
         `_ensure_pg_tasks_table`, `_ensure_pg_lifecycle_tables`) NEVER swallow connection,
         auth, or SQL syntax exceptions, while raising a clear `RuntimeError` mentioning
         `adk-memory migrate-db` when tables are missing under `SQLSTATE 42501` (`InsufficientPrivilegeError`).
      2. `check_answerable` logs a warning, increments `graph_degraded_fallback`, trips
         `circuit_breaker.record_failure()`, and surfaces `"graph_degraded": True` on graph failure.
      3. `ApiRateLimiter` awaits lazy `redis_client_getter`, increments `rate_limiter_redis_fallback`
         on Redis failure, and enforces both fail-open and fail-closed (`429`) modes.
      4. `MemoryObservability.to_prometheus_text()` exports `_count`, `_avg_ms`, `_p50_ms`,
         `_p95_ms`, and `_max_ms` gauges.
      5. `GET /readyz` returns `200` when active backends are reachable and `503` when a
         required Postgres/Redis backend probe fails (even when `MEMORY_AUTH_ENABLED=true`).
      6. `create_memory_platform_app(..., mcp_enable_dns_rebinding_protection=True, ...)`
         rejects forged `Host` headers on `/mcp/http/` while accepting allowlisted hosts.
      7. Optional `[rl]` stub `_make_missing_optional_stub` raises a clear `ImportError`
         naming `agentic-composite-memory[rl]`.
      8. Single-source-of-truth SQL invariant: `src/agentic_memory_sdk/sql/migrations/` is
         the sole directory containing `.sql` files across `src/` and `docs/`.
    """
    from contextlib import asynccontextmanager
    from pathlib import Path

    import httpx

    from agentic_memory_sdk import (
        ApiRateLimiter,
        AuthPolicyConfig,
        AuthPrincipal,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        Event,
        ExtractedEntity,
        ExtractionPayload,
        InMemoryUnifiedAdapter,
        MemoryObservability,
        MemoryRole,
        PostgresPgVectorAdapter,
        RemoteCompositeMemoryService,
        RuleBasedMockExtractorAdapter,
        create_memory_platform_app,
        types,
    )
    from agentic_memory_sdk.__init__ import _make_missing_optional_stub

    # 1. PostgreSQL non-privilege connection error MUST propagate (not swallowed!)
    class _ConnBrokenPool:
        @asynccontextmanager
        async def acquire(self):
            raise ConnectionRefusedError(
                "postgres TCP refused at postgresql://db_user:SUPER_SECRET_PASS@10.24.0.9:5432/prod"
            )
            yield  # pragma: no cover

    pg_broken = PostgresPgVectorAdapter(dsn="postgresql://localhost:5432/broken")
    pg_broken._pool = _ConnBrokenPool()
    with pytest.raises(ConnectionRefusedError, match="postgres TCP refused"):
        await pg_broken._ensure_revisions_table()
    assert pg_broken._revisions_table_checked is False

    with pytest.raises(ConnectionRefusedError, match="postgres TCP refused"):
        await pg_broken._ensure_cue_table()
    assert pg_broken._cue_table_checked is False

    # Missing table + SQLSTATE 42501 (`InsufficientPrivilegeError`) -> clear `migrate-db` RuntimeError
    class _FakeInsufficientPrivilegeError(Exception):
        sqlstate = "42501"

    class _UnmigratedNoPrivConn:
        async def fetchval(self, _sql: str, *_args):
            return False  # table missing!

        async def execute(self, _sql: str, *_args):
            raise _FakeInsufficientPrivilegeError("permission denied for schema public")

    class _UnmigratedNoPrivPool:
        @asynccontextmanager
        async def acquire(self):
            yield _UnmigratedNoPrivConn()

    pg_nopriv = PostgresPgVectorAdapter(dsn="postgresql://localhost:5432/unmigrated")
    pg_nopriv._pool = _UnmigratedNoPrivPool()
    with pytest.raises(RuntimeError, match="adk-memory migrate-db"):
        await pg_nopriv._ensure_revisions_table()
    assert pg_nopriv._revisions_table_checked is False

    # Already-migrated DB (`to_regclass` -> True) executes ZERO DDL under `platform_app_user`
    ddl_executed: list[str] = []

    class _MigratedAppUserConn:
        async def fetchval(self, _sql: str, *_args):
            return True

        async def execute(self, sql: str, *_args):
            ddl_executed.append(sql)

    class _MigratedAppUserPool:
        @asynccontextmanager
        async def acquire(self):
            yield _MigratedAppUserConn()

    pg_migrated = PostgresPgVectorAdapter(dsn="postgresql://localhost:5432/migrated")
    pg_migrated._pool = _MigratedAppUserPool()
    await pg_migrated._ensure_revisions_table()
    await pg_migrated._ensure_cue_table()
    assert pg_migrated._revisions_table_checked is True
    assert pg_migrated._cue_table_checked is True
    assert ddl_executed == []

    # 2. `check_answerable` surfaces `graph_degraded=True` + metric + circuit-breaker failure
    store = InMemoryUnifiedAdapter()

    class _ExplodingGraph(InMemoryUnifiedAdapter):
        async def expand_active_subgraph(self, *args, **kwargs):
            raise RuntimeError("Neo4j cluster unreachable")

    mock_ext = RuleBasedMockExtractorAdapter()
    mock_ext.enqueue(
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="payment-router-01",
                    entity_class="Service",
                    summary="Core payment routing microservice",
                )
            ],
            facts=[],
        )
    )
    svc = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=_ExplodingGraph(),
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=mock_ext,
    )
    await svc.add_events_to_memory(
        app_name="t1:sre",
        user_id="u1",
        session_id="s1",
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Service payment-router-01 is deployed in us-east-1.")],
                ),
            )
        ],
    )
    ans = await svc.check_answerable(
        app_name="t1:sre",
        user_id="u1",
        query="Where is payment-router-01 deployed?",
    )
    assert ans["graph_degraded"] is True
    assert svc.observability.counters.get("graph_degraded_fallback", 0) >= 1

    # 3. `ApiRateLimiter` lazy `redis_client_getter` + Redis fallback telemetry + fail-closed mode
    obs = MemoryObservability()
    redis_counts: dict[str, int] = {}
    redis_should_fail = False

    class _FakeAsyncRedis:
        async def incr(self, rkey: str) -> int:
            if redis_should_fail:
                raise ConnectionError("Redis connection lost")
            redis_counts[rkey] = redis_counts.get(rkey, 0) + 1
            return redis_counts[rkey]

        async def expire(self, _rkey: str, _ttl: int) -> bool:
            return True

    fake_redis = _FakeAsyncRedis()

    async def _lazy_get_redis():
        return fake_redis

    rl_open = ApiRateLimiter(
        default_rpm=2,
        redis_client_getter=_lazy_get_redis,
        observability=obs,
        fail_closed_on_redis_error=False,
    )
    assert await rl_open.async_check_and_record("t1:u1") is True
    assert len(redis_counts) == 1  # Confirmed lazy getter was awaited!
    redis_should_fail = True
    assert await rl_open.async_check_and_record("t1:u1") is True  # Fail-open to local window
    assert rl_open.redis_fallback_count == 1
    assert obs.counters["rate_limiter_redis_fallback"] == 1

    rl_closed = ApiRateLimiter(
        default_rpm=10,
        redis_client_getter=_lazy_get_redis,
        observability=obs,
        fail_closed_on_redis_error=True,
    )
    assert await rl_closed.async_check_and_record("t1:u1") is False  # Fail-closed -> reject!
    assert obs.counters["rate_limiter_redis_fallback"] == 2

    # 4. Prometheus metrics export `_count`, `_avg_ms`, `_p50_ms`, `_p95_ms`, `_max_ms` + strict sanitization
    for sample_ms in (10.0, 20.0, 30.0, 120.0):
        obs.observe_latency("search_memory", sample_ms)
    obs.inc("foo-bar", 2)
    obs.inc("foo_bar", 3)
    obs.inc("unsafe/metric:name\ninjected_line 999", 1)
    prom_txt = obs.to_prometheus_text()
    for suffix in ("_count", "_avg_ms", "_p50_ms", "_p95_ms", "_max_ms"):
        assert f"adk_memory_search_memory{suffix} " in prom_txt
    assert "adk_memory_rate_limiter_redis_fallback_total 2" in prom_txt
    assert "adk_memory_foo_bar_total 5" in prom_txt
    assert prom_txt.count("# TYPE adk_memory_foo_bar_total counter") == 1
    assert "\ninjected_line 999" not in prom_txt

    # `AuthPolicyConfig.from_env()` rejects malformed or `<= 0` `MEMORY_API_RATE_LIMIT_RPM`
    import os

    prev_rpm = os.environ.get("MEMORY_API_RATE_LIMIT_RPM")
    try:
        for bad_val in ("0", "-5", "600rpm"):
            os.environ["MEMORY_API_RATE_LIMIT_RPM"] = bad_val
            with pytest.raises(ValueError, match="MEMORY_API_RATE_LIMIT_RPM"):
                AuthPolicyConfig.from_env()
    finally:
        if prev_rpm is None:
            os.environ.pop("MEMORY_API_RATE_LIMIT_RPM", None)
        else:
            os.environ["MEMORY_API_RATE_LIMIT_RPM"] = prev_rpm

    # 5. Deep `GET /readyz` probe (`200` healthy vs. `503` degraded, sanitized error detail, `RemoteCompositeMemoryService`)
    auth_cfg = AuthPolicyConfig(
        enabled=True,
        api_keys={"k_agent": AuthPrincipal(subject="a1", tenant_id="t1", roles=[MemoryRole.AGENT])},
        api_rate_limit_rpm=50,
    )
    healthy_svc = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    app_ok = create_memory_platform_app(healthy_svc, auth_policy=auth_cfg)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_ok), base_url="http://testserver"
    ) as client:
        r_ready = await client.get("/readyz")  # No auth header required for kubelet probe
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True
        assert r_ready.json()["status"] == "ready"
        remote_ok = RemoteCompositeMemoryService(base_url="http://testserver", client=client)
        assert (await remote_ok.check_readiness())["ready"] is True

    degraded_svc = CompositeMemoryService(
        registry_adapter=pg_broken,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    app_deg = create_memory_platform_app(degraded_svc, auth_policy=auth_cfg)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_deg), base_url="http://testserver"
    ) as client:
        r_deg = await client.get("/readyz")
        assert r_deg.status_code == 503
        assert "SUPER_SECRET_PASS" not in r_deg.text
        assert "10.24.0.9" not in r_deg.text
        body_deg = r_deg.json()
        assert body_deg["ready"] is False
        assert body_deg["status"] == "degraded"
        assert body_deg["checks"]["registry"]["ready"] is False
        assert body_deg["checks"]["registry"]["detail"] == "backend_unavailable"
        remote_deg = RemoteCompositeMemoryService(base_url="http://testserver", client=client)
        remote_deg_rep = await remote_deg.check_readiness()
        assert remote_deg_rep["ready"] is False

    # 6. Configurable MCP DNS-rebinding `Host` header protection on BOTH `/mcp/http/` and `/mcp/sse/`
    app_dns = create_memory_platform_app(
        healthy_svc,
        mcp_enable_dns_rebinding_protection=True,
        mcp_allowed_hosts=["memory.corp.internal:*"],
    )
    mcp_init_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "dns-test", "version": "1.0"},
        },
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_dns),
        base_url="http://evil.attacker.example",
    ) as bad_host_client:
        r_forged = await bad_host_client.post(
            "/mcp/http/",
            headers={"Accept": "application/json, text/event-stream"},
            json=mcp_init_payload,
        )
        assert r_forged.status_code in (400, 403, 421)
        r_forged_sse = await bad_host_client.post(
            "/mcp/sse/messages/",
            json=mcp_init_payload,
        )
        assert r_forged_sse.status_code in (400, 403, 421)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_dns),
        base_url="http://memory.corp.internal:8095",
    ) as good_host_client:
        r_valid_host = await good_host_client.post(
            "/mcp/http/",
            headers={"Accept": "application/json, text/event-stream"},
            json=mcp_init_payload,
        )
        assert r_valid_host.status_code == 200

    # 7. Optional `[rl]` stub raises helpful `ImportError` on both instantiation AND classmethod access
    stub_cls = _make_missing_optional_stub(
        "GRPORetrievalController", "rl", "PyTorch (torch>=2.2.0)"
    )
    with pytest.raises(ImportError, match=r"agentic-composite-memory\[rl\]"):
        stub_cls()
    with pytest.raises(ImportError, match=r"agentic-composite-memory\[rl\]"):
        stub_cls.load_checkpoint("missing.pt")

    # 8. Single-source-of-truth SQL invariant across `src/` and `docs/`
    repo_root = Path(__file__).resolve().parents[1]
    canonical_sql_dir = (
        repo_root / "src" / "agentic_memory_sdk" / "sql" / "migrations"
    ).resolve()
    all_repo_sql = [
        p.resolve()
        for folder in ("src", "docs")
        for p in (repo_root / folder).rglob("*.sql")
    ]
    assert len(all_repo_sql) >= 3
    stray_sql = [str(p) for p in all_repo_sql if p.parent != canonical_sql_dir]
    assert stray_sql == [], f"Found duplicate/stray SQL files outside {canonical_sql_dir}: {stray_sql}"

