from __future__ import annotations

from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version as _pkg_version
import json
from typing import Any

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.openapi.utils import get_openapi
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False
    FastAPI = Any  # type: ignore[misc,assignment]
    HTTPException = Exception  # type: ignore[misc,assignment]
    Request = Any  # type: ignore[misc,assignment]
    get_openapi = Any  # type: ignore[misc,assignment]
    HTMLResponse = Any  # type: ignore[misc,assignment]
    JSONResponse = Any  # type: ignore[misc,assignment]
    PlainTextResponse = Any  # type: ignore[misc,assignment]
from pydantic import BaseModel, Field

from ..governance import PlatformOntologyRegistrar
from ..models import (
    ActiveSessionTurn,
    AppMemoryManifest,
    DomainPackSpec,
    GraphFactReadResult,
    HydratedPromptResponse,
    IntentRouteDecision,
    ReasoningTraceStep,
)
from ..ontology_loader import DomainPackLoader
from ..security import (
    ApiRateLimiter,
    AuthPolicyConfig,
    MemoryRole,
    reset_current_principal,
    set_current_principal,
)
from ..service import CompositeMemoryService, Event, types
from .mcp_server import MemoryMcpServerTools, create_mcp_server
from .ui_console import CONSOLE_HTML


class McpToolCallRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TurtleDomainPackRequest(BaseModel):
    pack_id: str
    turtle_content: str


class EventTurnPayload(BaseModel):
    author: str = "user"
    text: str


class IngestEventsRequest(BaseModel):
    app_name: str
    user_id: str
    session_id: str = "default_session"
    events: list[EventTurnPayload]
    custom_metadata: dict[str, Any] = Field(default_factory=dict)
    extraction_mode: str | None = None
    extraction_profile: str | None = None
    defer_extraction: bool | None = None
    segment_topically: bool = False
    extract_atomic_facts: bool = False
    consolidate_concepts: bool = True
    background: bool = False


class IngestDocumentRequest(BaseModel):
    app_name: str
    user_id: str
    content: str = ""
    content_base64: str | None = None
    document_title: str = "Document"
    filename: str = ""
    mime_type: str = ""
    session_id: str | None = None
    extract_ontology: bool = True
    register_playbooks: bool = True
    share_playbooks_in_domain: bool = True
    background: bool = False


class SearchMemoryRequest(BaseModel):
    app_name: str
    user_id: str
    query: str
    as_of_iso: str | None = None
    max_hops: int = 2
    query_mode: str = "both"
    retrieval_strategy: str = "harmonic_rrf"
    max_policy_steps: int = 3
    decompose_query: bool = False
    enable_relevance_filter: bool = False
    hydrate_parent_segments: bool = False
    max_hydration_tokens: int | None = None
    topics: list[str] | None = None
    entities: list[str] | None = None
    created_after: str | None = None
    created_before: str | None = None
    session_id: str | None = None
    recency_weight: float | None = None
    recency_half_life_days: float | None = None


class HydratePromptRequest(BaseModel):
    app_name: str
    user_id: str
    query: str
    session_id: str | None = None
    max_tokens: int = Field(default=2000, ge=64, le=128000)
    max_recent_turns: int = Field(default=8, ge=0, le=100)
    base_system_prompt: str = "You are a helpful enterprise assistant grounded in verified memory."
    check_semantic_cache: bool = True
    retrieval_strategy: str = "harmonic_rrf"
    topics: list[str] | None = None
    entities: list[str] | None = None
    created_after: str | None = None
    created_before: str | None = None
    recency_weight: float | None = None


class CreateSessionRequest(BaseModel):
    app_name: str
    user_id: str
    state: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = None
    ttl_seconds: int | None = None


class AppendSessionTurnRequest(BaseModel):
    app_name: str
    user_id: str
    turn: ActiveSessionTurn
    state_update: dict[str, Any] = Field(default_factory=dict)
    max_verbatim_events: int = 12
    max_window_tokens: int = 2400
    auto_consolidate_every_n: int = 4
    consolidate_in_background: bool = False
    ttl_seconds: int | None = None


class ConsolidateSessionRequest(BaseModel):
    app_name: str
    user_id: str
    background: bool = False


class UpsertUserSessionStateRequest(BaseModel):
    app_name: str
    user_id: str
    state_patch: dict[str, Any] = Field(default_factory=dict)


class RegisterIntentRouteRequest(BaseModel):
    app_name: str
    intent_name: str
    utterances: list[str]
    target_handler: str
    min_similarity: float = 0.72
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClassifyIntentRequest(BaseModel):
    app_name: str
    user_id: str
    query: str
    check_cache: bool = True
    playbook_threshold: float = 0.65
    cache_threshold: float | None = None


class StoreSemanticCacheRequest(BaseModel):
    app_name: str
    user_id: str
    query: str
    response_text: str
    referenced_entities: list[str] = Field(default_factory=list)
    ttl_seconds: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LookupSemanticCacheRequest(BaseModel):
    app_name: str
    user_id: str
    query: str
    similarity_threshold: float | None = None


class InvalidateSemanticCacheRequest(BaseModel):
    app_name: str
    user_id: str | None = None
    entity_names: list[str] = Field(default_factory=list)


class RecordTraceRequest(BaseModel):
    app_name: str
    user_id: str
    run_id: str
    session_id: str
    steps: list[ReasoningTraceStep]
    background: bool = False


class TriggerAutoDreamRequest(BaseModel):
    app_name: str | None = Field(
        None,
        description="Optional `tenant:app_name` or `app_name` filter; consolidates all apps in caller's tenant when omitted.",
    )
    tenant_id: str | None = Field(
        None,
        description="Optional tenant filter (for global `PLATFORM_ADMIN`); non-global principals are scoped to their own tenant.",
    )
    wait: bool = Field(
        True,
        description="When `true`, runs the 7-stage Auto-Dreaming cycle inline and returns `AutoDreamReport`; when `false`, enqueues onto `BackgroundTaskManager` and returns `task_id`.",
    )


class PurgeLineageRequest(BaseModel):
    app_name: str
    user_id: str


class RegisterPlaybookRequest(BaseModel):
    app_name: str
    user_id: str
    trigger_intent: str
    workflow_steps: list[str]
    resolution_summary: str
    share_in_domain: bool = True


class EvolveOntologyRequest(BaseModel):
    app_name: str
    min_confidence_to_promote: float = 0.75
    min_support_count: int = 1


class InduceDomainPackRequest(BaseModel):
    domain_name: str
    transcripts: list[str] = Field(default_factory=list)
    app_name: str | None = None
    version: str = "1.0.0"
    min_support_count: int = 1
    min_confidence: float = 0.70
    auto_register: bool = True


class SqlDdlDomainPackRequest(BaseModel):
    pack_id: str
    sql_ddl: str
    review_with_steward: bool = True


class OssieDomainPackRequest(BaseModel):
    pack_id: str
    ossie_content: str | dict[str, Any]
    review_with_steward: bool = True


class CertifyDomainPackRequest(BaseModel):
    pack_id: str
    certified_by: str = "domain_steward"


class CheckAnswerableRequest(BaseModel):
    app_name: str
    user_id: str
    query: str
    as_of_iso: str | None = None
    max_hops: int = 2


class EditMemoryRequest(BaseModel):
    app_name: str
    user_id: str
    new_content: str
    actor: str = "operator"
    reason: str = "Manual edit via API"


class UpsertWorkingBlockRequest(BaseModel):
    app_name: str = Field(..., description="Target `tenant:app_name` or `app_name`.")
    user_id: str = Field(..., description="User identifier owning this working block.")
    label: str = Field(..., description="Named block slot (e.g. `customer_profile`, `escalation_state`).")
    value: str = Field(..., description="Block text content (automatically PII-scrubbed and bounded).")
    mode: str = Field("replace", description="`replace` to overwrite or `append` to concatenate.")
    max_chars: int = Field(2000, ge=64, le=32000, description="Maximum character budget for this block.")
    actor: str = Field("agent", description="Actor recording the modification (`agent` or `operator`).")


class InvalidateGraphFactRequest(BaseModel):
    app_name: str = Field(..., description="Target `tenant:app_name` or `app_name` owning/reading the graph namespace.")
    user_id: str = Field("steward", description="Steward/operator user context.")
    source_name: str = Field(..., description="Canonical source entity name (case-insensitive match).")
    predicate: str = Field(..., description="Relationship predicate name (e.g. `FULFILLED_BY`, `DEPLOYED_IN`).")
    target_name: str = Field(..., description="Canonical target entity name (case-insensitive match).")
    invalidated_at_iso: str | None = Field(
        None,
        description="Optional ISO-8601 invalidation timestamp (`t_invalid`); defaults to current UTC time.",
    )
    actor: str = Field("ontology_steward", description="Human steward or compliance officer identifier.")
    reason: str = Field("Manual human steward invalidation", description="Audit reason recorded in `memory_revisions`.")


# ---------------------------------------------------------------------------
# Typed OpenAPI 3.1 Response Schemas for Enterprise SDK / Client Codegen
# ---------------------------------------------------------------------------
class PlatformHealthResponse(BaseModel):
    status: str
    circuit_breaker_state: str
    maintenance_worker_running: bool
    maintenance_last_stats: dict[str, Any] | None = None
    registered_domain_packs: list[str]


class PlatformTopologyResponse(BaseModel):
    adapters: dict[str, Any]
    workers: dict[str, Any]
    security: dict[str, bool]
    circuit_breaker_state: str
    default_extraction_mode: str
    registered_domain_packs: list[str]


class DomainPackListResponse(BaseModel):
    count: int
    packs: dict[str, dict[str, Any]]


class RegisteredAppSummary(BaseModel):
    tenant_id: str
    app_name: str
    read_namespaces: list[str]
    write_namespace: str
    tbox_version: str
    classes_count: int
    relations_count: int
    extraction_mode: str
    max_rpm: int | None = None
    updated_at: str | None = None


class RegisteredAppsListResponse(BaseModel):
    count: int
    apps: list[RegisteredAppSummary]


class AppGovernanceResponse(BaseModel):
    tenant_id: str
    app_name: str
    read_namespaces: list[str]
    write_namespace: str
    tbox: dict[str, Any]


class CandidateClassOverflowItem(BaseModel):
    proposed_class: str
    inferred_upper_class: str
    already_in_tbox: bool
    support_count: int
    sample_entities: list[str]


class CandidateRelationOverflowItem(BaseModel):
    proposed_predicate: str
    proposed_domain: str
    proposed_range: str
    already_in_tbox: bool
    support_count: int
    max_confidence: float
    sample_facts: list[str]
    source_episode_ids: list[str]


class OverflowQueueResponse(BaseModel):
    tenant_id: str
    app_name: str
    quarantine_namespace: str
    target_governed_namespace: str
    candidate_classes_count: int
    candidate_relations_count: int
    candidate_classes: list[CandidateClassOverflowItem]
    candidate_relations: list[CandidateRelationOverflowItem]


class GraphFactsListResponse(BaseModel):
    count: int
    facts: list[GraphFactReadResult]


class InvalidateGraphFactResponse(BaseModel):
    status: str
    invalidated_count: int
    invalidated_at_iso: str
    revision: dict[str, Any]


class PlaybookSummaryItem(BaseModel):
    playbook_id: str
    tenant_id: str
    namespace: str
    app_name: str
    trigger_intent: str
    workflow_steps: list[str]
    resolution_summary: str
    success_count: int


class PlaybookListResponse(BaseModel):
    count: int
    playbooks: list[PlaybookSummaryItem]


class DeletePlaybookResponse(BaseModel):
    status: str
    playbook_id: str
    revision: dict[str, Any]


class OutboxPreviewItem(BaseModel):
    outbox_id: str
    tenant_id: str
    operation_type: str
    attempts: int


class OutboxStatusResponse(BaseModel):
    counts_by_status: dict[str, int]
    pending_preview_count: int
    pending_preview: list[OutboxPreviewItem]


class SerializedMemoryItem(BaseModel):
    id: str | None = None
    author: str
    timestamp: str | None = None
    text: str


class SearchMemoryRestResponse(BaseModel):
    memories: list[SerializedMemoryItem]
    query_mode: str
    retrieval_strategy: str
    retrieval_trace: list[dict[str, Any]]


class MemoryItemsListResponse(BaseModel):
    count: int
    memories: list[dict[str, Any]]


class MemoryRevisionsListResponse(BaseModel):
    count: int
    revisions: list[dict[str, Any]]


class WorkingBlocksListResponse(BaseModel):
    count: int
    blocks: list[dict[str, Any]]


class PurgeLineageResponse(BaseModel):
    status: str
    user_id: str
    purged_episode_ids: list[str]


class BackgroundTasksStatusResponse(BaseModel):
    queue_workers_running: bool
    worker_concurrency: int
    pending_queue_depth: int
    max_queue_size: int
    outbox_worker_running: bool
    auto_dream_scheduler_running: bool
    writes_since_last_dream: int
    dream_config: dict[str, Any]
    task_counts_by_status: dict[str, int]
    last_dream_report: dict[str, Any] | None = None


class BackgroundTasksListResponse(BaseModel):
    count: int
    tasks: list[dict[str, Any]]


OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "Platform & Health",
        "description": "Liveness/readiness probes, live hexagonal storage topology inspection, and Prometheus/JSON metrics.",
    },
    {
        "name": "Ontology Catalog & Steward",
        "description": "Register, review, induce (cold-start from transcripts/SQL/OWL/Ossie), certify, and audit Layer-1 Domain Packs.",
    },
    {
        "name": "Application Lifecycle",
        "description": "Onboard multi-tenant agent applications (`AppMemoryManifest`), list registered apps, and inspect compiled TBox governance.",
    },
    {
        "name": "Human-in-the-Loop Graph & Overflow Governance",
        "description": "Inspect quarantined Bucket-2 candidate concepts (`GET /v1/ontology/overflow`), promote recurring schemas (`POST /v1/ontology/evolve`), query structured bi-temporal graph facts (`GET /v1/graph/facts`), and manually invalidate erroneous graph edges (`POST /v1/graph/facts/invalidate`).",
    },
    {
        "name": "Agent Memory Data Plane",
        "description": "Ingest conversational turns and multi-format documents/runbooks, run pre-flight `check-answerable` gates, and execute 3-tier Dual-Fidelity + Bi-Temporal Graph recall.",
    },
    {
        "name": "Human-in-the-Loop Memory Curation & Working Blocks",
        "description": "Inspect, manually edit, or delete user memories, audit immutable `MemoryRevisionRecord`s, and manage Letta-style Core Working Memory Blocks.",
    },
    {
        "name": "Procedural Playbooks & Traces",
        "description": "Record Tier-3 agent tool-call trajectories and register, list, or retire reusable Procedural Playbook SOPs.",
    },
    {
        "name": "Graph Outbox, Maintenance & GDPR Compliance",
        "description": "Inspect/flush the ACID graph transactional outbox, trigger Sleep-Time maintenance/compaction, and execute cascading GDPR Right-to-be-Forgotten lineage purges.",
    },
    {
        "name": "Auto-Dreaming & Managed Background Tasks",
        "description": "App-managed async ingestion/trace worker pool, multi-replica-safe 7-stage Auto-Dreaming cognitive consolidation (`POST /v1/tasks/dream`), job inspection (`GET /v1/tasks`), and dead-letter task replay (`POST /v1/tasks/{task_id}/retry`).",
    },
    {
        "name": "MCP Protocol & Governance UI",
        "description": "Co-hosted MCP `2026-07-28` / `2025-11-25` tool discovery, stateless RPC bridge, and Visual Governance Console (`GET /ui`).",
    },
]


def create_memory_platform_app(
    service: CompositeMemoryService,
    registrar: PlatformOntologyRegistrar | None = None,
    enable_outbox_worker: bool = True,
    outbox_interval_sec: float = 2.0,
    enable_maintenance_worker: bool = False,
    maintenance_interval_sec: float = 300.0,
    maintenance_min_episodes_to_compact: int = 4,
    maintenance_min_overflow_confidence: float = 0.55,
    maintenance_run_immediately: bool = False,
    enable_background_queue: bool = True,
    enable_auto_dream: bool | None = None,
    auto_dream_write_threshold: int | None = None,
    mount_mcp: bool = True,
    auth_policy: AuthPolicyConfig | None = None,
) -> FastAPI:
    """
    Creates the Unified Multi-Tenant Memory-as-a-Service FastAPI + MCP application.
    Serves BOTH:
      1. FastAPI REST Control & Data Plane (`/v1/...`) for `RemoteCompositeMemoryService`
      2. Model Context Protocol (MCP) Server (`/mcp/sse`, `/mcp/http`, `/v1/mcp/tools`, `/v1/mcp/call`)
    from a single ASGI process / Kubernetes Pod.
    """

    if not HAS_FASTAPI:
        raise ImportError(
            "FastAPI is required to run the HTTP/MCP platform server. "
            "Install with: pip install 'agentic-composite-memory[server]'"
        )

    ont_registrar = registrar or PlatformOntologyRegistrar(service.registry)
    mcp_tools = (
        MemoryMcpServerTools(service=service, registrar=ont_registrar)
        if mount_mcp
        else None
    )
    mcp_server = (
        create_mcp_server(service=service, registrar=ont_registrar)
        if mount_mcp
        else None
    )
    mcp_http_app: Any = None
    if mount_mcp and mcp_server is not None and hasattr(mcp_server, "streamable_http_app"):
        try:
            from mcp.server.transport_security import TransportSecuritySettings

            sec = TransportSecuritySettings(enable_dns_rebinding_protection=False)
            mcp_http_app = mcp_server.streamable_http_app(
                streamable_http_path="/",
                stateless_http=True,
                json_response=True,
                transport_security=sec,
            )
        except TypeError:
            mcp_http_app = mcp_server.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.background_tasks.outbox_interval_sec = outbox_interval_sec
        service.background_tasks.dream_config.interval_sec = maintenance_interval_sec
        service.background_tasks.dream_config.min_episodes_to_compact = (
            maintenance_min_episodes_to_compact
        )
        service.background_tasks.dream_config.min_overflow_confidence = (
            maintenance_min_overflow_confidence
        )
        if auto_dream_write_threshold is not None:
            service.background_tasks.dream_config.write_trigger_threshold = (
                auto_dream_write_threshold
            )
        should_run_dream = (
            enable_auto_dream
            if enable_auto_dream is not None
            else enable_maintenance_worker
        )
        await service.start_background_workers(
            enable_queue_workers=enable_background_queue,
            enable_outbox_relay=enable_outbox_worker,
            enable_auto_dream=should_run_dream,
            run_dream_immediately=maintenance_run_immediately,
        )
        try:
            if (
                mcp_server is not None
                and hasattr(mcp_server, "session_manager")
                and getattr(mcp_server.session_manager, "_task_group", None) is None
            ):
                mcp_server.session_manager._has_started = False
                async with mcp_server.session_manager.run():
                    yield
            else:
                yield
        finally:
            await service.stop_background_workers(drain=True)

    try:
        _api_version = _pkg_version("agentic-composite-memory")
    except PackageNotFoundError:
        _api_version = "0.7.0"

    app = FastAPI(
        title="ADK Enterprise Composite Memory Platform API",
        version=_api_version,
        description=(
            "Enterprise Multi-Tenant Ontology-Grounded Memory Platform combining Dual-Fidelity "
            "Episodic & Cue-Anchored Memory (Tier 1), Stratified Ontology (TBox) & Bi-Temporal "
            "Knowledge Graph (Tier 2), Procedural Playbooks & Working Memory Blocks (Tier 3), "
            "Human-in-the-Loop Governance APIs, and Co-Hosted MCP `2026-07-28`."
        ),
        openapi_tags=OPENAPI_TAGS,
        contact={"name": "Agentic Composite Memory Platform", "url": "https://github.com/sthitaprajnas/adk-memory-platform"},
        license_info={"name": "Apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0.html"},
        lifespan=lifespan,
    )

    def _custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
            tags=OPENAPI_TAGS,
            contact=app.contact,
            license_info=app.license_info,
        )
        components = schema.setdefault("components", {})
        sec_schemes = components.setdefault("securitySchemes", {})
        sec_schemes["BearerAuth"] = {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
            "description": "Enterprise OIDC/HS256 Bearer JWT carrying `sub`, `tenant_id`, `roles`, and optional `allowed_apps` / `allowed_users`.",
        }
        sec_schemes["ApiKeyAuth"] = {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
            "description": "Scoped service or steward API key configured via `MEMORY_ADMIN_API_KEY`, `MEMORY_AGENT_API_KEY`, or `MEMORY_API_KEYS_JSON`.",
        }
        public_set = set(auth_policy.public_paths) if auth_policy is not None else {"/health", "/healthz", "/ui"}
        for route_path, path_item in schema.get("paths", {}).items():
            if route_path in public_set or not isinstance(path_item, dict):
                continue
            for method_key, op_obj in path_item.items():
                if method_key.lower() in ("get", "post", "put", "patch", "delete") and isinstance(op_obj, dict):
                    op_obj.setdefault("security", [{"BearerAuth": []}, {"ApiKeyAuth": []}])
        app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = _custom_openapi  # type: ignore[method-assign]

    @app.get(
        "/health",
        response_model=PlatformHealthResponse,
        tags=["Platform & Health"],
        summary="Platform liveness and circuit-breaker health check",
    )
    @app.get(
        "/healthz",
        response_model=PlatformHealthResponse,
        tags=["Platform & Health"],
        summary="Kubernetes liveness/readiness probe",
    )
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "circuit_breaker_state": service.circuit_breaker.state,
            "maintenance_worker_running": service.maintenance_worker_running,
            "maintenance_last_stats": service._maintenance_last_stats,
            "registered_domain_packs": sorted(
                {p.pack_id for p in ont_registrar._domain_packs.values()}
            ),
        }

    @app.get(
        "/v1/platform/topology",
        response_model=PlatformTopologyResponse,
        tags=["Platform & Health"],
        summary="Inspect active storage adapters per layer, background workers, and security posture",
    )
    async def inspect_platform_topology() -> dict[str, Any]:
        """Returns the active adapter bound to each hexagonal port (`Registry`, `Seed`, `Graph`, `Playbook`, `Embedder`, `Extractor`)."""
        return service.get_platform_topology(
            registrar=ont_registrar,
            auth_enabled=bool(auth_policy is not None and auth_policy.enabled),
        )

    # ------------------------------------------------------------------------
    # CONTROL PLANE: Domain Pack Catalog & ADK App Registration
    # ------------------------------------------------------------------------
    @app.get(
        "/v1/domains/packs",
        response_model=DomainPackListResponse,
        tags=["Ontology Catalog & Steward"],
        summary="List all registered Layer-1 Federated Domain Packs",
    )
    async def list_domain_packs() -> dict[str, Any]:
        """Lists all registered Layer 1 Federated Domain Packs in the catalog."""
        unique_packs = {
            p.pack_id: p.model_dump() for p in ont_registrar._domain_packs.values()
        }
        return {"count": len(unique_packs), "packs": unique_packs}

    @app.post(
        "/v1/domains/packs",
        tags=["Ontology Catalog & Steward"],
        summary="Register a Layer-1 Federated Domain Pack (JSON)",
    )
    @app.post("/v1/domains/register", include_in_schema=False)
    async def register_domain_pack(pack: DomainPackSpec) -> dict[str, Any]:
        """Registers a plug-and-play Layer 1 Federated Domain Pack (JSON/Pydantic)."""
        ont_registrar.register_domain_pack(pack)
        return {
            "status": "registered",
            "pack_id": pack.pack_id,
            "domain_name": pack.domain_name,
            "classes_count": len(pack.classes),
            "relations_count": len(pack.relations),
        }

    @app.post(
        "/v1/domains/packs/review",
        tags=["Ontology Catalog & Steward"],
        summary="Review and refine a proposed Domain Pack via Ontology Intelligence Steward",
    )
    async def review_and_refine_domain_pack(
        pack: DomainPackSpec, auto_register: bool = True
    ) -> dict[str, Any]:
        """
        Reviews a proposed Domain Pack via Ontology Intelligence Steward:
        roots unanchored classes under Layer 0, normalizes predicates, infers functional/transitive
        flags, and records an immutable OntologyAuditLogEntry.
        """
        refined, audit = ont_registrar.review_and_refine_domain_pack(
            pack, auto_register=auto_register
        )
        return {
            "status": "reviewed_and_registered" if auto_register else "reviewed",
            "refined_pack": refined.model_dump(),
            "audit_entry": audit.model_dump(),
        }

    @app.post(
        "/v1/domains/packs/induce",
        tags=["Ontology Catalog & Steward"],
        summary="Cold-start autonomous Domain Pack induction from transcripts or app episodes",
    )
    async def induce_domain_pack(req: InduceDomainPackRequest) -> dict[str, Any]:
        """
        Cold-Start Autonomous Ontology Induction: synthesizes a Layer-1 `DomainPackSpec`
        from sample conversation transcripts or stored app episodes.
        """
        pack, audit, stats = await service.induce_domain_pack(
            domain_name=req.domain_name,
            transcripts=req.transcripts or None,
            app_name=req.app_name,
            version=req.version,
            min_support_count=req.min_support_count,
            min_confidence=req.min_confidence,
            auto_register=req.auto_register,
            registrar=ont_registrar,
        )
        return {
            "status": "induced_and_registered" if req.auto_register else "induced",
            "pack": pack.model_dump(),
            "audit_entry": audit.model_dump(),
            "stats": stats,
        }

    @app.post(
        "/v1/domains/evolve/{app_name}",
        tags=["Human-in-the-Loop Graph & Overflow Governance"],
        summary="Promote recurring quarantined overflow concepts into governed TBox (path variant)",
    )
    async def evolve_app_ontology(
        app_name: str,
        min_confidence: float = 0.75,
        min_support_count: int = 1,
    ) -> dict[str, Any]:
        """
        Bottom-Up Ontology Evolution: scans quarantined overflow in `app:{tenant}:{app}`,
        promotes recurring high-confidence candidate classes & predicates into the governed TBox
        and ABox, and records provenance back to the originating `source_episode_ids`.
        """
        audit = await service.evolve_app_ontology_from_overflow(
            app_name=app_name,
            min_confidence_to_promote=min_confidence,
            min_support_count=min_support_count,
            registrar=ont_registrar,
        )
        return {"status": "evolved", "audit_entry": audit.model_dump()}

    @app.get(
        "/v1/audit/ontology",
        tags=["Ontology Catalog & Steward"],
        summary="List immutable ontology steward review, certification, and evolution audit entries",
    )
    async def get_ontology_audit_log() -> dict[str, Any]:
        """Returns the immutable schema provenance audit log."""
        return {
            "audit_count": len(ont_registrar.audit_log),
            "entries": [e.model_dump() for e in ont_registrar.audit_log],
        }

    @app.post(
        "/v1/domains/packs/turtle",
        tags=["Ontology Catalog & Steward"],
        summary="Compile and register a W3C OWL 2 / SHACL Turtle (.ttl) Domain Pack",
    )
    async def register_domain_pack_from_turtle(
        req: TurtleDomainPackRequest,
    ) -> dict[str, Any]:
        """Compiles and registers a W3C OWL/RDFS Turtle (.ttl) ontology as a Domain Pack."""
        pack = DomainPackLoader.from_turtle(req.pack_id, req.turtle_content)
        ont_registrar.register_domain_pack(pack)
        return {
            "status": "registered",
            "pack_id": pack.pack_id,
            "domain_name": pack.domain_name,
            "classes": pack.classes,
            "relations": {k: v.model_dump() for k, v in pack.relations.items()},
        }

    @app.post(
        "/v1/domains/packs/sql-ddl",
        tags=["Ontology Catalog & Steward"],
        summary="Compile and register a relational SQL DDL schema as a Domain Pack",
    )
    async def register_domain_pack_from_sql_ddl(
        req: SqlDdlDomainPackRequest,
    ) -> dict[str, Any]:
        """Compiles and registers a relational SQL DDL schema (`CREATE TABLE ...`) as a Layer-1 Domain Pack."""
        pack = DomainPackLoader.from_sql_ddl(req.pack_id, req.sql_ddl)
        if req.review_with_steward:
            pack, audit = ont_registrar.review_and_refine_domain_pack(
                pack, auto_register=True
            )
            return {
                "status": "reviewed_and_registered",
                "pack_id": pack.pack_id,
                "domain_name": pack.domain_name,
                "classes": pack.classes,
                "relations": {k: v.model_dump() for k, v in pack.relations.items()},
                "synonyms": pack.synonyms,
                "audit_entry": audit.model_dump(),
            }
        ont_registrar.register_domain_pack(pack)
        return {
            "status": "registered",
            "pack_id": pack.pack_id,
            "domain_name": pack.domain_name,
            "classes": pack.classes,
            "relations": {k: v.model_dump() for k, v in pack.relations.items()},
            "synonyms": pack.synonyms,
        }

    @app.post(
        "/v1/domains/packs/ossie",
        tags=["Ontology Catalog & Steward"],
        summary="Compile and register an Apache Ossie / BI semantic model as a Domain Pack",
    )
    async def register_domain_pack_from_ossie(
        req: OssieDomainPackRequest,
    ) -> dict[str, Any]:
        """Compiles and registers an Apache Ossie / BI Semantic Model (YAML or JSON) as a Layer-1 Domain Pack."""
        pack = DomainPackLoader.from_ossie_yaml(req.pack_id, req.ossie_content)
        if req.review_with_steward:
            pack, audit = ont_registrar.review_and_refine_domain_pack(
                pack, auto_register=True
            )
            return {
                "status": "reviewed_and_registered",
                "pack_id": pack.pack_id,
                "domain_name": pack.domain_name,
                "classes": pack.classes,
                "relations": {k: v.model_dump() for k, v in pack.relations.items()},
                "synonyms": pack.synonyms,
                "certified": pack.certified,
                "audit_entry": audit.model_dump(),
            }
        ont_registrar.register_domain_pack(pack)
        return {
            "status": "registered",
            "pack_id": pack.pack_id,
            "domain_name": pack.domain_name,
            "classes": pack.classes,
            "relations": {k: v.model_dump() for k, v in pack.relations.items()},
            "synonyms": pack.synonyms,
            "certified": pack.certified,
        }

    @app.post(
        "/v1/domains/packs/certify",
        tags=["Ontology Catalog & Steward"],
        summary="Mark a registered or induced Domain Pack as human-steward certified",
    )
    async def certify_domain_pack(
        req: CertifyDomainPackRequest,
    ) -> dict[str, Any]:
        """Marks a registered or auto-induced Domain Pack as steward-certified (`certified=True`)."""
        try:
            pack, audit = ont_registrar.certify_domain_pack(
                pack_id=req.pack_id, certified_by=req.certified_by
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "status": "certified",
            "pack_id": pack.pack_id,
            "certified": pack.certified,
            "certified_by": pack.certified_by,
            "audit_entry": audit.model_dump(),
        }

    @app.get(
        "/v1/apps",
        response_model=RegisteredAppsListResponse,
        tags=["Application Lifecycle"],
        summary="List onboarded agent applications scoped to the caller's tenant",
    )
    async def list_registered_apps(tenant_id: str | None = None) -> dict[str, Any]:
        """Lists registered agent applications (`AppMemoryManifest`) visible to the authenticated caller."""
        apps_list = await service.list_registered_apps(tenant_id=tenant_id)
        return {"count": len(apps_list), "apps": apps_list}

    @app.post(
        "/v1/apps/register",
        tags=["Application Lifecycle"],
        summary="Onboard an agent application manifest, Domain Pack subscriptions, and retention policy",
    )
    @app.post("/v1/apps/onboard", include_in_schema=False)
    async def register_adk_app(manifest: AppMemoryManifest) -> dict[str, Any]:
        """Registers an ADK agent app's Governance Tier, Domain Pack subscriptions, and custom types."""
        compiled_tbox = await ont_registrar.register_adk_app(manifest)
        return {
            "status": "registered",
            "tenant_id": manifest.tenant_id,
            "app_name": manifest.app_name,
            "governance_tier": manifest.governance_tier.value,
            "compiled_classes": list(compiled_tbox.classes.keys()),
            "compiled_predicates": list(compiled_tbox.relations.keys()),
        }

    @app.get(
        "/v1/apps/{tenant_id}/{app_name}",
        response_model=AppGovernanceResponse,
        tags=["Application Lifecycle"],
        summary="Inspect an onboarded application's compiled TBox and active read/write namespaces",
    )
    async def inspect_app_governance(tenant_id: str, app_name: str) -> dict[str, Any]:
        """Inspects an ADK app's compiled TBox, governance tier, and active read/write namespaces."""
        ctx = await service.registry.resolve_context(tenant_id, app_name, "inspector")
        return {
            "tenant_id": ctx.tenant_id,
            "app_name": ctx.app_name,
            "read_namespaces": ctx.read_namespaces,
            "write_namespace": ctx.write_namespace,
            "tbox": ctx.tbox.model_dump(),
        }

    # ------------------------------------------------------------------------
    # HUMAN-IN-THE-LOOP GRAPH & OVERFLOW GOVERNANCE
    # ------------------------------------------------------------------------
    @app.get(
        "/v1/ontology/overflow",
        response_model=OverflowQueueResponse,
        tags=["Human-in-the-Loop Graph & Overflow Governance"],
        summary="Inspect quarantined Bucket-2 candidate classes and predicates awaiting steward review",
    )
    async def inspect_ontology_overflow(app_name: str) -> dict[str, Any]:
        """Lists novel candidate entity classes and relationships quarantined in `app:{tenant}:{app}`."""
        return await service.inspect_app_ontology_overflow(app_name=app_name)

    @app.get(
        "/v1/graph/facts",
        response_model=GraphFactsListResponse,
        tags=["Human-in-the-Loop Graph & Overflow Governance"],
        summary="Query or list structured Tier-2 Bi-Temporal Knowledge Graph facts (active or historical)",
    )
    async def list_graph_facts(
        app_name: str,
        user_id: str = "inspector",
        query: str = "",
        as_of_iso: str | None = None,
        max_hops: int = 2,
        limit: int = 50,
        include_historical: bool = False,
    ) -> dict[str, Any]:
        """Returns structured `GraphFactReadResult` records across the app's readable graph namespaces."""
        facts = await service.query_graph_facts(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_iso,
            max_hops=max_hops,
            limit=limit,
            include_historical=include_historical,
        )
        return {"count": len(facts), "facts": [f.model_dump() for f in facts]}

    @app.post(
        "/v1/graph/facts/invalidate",
        response_model=InvalidateGraphFactResponse,
        tags=["Human-in-the-Loop Graph & Overflow Governance"],
        summary="Manually close (t_invalid) an erroneous or revoked active graph relationship",
    )
    async def invalidate_graph_fact_endpoint(
        req: InvalidateGraphFactRequest,
    ) -> dict[str, Any]:
        """Human Steward / Compliance correction: marks an active bi-temporal graph edge invalid and logs a revision."""
        try:
            return await service.invalidate_graph_fact(
                app_name=req.app_name,
                user_id=req.user_id,
                source_name=req.source_name,
                predicate=req.predicate,
                target_name=req.target_name,
                invalidated_at_iso=req.invalidated_at_iso,
                actor=req.actor,
                reason=req.reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------------
    # DATA PLANE: Write, Read, Trace, Outbox & Lineage Purge
    # ------------------------------------------------------------------------
    @app.post(
        "/v1/memory/events",
        tags=["Agent Memory Data Plane"],
        summary="Ingest conversation turns with PII scrubbing, reconciliation, segmentation, and graph extraction",
    )
    async def ingest_events(req: IngestEventsRequest) -> dict[str, Any]:
        adk_events = [
            Event(
                author=e.author,
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=e.text)],
                ),
            )
            for e in req.events
        ]
        try:
            if req.background:
                task_rec = await service.enqueue_events_to_memory(
                    app_name=req.app_name,
                    user_id=req.user_id,
                    events=adk_events,
                    session_id=req.session_id,
                    custom_metadata=req.custom_metadata,
                    defer_extraction=req.defer_extraction,
                    extraction_mode=req.extraction_mode,
                    segment_topically=req.segment_topically,
                    extract_atomic_facts=req.extract_atomic_facts,
                )
                return {
                    "status": "queued",
                    "task_id": task_rec.task_id,
                    "events_queued": len(adk_events),
                }
            await service.add_events_to_memory(
                app_name=req.app_name,
                user_id=req.user_id,
                events=adk_events,
                session_id=req.session_id,
                custom_metadata=req.custom_metadata,
                defer_extraction=req.defer_extraction,
                extraction_mode=req.extraction_mode,
                extraction_profile=req.extraction_profile,
                segment_topically=req.segment_topically,
                extract_atomic_facts=req.extract_atomic_facts,
                consolidate_concepts=req.consolidate_concepts,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {
            "status": "committed",
            "events_ingested": len(adk_events),
            "segment_topically": req.segment_topically,
            "extract_atomic_facts": req.extract_atomic_facts,
        }

    @app.post(
        "/v1/memory/documents",
        tags=["Agent Memory Data Plane"],
        summary="Ingest multi-format documents and operational runbooks into hierarchical memory, graph, and playbooks",
    )
    async def ingest_document_endpoint(req: IngestDocumentRequest) -> dict[str, Any]:
        """
        Ingests a structured document or operational runbook (Markdown, Text, HTML, CSV, JSON,
        YAML, Word `.docx`, PowerPoint `.pptx`, Excel `.xlsx`, or `.pdf`) into hierarchical
        Harmonic Memories + Tier-2 Ontology Graph + Tier-3 Procedural Playbooks.
        """
        try:
            if req.background:
                task_rec = await service.enqueue_document_ingestion(
                    app_name=req.app_name,
                    user_id=req.user_id,
                    content=req.content,
                    content_base64=req.content_base64,
                    document_title=req.document_title,
                    filename=req.filename,
                    mime_type=req.mime_type,
                    session_id=req.session_id,
                    extract_ontology=req.extract_ontology,
                    register_playbooks=req.register_playbooks,
                    share_playbooks_in_domain=req.share_playbooks_in_domain,
                )
                return {
                    "status": "queued",
                    "task_id": task_rec.task_id,
                    "document_title": req.document_title,
                }
            report = await service.ingest_document(
                app_name=req.app_name,
                user_id=req.user_id,
                content=req.content,
                content_base64=req.content_base64,
                document_title=req.document_title,
                filename=req.filename,
                mime_type=req.mime_type,
                session_id=req.session_id,
                extract_ontology=req.extract_ontology,
                register_playbooks=req.register_playbooks,
                share_playbooks_in_domain=req.share_playbooks_in_domain,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {"status": "ingested", **report.model_dump()}

    @app.post(
        "/v1/memory/search",
        response_model=SearchMemoryRestResponse,
        tags=["Agent Memory Data Plane"],
        summary="Execute 3-tier Dual-Fidelity + Bi-Temporal Graph + Procedural Playbook recall",
    )
    async def search_memory(req: SearchMemoryRequest) -> dict[str, Any]:
        resp, trace = await service.search_memory_with_trace(
            app_name=req.app_name,
            user_id=req.user_id,
            query=req.query,
            as_of_iso=req.as_of_iso,
            max_hops=req.max_hops,
            query_mode=req.query_mode,
            retrieval_strategy=req.retrieval_strategy,
            max_policy_steps=req.max_policy_steps,
            decompose_query=req.decompose_query,
            enable_relevance_filter=req.enable_relevance_filter,
            hydrate_parent_segments=req.hydrate_parent_segments,
            max_hydration_tokens=req.max_hydration_tokens,
            topics=req.topics,
            entities=req.entities,
            created_after=req.created_after,
            created_before=req.created_before,
            session_id=req.session_id,
            recency_weight=req.recency_weight,
            recency_half_life_days=req.recency_half_life_days,
        )
        serialized = []
        for m in resp.memories:
            text_val = ""
            if getattr(m, "content", None) and getattr(m.content, "parts", None):
                text_val = "\n".join(
                    p.text for p in m.content.parts if getattr(p, "text", None)
                )
            serialized.append(
                {
                    "id": getattr(m, "id", None),
                    "author": getattr(m, "author", "memory"),
                    "timestamp": getattr(m, "timestamp", None),
                    "text": text_val,
                }
            )
        return {
            "memories": serialized,
            "query_mode": req.query_mode,
            "retrieval_strategy": req.retrieval_strategy,
            "retrieval_trace": [s.model_dump() for s in trace],
        }

    @app.post(
        "/v1/memory/check-answerable",
        tags=["Agent Memory Data Plane"],
        summary="Pre-flight hallucination gate checking ontology & 3-tier memory coverage",
    )
    async def check_answerable(req: CheckAnswerableRequest) -> dict[str, Any]:
        """
        Pre-flight Ontology & 3-Tier Memory Answerability / Coverage Check:
        Evaluates whether the app's governed TBox and 3-Tier Memory cover the concepts in `req.query`.
        """
        return await service.check_answerable(
            app_name=req.app_name,
            user_id=req.user_id,
            query=req.query,
            as_of_iso=req.as_of_iso,
            max_hops=req.max_hops,
            registrar=ont_registrar,
        )

    @app.post(
        "/v1/memory/prompt",
        response_model=HydratedPromptResponse,
        tags=["Agent Memory Data Plane"],
        summary="Single-call token-budgeted 5-layer prompt hydration (Working Blocks + Playbooks + Graph + Episodes + Active Session)",
    )
    async def hydrate_prompt_endpoint(req: HydratePromptRequest) -> HydratedPromptResponse:
        return await service.hydrate_session_prompt(
            app_name=req.app_name,
            user_id=req.user_id,
            query=req.query,
            session_id=req.session_id,
            max_tokens=req.max_tokens,
            max_recent_turns=req.max_recent_turns,
            base_system_prompt=req.base_system_prompt,
            check_semantic_cache=req.check_semantic_cache,
            retrieval_strategy=req.retrieval_strategy,
            topics=req.topics,
            entities=req.entities,
            created_after=req.created_after,
            created_before=req.created_before,
            recency_weight=req.recency_weight,
        )

    # ------------------------------------------------------------------------
    # ACTIVE SESSION MANAGEMENT, COMPACTION & AUTO-CONSOLIDATION
    # ------------------------------------------------------------------------
    @app.post(
        "/v1/sessions",
        tags=["Active Sessions & Rolling Window"],
        summary="Create or update a durable multi-pod agent session with cross-session user state",
    )
    async def create_session_endpoint(req: CreateSessionRequest) -> dict[str, Any]:
        rec = await service.create_managed_session(
            app_name=req.app_name,
            user_id=req.user_id,
            state=req.state,
            session_id=req.session_id,
            ttl_seconds=req.ttl_seconds,
        )
        return {"status": "created", "session": rec.model_dump()}

    @app.get(
        "/v1/sessions",
        tags=["Active Sessions & Rolling Window"],
        summary="List active durable sessions for an application and optional user",
    )
    async def list_sessions_endpoint(
        app_name: str, user_id: str | None = None
    ) -> dict[str, Any]:
        sessions = await service.list_managed_sessions(app_name=app_name, user_id=user_id)
        return {"count": len(sessions), "sessions": [s.model_dump() for s in sessions]}

    @app.get(
        "/v1/sessions/user-state",
        tags=["Active Sessions & Rolling Window"],
        summary="Fetch cross-session persisted user-scoped state",
    )
    async def get_user_session_state_endpoint(
        app_name: str, user_id: str
    ) -> dict[str, Any]:
        st = await service.get_managed_user_state(app_name=app_name, user_id=user_id)
        return {"app_name": app_name, "user_id": user_id, "user_state": st}

    @app.put(
        "/v1/sessions/user-state",
        tags=["Active Sessions & Rolling Window"],
        summary="Update cross-session persisted user-scoped state",
    )
    async def upsert_user_session_state_endpoint(
        req: UpsertUserSessionStateRequest,
    ) -> dict[str, Any]:
        st = await service.upsert_managed_user_state(
            app_name=req.app_name,
            user_id=req.user_id,
            state_patch=req.state_patch,
        )
        return {"status": "updated", "user_state": st}

    @app.get(
        "/v1/sessions/{session_id}",
        tags=["Active Sessions & Rolling Window"],
        summary="Retrieve an active session including rolling window summary and events",
    )
    async def get_session_endpoint(
        session_id: str, app_name: str, user_id: str
    ) -> dict[str, Any]:
        rec = await service.get_managed_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        )
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return {"session": rec.model_dump()}

    @app.post(
        "/v1/sessions/{session_id}/events",
        tags=["Active Sessions & Rolling Window"],
        summary="Append an event to an active session with rolling compaction and auto-consolidation",
    )
    async def append_session_turn_endpoint(
        session_id: str, req: AppendSessionTurnRequest
    ) -> dict[str, Any]:
        rec = await service.append_managed_session_turn(
            app_name=req.app_name,
            user_id=req.user_id,
            session_id=session_id,
            turn=req.turn,
            state_update=req.state_update,
            max_verbatim_events=req.max_verbatim_events,
            max_window_tokens=req.max_window_tokens,
            auto_consolidate_every_n=req.auto_consolidate_every_n,
            consolidate_in_background=req.consolidate_in_background,
            ttl_seconds=req.ttl_seconds,
        )
        return {"status": "appended", "session": rec.model_dump()}

    @app.post(
        "/v1/sessions/{session_id}/consolidate",
        tags=["Active Sessions & Rolling Window"],
        summary="Flush unconsolidated session delta turns into 4-Tier Long-Term Memory",
    )
    async def consolidate_session_endpoint(
        session_id: str, req: ConsolidateSessionRequest
    ) -> dict[str, Any]:
        try:
            return await service.consolidate_managed_session(
                app_name=req.app_name,
                user_id=req.user_id,
                session_id=session_id,
                background=req.background,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete(
        "/v1/sessions/{session_id}",
        tags=["Active Sessions & Rolling Window"],
        summary="Delete an active session (optionally flushing remaining delta turns to long-term memory)",
    )
    async def delete_session_endpoint(
        session_id: str,
        app_name: str,
        user_id: str,
        consolidate_before_delete: bool = True,
    ) -> dict[str, Any]:
        deleted = await service.delete_managed_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            consolidate_before_delete=consolidate_before_delete,
        )
        return {"status": "deleted" if deleted else "not_found", "deleted": deleted}

    # ------------------------------------------------------------------------
    # FACT-AWARE SEMANTIC CACHE & SUB-10MS INTENT ROUTER
    # ------------------------------------------------------------------------
    @app.post(
        "/v1/router/routes",
        tags=["Intent Router & Fact-Aware Semantic Cache"],
        summary="Register a fast embedding + lexical intent route for an application",
    )
    async def register_intent_route_endpoint(
        req: RegisterIntentRouteRequest,
    ) -> dict[str, Any]:
        route = await service.register_intent_route(
            app_name=req.app_name,
            intent_name=req.intent_name,
            utterances=req.utterances,
            target_handler=req.target_handler,
            min_similarity=req.min_similarity,
            metadata=req.metadata,
        )
        return {"status": "registered", "route": route.model_dump(exclude={"utterance_embeddings"})}

    @app.post(
        "/v1/router/classify",
        response_model=IntentRouteDecision,
        tags=["Intent Router & Fact-Aware Semantic Cache"],
        summary="Classify query across registered Intent Routes, Tier-3 Playbooks, and Fact-Aware Semantic Cache",
    )
    async def classify_intent_endpoint(req: ClassifyIntentRequest) -> IntentRouteDecision:
        return await service.classify_intent_and_cache(
            app_name=req.app_name,
            user_id=req.user_id,
            query=req.query,
            check_cache=req.check_cache,
            playbook_threshold=req.playbook_threshold,
            cache_threshold=req.cache_threshold,
        )

    @app.post(
        "/v1/cache/store",
        tags=["Intent Router & Fact-Aware Semantic Cache"],
        summary="Store a tenant/user-isolated semantic cache response tagged with bi-temporal entity watermarks",
    )
    async def store_semantic_cache_endpoint(
        req: StoreSemanticCacheRequest,
    ) -> dict[str, Any]:
        entry = await service.store_semantic_cache(
            app_name=req.app_name,
            user_id=req.user_id,
            query=req.query,
            response_text=req.response_text,
            referenced_entities=req.referenced_entities,
            ttl_seconds=req.ttl_seconds,
            metadata=req.metadata,
        )
        return {"status": "cached", "entry": entry.model_dump(exclude={"query_embedding"})}

    @app.post(
        "/v1/cache/lookup",
        tags=["Intent Router & Fact-Aware Semantic Cache"],
        summary="Lookup a fresh semantic cache response (auto-evicts entries invalidated by graph/episode mutations)",
    )
    async def lookup_semantic_cache_endpoint(
        req: LookupSemanticCacheRequest,
    ) -> dict[str, Any]:
        return await service.lookup_semantic_cache(
            app_name=req.app_name,
            user_id=req.user_id,
            query=req.query,
            similarity_threshold=req.similarity_threshold,
        )

    @app.post(
        "/v1/cache/invalidate",
        tags=["Intent Router & Fact-Aware Semantic Cache"],
        summary="Explicitly invalidate semantic cache entries for an app, user, or specific graph entities",
    )
    async def invalidate_semantic_cache_endpoint(
        req: InvalidateSemanticCacheRequest,
    ) -> dict[str, Any]:
        return await service.invalidate_semantic_cache(
            app_name=req.app_name,
            user_id=req.user_id,
            entity_names=req.entity_names,
        )

    @app.post(
        "/v1/traces",
        tags=["Procedural Playbooks & Traces"],
        summary="Record a Tier-3 agent tool-call reasoning trace linked to graph entities",
    )
    @app.post("/v1/traces/record", include_in_schema=False)
    async def record_trace(req: RecordTraceRequest) -> dict[str, Any]:
        if req.background:
            task_rec = await service.enqueue_decision_trace(
                app_name=req.app_name,
                user_id=req.user_id,
                run_id=req.run_id,
                session_id=req.session_id,
                steps=req.steps,
            )
            return {
                "status": "queued",
                "task_id": task_rec.task_id,
                "run_id": req.run_id,
                "steps": len(req.steps),
            }
        await service.record_decision_trace(
            app_name=req.app_name,
            user_id=req.user_id,
            run_id=req.run_id,
            session_id=req.session_id,
            steps=req.steps,
        )
        return {"status": "recorded", "run_id": req.run_id, "steps": len(req.steps)}

    @app.get(
        "/v1/playbooks",
        response_model=PlaybookListResponse,
        tags=["Procedural Playbooks & Traces"],
        summary="List active Tier-3 Procedural Playbook SOPs visible to an application",
    )
    async def list_playbooks_endpoint(
        app_name: str, user_id: str = "inspector"
    ) -> dict[str, Any]:
        pbs = await service.list_playbooks(app_name=app_name, user_id=user_id)
        return {
            "count": len(pbs),
            "playbooks": [pb.model_dump(exclude={"embedding"}) for pb in pbs],
        }

    @app.post(
        "/v1/playbooks/register",
        tags=["Procedural Playbooks & Traces"],
        summary="Register or reinforce a reusable Tier-3 Procedural Playbook SOP",
    )
    async def register_playbook(req: RegisterPlaybookRequest) -> dict[str, Any]:
        pb = await service.register_playbook(
            app_name=req.app_name,
            user_id=req.user_id,
            trigger_intent=req.trigger_intent,
            workflow_steps=req.workflow_steps,
            resolution_summary=req.resolution_summary,
            share_in_domain=req.share_in_domain,
        )
        return {
            "status": "registered",
            "playbook_id": pb.playbook_id,
            "success_count": pb.success_count,
            "namespace": pb.namespace,
        }

    @app.delete(
        "/v1/playbooks/{playbook_id}",
        response_model=DeletePlaybookResponse,
        tags=["Procedural Playbooks & Traces"],
        summary="Retire/delete an outdated Tier-3 Procedural Playbook SOP",
    )
    async def delete_playbook_endpoint(
        playbook_id: str,
        app_name: str,
        user_id: str = "steward",
        actor: str = "ontology_steward",
        reason: str = "Manual playbook retirement",
    ) -> dict[str, Any]:
        try:
            return await service.delete_playbook(
                app_name=app_name,
                playbook_id=playbook_id,
                user_id=user_id,
                actor=actor,
                reason=reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post(
        "/v1/ontology/evolve",
        tags=["Human-in-the-Loop Graph & Overflow Governance"],
        summary="Promote recurring quarantined Bucket-2 concepts into the governed ontology and graph",
    )
    async def evolve_ontology(req: EvolveOntologyRequest) -> dict[str, Any]:
        audit = await service.evolve_app_ontology_from_overflow(
            req.app_name,
            min_confidence_to_promote=req.min_confidence_to_promote,
            min_support_count=req.min_support_count,
            registrar=ont_registrar,
        )
        return {"status": "evolved", **audit.model_dump()}

    @app.get(
        "/v1/outbox/status",
        response_model=OutboxStatusResponse,
        tags=["Graph Outbox, Maintenance & GDPR Compliance"],
        summary="Inspect pending/retry/dead-letter ACID graph transactional outbox counts (Global Admin)",
    )
    async def inspect_outbox_status(batch_size: int = 50) -> dict[str, Any]:
        return await service.get_outbox_status(batch_size=batch_size)

    @app.post(
        "/v1/outbox/flush",
        tags=["Graph Outbox, Maintenance & GDPR Compliance"],
        summary="Flush pending graph mutations from the transactional outbox to Neo4j/Neptune (Global Admin)",
    )
    async def flush_outbox(batch_size: int = 25) -> dict[str, Any]:
        processed = await service.process_outbox_batch(batch_size=batch_size)
        return {"status": "flushed", "processed_count": processed}

    @app.post(
        "/v1/lineage/purge",
        response_model=PurgeLineageResponse,
        tags=["Graph Outbox, Maintenance & GDPR Compliance"],
        summary="Execute cascading GDPR Right-to-be-Forgotten user lineage deletion across all tiers",
    )
    async def purge_lineage(req: PurgeLineageRequest) -> dict[str, Any]:
        purged_ids = await service.purge_user_lineage(
            app_name=req.app_name, user_id=req.user_id
        )
        return {
            "status": "purged",
            "user_id": req.user_id,
            "purged_episode_ids": purged_ids,
        }

    @app.post(
        "/v1/maintenance/run",
        tags=["Graph Outbox, Maintenance & GDPR Compliance"],
        summary="Trigger Sleep-Time batch extraction, TTL expiration, session compaction, and entity dossiers",
    )
    async def run_maintenance(
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
    ) -> dict[str, Any]:
        """Triggers behind-the-scenes Auto-Summarization (Episodic Compaction) and Auto-Cleanup."""
        stats = await service.run_memory_maintenance(
            min_episodes_to_compact=min_episodes_to_compact,
            min_overflow_confidence=min_overflow_confidence,
        )
        return {"status": "completed", **stats}

    # ------------------------------------------------------------------------
    # AUTO-DREAMING & APP-MANAGED BACKGROUND TASKS
    # ------------------------------------------------------------------------
    @app.get(
        "/v1/tasks/status",
        response_model=BackgroundTasksStatusResponse,
        tags=["Auto-Dreaming & Managed Background Tasks"],
        summary="Inspect managed background queue workers, outbox relay, and Auto-Dreaming scheduler status",
    )
    async def get_background_tasks_status() -> dict[str, Any]:
        return service.background_tasks.status_snapshot()

    @app.get(
        "/v1/tasks",
        response_model=BackgroundTasksListResponse,
        tags=["Auto-Dreaming & Managed Background Tasks"],
        summary="List tenant-scoped managed background tasks (queued, running, succeeded, failed)",
    )
    async def list_background_tasks(
        tenant_id: str | None = None,
        app_name: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        tasks = await service.background_tasks.list_tasks(
            tenant_id=tenant_id,
            app_name=app_name,
            status=status,
            limit=limit,
        )
        return {"count": len(tasks), "tasks": [t.model_dump() for t in tasks]}

    @app.get(
        "/v1/tasks/{task_id}",
        tags=["Auto-Dreaming & Managed Background Tasks"],
        summary="Inspect a specific managed background task's status, attempts, duration, and result",
    )
    async def get_background_task(task_id: str) -> dict[str, Any]:
        rec = await service.background_tasks.get_task(task_id)
        if rec is None:
            raise HTTPException(
                status_code=404, detail=f"Background task '{task_id}' not found."
            )
        return rec.model_dump()

    @app.post(
        "/v1/tasks/dream",
        tags=["Auto-Dreaming & Managed Background Tasks"],
        summary="Trigger or enqueue a 7-Stage Auto-Dreaming cognitive consolidation cycle",
    )
    async def trigger_auto_dream_endpoint(
        req: TriggerAutoDreamRequest,
    ) -> dict[str, Any]:
        if not req.wait:
            rec = await service.enqueue_auto_dream(
                app_name=req.app_name,
                tenant_id=req.tenant_id,
                triggered_by="api_async",
                registrar=ont_registrar,
            )
            return {
                "status": "queued",
                "task_id": rec.task_id,
                "task_type": rec.task_type,
            }
        report = await service.background_tasks.run_dream_with_distributed_lock(
            triggered_by="api_sync",
            tenant_id=req.tenant_id,
            app_name=req.app_name,
            registrar=ont_registrar,
        )
        return {"status": "completed", **report.model_dump()}

    @app.post(
        "/v1/tasks/{task_id}/retry",
        tags=["Auto-Dreaming & Managed Background Tasks"],
        summary="Re-queue a failed background task onto the managed worker pool",
    )
    async def retry_background_task_endpoint(task_id: str) -> dict[str, Any]:
        try:
            rec = await service.background_tasks.retry_task(task_id)
            return {"status": "requeued", **rec.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------------
    # ENTERPRISE AUTHENTICATION, RBAC & TENANT-ISOLATION MIDDLEWARE
    # ------------------------------------------------------------------------
    @app.exception_handler(PermissionError)
    async def permission_error_handler(_request: Request, exc: PermissionError):
        service.observability.inc("tenant_isolation_denied")
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    if auth_policy is not None and auth_policy.enabled:
        _redis_rl_client = getattr(service.playbook_adapter, "_redis", None)
        api_rate_limiter = (
            ApiRateLimiter(
                default_rpm=auth_policy.api_rate_limit_rpm,
                redis_client=_redis_rl_client,
            )
            if auth_policy.api_rate_limit_rpm is not None
            else None
        )

        @app.middleware("http")
        async def auth_and_rbac_middleware(request: Request, call_next: Any):
            path = request.url.path
            if any(path == p or path.startswith(p + "/") for p in auth_policy.public_paths):
                return await call_next(request)
            try:
                principal = await auth_policy.authenticate(
                    request.headers.get("authorization"),
                    request.headers.get("x-api-key"),
                    headers=request.headers,
                )
            except PermissionError as exc:
                service.observability.inc("auth_denied")
                return JSONResponse(status_code=401, content={"detail": str(exc)})

            # Optional per-principal API rate limiting (429 Too Many Requests; Redis-backed if configured)
            if api_rate_limiter is not None:
                rl_key = f"{principal.tenant_id}:{principal.subject}"
                if not await api_rate_limiter.async_check_and_record(rl_key):
                    service.observability.inc("rate_limit_denied")
                    return JSONResponse(
                        status_code=429,
                        content={"detail": f"Rate limit exceeded for '{principal.subject}'"},
                    )

            # Parse JSON body once for mutating requests to enforce RBAC & tenant/scope isolation
            # across query params, path params, top-level body, and MCP tool/resource calls.
            parsed_body: dict[str, Any] | None = None
            if request.method in ("POST", "PUT", "PATCH", "DELETE"):
                body_bytes = await request.body()
                if body_bytes:
                    try:
                        raw_parsed = json.loads(body_bytes.decode("utf-8"))
                        if isinstance(raw_parsed, dict):
                            parsed_body = raw_parsed
                    except Exception:
                        parsed_body = None

            # 1. Determine required RBAC role & global-admin requirement
            required_role = auth_policy.required_role_for_route(request.method, path)
            requires_global_admin = auth_policy.is_global_admin_route(path)
            mcp_tool_name: str | None = None
            mcp_args: dict[str, Any] | None = None
            mcp_resource_uri: str | None = None

            if path.rstrip("/") == "/v1/mcp/call" and isinstance(parsed_body, dict):
                mcp_tool_name = str(parsed_body.get("tool_name", "") or "")
                if isinstance(parsed_body.get("arguments"), dict):
                    mcp_args = parsed_body["arguments"]
                if mcp_tool_name:
                    required_role = auth_policy.required_role_for_mcp_tool(mcp_tool_name)
                    requires_global_admin = requires_global_admin or auth_policy.is_global_admin_mcp_tool(
                        mcp_tool_name
                    )
            elif (path.startswith("/mcp/http") or path.startswith("/mcp/sse")) and isinstance(parsed_body, dict):
                rpc_method = str(parsed_body.get("method", "") or "")
                rpc_params = parsed_body.get("params") if isinstance(parsed_body.get("params"), dict) else {}
                if rpc_method == "tools/call":
                    mcp_tool_name = str(rpc_params.get("name", "") or "")
                    if isinstance(rpc_params.get("arguments"), dict):
                        mcp_args = rpc_params["arguments"]
                    if mcp_tool_name:
                        required_role = auth_policy.required_role_for_mcp_tool(mcp_tool_name)
                        requires_global_admin = requires_global_admin or auth_policy.is_global_admin_mcp_tool(
                            mcp_tool_name
                        )
                elif rpc_method == "resources/read":
                    mcp_resource_uri = str(rpc_params.get("uri", "") or "")

            if not principal.has_role(required_role):
                service.observability.inc("rbac_denied")
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": f"Forbidden: requires role '{required_role.value}' "
                        f"(caller '{principal.subject}' has {[r.value for r in principal.roles]})"
                    },
                )
            if requires_global_admin and not (
                principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
            ):
                service.observability.inc("rbac_denied")
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": "Forbidden: global cross-tenant operation requires PLATFORM_ADMIN with tenant_id='*'"
                    },
                )

            # 2. Collect ALL scope candidates (query, path, body, MCP arguments, MCP resource URI)
            q_tenant = request.query_params.get("tenant_id")
            q_app = request.query_params.get("app_name")
            q_user = request.query_params.get("user_id")

            b_tenant = parsed_body.get("tenant_id") if isinstance(parsed_body, dict) else None
            b_app = parsed_body.get("app_name") if isinstance(parsed_body, dict) else None
            b_user = parsed_body.get("user_id") if isinstance(parsed_body, dict) else None

            # Reject query-vs-body parameter smuggling (e.g. ?app_name=tenantA:app with body tenantB:app)
            for label, qv, bv in (
                ("tenant_id", q_tenant, b_tenant),
                ("app_name", q_app, b_app),
                ("user_id", q_user, b_user),
            ):
                if qv and bv and str(qv) != str(bv):
                    service.observability.inc("tenant_isolation_denied")
                    return JSONResponse(
                        status_code=403,
                        content={
                            "detail": f"Tenant isolation violation: conflicting '{label}' between query string and body"
                        },
                    )

            scope_checks: list[tuple[str | None, str | None, str | None]] = [
                (q_tenant, q_app, q_user),
                (
                    str(b_tenant) if b_tenant is not None else None,
                    str(b_app) if b_app is not None else None,
                    str(b_user) if b_user is not None else None,
                ),
            ]

            # Path-parameter scopes: `/v1/apps/{tenant_id}/{app_name}` and `/v1/domains/evolve/{app_name}`
            path_parts = [seg for seg in path.strip("/").split("/") if seg]
            if (
                len(path_parts) == 4
                and path_parts[0] == "v1"
                and path_parts[1] == "apps"
                and path_parts[2] not in ("register", "onboard")
            ):
                scope_checks.append((path_parts[2], path_parts[3], None))
            elif (
                len(path_parts) == 4
                and path_parts[0] == "v1"
                and path_parts[1] == "domains"
                and path_parts[2] == "evolve"
            ):
                scope_checks.append((None, path_parts[3], None))

            # MCP tool arguments scope (`/v1/mcp/call`, `/mcp/http`, `/mcp/sse`, including nested `execute_memory_tool`)
            if isinstance(mcp_args, dict):
                scope_checks.append(
                    (
                        str(mcp_args["tenant_id"]) if mcp_args.get("tenant_id") is not None else None,
                        str(mcp_args["app_name"]) if mcp_args.get("app_name") is not None else None,
                        str(mcp_args["user_id"]) if mcp_args.get("user_id") is not None else None,
                    )
                )
                nested_args = mcp_args.get("arguments")
                if mcp_tool_name == "execute_memory_tool" and isinstance(nested_args, dict):
                    scope_checks.append(
                        (
                            str(nested_args["tenant_id"]) if nested_args.get("tenant_id") is not None else None,
                            str(nested_args["app_name"]) if nested_args.get("app_name") is not None else None,
                            str(nested_args["user_id"]) if nested_args.get("user_id") is not None else None,
                        )
                    )

            # MCP resource URI scope (`memory://apps/{tenant_id}/{app_name}/tbox`)
            if mcp_resource_uri and mcp_resource_uri.startswith("memory://apps/"):
                uri_parts = mcp_resource_uri[len("memory://apps/") :].strip("/").split("/")
                if len(uri_parts) >= 2:
                    scope_checks.append((uri_parts[0], uri_parts[1], None))

            try:
                for t_val, a_val, u_val in scope_checks:
                    if t_val or a_val or u_val:
                        auth_policy.authorize_tenant_and_scope(
                            principal,
                            target_tenant_id=t_val,
                            target_app_name=a_val,
                            target_user_id=u_val,
                        )
            except PermissionError as exc:
                service.observability.inc("tenant_isolation_denied")
                return JSONResponse(status_code=403, content={"detail": str(exc)})

            request.state.principal = principal
            ctx_token = set_current_principal(principal)
            try:
                return await call_next(request)
            finally:
                reset_current_principal(ctx_token)

    # ------------------------------------------------------------------------
    # MEMORY INSPECTOR, REVISIONS, WORKING BLOCKS, OBSERVABILITY & CONSOLE UI
    # ------------------------------------------------------------------------
    @app.get(
        "/ui",
        response_class=HTMLResponse,
        tags=["MCP Protocol & Governance UI"],
        summary="Visual Memory & Ontology Governance Console UI",
    )
    async def governance_console_ui() -> HTMLResponse:
        """Serves the bundled Visual Memory & Ontology Governance Console UI."""
        return HTMLResponse(content=CONSOLE_HTML.replace("{{VERSION}}", _api_version))

    @app.get(
        "/v1/memory/items",
        response_model=MemoryItemsListResponse,
        tags=["Human-in-the-Loop Memory Curation & Working Blocks"],
        summary="List stored episodic and cognitive memories for human inspection or editing",
    )
    async def list_memory_items(
        app_name: str,
        user_id: str,
        include_expired: bool = False,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Lists stored episodic & cognitive memories for inspection/editing."""
        items = await service.list_user_memories(
            app_name, user_id, include_expired=include_expired, limit=limit
        )
        return {"count": len(items), "memories": items}

    @app.put(
        "/v1/memory/items/{episode_id}",
        tags=["Human-in-the-Loop Memory Curation & Working Blocks"],
        summary="Manually edit a user memory, re-embed it, and record an immutable MANUAL_EDIT revision",
    )
    async def edit_memory_item(episode_id: str, req: EditMemoryRequest) -> dict[str, Any]:
        """Manually edits a memory, re-embeds it, and records an immutable revision."""
        try:
            return await service.edit_user_memory(
                app_name=req.app_name,
                user_id=req.user_id,
                episode_id=episode_id,
                new_content=req.new_content,
                actor=req.actor,
                reason=req.reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete(
        "/v1/memory/items/{episode_id}",
        tags=["Human-in-the-Loop Memory Curation & Working Blocks"],
        summary="Manually delete a single memory item and record an immutable DELETE revision",
    )
    async def delete_memory_item(
        episode_id: str,
        app_name: str,
        user_id: str,
        actor: str = "operator",
        reason: str = "Manual delete via API",
    ) -> dict[str, Any]:
        """Deletes a single memory record and logs an immutable DELETE revision."""
        try:
            return await service.delete_user_memory(
                app_name=app_name,
                user_id=user_id,
                episode_id=episode_id,
                actor=actor,
                reason=reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(
        "/v1/memory/revisions",
        response_model=MemoryRevisionsListResponse,
        tags=["Human-in-the-Loop Memory Curation & Working Blocks"],
        summary="List immutable memory and graph revision audit records",
    )
    async def list_memory_revisions(
        app_name: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Lists immutable memory revision history (ADD/UPDATE/RESOLVE/EXPIRE/DELETE/MANUAL_EDIT/GRAPH_FACT_INVALIDATE)."""
        revs = await service.async_get_memory_revisions(
            app_name=app_name, user_id=user_id, limit=limit
        )
        return {"count": len(revs), "revisions": [r.model_dump() for r in revs]}

    @app.get(
        "/v1/memory/blocks",
        response_model=WorkingBlocksListResponse,
        tags=["Human-in-the-Loop Memory Curation & Working Blocks"],
        summary="List Letta-style Core Working Memory Blocks for a user and application",
    )
    async def list_working_blocks(app_name: str, user_id: str) -> dict[str, Any]:
        """Lists Letta-style self-editable Core Working Memory Blocks for a user/app."""
        blocks = await service.async_get_working_memory_blocks(app_name, user_id)
        return {"count": len(blocks), "blocks": [b.model_dump() for b in blocks]}

    @app.post(
        "/v1/memory/blocks",
        tags=["Human-in-the-Loop Memory Curation & Working Blocks"],
        summary="Create, replace, or append to a Core Working Memory Block",
    )
    async def upsert_working_block(req: UpsertWorkingBlockRequest) -> dict[str, Any]:
        """Creates, replaces, or appends to a Letta-style Core Working Memory Block."""
        blk = await service.async_upsert_working_memory_block(
            app_name=req.app_name,
            user_id=req.user_id,
            label=req.label,
            value=req.value,
            mode=req.mode,
            max_chars=req.max_chars,
            actor=req.actor,
        )
        return {"status": "saved", "block": blk.model_dump()}

    @app.get(
        "/v1/metrics",
        tags=["Platform & Health"],
        summary="OpenTelemetry-compatible JSON counters and latency percentiles",
    )
    async def get_metrics_json() -> dict[str, Any]:
        """Returns OpenTelemetry-compatible observability counters & latency percentiles."""
        return service.observability.snapshot()

    @app.get(
        "/metrics",
        response_class=PlainTextResponse,
        tags=["Platform & Health"],
        summary="Prometheus text-format telemetry endpoint",
    )
    async def get_metrics_prometheus() -> PlainTextResponse:
        """Returns Prometheus text-format metrics for scraping."""
        return PlainTextResponse(content=service.observability.to_prometheus_text())

    # ------------------------------------------------------------------------
    # UNIFIED MCP LAYER: Co-hosted MCP SSE, Streamable HTTP & Stateless Tool RPC
    # ------------------------------------------------------------------------
    if mount_mcp and mcp_tools is not None and mcp_server is not None:

        @app.get(
            "/v1/mcp/tools",
            tags=["MCP Protocol & Governance UI"],
            summary="Discover co-hosted MCP protocol versions, tools, resources, and prompts",
        )
        async def list_mcp_tools() -> dict[str, Any]:
            """Lists all MCP tools, resources, prompts, and protocol versions exposed by this pod."""
            return {
                "server_name": "adk-composite-memory",
                "protocol_version": "2026-07-28",
                "supported_protocol_versions": [
                    "2026-07-28",
                    "2025-11-25",
                    "2025-06-18",
                    "2025-03-26",
                ],
                "transports": {
                    "sse": "/mcp/sse",
                    "streamable_http": "/mcp/http",
                    "stateless_rpc": "/v1/mcp/call",
                },
                "tools": MemoryMcpServerTools.TOOL_NAMES,
                "resources": MemoryMcpServerTools.RESOURCE_URIS,
                "prompts": MemoryMcpServerTools.PROMPT_NAMES,
            }

        @app.post(
            "/v1/mcp/call",
            tags=["MCP Protocol & Governance UI"],
            summary="Invoke any of the 18 MCP memory tools over stateless HTTP JSON",
        )
        async def call_mcp_tool(req: McpToolCallRequest) -> dict[str, Any]:
            """Stateless Kubernetes-friendly HTTP endpoint to invoke any MCP memory tool."""
            fn = getattr(mcp_tools, req.tool_name, None)
            if fn is None or req.tool_name.startswith("_"):
                raise HTTPException(
                    status_code=404, detail=f"Unknown MCP tool: {req.tool_name}"
                )
            res = await fn(**req.arguments)
            return {"tool_name": req.tool_name, "result": res}

        if hasattr(mcp_server, "sse_app"):
            app.mount("/mcp/sse", mcp_server.sse_app())
        if mcp_http_app is not None:
            async def _auto_lifespan_mcp_http(scope: Any, receive: Any, send: Any) -> None:
                sm = getattr(mcp_server, "session_manager", None)
                if sm is not None and getattr(sm, "_task_group", None) is None:
                    sm._has_started = False
                    async with sm.run():
                        await mcp_http_app(scope, receive, send)
                    sm._has_started = False
                else:
                    await mcp_http_app(scope, receive, send)

            app.mount("/mcp/http", _auto_lifespan_mcp_http)

    return app
