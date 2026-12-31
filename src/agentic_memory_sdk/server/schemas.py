from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..models import (
    ActiveSessionTurn,
    GraphFactReadResult,
    ReasoningTraceStep,
)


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
    max_hydration_tokens: int | Literal["auto"] | None = None
    hydrate_session_window: bool = False
    chronological_order: bool = False
    topics: list[str] | None = None
    entities: list[str] | None = None
    created_after: str | None = None
    created_before: str | None = None
    session_id: str | None = None
    recency_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    recency_half_life_days: float | None = Field(default=None, gt=0.0)
    decay_mode: Literal["auto", "exponential", "act_r", "none"] | None = None
    record_rehearsal: bool | None = None
    preset: Literal["fast", "balanced", "deep_multihop"] | None = None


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
    recency_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    decay_mode: Literal["auto", "exponential", "act_r", "none"] | None = None
    record_rehearsal: bool | None = None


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


class UpsertSessionCheckpointRequest(BaseModel):
    app_name: str
    user_id: str
    checkpoint_blob_b64: str
    expected_revision: int | None = None
    events: list[ActiveSessionTurn] | None = None
    rolling_summary: str | None = None
    compacted_event_count: int | None = None
    consolidated_event_count: int | None = None
    state: dict[str, Any] | None = None
    ttl_seconds: int | None = None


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


class ReplayOutboxDlqRequest(BaseModel):
    tenant_id: str = "*"
    limit: int = Field(default=100, ge=1, le=5000)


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


class ReadinessComponentStatus(BaseModel):
    status: str
    ready: bool
    adapter: str
    latency_ms: float
    detail: str


class PlatformReadinessResponse(BaseModel):
    status: str
    ready: bool
    circuit_breaker_state: str
    checks: dict[str, ReadinessComponentStatus]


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
    status: str = "PENDING"
    last_error: str | None = None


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

