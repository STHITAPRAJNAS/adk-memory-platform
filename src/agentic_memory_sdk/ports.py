from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from .models import (
    CompiledTBox,
    DomainPackSpec,
    EpisodicRecord,
    ExtractionPayload,
    GraphEdgeMutation,
    GraphFactReadResult,
    GraphVertexUpsert,
    ManagedSessionRecord,
    OntologyAuditLogEntry,
    OutboxOperation,
    PlatformTenantContext,
    PlaybookRecord,
    ReasoningTraceStep,
)


@runtime_checkable
class RegistryStoreAdapter(Protocol):
    """Port for Platform Entitlements & Ontology TBox Registry."""

    async def register_app(
        self,
        tenant_id: str,
        app_name: str,
        read_namespaces: list[str],
        write_namespace: str,
        tbox: CompiledTBox,
    ) -> None: ...

    async def resolve_context(
        self, tenant_id: str, app_name: str, user_id: str
    ) -> PlatformTenantContext: ...


@runtime_checkable
class EpisodicStoreAdapter(Protocol):
    """
    Hexagonal Port for Tier 1 Episodic Memory, Dual-Fidelity Cue Anchors,
    Cognitive Reconciliation Lifecycle, and the Transactional Outbox.
    Implementations:
      - `PostgresPgVectorAdapter` (`PostgresEpisodicAdapter`)
      - `OpenSearchSeedAdapter` (`OpenSearchEpisodicAdapter`)
      - `RedisEpisodicAndSeedAdapter` (`RedisEpisodicAdapter`)
      - `InMemoryUnifiedAdapter` (`InMemoryEpisodicAdapter`)
    """

    async def commit_episodes_and_outbox(
        self,
        ctx: PlatformTenantContext,
        episodes: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
    ) -> None: ...

    async def search_episodes(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 4,
    ) -> list[EpisodicRecord]: ...

    async def fetch_pending_outbox(self, batch_size: int = 25) -> list[OutboxOperation]: ...

    async def mark_outbox_processed(self, outbox_id: str) -> None: ...

    async def mark_outbox_failed(self, outbox_id: str, error_msg: str) -> None: ...

    async def purge_user_data(self, ctx: PlatformTenantContext) -> list[str]:
        """Deletes user episodes/cues and returns purged episode_ids for graph lineage cleanup."""
        ...


@runtime_checkable
class SemanticStoreAdapter(Protocol):
    """
    Hexagonal Port for Tier 2 Semantic Concept/Entity Vector+Lexical Index,
    Entity Resolution Guard (`resolve_existing_vertex_id`), Hybrid RRF Seeding
    (`hybrid_seed_search`), and Layer-3 Semantic Entity Dossiers.
    Can be wired independently from `EpisodicStoreAdapter` and `GraphStoreAdapter`
    (e.g., PostgreSQL Episodic + OpenSearch Semantic + Amazon Neptune / Neo4j Graph).
    Implementations:
      - `PostgresPgVectorAdapter` (`PostgresSemanticAdapter`)
      - `OpenSearchSeedAdapter` (`OpenSearchSemanticAdapter`)
      - `RedisEpisodicAndSeedAdapter` (`RedisSemanticAdapter`)
      - `InMemoryUnifiedAdapter` (`InMemorySemanticAdapter`)
    """

    async def upsert_semantic_seeds(
        self,
        ctx: PlatformTenantContext,
        vertex_upserts: Sequence[GraphVertexUpsert],
    ) -> None: ...

    async def resolve_existing_vertex_id(
        self,
        ctx: PlatformTenantContext,
        entity_class: str,
        canonical_name: str,
        embedding: list[float],
        similarity_threshold: float = 0.91,
    ) -> str | None: ...

    async def hybrid_seed_search(
        self,
        ctx: PlatformTenantContext,
        query_text: str,
        query_embedding: list[float],
        limit: int = 8,
    ) -> list[GraphVertexUpsert]: ...

    async def list_namespace_seeds(
        self,
        ctx: PlatformTenantContext,
        namespace: str,
        limit: int = 200,
    ) -> list[GraphVertexUpsert]: ...

    async def update_seed_dossier(
        self,
        tenant_id: str,
        vertex_id: str,
        dossier_summary: str,
        embedding: list[float] | None = None,
    ) -> bool: ...

    async def purge_user_semantic_seeds(self, ctx: PlatformTenantContext) -> int: ...


@runtime_checkable
class EpisodicAndSeedStoreAdapter(EpisodicStoreAdapter, SemanticStoreAdapter, Protocol):
    """
    Backwards-compatible composite port for unified adapters that implement both
    `EpisodicStoreAdapter` and `SemanticStoreAdapter` on a single storage engine.
    """

    pass


@runtime_checkable
class GraphStoreAdapter(Protocol):
    """
    Hexagonal Port for Tier 2 Bi-Temporal Knowledge Graph (`t_valid`, `t_invalid`)
    & Tier 3 Procedural Reasoning Traces (`AgentRun -> ToolCall -> Entity`).
    Implementations:
      - `NeptuneOpenCypherAdapter` (Amazon Neptune)
      - `Neo4jGraphAdapter` (Neo4j Enterprise / Aura / Community)
      - `PostgresGraphAdapter` (PostgreSQL Bi-Temporal Relational Graph)
      - `RedisGraphAdapter` (Redis Low-Latency Bi-Temporal Graph)
      - `InMemoryUnifiedAdapter` (`InMemoryGraphAdapter`)
    """

    async def upsert_vertices_and_bitemporal_edges(
        self,
        tenant_id: str,
        vertices: Sequence[GraphVertexUpsert],
        edges: Sequence[GraphEdgeMutation],
    ) -> None: ...

    async def expand_active_subgraph(
        self,
        ctx: PlatformTenantContext,
        seed_vertex_ids: Sequence[str],
        as_of_iso: str | None = None,
        max_hops: int = 2,
        limit: int = 25,
    ) -> list[GraphFactReadResult]: ...

    async def record_reasoning_trace(
        self,
        ctx: PlatformTenantContext,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
    ) -> None: ...

    async def purge_episode_lineage(
        self, tenant_id: str, episode_ids: Sequence[str], user_id: str
    ) -> None: ...


@runtime_checkable
class PlaybookStoreAdapter(Protocol):
    """
    Hexagonal Port for Tier 3 Procedural Playbook Caching & Semantic Workflow Recall.
    Implementations:
      - `RedisPlaybookAndWorkingAdapter` (Redis / ElastiCache / MemoryDB / Azure Managed Redis)
      - `PostgresPlaybookAdapter` (PostgreSQL + pgvector)
      - `InMemoryUnifiedAdapter` / `PostgresUnifiedAdapter` / `RedisUnifiedAdapter`
    """

    async def upsert_playbook(self, playbook: PlaybookRecord) -> PlaybookRecord: ...

    async def match_playbooks(
        self,
        tenant_id: str,
        read_namespaces: list[str],
        query_embedding: list[float],
        similarity_threshold: float = 0.65,
        limit: int = 2,
    ) -> list[PlaybookRecord]: ...


@runtime_checkable
class EmbeddingAdapter(Protocol):
    """Hexagonal Port for generating dense vector embeddings."""

    async def embed(self, text: str) -> list[float]: ...


@runtime_checkable
class OntologyExtractorAdapter(Protocol):
    """Hexagonal Port for TBox-constrained LLM / hybrid ontology extraction."""

    async def extract(
        self, transcript: str, tbox: CompiledTBox
    ) -> ExtractionPayload: ...


@runtime_checkable
class SessionStoreAdapter(Protocol):
    """
    Hexagonal Port for Durable Multi-Pod Active Agent Sessions, Rolling Working-Window
    Compaction State, Cross-Session User State, and LangGraph Thread Checkpoints.
    Implementations:
      - `PostgresSessionStoreAdapter` (PostgreSQL with fail-closed `FORCE ROW LEVEL SECURITY`)
      - `RedisSessionStoreAdapter` (Redis with native key TTL expiration)
      - `InMemorySessionStoreAdapter` (Zero-dependency local / test reference store)
    """

    async def upsert_session(
        self,
        tenant_id: str,
        record: ManagedSessionRecord,
        ttl_seconds: int | None = None,
        expected_revision: int | None = None,
    ) -> ManagedSessionRecord: ...

    async def get_session(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> ManagedSessionRecord | None: ...

    async def list_sessions(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str | None = None,
    ) -> list[ManagedSessionRecord]: ...

    async def delete_session(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> bool: ...

    async def get_user_state(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
    ) -> dict[str, Any]: ...

    async def upsert_user_state(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        state_patch: dict[str, Any],
    ) -> dict[str, Any]: ...

    async def purge_user_sessions(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
    ) -> int: ...


@runtime_checkable
class DomainCatalogStoreAdapter(Protocol):
    """
    Hexagonal Port for Durable Multi-Pod Layer-1 Domain Pack Catalog & Ontology Audit Log.
    Implemented by `PostgresPgVectorAdapter`, `RedisRegistryAdapter`, `InMemoryUnifiedAdapter`,
    or any custom `RegistryStoreAdapter` registered via `PlatformAdapterRegistry`.
    """

    async def upsert_domain_pack(
        self, tenant_id: str, pack: DomainPackSpec
    ) -> None: ...

    async def list_domain_packs(
        self, tenant_id: str = "*"
    ) -> list[DomainPackSpec]: ...

    async def append_ontology_audit(
        self, entry: OntologyAuditLogEntry
    ) -> None: ...

    async def list_ontology_audits(
        self, tenant_id: str = "*", limit: int = 200
    ) -> list[OntologyAuditLogEntry]: ...


@runtime_checkable
class MaintenanceCapableEpisodicAdapter(Protocol):
    """
    Optional extension port enabling behind-the-scenes Sleep-Time batch extraction,
    ephemeral chitchat pruning, TTL expiration sweeps, and session compaction on
    any custom or non-SQL `EpisodicStoreAdapter` (e.g., Redis, OpenSearch, Qdrant, MongoDB).
    """

    async def list_episodes_for_maintenance(
        self, tenant_id: str | None = None
    ) -> list[EpisodicRecord]: ...

    async def delete_episodes_by_ids(
        self, tenant_id: str, episode_ids: Sequence[str]
    ) -> int: ...

    async def clear_extraction_pending_flag(
        self, tenant_id: str, episode_ids: Sequence[str]
    ) -> int: ...


@runtime_checkable
class TokenVerifierAdapter(Protocol):
    """
    Hexagonal Auth Port for pluggable Bearer Token Verification (OIDC/JWKS, SAML assertions,
    SPIFFE/SPIRE JWT-SVIDs, or internal IAM tokens).
    """

    async def verify_token(
        self, token: str, *, revoked_jtis: set[str] | None = None
    ) -> Any: ...


@runtime_checkable
class RequestAuthenticatorAdapter(Protocol):
    """
    Hexagonal Auth Port for pluggable HTTP/MCP Request Authentication (Envoy/Istio mTLS headers,
    AWS ALB OIDC headers, Google IAP assertions, or custom API gateways).
    """

    async def authenticate_request(self, headers: Mapping[str, str]) -> Any: ...


@runtime_checkable
class DlpScrubberAdapter(Protocol):
    """
    Hexagonal Governance Port for pluggable Enterprise DLP redaction (e.g., Microsoft Presidio,
    Google Cloud Sensitive Data Protection, AWS Macie, or custom regex/NER pipelines).
    """

    def __call__(self, text: str) -> str: ...


__all__ = [
    "RegistryStoreAdapter",
    "EpisodicStoreAdapter",
    "SemanticStoreAdapter",
    "EpisodicAndSeedStoreAdapter",
    "GraphStoreAdapter",
    "PlaybookStoreAdapter",
    "EmbeddingAdapter",
    "OntologyExtractorAdapter",
    "SessionStoreAdapter",
    "DomainCatalogStoreAdapter",
    "MaintenanceCapableEpisodicAdapter",
    "TokenVerifierAdapter",
    "RequestAuthenticatorAdapter",
    "DlpScrubberAdapter",
    "Any",
]
