from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from ._adk_types import SearchMemoryResponse
    from .background_tasks import BackgroundTaskManager
    from .governance import AsyncCircuitBreaker, PlatformOntologyRegistrar, TenantRateLimiter
    from .models import (
        DocumentIngestionReport,
        EpisodicRecord,
        ExtractionMode,
        ExtractionProfile,
        GraphEdgeMutation,
        GraphVertexUpsert,
        HarmonicQueryMode,
        MemoryRevisionRecord,
        OntologyAuditLogEntry,
        PlatformTenantContext,
        PlaybookRecord,
        ReasoningTraceStep,
        RetrievalStrategy,
        WorkingMemoryBlock,
    )
    from .ports import (
        EmbeddingAdapter,
        EpisodicStoreAdapter,
        GraphStoreAdapter,
        OntologyExtractorAdapter,
        PlaybookStoreAdapter,
        RegistryStoreAdapter,
        SemanticStoreAdapter,
        SessionStoreAdapter,
    )
    from .security import MemoryObservability
    from .semantic_cache import FactAwareSemanticCache, SemanticIntentRouter

    class _ServiceMixinHost:
        registry: RegistryStoreAdapter
        episodic_store: EpisodicStoreAdapter
        semantic_store: SemanticStoreAdapter
        seed_store: Any
        graph: GraphStoreAdapter
        embedder: EmbeddingAdapter
        extractor: OntologyExtractorAdapter
        playbook_adapter: PlaybookStoreAdapter
        session_store: SessionStoreAdapter
        semantic_cache: FactAwareSemanticCache
        intent_router: SemanticIntentRouter
        background_tasks: BackgroundTaskManager
        circuit_breaker: AsyncCircuitBreaker
        rate_limiter: TenantRateLimiter
        observability: MemoryObservability
        default_tenant_id: str
        max_context_tokens: int
        graph_timeout_sec: float
        sync_outbox_immediately: bool
        default_extraction_mode: ExtractionMode
        fact_distiller_llm_fn: Any
        dlp_scrubber_fn: Any
        memory_revisions: list[MemoryRevisionRecord]
        working_memory_blocks: dict[tuple[str, str, str, str], WorkingMemoryBlock]
        _recorded_trace_history: list[dict[str, Any]]
        _outbox_task: asyncio.Task[None] | None
        _outbox_stop_event: asyncio.Event | None
        _maintenance_task: asyncio.Task[None] | None
        _maintenance_stop_event: asyncio.Event | None
        _maintenance_lock: asyncio.Lock
        _maintenance_last_stats: dict[str, Any] | None
        _pg_lifecycle_tables_ready: bool
        _session_write_locks: dict[tuple[str, str, str, str], asyncio.Lock]
        _recent_content_hashes: dict[tuple[str, str, str], set[str]]

        @property
        def maintenance_worker_running(self) -> bool: ...
        def _pg_lifecycle_store(self) -> Any: ...
        def _scrub_text(self, text: str) -> str: ...
        def _scrub_value(self, value: Any) -> Any: ...
        @staticmethod
        def _is_named_dialogue_author(author: str | None) -> bool: ...
        @staticmethod
        def _compute_turn_content_sha256(
            tenant_id: str,
            app_name: str,
            user_id: str,
            author: str,
            clean_text: str,
        ) -> str: ...
        async def _index_episode_cue_anchors(
            self, ctx: PlatformTenantContext, episodes: Sequence[EpisodicRecord]
        ) -> None: ...
        def _split_tenant_app(self, app_name: str, user_id: str | None = None) -> tuple[str, str]: ...
        async def _extract_entities_and_edges(
            self,
            ctx: PlatformTenantContext,
            sanitized_transcript: list[str],
            source_ep_id: str,
            target_episodes: Sequence[EpisodicRecord] | None = None,
            extraction_profile: ExtractionProfile | None = None,
        ) -> tuple[list[GraphVertexUpsert], list[GraphEdgeMutation]]: ...
        async def add_events_to_memory(self, *args: Any, **kwargs: Any) -> None: ...
        async def enqueue_events_to_memory(self, *args: Any, **kwargs: Any) -> Any: ...
        async def ingest_document(
            self,
            *,
            app_name: str,
            user_id: str,
            content: str | bytes = "",
            content_base64: str | None = None,
            document_title: str = "",
            filename: str = "",
            mime_type: str = "",
            session_id: str | None = None,
            extract_ontology: bool = True,
            register_playbooks: bool = True,
            share_playbooks_in_domain: bool = True,
        ) -> DocumentIngestionReport: ...
        async def search_memory(
            self,
            *,
            app_name: str,
            user_id: str,
            query: str,
            as_of_iso: str | None = None,
            max_hops: int = 2,
            query_mode: HarmonicQueryMode | str = ...,
            retrieval_strategy: RetrievalStrategy | str = ...,
            max_policy_steps: int = 3,
            decompose_query: bool = False,
            enable_relevance_filter: bool = False,
            hydrate_parent_segments: bool = False,
            max_hydration_tokens: int | str | None = None,
            hydrate_session_window: bool = False,
            chronological_order: bool = False,
            topics: Sequence[str] | None = None,
            entities: Sequence[str] | None = None,
            created_after: str | None = None,
            created_before: str | None = None,
            session_id: str | None = None,
            recency_weight: float | None = None,
            recency_half_life_days: float | None = None,
            decay_mode: str | None = None,
            record_rehearsal: bool | None = None,
            policy_llm_fn: Any = None,
            grpo_controller: Any = None,
            query_decomposer_llm_fn: Any = None,
            relevance_filter_llm_fn: Any = None,
            preset: str | None = None,
        ) -> SearchMemoryResponse: ...
        async def record_decision_trace(
            self,
            *,
            app_name: str,
            user_id: str,
            run_id: str,
            session_id: str,
            steps: list[ReasoningTraceStep],
        ) -> None: ...
        async def register_playbook(
            self,
            *,
            app_name: str,
            user_id: str,
            trigger_intent: str,
            workflow_steps: list[str],
            resolution_summary: str,
            share_in_domain: bool = True,
        ) -> PlaybookRecord: ...
        async def list_playbooks(
            self, app_name: str, user_id: str = "system_admin"
        ) -> list[PlaybookRecord]: ...
        async def list_registered_apps(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]: ...
        async def inspect_app_ontology_overflow(self, *args: Any, **kwargs: Any) -> dict[str, Any]: ...
        async def check_readiness(
            self, timeout_sec: float = 2.5, *, include_error_details: bool = False
        ) -> dict[str, Any]: ...
        async def process_outbox_batch(self, batch_size: int = 25) -> int: ...
        async def run_memory_maintenance(
            self,
            *,
            min_episodes_to_compact: int = 4,
            min_overflow_confidence: float = 0.55,
            tenant_filter: str | None = None,
        ) -> dict[str, int]: ...
        async def evolve_app_ontology_from_overflow(
            self,
            app_name: str,
            *,
            min_confidence_to_promote: float = 0.75,
            min_support_count: int = 1,
            registrar: PlatformOntologyRegistrar | None = None,
        ) -> OntologyAuditLogEntry: ...
        async def _ensure_pg_lifecycle_tables(self) -> None: ...
        async def _persist_pg_revision_only(self, rev: MemoryRevisionRecord) -> None: ...
        async def _persist_revision(self, rev: MemoryRevisionRecord) -> None: ...
        async def _fetch_user_episodes_for_reconciliation(
            self,
            ctx: PlatformTenantContext,
            limit: int = 250,
            *,
            include_archived: bool = False,
        ) -> list[EpisodicRecord]: ...
        async def async_get_working_memory_blocks(
            self, app_name: str, user_id: str
        ) -> list[WorkingMemoryBlock]: ...
        async def async_upsert_working_memory_block(
            self,
            *,
            app_name: str,
            user_id: str,
            label: str,
            value: str,
            mode: str = "replace",
            max_chars: int = 2000,
            actor: str = "agent",
        ) -> WorkingMemoryBlock: ...
        async def list_user_memories(
            self,
            app_name: str,
            user_id: str,
            *,
            include_expired: bool = False,
            include_archived: bool = False,
            limit: int = 100,
        ) -> list[dict[str, Any]]: ...
        async def consolidate_managed_session(
            self,
            *,
            app_name: str,
            user_id: str,
            session_id: str,
            background: bool = False,
            max_cas_retries: int = 6,
        ) -> dict[str, Any]: ...
else:

    class _ServiceMixinHost:
        pass
