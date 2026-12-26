from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

# Graceful import fallback when running outside a Google ADK environment
try:
    from google.adk.events.event import Event
    from google.adk.memory.base_memory_service import (
        BaseMemoryService,
        SearchMemoryResponse,
    )
    from google.adk.memory.memory_entry import MemoryEntry
    from google.adk.sessions.session import Session
    from google.genai import types

    HAS_ADK = True
except ImportError:
    HAS_ADK = False

    @dataclass
    class _Part:
        text: str | None = None

        @classmethod
        def from_text(cls, *, text: str) -> "_Part":
            return cls(text=text)

    @dataclass
    class _Content:
        role: str = "user"
        parts: list[_Part] = field(default_factory=list)

    class _TypesNamespace:
        Part = _Part
        Content = _Content

    types = _TypesNamespace()  # type: ignore

    @dataclass
    class Event:  # type: ignore
        author: str = "user"
        content: Any = None

    @dataclass
    class MemoryEntry:  # type: ignore
        content: Any
        author: str | None = None
        timestamp: str | None = None
        id: str | None = None
        custom_metadata: dict[str, Any] = field(default_factory=dict)

    @dataclass
    class SearchMemoryResponse:  # type: ignore
        memories: list[MemoryEntry] = field(default_factory=list)

    @dataclass
    class Session:  # type: ignore
        id: str
        app_name: str
        user_id: str
        events: list[Event] = field(default_factory=list)

    class BaseMemoryService:  # type: ignore
        pass


from .adapters.redis_playbook import RedisPlaybookAndWorkingAdapter
from .adapters.session_stores import (
    InMemorySessionStoreAdapter,
    PostgresSessionStoreAdapter,
    RedisSessionStoreAdapter,
    StaleSessionRevisionError,
)
from .governance import (
    AsyncCircuitBreaker,
    MemoryReconciliationEngine,
    PIIScrubber,
    PlatformOntologyRegistrar,
    SmartMemoryClassifier,
    TBoxRuntimeValidator,
    TenantRateLimiter,
    TokenBudgetSerializer,
)
from .harmonic import (
    ConceptAbstractionConsolidator,
    HarmonicAtomicFactDistiller,
    HarmonicDistiller,
    HarmonicDocumentProcessor,
    HarmonicFrontierExpander,
    HarmonicQueryDecomposer,
    HarmonicRelevanceFilter,
    HarmonicWeightedRRF,
    IterativePolicyRetriever,
    TopicalConversationSegmenter,
)
from .background_tasks import BackgroundTaskManager
from .models import (
    ActiveSessionTurn,
    AutoDreamConfig,
    AutoDreamReport,
    BackgroundTaskRecord,
    CompiledTBox,
    DecomposedQueryPlan,
    DocumentIngestionReport,
    DomainPackSpec,
    EpisodicRecord,
    ExtractionMode,
    ExtractionPayload,
    ExtractionProfile,
    GraphEdgeMutation,
    GraphFactReadResult,
    GraphVertexUpsert,
    HarmonicCueAnchorRecord,
    HarmonicQueryMode,
    HydratedPromptResponse,
    IntentRouteDecision,
    IntentRouteSpec,
    ManagedSessionRecord,
    MemoryRevisionRecord,
    MemoryScope,
    OntologyAuditLogEntry,
    OutboxOperation,
    PlatformTenantContext,
    PlaybookRecord,
    PolicyRetrievalStep,
    ReasoningTraceStep,
    RelationRule,
    RetrievalStrategy,
    SemanticCacheEntry,
    UpperConceptType,
    WorkingMemoryBlock,
)
from .security import MemoryObservability, MemoryRole, get_current_principal
from .semantic_cache import FactAwareSemanticCache, SemanticIntentRouter
from .ports import (
    EmbeddingAdapter,
    EpisodicAndSeedStoreAdapter,
    EpisodicStoreAdapter,
    GraphStoreAdapter,
    OntologyExtractorAdapter,
    PlaybookStoreAdapter,
    RegistryStoreAdapter,
    SemanticStoreAdapter,
    SessionStoreAdapter,
)

logger = logging.getLogger(__name__)


class CompositeMemoryService(BaseMemoryService):
    """
    Domain-Agnostic, Multi-Tenant Google ADK `BaseMemoryService` Implementation.
    Unifies:
      - Tier 1 (`EpisodicStoreAdapter`): Immutable Dual-Fidelity Episodic Memory & Cue Anchors
      - Tier 2 (`SemanticStoreAdapter` + `GraphStoreAdapter`): Semantic Entity/Concept Seed Index
        + Stratified Ontology-Grounded Bi-Temporal Knowledge Graph (`t_valid`, `t_invalid`)
      - Tier 3 (`PlaybookStoreAdapter` + `GraphStoreAdapter`): Procedural Playbooks & Reasoning Traces
      - Managed Background Task Supervisor & 7-Stage Auto-Dreaming Consolidation Engine
    Decouples agents from underlying storage engines via independent Hexagonal Ports & Adapters.
    """

    def __init__(
        self,
        registry_adapter: RegistryStoreAdapter,
        seed_store_adapter: EpisodicAndSeedStoreAdapter | EpisodicStoreAdapter | None = None,
        graph_adapter: GraphStoreAdapter | None = None,
        embedding_adapter: EmbeddingAdapter | None = None,
        extractor_adapter: OntologyExtractorAdapter | None = None,
        default_tenant_id: str = "t1",
        max_context_tokens: int = 1500,
        graph_timeout_sec: float = 1.5,
        sync_outbox_immediately: bool = True,
        default_extraction_mode: ExtractionMode | str = ExtractionMode.HOT,
        playbook_adapter: PlaybookStoreAdapter | None = None,
        policy_llm_fn: Any = None,
        segmenter_llm_fn: Any = None,
        query_decomposer_llm_fn: Any = None,
        relevance_filter_llm_fn: Any = None,
        fact_distiller_llm_fn: Any = None,
        grpo_controller: Any = None,
        grpo_checkpoint_path: str | None = None,
        *,
        episodic_adapter: EpisodicStoreAdapter | None = None,
        semantic_adapter: SemanticStoreAdapter | None = None,
        session_adapter: SessionStoreAdapter | None = None,
        auto_dream_config: AutoDreamConfig | None = None,
        background_worker_concurrency: int = 2,
        background_queue_max_size: int = 1024,
    ):
        resolved_episodic = episodic_adapter or seed_store_adapter
        resolved_semantic: Any = semantic_adapter or seed_store_adapter
        if resolved_episodic is None or resolved_semantic is None:
            raise ValueError(
                "CompositeMemoryService requires either `seed_store_adapter` (unified) or explicit "
                "`episodic_adapter` and `semantic_adapter` instances."
            )
        if graph_adapter is None or embedding_adapter is None or extractor_adapter is None:
            raise ValueError(
                "CompositeMemoryService requires `graph_adapter`, `embedding_adapter`, and `extractor_adapter`."
            )

        self.registry = registry_adapter
        self.episodic_store: EpisodicStoreAdapter = resolved_episodic
        self.semantic_store: SemanticStoreAdapter = resolved_semantic
        # Backwards-compatible alias pointing to the episodic store adapter
        self.seed_store: Any = resolved_episodic
        self.graph = graph_adapter
        self.embedder = embedding_adapter
        self.extractor = extractor_adapter
        self.default_tenant_id = default_tenant_id
        self.max_context_tokens = max_context_tokens
        self.graph_timeout_sec = graph_timeout_sec
        self.sync_outbox_immediately = sync_outbox_immediately
        self.default_extraction_mode = ExtractionMode(default_extraction_mode)
        self.policy_llm_fn = policy_llm_fn
        self.segmenter_llm_fn = segmenter_llm_fn
        self.query_decomposer_llm_fn = query_decomposer_llm_fn
        self.relevance_filter_llm_fn = relevance_filter_llm_fn
        self.fact_distiller_llm_fn = fact_distiller_llm_fn
        self.grpo_controller = grpo_controller
        eff_grpo_ckpt = grpo_checkpoint_path or os.environ.get("ADK_GRPO_CHECKPOINT_PATH")
        if self.grpo_controller is None and eff_grpo_ckpt:
            from .grpo_policy import GRPORetrievalController

            self.grpo_controller = GRPORetrievalController.load_checkpoint(eff_grpo_ckpt)
        if playbook_adapter is not None:
            self.playbook_adapter: PlaybookStoreAdapter = playbook_adapter
        elif isinstance(resolved_episodic, PlaybookStoreAdapter):
            self.playbook_adapter = resolved_episodic
        else:
            self.playbook_adapter = RedisPlaybookAndWorkingAdapter()
        self.circuit_breaker = AsyncCircuitBreaker(
            failure_threshold=3, recovery_timeout_sec=30.0
        )
        self.rate_limiter = TenantRateLimiter(window_sec=60.0)
        self.observability = MemoryObservability()
        self.memory_revisions: list[MemoryRevisionRecord] = []
        self.working_memory_blocks: dict[tuple[str, str, str, str], WorkingMemoryBlock] = {}
        self._recorded_trace_history: list[dict[str, Any]] = []
        self._outbox_task: asyncio.Task[None] | None = None
        self._outbox_stop_event: asyncio.Event | None = None
        self._maintenance_task: asyncio.Task[None] | None = None
        self._maintenance_stop_event: asyncio.Event | None = None
        self._maintenance_lock = asyncio.Lock()
        self._maintenance_last_stats: dict[str, Any] | None = None
        self._pg_lifecycle_tables_ready: bool = False
        self.last_retrieval_trace: list[PolicyRetrievalStep] = []
        self._recent_content_hashes: dict[tuple[str, str, str], set[str]] = {}
        self._session_write_locks: dict[tuple[str, str, str, str], asyncio.Lock] = {}

        # Auto-wire Hexagonal SessionStoreAdapter (Postgres RLS -> Redis -> InMemory)
        redis_backed_source = next(
            (
                cand
                for cand in (self.episodic_store, self.playbook_adapter, self.registry)
                if getattr(cand, "redis_url", None)
            ),
            None,
        )
        pg_backed_source = self._pg_lifecycle_store()
        if session_adapter is not None:
            self.session_store: SessionStoreAdapter = session_adapter
        elif pg_backed_source is not None:
            self.session_store = PostgresSessionStoreAdapter(pool_source=pg_backed_source)
        elif redis_backed_source is not None:
            self.session_store = RedisSessionStoreAdapter(
                redis_source=redis_backed_source,
                key_prefix=str(getattr(redis_backed_source, "key_prefix", "adk_memory")),
            )
        else:
            self.session_store = InMemorySessionStoreAdapter()

        # Fact-Aware Semantic Cache & Sub-5ms Intent Router (auto-invalidated on fact/episode mutations)
        self.semantic_cache = FactAwareSemanticCache(
            embedder=self.embedder,
            redis_source=redis_backed_source,
        )
        self.intent_router = SemanticIntentRouter(
            embedder=self.embedder,
            semantic_cache=self.semantic_cache,
        )
        self.background_tasks = BackgroundTaskManager(
            self,
            dream_config=auto_dream_config,
            worker_concurrency=background_worker_concurrency,
            max_queue_size=background_queue_max_size,
        )

    @classmethod
    def from_postgres_stack(
        cls,
        dsn: str,
        embedding_adapter: EmbeddingAdapter,
        extractor_adapter: OntologyExtractorAdapter,
        auth_provider: Any = None,
        tls_config: Any = None,
        default_tenant_id: str = "t1",
        default_extraction_mode: ExtractionMode | str = ExtractionMode.HOT,
    ) -> "CompositeMemoryService":
        """
        Creates a single-stack Pure PostgreSQL `CompositeMemoryService` where Registry,
        Tier 1 Episodic, Tier 2 Seed + Bi-Temporal Graph, and Tier 3 Playbooks all run
        on PostgreSQL (`PostgresUnifiedAdapter`) with optional enterprise cloud IAM/mTLS auth.
        """
        from .adapters.postgres_unified import PostgresUnifiedAdapter

        unified = PostgresUnifiedAdapter(
            dsn=dsn,
            auth_provider=auth_provider,
            tls_config=tls_config,
        )
        return cls(
            registry_adapter=unified,
            seed_store_adapter=unified,
            graph_adapter=unified,
            embedding_adapter=embedding_adapter,
            extractor_adapter=extractor_adapter,
            default_tenant_id=default_tenant_id,
            sync_outbox_immediately=True,
            default_extraction_mode=default_extraction_mode,
            playbook_adapter=unified,  # type: ignore[arg-type]
        )

    @classmethod
    def from_redis_stack(
        cls,
        redis_url: str,
        embedding_adapter: EmbeddingAdapter,
        extractor_adapter: OntologyExtractorAdapter,
        auth_provider: Any = None,
        tls_config: Any = None,
        key_prefix: str = "adk_memory",
        default_tenant_id: str = "t1",
        default_extraction_mode: ExtractionMode | str = ExtractionMode.HOT,
    ) -> "CompositeMemoryService":
        """
        Creates a single-stack Pure Redis `CompositeMemoryService` where Registry,
        Tier 1 Episodic, Tier 2 Seed + Bi-Temporal Graph, and Tier 3 Playbooks all run
        on Redis (`RedisUnifiedAdapter`) with optional enterprise cloud IAM/mTLS auth.
        """
        from .adapters.redis_unified import RedisUnifiedAdapter

        unified = RedisUnifiedAdapter(
            redis_url=redis_url,
            key_prefix=key_prefix,
            auth_provider=auth_provider,
            tls_config=tls_config,
        )
        return cls(
            registry_adapter=unified,
            seed_store_adapter=unified,
            graph_adapter=unified,
            embedding_adapter=embedding_adapter,
            extractor_adapter=extractor_adapter,
            default_tenant_id=default_tenant_id,
            sync_outbox_immediately=True,
            default_extraction_mode=default_extraction_mode,
            playbook_adapter=unified,
        )

    @classmethod
    def from_postgres_neptune_stack(
        cls,
        dsn: str,
        neptune_endpoint: dict[str, str] | str,
        embedding_adapter: EmbeddingAdapter,
        extractor_adapter: OntologyExtractorAdapter,
        *,
        region: str = "us-east-1",
        postgres_auth_provider: Any = None,
        postgres_tls_config: Any = None,
        neptune_auth_provider: Any = None,
        redis_url: str | None = None,
        redis_auth_provider: Any = None,
        redis_tls_config: Any = None,
        default_tenant_id: str = "t1",
        default_extraction_mode: ExtractionMode | str = ExtractionMode.HOT,
    ) -> "CompositeMemoryService":
        """
        Creates a readymade `PostgreSQL (pgvector + RLS) + Amazon Neptune` stack:
          - Registry, Tier-1 Dual-Fidelity Episodic/Cue Anchors/Seed Index, Revisions,
            and Transactional Outbox run on PostgreSQL (`PostgresPgVectorAdapter`).
          - Tier-2 Bi-Temporal Ontology Graph & Reasoning Traces run on Amazon Neptune
            openCypher (`NeptuneOpenCypherAdapter`, supporting AWS IAM SigV4 / STS).
          - Tier-3 Procedural Playbooks run on Redis (`RedisPlaybookAndWorkingAdapter`)
            when `redis_url` is provided, or PostgreSQL (`PostgresPlaybookAdapter`) otherwise.
        """
        from .adapters.neptune_cypher import NeptuneOpenCypherAdapter
        from .adapters.postgres_pgvector import PostgresPgVectorAdapter
        from .adapters.postgres_unified import PostgresPlaybookAdapter

        pg_adapter = PostgresPgVectorAdapter(
            dsn=dsn,
            auth_provider=postgres_auth_provider,
            tls_config=postgres_tls_config,
        )
        neptune_adapter = NeptuneOpenCypherAdapter(
            endpoint_by_tenant=neptune_endpoint,
            region=region,
            aws_auth_provider=neptune_auth_provider,
        )
        playbook_adapter: PlaybookStoreAdapter
        if redis_url:
            playbook_adapter = RedisPlaybookAndWorkingAdapter(
                redis_url=redis_url,
                auth_provider=redis_auth_provider,
                tls_config=redis_tls_config,
            )
        else:
            playbook_adapter = PostgresPlaybookAdapter(
                dsn=dsn,
                auth_provider=postgres_auth_provider,
                tls_config=postgres_tls_config,
            )
        return cls(
            registry_adapter=pg_adapter,
            seed_store_adapter=pg_adapter,
            graph_adapter=neptune_adapter,
            embedding_adapter=embedding_adapter,
            extractor_adapter=extractor_adapter,
            default_tenant_id=default_tenant_id,
            sync_outbox_immediately=True,
            default_extraction_mode=default_extraction_mode,
            playbook_adapter=playbook_adapter,
        )

    from_aws_neptune_stack = from_postgres_neptune_stack

    @classmethod
    def from_opensearch_neptune_stack(
        cls,
        *,
        postgres_dsn: str,
        opensearch_hosts: list[dict[str, Any]] | list[str],
        neptune_endpoint: dict[str, str] | str,
        embedding_adapter: EmbeddingAdapter,
        extractor_adapter: OntologyExtractorAdapter,
        region: str = "us-east-1",
        opensearch_http_auth: tuple[str, str] | Any = None,
        opensearch_use_ssl: bool = True,
        opensearch_auth_provider: Any = None,
        opensearch_aws_service: str = "es",
        postgres_auth_provider: Any = None,
        postgres_tls_config: Any = None,
        neptune_auth_provider: Any = None,
        redis_url: str | None = None,
        redis_auth_provider: Any = None,
        redis_tls_config: Any = None,
        registry_adapter: RegistryStoreAdapter | None = None,
        default_tenant_id: str = "t1",
        default_extraction_mode: ExtractionMode | str = ExtractionMode.HOT,
    ) -> "CompositeMemoryService":
        """
        Creates a readymade `PostgreSQL Registry + Amazon OpenSearch Seed/Episodic + Amazon Neptune Graph`
        stack (with optional ElastiCache Redis or PostgreSQL Playbooks).
        """
        from .adapters.neptune_cypher import NeptuneOpenCypherAdapter
        from .adapters.opensearch_seed import OpenSearchSeedAdapter
        from .adapters.postgres_pgvector import PostgresPgVectorAdapter
        from .adapters.postgres_unified import PostgresPlaybookAdapter

        reg_adapter: RegistryStoreAdapter = (
            registry_adapter
            if registry_adapter is not None
            else PostgresPgVectorAdapter(
                dsn=postgres_dsn,
                auth_provider=postgres_auth_provider,
                tls_config=postgres_tls_config,
            )
        )
        os_adapter = OpenSearchSeedAdapter(
            hosts=opensearch_hosts,
            http_auth=opensearch_http_auth,
            use_ssl=opensearch_use_ssl,
            aws_auth_provider=opensearch_auth_provider,
            aws_region=region,
            aws_service=opensearch_aws_service,
        )
        neptune_adapter = NeptuneOpenCypherAdapter(
            endpoint_by_tenant=neptune_endpoint,
            region=region,
            aws_auth_provider=neptune_auth_provider,
        )
        playbook_adapter: PlaybookStoreAdapter
        if redis_url:
            playbook_adapter = RedisPlaybookAndWorkingAdapter(
                redis_url=redis_url,
                auth_provider=redis_auth_provider,
                tls_config=redis_tls_config,
            )
        else:
            playbook_adapter = PostgresPlaybookAdapter(
                dsn=postgres_dsn,
                auth_provider=postgres_auth_provider,
                tls_config=postgres_tls_config,
            )
        return cls(
            registry_adapter=reg_adapter,
            seed_store_adapter=os_adapter,
            graph_adapter=neptune_adapter,
            embedding_adapter=embedding_adapter,
            extractor_adapter=extractor_adapter,
            default_tenant_id=default_tenant_id,
            sync_outbox_immediately=True,
            default_extraction_mode=default_extraction_mode,
            playbook_adapter=playbook_adapter,
        )

    from_aws_opensearch_neptune_stack = from_opensearch_neptune_stack

    @classmethod
    def from_modular_adapters(
        cls,
        *,
        registry_adapter: RegistryStoreAdapter,
        episodic_adapter: EpisodicStoreAdapter,
        semantic_adapter: SemanticStoreAdapter,
        graph_adapter: GraphStoreAdapter,
        playbook_adapter: PlaybookStoreAdapter,
        embedding_adapter: EmbeddingAdapter,
        extractor_adapter: OntologyExtractorAdapter,
        session_adapter: SessionStoreAdapter | None = None,
        default_tenant_id: str = "t1",
        default_extraction_mode: ExtractionMode | str = ExtractionMode.HOT,
        auto_dream_config: AutoDreamConfig | None = None,
    ) -> "CompositeMemoryService":
        """
        Constructs `CompositeMemoryService` by plugging independent Hexagonal Adapters into
        each distinct memory layer (Registry, Episodic, Semantic, Graph, Playbooks, Session, Embedding, Extractor).
        """
        return cls(
            registry_adapter=registry_adapter,
            episodic_adapter=episodic_adapter,
            semantic_adapter=semantic_adapter,
            graph_adapter=graph_adapter,
            playbook_adapter=playbook_adapter,
            embedding_adapter=embedding_adapter,
            extractor_adapter=extractor_adapter,
            session_adapter=session_adapter,
            default_tenant_id=default_tenant_id,
            default_extraction_mode=default_extraction_mode,
            auto_dream_config=auto_dream_config,
        )

    def _pg_lifecycle_store(self) -> Any:
        """Returns the PostgreSQL pool-backed store (`episodic_store`, `semantic_store`, or `registry`), if configured."""
        for cand in (self.episodic_store, self.semantic_store, self.registry):
            if hasattr(cand, "_get_pool"):
                return cand
        return None

    async def _extract_entities_and_edges(
        self,
        ctx: PlatformTenantContext,
        sanitized_transcript: list[str],
        source_ep_id: str,
        target_episodes: Sequence[EpisodicRecord] | None = None,
        extraction_profile: ExtractionProfile | None = None,
    ) -> tuple[list[GraphVertexUpsert], list[GraphEdgeMutation]]:
        """
        Shared extraction helper used by both Hot-Path (`add_events_to_memory`)
        and Batch Sleep-Time Mode (`run_memory_maintenance`).
        Respects per-app `ExtractionProfile` (`full_ontology`, `preferences_only`, `custom_schema`, etc.).
        """
        vertex_upserts: list[GraphVertexUpsert] = []
        edge_mutations: list[GraphEdgeMutation] = []
        eff_profile = extraction_profile or ctx.tbox.extraction_profile
        if not sanitized_transcript or eff_profile in (
            ExtractionProfile.DISCRETE_FACTS,
            ExtractionProfile.ROLLING_SUMMARY,
        ):
            return vertex_upserts, edge_mutations

        eff_ctx = ctx
        if eff_profile == ExtractionProfile.CUSTOM_SCHEMA and ctx.tbox.allow_emergent_overflow:
            strict_tbox = ctx.tbox.model_copy(update={"allow_emergent_overflow": False})
            eff_ctx = ctx.model_copy(update={"tbox": strict_tbox})

        try:
            raw_extraction = await self.extractor.extract(
                "\n".join(sanitized_transcript), eff_ctx.tbox
            )
            if eff_profile == ExtractionProfile.PREFERENCES_ONLY:
                kept_ents = []
                kept_ent_names: set[str] = set()
                cog_upper = {
                    UpperConceptType.PREFERENCE.value,
                    UpperConceptType.GUARDRAIL.value,
                    UpperConceptType.LESSON.value,
                    UpperConceptType.GOAL.value,
                }
                for ent in raw_extraction.entities:
                    if (
                        SmartMemoryClassifier.is_user_scoped_entity(ent, eff_ctx.tbox)
                        or eff_ctx.tbox.resolve_upper_class(ent.entity_class) in cog_upper
                        or ent.scope == MemoryScope.USER_GLOBAL
                    ):
                        kept_ents.append(ent)
                        kept_ent_names.add(ent.canonical_name)
                kept_facts = []
                for f in raw_extraction.facts:
                    if SmartMemoryClassifier.is_user_scoped_fact(f, kept_ent_names) or (
                        f.source_entity in kept_ent_names or f.target_entity in kept_ent_names
                    ):
                        kept_facts.append(f)
                        for ename, ecls in (
                            (f.source_entity, f.source_class),
                            (f.target_entity, f.target_class),
                        ):
                            if ename not in kept_ent_names:
                                from .models import ExtractedEntity

                                kept_ents.append(
                                    ExtractedEntity(
                                        canonical_name=ename,
                                        entity_class=ecls,
                                        summary=f.fact_summary,
                                        confidence=f.confidence,
                                        scope=f.scope,
                                    )
                                )
                                kept_ent_names.add(ename)
                raw_extraction = raw_extraction.model_copy(
                    update={"entities": kept_ents, "facts": kept_facts}
                )
            elif eff_profile == ExtractionProfile.CUSTOM_SCHEMA:
                allowed_cls = set(eff_ctx.tbox.classes.keys())
                allowed_rel = set(eff_ctx.tbox.relations.keys())
                filtered_ents = [
                    e for e in raw_extraction.entities if e.entity_class in allowed_cls
                ]
                filtered_names = {e.canonical_name for e in filtered_ents}
                filtered_facts = [
                    f
                    for f in raw_extraction.facts
                    if f.predicate in allowed_rel
                    and f.source_entity in filtered_names
                    and f.target_entity in filtered_names
                ]
                raw_extraction = raw_extraction.model_copy(
                    update={"entities": filtered_ents, "facts": filtered_facts}
                )

            if (
                raw_extraction.is_ephemeral_chitchat
                and not raw_extraction.entities
                and not raw_extraction.facts
                and target_episodes
            ):
                for ep in target_episodes:
                    ep.metadata["ephemeral"] = True
                    if raw_extraction.classification_reason:
                        ep.metadata["ephemeral_reason"] = (
                            raw_extraction.classification_reason
                        )
            elif target_episodes and not raw_extraction.is_ephemeral_chitchat:
                extracted_ent_names = [
                    e.canonical_name for e in raw_extraction.entities if e.canonical_name
                ]
                # Enrich target episodes with ontology-aware Harmonic Primary Abstraction, Cue Anchors & Entities
                for ep in target_episodes:
                    if (
                        ep.metadata.get("ephemeral")
                        or ep.metadata.get("is_atomic_fact")
                        or ep.metadata.get("is_parent_segment")
                    ):
                        continue
                    enriched_abs, enriched_cues = HarmonicDistiller.distill(
                        ep.content_text, payload=raw_extraction
                    )
                    if enriched_abs and enriched_abs != ep.primary_abstraction:
                        ep.primary_abstraction = enriched_abs
                        ep.metadata["primary_abstraction"] = enriched_abs
                    if raw_extraction.primary_abstraction.strip():
                        ep.embedding = await self.embedder.embed(ep.primary_abstraction)
                    if enriched_cues:
                        merged_cues = list(dict.fromkeys([*ep.cue_anchors, *enriched_cues]))[:5]
                        ep.cue_anchors = merged_cues
                        ep.metadata["cue_anchors"] = merged_cues
                    if extracted_ent_names:
                        prev_ents = list(ep.metadata.get("entities") or [])
                        ep.metadata["entities"] = list(
                            dict.fromkeys([*prev_ents, *extracted_ent_names])
                        )

            routed_entities, routed_facts = TBoxRuntimeValidator.validate_and_partition(
                eff_ctx, raw_extraction
            )

            name_to_vertex_id: dict[str, str] = {}
            cleaned_entities = [
                (ent, target_ns, PIIScrubber.scrub(ent.summary))
                for ent, target_ns in routed_entities
            ]
            ent_vectors = await asyncio.gather(
                *(
                    self.embedder.embed(f"{ent.canonical_name}: {clean_summary}")
                    for ent, _target_ns, clean_summary in cleaned_entities
                )
            )
            for (ent, target_ns, clean_summary), ent_vec in zip(
                cleaned_entities, ent_vectors
            ):
                existing_vid = await self.semantic_store.resolve_existing_vertex_id(
                    ctx, ent.entity_class, ent.canonical_name, ent_vec
                )
                vid = existing_vid or GraphVertexUpsert.deterministic_id(
                    ctx.tenant_id, target_ns, ent.entity_class, ent.canonical_name
                )
                name_to_vertex_id[ent.canonical_name] = vid

                vertex_upserts.append(
                    GraphVertexUpsert(
                        vertex_id=vid,
                        tenant_id=ctx.tenant_id,
                        namespace=target_ns,
                        entity_class=ent.entity_class,
                        upper_class=ctx.tbox.resolve_upper_class(ent.entity_class),
                        canonical_name=ent.canonical_name,
                        summary=clean_summary,
                        embedding=ent_vec,
                    )
                )

            for fact, target_ns, is_func in routed_facts:
                src_vid = name_to_vertex_id.get(fact.source_entity)
                tgt_vid = name_to_vertex_id.get(fact.target_entity)
                if not src_vid or not tgt_vid or src_vid == tgt_vid:
                    continue

                edge_mutations.append(
                    GraphEdgeMutation(
                        edge_id=f"e_{uuid.uuid4().hex[:16]}",
                        tenant_id=ctx.tenant_id,
                        namespace=target_ns,
                        source_vertex_id=src_vid,
                        target_vertex_id=tgt_vid,
                        predicate=fact.predicate,
                        fact_summary=PIIScrubber.scrub(fact.fact_summary),
                        is_functional=is_func,
                        confidence=fact.confidence,
                        source_episode_id=source_ep_id,
                        source_app=ctx.app_name,
                        user_id=ctx.user_id,
                        t_valid=fact.valid_from or GraphEdgeMutation.model_fields["t_valid"].default_factory(),  # type: ignore
                    )
                )
        except Exception as exc:
            logger.warning(
                "Ontology extraction failed; committing episodic memory only: %s", exc
            )
        return vertex_upserts, edge_mutations

    def _split_tenant_app(
        self, app_name: str, user_id: str | None = None
    ) -> tuple[str, str]:
        principal = get_current_principal()
        if ":" in app_name:
            t_id, a_name = app_name.split(":", 1)
        else:
            # When authenticated, a bare app_name resolves to the caller's OWN tenant (never `default_tenant_id`!)
            if principal is not None and principal.tenant_id != "*":
                t_id, a_name = principal.tenant_id, app_name
            else:
                t_id, a_name = self.default_tenant_id, app_name

        if principal is not None:
            is_global_admin = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
            )
            if not is_global_admin:
                if t_id != principal.tenant_id:
                    raise PermissionError(
                        f"Tenant isolation violation: principal tenant '{principal.tenant_id}' "
                        f"cannot access tenant '{t_id}'"
                    )
                if (
                    principal.allowed_apps is not None
                    and a_name not in principal.allowed_apps
                    and f"{t_id}:{a_name}" not in principal.allowed_apps
                ):
                    raise PermissionError(
                        f"App scope violation: principal '{principal.subject}' not allowed on app '{a_name}'"
                    )
                if (
                    principal.allowed_users is not None
                    and user_id is not None
                    and user_id not in principal.allowed_users
                ):
                    raise PermissionError(
                        f"User scope violation: principal '{principal.subject}' not allowed on user '{user_id}'"
                    )
        return t_id, a_name

    # ========================================================================
    # ADK CONTRACT 1: Full Session Ingestion
    # ========================================================================
    async def add_session_to_memory(self, session: Session) -> None:
        await self.add_events_to_memory(
            app_name=session.app_name,
            user_id=session.user_id,
            events=session.events,
            session_id=session.id,
        )

    # ========================================================================
    # ADK CONTRACT 2: Delta Event Ingestion (Hot-Path OR Sleep-Time Batch Mode)
    # ========================================================================
    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: dict[str, Any] | None = None,
        defer_extraction: bool | None = None,
        extraction_mode: ExtractionMode | str | None = None,
        extraction_profile: ExtractionProfile | str | None = None,
        segment_topically: bool = False,
        segmenter_llm_fn: Any = None,
        extract_atomic_facts: bool = False,
        fact_distiller_llm_fn: Any = None,
        consolidate_concepts: bool = True,
    ) -> None:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)

        if not self.rate_limiter.check_and_record(
            ctx.tenant_id, ctx.app_name, max_rpm=ctx.max_rpm
        ):
            raise RuntimeError(
                f"Rate limit exceeded for tenant='{ctx.tenant_id}', app='{ctx.app_name}' (max_rpm={ctx.max_rpm})"
            )

        eff_profile = (
            ExtractionProfile(extraction_profile)
            if extraction_profile is not None
            else ctx.tbox.extraction_profile
        )
        if extraction_mode is not None:
            should_defer = ExtractionMode(extraction_mode) == ExtractionMode.SLEEP_TIME
        elif defer_extraction is not None:
            should_defer = defer_extraction
        else:
            should_defer = (
                ctx.tbox.extraction_mode == ExtractionMode.SLEEP_TIME
                or self.default_extraction_mode == ExtractionMode.SLEEP_TIME
            )
        if eff_profile in (ExtractionProfile.DISCRETE_FACTS, ExtractionProfile.ROLLING_SUMMARY):
            should_defer = False

        episodic_records: list[EpisodicRecord] = []
        sanitized_transcript: list[str] = []
        reconciliation_pool: list[EpisodicRecord] | None = None
        batch_episode_by_id: dict[str, EpisodicRecord] = {}
        pending_reconciliation_patches: list[dict[str, Any]] = []
        pending_revisions: list[MemoryRevisionRecord] = []
        reconcile_total_ms = 0.0
        reconcile_noop_count = 0
        reconcile_updated_count = 0
        ingested_turn_count = 0
        hash_scope_key = (ctx.tenant_id, ctx.app_name, ctx.user_id)
        seen_hashes = self._recent_content_hashes.setdefault(hash_scope_key, set())

        # 1. Scrub PII/Secrets, SHA-256 content-hash pre-dedup, and embed raw episodic chunks
        prev_text: str | None = None
        session_turn_idx = 0
        for ev in events:
            if not getattr(ev, "content", None) or not getattr(ev.content, "parts", None):
                continue
            raw_text = "\n".join(
                p.text for p in ev.content.parts if getattr(p, "text", None)
            )
            if not raw_text.strip():
                continue

            clean_text = PIIScrubber.scrub(raw_text)
            author = getattr(ev, "author", None) or "agent"
            is_ephemeral = SmartMemoryClassifier.is_ephemeral_turn(
                clean_text, preceding_text=prev_text
            )
            prev_text = clean_text

            norm_turn = " ".join(clean_text.strip().lower().split())
            content_sha256 = hashlib.sha256(
                f"{ctx.tenant_id}:{ctx.app_name}:{ctx.user_id}:{author.lower()}:{norm_turn}".encode(
                    "utf-8"
                )
            ).hexdigest()

            # Zero-cost SHA-256 Pre-Dedup BEFORE calling embedder or LLM extractor
            if not is_ephemeral and ctx.tbox.enable_content_hash_dedup:
                if reconciliation_pool is None:
                    fetched_eps = await self._fetch_user_episodes_for_reconciliation(ctx)
                    reconciliation_pool = [
                        ep.model_copy(update={"metadata": dict(ep.metadata)})
                        for ep in fetched_eps
                    ]
                    self.observability.inc("reconciliation_db_fetches")
                    for existing_ep in reconciliation_pool:
                        if existing_ep.metadata.get("reconciled_status") in ("SUPERSEDED", "RESOLVED"):
                            continue
                        ex_hash = existing_ep.metadata.get("content_sha256")
                        if ex_hash:
                            seen_hashes.add(str(ex_hash))
                if content_sha256 in seen_hashes:
                    self.observability.inc("content_hash_dedup_hits")
                    reconcile_noop_count += 1
                    continue

            ep_meta = dict(custom_metadata or {})
            ep_meta["session_turn_index"] = session_turn_idx
            ep_meta["content_sha256"] = content_sha256
            ep_meta["extraction_profile"] = eff_profile.value
            session_turn_idx += 1
            cog_types: list[str] = []
            primary_abs = ""
            cue_list: list[str] = []
            if is_ephemeral:
                ep_meta["ephemeral"] = True
            else:
                cog = SmartMemoryClassifier.classify_cognitive_markers(clean_text)
                cog_types = list(cog["cognitive_types"])
                if cog_types:
                    ep_meta["cognitive_types"] = cog_types
                if cog["pinned_cognitive"]:
                    ep_meta["pinned_cognitive"] = True
                if should_defer:
                    ep_meta["extraction_pending"] = True
                primary_abs, cue_list = HarmonicDistiller.distill(clean_text)
                if primary_abs:
                    ep_meta["primary_abstraction"] = primary_abs
                if cue_list:
                    ep_meta["cue_anchors"] = list(cue_list)
                # Structured topics & entity tags for filtered hybrid retrieval
                inferred_topics = list(
                    dict.fromkeys(
                        [
                            *(ep_meta.get("topics") or []),
                            *cog_types,
                            *([c.split()[0].lower() for c in cue_list if c.strip()]),
                        ]
                    )
                )
                if inferred_topics:
                    ep_meta["topics"] = inferred_topics
                if ep_meta.get("entities"):
                    ep_meta["entities"] = list(dict.fromkeys(ep_meta["entities"]))

            # Dual-Fidelity Indexing:
            # 1) Keep full speaker-attributed turn semantics on `ep.embedding` so primary vector search
            #    never suffers truncation or cross-turn topic dilution.
            # 2) Index concise `[Entity + Aspect]` `cue_anchors` in `harmonic_cue_anchors`
            #    and link `prev_episode_id` / `next_episode_id` for session-window hydration.
            is_named_dialogue = bool(
                author
                and author.lower()
                not in (
                    "user",
                    "agent",
                    "assistant",
                    "system",
                    "document_ingestor",
                    "segment_summary",
                )
            )
            embed_input = f"{author}: {clean_text}" if is_named_dialogue else clean_text
            vec = await self.embedder.embed(embed_input)

            now_dt = datetime.now(timezone.utc)
            explicit_exp = ep_meta.get("expires_at")
            computed_exp = (
                str(explicit_exp)
                if explicit_exp
                else MemoryReconciliationEngine.compute_default_expiration(
                    now_dt, cog_types, ctx.tbox.retention_policy
                )
            )
            if computed_exp:
                ep_meta["expires_at"] = computed_exp

            # Free-text cognitive reconciliation (ADD / UPDATE / RESOLVE / NOOP)
            # Single DB fetch per batch: reconcile against and mutate an in-memory working set.
            reconcile_decision = None
            if not is_ephemeral:
                t_rec0 = time.perf_counter()
                if reconciliation_pool is None:
                    fetched_eps = await self._fetch_user_episodes_for_reconciliation(ctx)
                    reconciliation_pool = [
                        ep.model_copy(update={"metadata": dict(ep.metadata)})
                        for ep in fetched_eps
                    ]
                    self.observability.inc("reconciliation_db_fetches")
                reconcile_decision = MemoryReconciliationEngine.reconcile_episode(
                    clean_text,
                    reconciliation_pool,
                    new_primary_abstraction=primary_abs,
                )
                reconcile_total_ms += (time.perf_counter() - t_rec0) * 1000.0
                if reconcile_decision.action == "NOOP":
                    reconcile_noop_count += 1
                    continue
                if reconcile_decision.action in ("UPDATE", "RESOLVE") and reconcile_decision.target_episode_id:
                    target_id = reconcile_decision.target_episode_id
                    action_val = reconcile_decision.action
                    status_val = "SUPERSEDED" if action_val == "UPDATE" else "RESOLVED"
                    exp_iso = (
                        datetime.now(timezone.utc)
                        + timedelta(days=ctx.tbox.retention_policy.completed_goal_ttl_days)
                    ).isoformat()
                    prev_content: str | None = None
                    for pool_ep in reconciliation_pool:
                        if pool_ep.episode_id == target_id:
                            prev_content = pool_ep.content_text
                            pool_ep.metadata["reconciled_status"] = status_val
                            if action_val == "RESOLVE":
                                pool_ep.expires_at = exp_iso
                                pool_ep.metadata["expires_at"] = exp_iso
                            break

                    if target_id in batch_episode_by_id:
                        intra_ep = batch_episode_by_id[target_id]
                        intra_ep.metadata["reconciled_status"] = status_val
                        if action_val == "RESOLVE":
                            intra_ep.expires_at = exp_iso
                            intra_ep.metadata["expires_at"] = exp_iso
                    else:
                        pending_reconciliation_patches.append(
                            {
                                "episode_id": target_id,
                                "action": action_val,
                                "status": status_val,
                                "expires_at": exp_iso if action_val == "RESOLVE" else None,
                                "unlink_cues": action_val == "UPDATE",
                            }
                        )

                    pending_revisions.append(
                        MemoryRevisionRecord(
                            tenant_id=ctx.tenant_id,
                            app_name=ctx.app_name,
                            user_id=ctx.user_id,
                            memory_id=target_id,
                            action="UPDATE" if action_val == "UPDATE" else "RESOLVE",
                            previous_content=prev_content,
                            new_content=reconcile_decision.merged_content or clean_text,
                            reason=reconcile_decision.reason,
                            actor="memory_reconciliation_engine",
                        )
                    )
                    ep_meta["reconciled_from_episode_id"] = target_id
                    ep_meta["reconciliation_action"] = action_val
                    reconcile_updated_count += 1

            ep = EpisodicRecord(
                tenant_id=ctx.tenant_id,
                app_name=ctx.app_name,
                user_id=ctx.user_id,
                session_id=session_id or "default_session",
                namespace=ctx.app_private_namespace,
                author=author,
                content_text=clean_text,
                primary_abstraction=primary_abs,
                cue_anchors=cue_list,
                embedding=vec,
                created_at=now_dt,
                expires_at=computed_exp,
                metadata=ep_meta,
            )
            episodic_records.append(ep)
            batch_episode_by_id[ep.episode_id] = ep
            if not is_ephemeral and reconciliation_pool is not None:
                reconciliation_pool.append(
                    ep.model_copy(update={"metadata": dict(ep.metadata)})
                )
            pending_revisions.append(
                MemoryRevisionRecord(
                    tenant_id=ctx.tenant_id,
                    app_name=ctx.app_name,
                    user_id=ctx.user_id,
                    memory_id=ep.episode_id,
                    action="ADD",
                    new_content=clean_text,
                    reason=(
                        reconcile_decision.reason
                        if reconcile_decision
                        else "Ephemeral turn stored"
                    ),
                    actor=author,
                )
            )
            ingested_turn_count += 1
            if not is_ephemeral:
                if len(seen_hashes) > 2048:
                    seen_hashes.clear()
                seen_hashes.add(content_sha256)
                sanitized_transcript.append(f"{author}: {clean_text}")

        if reconciliation_pool is not None:
            self.observability.observe_latency("reconciliation_ms", reconcile_total_ms)
        if reconcile_noop_count:
            self.observability.inc("reconcile_noop", reconcile_noop_count)

        if not episodic_records:
            return

        # Link consecutive non-ephemeral turns within this session batch bidirectionally
        seq_non_eph = [ep for ep in episodic_records if not ep.metadata.get("ephemeral")]
        for seq_i, seq_ep in enumerate(seq_non_eph):
            if seq_i > 0:
                seq_ep.metadata["prev_episode_id"] = seq_non_eph[seq_i - 1].episode_id
            if seq_i + 1 < len(seq_non_eph):
                seq_ep.metadata["next_episode_id"] = seq_non_eph[seq_i + 1].episode_id

        # 1b. Optional Topical Conversation Segmentation & Atomic-Fact <-> Parent-Segment Linking
        topical_segments_count = 0
        atomic_facts_count = 0
        eff_fact_llm_fn = fact_distiller_llm_fn or self.fact_distiller_llm_fn
        if segment_topically or extract_atomic_facts:
            non_ephemeral_eps = [
                ep for ep in episodic_records if not ep.metadata.get("ephemeral")
            ]
            if non_ephemeral_eps:
                turn_dicts = [
                    {
                        "author": ep.author,
                        "text": ep.content_text,
                        "timestamp": ep.metadata.get("turn_timestamp"),
                    }
                    for ep in non_ephemeral_eps
                ]
                segments = await TopicalConversationSegmenter.segment_turns(
                    turn_dicts,
                    embedder=self.embedder,
                    segmenter_llm_fn=segmenter_llm_fn or self.segmenter_llm_fn,
                )
                parent_segments_to_add: list[EpisodicRecord] = []
                fact_tasks: list[tuple[list[EpisodicRecord], str | None, int, Any]] = []
                ref_ts = str(
                    (custom_metadata or {}).get("session_date")
                    or (custom_metadata or {}).get("reference_timestamp")
                    or ""
                ).strip()

                for seg in segments:
                    seg_children = [
                        non_ephemeral_eps[i]
                        for i in seg.turn_indices
                        if 0 <= i < len(non_ephemeral_eps)
                    ]
                    if not seg_children:
                        continue
                    first_turn_idx = int(seg_children[0].metadata.get("session_turn_index", 0) or 0)
                    parent_id: str | None = None
                    if len(seg_children) >= 2:
                        parent_id = str(uuid.uuid4())
                        child_ids = [c.episode_id for c in seg_children]
                        seg_cues = HarmonicDistiller.distill_cue_anchors(
                            seg.combined_text, primary_abstraction=seg.topic
                        )
                        seg_vec = await self.embedder.embed(seg.topic or seg.combined_text)
                        parent_meta = {
                            **(custom_metadata or {}),
                            "is_parent_segment": True,
                            "segment_index": seg.segment_index,
                            "segment_topic": seg.topic,
                            "shift_reason": seg.shift_reason,
                            "child_episode_ids": child_ids,
                            "session_turn_index": first_turn_idx,
                            "primary_abstraction": seg.topic,
                            "cue_anchors": seg_cues,
                        }
                        parent_ep = EpisodicRecord(
                            episode_id=parent_id,
                            tenant_id=ctx.tenant_id,
                            app_name=ctx.app_name,
                            user_id=ctx.user_id,
                            session_id=session_id or seg_children[0].session_id,
                            namespace=ctx.app_private_namespace,
                            author="segment_summary",
                            content_text=f"[TOPICAL_EPISODE: {seg.topic}]\n{seg.combined_text}",
                            primary_abstraction=seg.topic,
                            cue_anchors=seg_cues,
                            embedding=seg_vec,
                            metadata=parent_meta,
                        )
                        for child_ep in seg_children:
                            child_ep.metadata["parent_segment_id"] = parent_id
                            child_ep.metadata["segment_topic"] = seg.topic
                        parent_segments_to_add.append(parent_ep)

                    if extract_atomic_facts:
                        fact_tasks.append((seg_children, parent_id, first_turn_idx, seg.combined_text))

                if parent_segments_to_add:
                    episodic_records.extend(parent_segments_to_add)
                    topical_segments_count = len(parent_segments_to_add)

                if extract_atomic_facts and fact_tasks:
                    distill_conc = max(
                        1, int(os.environ.get("ADK_FACT_DISTILL_CONCURRENCY", "2"))
                    )
                    fact_sem = asyncio.Semaphore(distill_conc)

                    async def _distill_one(seg_txt: str):
                        async with fact_sem:
                            return await HarmonicAtomicFactDistiller.distill_segment(
                                seg_txt,
                                reference_timestamp=ref_ts,
                                llm_fn=eff_fact_llm_fn,
                            )

                    distilled_lists = await asyncio.gather(
                        *[_distill_one(stxt) for (_ch, _pid, _tidx, stxt) in fact_tasks]
                    )
                    staged_facts: list[tuple[list[EpisodicRecord], str | None, int, str, str, list[str]]] = []
                    for (seg_children, parent_id, first_turn_idx, _stxt), facts in zip(
                        fact_tasks, distilled_lists
                    ):
                        for f_item in facts:
                            clean_idx = PIIScrubber.scrub(f_item.index)
                            clean_ft = PIIScrubber.scrub(f_item.fact_text)
                            clean_cues = [PIIScrubber.scrub(c) for c in f_item.cues if c.strip()]
                            staged_facts.append(
                                (seg_children, parent_id, first_turn_idx, clean_idx, clean_ft, clean_cues)
                            )

                    if staged_facts:
                        if consolidate_concepts:
                            consolidated_facts = ConceptAbstractionConsolidator.consolidate_staged_batch(
                                staged_facts
                            )
                        else:
                            consolidated_facts = [
                                (ch, [pid] if pid else [], tidx, c_idx, c_ft, cc)
                                for (ch, pid, tidx, c_idx, c_ft, cc) in staged_facts
                            ]

                        prepared_facts: list[tuple[list[str], list[str], int, str, str, list[str], str | None]] = []
                        for seg_children, p_ids, first_turn_idx, c_idx, c_ft, c_cues in consolidated_facts:
                            src_eids = [c.episode_id for c in seg_children]
                            merged_pids = list(p_ids)
                            merged_ft = c_ft
                            merged_cues = list(c_cues)
                            superseded_fact_id: str | None = None

                            if consolidate_concepts and reconciliation_pool is not None:
                                prior_fact = ConceptAbstractionConsolidator.find_cross_session_concept_match(
                                    c_idx=c_idx,
                                    c_ft=c_ft,
                                    c_cues=c_cues,
                                    reconciliation_pool=reconciliation_pool,
                                )
                                if prior_fact is not None:
                                    norm_prior = " ".join(prior_fact.content_text.strip().lower().split())
                                    norm_curr = " ".join(c_ft.strip().lower().split())
                                    if norm_curr == norm_prior:
                                        reconcile_noop_count += 1
                                        continue
                                    superseded_fact_id = prior_fact.episode_id
                                    merged_ft = ConceptAbstractionConsolidator.merge_fact_sentences(
                                        prior_fact.content_text, c_ft
                                    )
                                    prev_cues = prior_fact.cue_anchors or list(
                                        prior_fact.metadata.get("cue_anchors") or []
                                    )
                                    merged_cues = list(
                                        dict.fromkeys([*prev_cues, *merged_cues])
                                    )[:6]
                                    prev_srcs = list(prior_fact.metadata.get("source_episode_ids") or [])
                                    src_eids = list(dict.fromkeys([*prev_srcs, *src_eids]))
                                    prev_pids = list(prior_fact.metadata.get("parent_segment_ids") or [])
                                    if (
                                        isinstance(prior_fact.metadata.get("parent_segment_id"), str)
                                        and prior_fact.metadata["parent_segment_id"] not in prev_pids
                                    ):
                                        prev_pids.append(prior_fact.metadata["parent_segment_id"])
                                    merged_pids = list(dict.fromkeys([*prev_pids, *merged_pids]))

                                    prior_fact.metadata["reconciled_status"] = "SUPERSEDED"
                                    if superseded_fact_id in batch_episode_by_id:
                                        batch_episode_by_id[superseded_fact_id].metadata[
                                            "reconciled_status"
                                        ] = "SUPERSEDED"
                                    else:
                                        pending_reconciliation_patches.append(
                                            {
                                                "episode_id": superseded_fact_id,
                                                "action": "UPDATE",
                                                "status": "SUPERSEDED",
                                                "expires_at": None,
                                                "unlink_cues": True,
                                            }
                                        )
                                    pending_revisions.append(
                                        MemoryRevisionRecord(
                                            tenant_id=ctx.tenant_id,
                                            app_name=ctx.app_name,
                                            user_id=ctx.user_id,
                                            memory_id=superseded_fact_id,
                                            action="CONSOLIDATE_CONCEPT",
                                            previous_content=prior_fact.content_text,
                                            new_content=merged_ft,
                                            reason=f"Consolidated evolving concept '{c_idx}' across sessions",
                                            actor="concept_abstraction_consolidator",
                                        )
                                    )
                                    self.observability.inc("concepts_consolidated")

                            prepared_facts.append(
                                (
                                    src_eids,
                                    merged_pids,
                                    first_turn_idx,
                                    c_idx,
                                    merged_ft,
                                    merged_cues,
                                    superseded_fact_id,
                                )
                            )

                        if prepared_facts:
                            fact_vecs = await asyncio.gather(
                                *[
                                    self.embedder.embed(f"{c_idx}: {m_ft}")
                                    for (_se, _pids, _tidx, c_idx, m_ft, _mc, _sup) in prepared_facts
                                ]
                            )
                            for (
                                src_eids,
                                merged_pids,
                                first_turn_idx,
                                c_idx,
                                m_ft,
                                m_cues,
                                sup_id,
                            ), f_vec in zip(prepared_facts, fact_vecs):
                                f_meta: dict[str, Any] = {
                                    **(custom_metadata or {}),
                                    "is_atomic_fact": True,
                                    "source_episode_ids": src_eids,
                                    "session_turn_index": first_turn_idx,
                                    "primary_abstraction": c_idx,
                                    "cue_anchors": m_cues,
                                }
                                if merged_pids:
                                    f_meta["parent_segment_id"] = merged_pids[-1]
                                    f_meta["parent_segment_ids"] = merged_pids
                                if sup_id:
                                    f_meta["consolidated_from_episode_id"] = sup_id
                                fact_ep = EpisodicRecord(
                                    tenant_id=ctx.tenant_id,
                                    app_name=ctx.app_name,
                                    user_id=ctx.user_id,
                                    session_id=session_id or "default_session",
                                    namespace=ctx.app_private_namespace,
                                    author="atomic_fact",
                                    content_text=m_ft,
                                    primary_abstraction=c_idx,
                                    cue_anchors=m_cues,
                                    embedding=f_vec,
                                    metadata=f_meta,
                                )
                                episodic_records.append(fact_ep)
                                batch_episode_by_id[fact_ep.episode_id] = fact_ep
                                if reconciliation_pool is not None:
                                    reconciliation_pool.append(
                                        fact_ep.model_copy(update={"metadata": dict(fact_ep.metadata)})
                                    )
                                pending_revisions.append(
                                    MemoryRevisionRecord(
                                        tenant_id=ctx.tenant_id,
                                        app_name=ctx.app_name,
                                        user_id=ctx.user_id,
                                        memory_id=fact_ep.episode_id,
                                        action="ADD",
                                        new_content=m_ft,
                                        reason="Distilled decontextualized atomic fact from conversation segment",
                                        actor="atomic_fact_distiller",
                                    )
                                )
                                atomic_facts_count += 1

        # 2. Hot-Path Mode vs. Sleep-Time Deferred Mode & ExtractionProfile Routing
        vertex_upserts: list[GraphVertexUpsert] = []
        edge_mutations: list[GraphEdgeMutation] = []

        if eff_profile == ExtractionProfile.ROLLING_SUMMARY and sanitized_transcript:
            eff_sid = session_id or "default_session"
            summary_snippet = " | ".join(sanitized_transcript)[:900]
            rolling_text = f"[ROLLING_SESSION_SUMMARY ({eff_sid})]: {summary_snippet}"
            rolling_vec = await self.embedder.embed(rolling_text)
            rolling_abs, rolling_cues = HarmonicDistiller.distill(rolling_text)
            rolling_ep = EpisodicRecord(
                tenant_id=ctx.tenant_id,
                app_name=ctx.app_name,
                user_id=ctx.user_id,
                session_id=eff_sid,
                namespace=ctx.app_private_namespace,
                author="rolling_summarizer",
                content_text=rolling_text,
                primary_abstraction=rolling_abs,
                cue_anchors=rolling_cues,
                embedding=rolling_vec,
                metadata={
                    **(custom_metadata or {}),
                    "is_summary": True,
                    "is_rolling_summary": True,
                    "extraction_profile": eff_profile.value,
                    "primary_abstraction": rolling_abs,
                    "cue_anchors": rolling_cues,
                },
            )
            episodic_records.append(rolling_ep)

        if sanitized_transcript and not should_defer and eff_profile not in (
            ExtractionProfile.DISCRETE_FACTS,
            ExtractionProfile.ROLLING_SUMMARY,
        ):
            vertex_upserts, edge_mutations = await self._extract_entities_and_edges(
                ctx=ctx,
                sanitized_transcript=sanitized_transcript,
                source_ep_id=episodic_records[-1].episode_id,
                target_episodes=episodic_records,
                extraction_profile=eff_profile,
            )

        # 3. Build Transactional Outbox Operation for Graph Store
        outbox_op = None
        if vertex_upserts or edge_mutations:
            outbox_op = OutboxOperation(
                tenant_id=ctx.tenant_id,
                operation_type="UPSERT_GRAPH_BATCH",
                payload={
                    "vertices": [
                        v.model_dump(exclude={"embedding"}) for v in vertex_upserts
                    ],
                    "edges": [e.model_dump() for e in edge_mutations],
                },
            )

        # 4. Pre-compute cue anchor embeddings & commit all writes in ONE atomic transaction
        await self._commit_ingestion_transaction(
            ctx=ctx,
            episodic_records=episodic_records,
            vertex_upserts=vertex_upserts,
            outbox_op=outbox_op,
            reconciliation_patches=pending_reconciliation_patches,
            revisions=pending_revisions,
        )
        self.observability.inc("episodes_ingested", ingested_turn_count)
        if reconcile_updated_count:
            self.observability.inc("reconcile_updated", reconcile_updated_count)
        if topical_segments_count:
            self.observability.inc("topical_segments_created", topical_segments_count)
        if atomic_facts_count:
            self.observability.inc("atomic_facts_distilled", atomic_facts_count)

        if self.sync_outbox_immediately and outbox_op is not None:
            await self.process_outbox_batch(batch_size=10)
        elif outbox_op is not None:
            self.background_tasks.notify_outbox()
        await self.semantic_cache.bump_mutation_watermark(
            ctx.tenant_id,
            user_id=ctx.user_id,
            entity_names=[v.canonical_name for v in vertex_upserts],
        )
        self.background_tasks.notify_write_activity(ingested_turn_count)

    async def _build_episode_cue_anchor_records(
        self, ctx: PlatformTenantContext, episodes: Sequence[EpisodicRecord]
    ) -> list[HarmonicCueAnchorRecord]:
        """Embeds novel cue anchor phrases before opening the storage write transaction."""
        if not hasattr(self.episodic_store, "upsert_cue_anchors") and not hasattr(
            self.episodic_store, "commit_ingestion_batch"
        ):
            return []
        cue_to_ep_ids: dict[str, list[str]] = {}
        cue_display: dict[str, str] = {}
        for ep in episodes:
            if ep.metadata.get("ephemeral") or ep.metadata.get("reconciled_status") == "SUPERSEDED":
                continue
            for raw_cue in ep.cue_anchors:
                norm = " ".join(raw_cue.strip().lower().split())
                if not norm:
                    continue
                cue_display.setdefault(norm, raw_cue.strip())
                cue_to_ep_ids.setdefault(norm, []).append(ep.episode_id)
        if not cue_to_ep_ids:
            return []
        norms = list(cue_to_ep_ids.keys())
        vecs = await asyncio.gather(*(self.embedder.embed(cue_display[n]) for n in norms))
        return [
            HarmonicCueAnchorRecord(
                cue_id=HarmonicCueAnchorRecord.deterministic_id(
                    ctx.tenant_id, ctx.app_name, ctx.user_id, cue_display[n]
                ),
                tenant_id=ctx.tenant_id,
                app_name=ctx.app_name,
                user_id=ctx.user_id,
                namespace=ctx.app_private_namespace,
                cue_text=cue_display[n],
                embedding=vec,
                linked_episode_ids=cue_to_ep_ids[n],
            )
            for n, vec in zip(norms, vecs)
        ]

    async def _commit_ingestion_transaction(
        self,
        *,
        ctx: PlatformTenantContext,
        episodic_records: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
        reconciliation_patches: Sequence[dict[str, Any]] = (),
        revisions: Sequence[MemoryRevisionRecord] = (),
    ) -> None:
        """
        Pre-embeds cue anchors and commits reconciliation patches, episodes, seed vertices,
        cue anchors, memory revisions, and the transactional outbox atomically.
        """
        cue_records = await self._build_episode_cue_anchor_records(ctx, episodic_records)
        t_commit0 = time.perf_counter()
        split_semantic = self.semantic_store is not self.episodic_store
        episodic_vertices: Sequence[GraphVertexUpsert] = (
            () if split_semantic else vertex_upserts
        )
        if split_semantic and vertex_upserts:
            await self.semantic_store.upsert_semantic_seeds(ctx, vertex_upserts)

        if hasattr(self.episodic_store, "commit_ingestion_batch"):
            await getattr(self.episodic_store, "commit_ingestion_batch")(
                ctx,
                episodes=episodic_records,
                vertex_upserts=episodic_vertices,
                outbox_op=outbox_op,
                cue_anchors=cue_records,
                reconciliation_patches=reconciliation_patches,
                revisions=revisions,
            )
            self.memory_revisions.extend(revisions)
            if (
                revisions
                and not hasattr(self.episodic_store, "_get_pool")
                and self._pg_lifecycle_store() is not None
            ):
                for rev in revisions:
                    await self._persist_pg_revision_only(rev)
        else:
            # Fallback for custom third-party adapters implementing only `commit_episodes_and_outbox`
            for patch in reconciliation_patches:
                if hasattr(self.episodic_store, "patch_episode_metadata"):
                    fb_patch = dict(patch.get("metadata_patch") or {})
                    if patch.get("status"):
                        fb_patch.setdefault("reconciled_status", str(patch["status"]))
                    if patch.get("expires_at"):
                        fb_patch.setdefault("expires_at", str(patch["expires_at"]))
                    await getattr(self.episodic_store, "patch_episode_metadata")(
                        ctx,
                        str(patch["episode_id"]),
                        fb_patch,
                    )
                if patch.get("unlink_cues") and hasattr(self.episodic_store, "unlink_episodes_from_cues"):
                    await getattr(self.episodic_store, "unlink_episodes_from_cues")(
                        ctx, [str(patch["episode_id"])]
                    )
            await self.episodic_store.commit_episodes_and_outbox(
                ctx, episodic_records, episodic_vertices, outbox_op
            )
            if cue_records and hasattr(self.episodic_store, "upsert_cue_anchors"):
                await getattr(self.episodic_store, "upsert_cue_anchors")(ctx, cue_records)
            for rev in revisions:
                await self._persist_revision(rev)
        self.observability.observe_latency(
            "atomic_commit_ms", (time.perf_counter() - t_commit0) * 1000.0
        )
        if cue_records:
            self.observability.inc("cue_anchors_indexed", len(cue_records))

    async def _index_episode_cue_anchors(
        self, ctx: PlatformTenantContext, episodes: Sequence[EpisodicRecord]
    ) -> None:
        """Embeds and persists many-to-many Harmonic Cue Anchors linking cues -> episode_ids."""
        records = await self._build_episode_cue_anchor_records(ctx, episodes)
        if not records or not hasattr(self.episodic_store, "upsert_cue_anchors"):
            return
        await getattr(self.episodic_store, "upsert_cue_anchors")(ctx, records)
        self.observability.inc("cue_anchors_indexed", len(records))

    # ========================================================================
    # ADK CONTRACT 3: Direct Memory Entry Ingestion
    # ========================================================================
    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: dict[str, Any] | None = None,
    ) -> None:
        synthetic_events = [
            Event(author=m.author or "user", content=m.content)
            for m in memories
            if getattr(m, "content", None)
        ]
        await self.add_events_to_memory(
            app_name=app_name,
            user_id=user_id,
            events=synthetic_events,
            custom_metadata=custom_metadata,
        )

    async def ingest_document(
        self,
        *,
        app_name: str,
        user_id: str,
        content: str | bytes = "",
        content_base64: str | None = None,
        document_title: str = "Document",
        filename: str = "",
        mime_type: str = "",
        session_id: str | None = None,
        extract_ontology: bool = True,
        register_playbooks: bool = True,
        share_playbooks_in_domain: bool = True,
    ) -> DocumentIngestionReport:
        """
        Hierarchical Multi-Format Document & Runbook Ingestion (`DocumentMemoryBuilder` upgrade).

        Parses Markdown, Text, HTML, CSV/TSV, JSON, YAML, Word (`.docx`), PowerPoint (`.pptx`),
        Excel (`.xlsx`), and PDF (`.pdf`) into hierarchical `Document > H1 > H2` sections:
          - Factual sections -> Harmonic Episodic Memories + Tier-2 Bi-Temporal Ontology Graph
          - Procedural SOP/Runbook sections -> Harmonic Episodic Memories + Tier-3 `PlaybookRecord`s
        """
        import base64

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        if not self.rate_limiter.check_and_record(
            ctx.tenant_id, ctx.app_name, max_rpm=ctx.max_rpm
        ):
            raise RuntimeError(
                f"Rate limit exceeded for tenant='{ctx.tenant_id}', app='{ctx.app_name}'"
            )

        raw_input: str | bytes
        if content_base64:
            raw_input = base64.b64decode(content_base64)
        else:
            raw_input = content

        fmt, entries = HarmonicDocumentProcessor.build_section_entries(
            raw_input,
            document_title=PIIScrubber.scrub(document_title),
            filename=filename,
            mime_type=mime_type,
        )
        if not entries:
            return DocumentIngestionReport(
                document_title=document_title,
                format_detected=fmt,
                sections_processed=0,
                factual_memories_ingested=0,
                procedural_playbooks_registered=0,
            )

        doc_session = session_id or f"doc_{uuid.uuid4().hex[:10]}"
        episodic_records: list[EpisodicRecord] = []
        pending_doc_revisions: list[MemoryRevisionRecord] = []
        pending_playbooks: list[tuple[str, list[str], str]] = []
        sanitized_transcript: list[str] = []
        playbook_ids: list[str] = []
        factual_cnt = 0
        procedural_cnt = 0

        for entry in entries:
            clean_body = PIIScrubber.scrub(entry.content_text)
            clean_abs = PIIScrubber.scrub(entry.primary_abstraction)
            clean_cues = [PIIScrubber.scrub(c) for c in entry.cue_anchors if c.strip()]
            vec = await self.embedder.embed(clean_abs or clean_body)
            ep = EpisodicRecord(
                tenant_id=ctx.tenant_id,
                app_name=ctx.app_name,
                user_id=ctx.user_id,
                session_id=doc_session,
                namespace=ctx.app_private_namespace,
                author="document_ingestor",
                content_text=clean_body,
                primary_abstraction=clean_abs,
                cue_anchors=clean_cues,
                embedding=vec,
                metadata={
                    "document_title": document_title,
                    "filename": filename,
                    "format": fmt,
                    "hierarchy_path": entry.hierarchy_path,
                    "memory_type": entry.memory_type,
                    "primary_abstraction": clean_abs,
                    "cue_anchors": clean_cues,
                },
            )
            episodic_records.append(ep)
            sanitized_transcript.append(clean_body)
            pending_doc_revisions.append(
                MemoryRevisionRecord(
                    tenant_id=ctx.tenant_id,
                    app_name=ctx.app_name,
                    user_id=ctx.user_id,
                    memory_id=ep.episode_id,
                    action="ADD",
                    new_content=clean_body,
                    reason=f"Ingested {entry.memory_type} document section '{entry.hierarchy_path}'",
                    actor="document_ingestor",
                )
            )

            if entry.memory_type == "procedural":
                procedural_cnt += 1
                if register_playbooks and entry.workflow_steps:
                    pending_playbooks.append(
                        (
                            PIIScrubber.scrub(entry.hierarchy_path),
                            [PIIScrubber.scrub(s) for s in entry.workflow_steps],
                            PIIScrubber.scrub(entry.summary),
                        )
                    )
            else:
                factual_cnt += 1

        vertex_upserts: list[GraphVertexUpsert] = []
        edge_mutations: list[GraphEdgeMutation] = []
        if extract_ontology and sanitized_transcript:
            vertex_upserts, edge_mutations = await self._extract_entities_and_edges(
                ctx=ctx,
                sanitized_transcript=sanitized_transcript,
                source_ep_id=episodic_records[-1].episode_id,
                target_episodes=None,
            )

        outbox_op = None
        if vertex_upserts or edge_mutations:
            outbox_op = OutboxOperation(
                tenant_id=ctx.tenant_id,
                operation_type="UPSERT_GRAPH_BATCH",
                payload={
                    "vertices": [
                        v.model_dump(exclude={"embedding"}) for v in vertex_upserts
                    ],
                    "edges": [e.model_dump() for e in edge_mutations],
                },
            )

        await self._commit_ingestion_transaction(
            ctx=ctx,
            episodic_records=episodic_records,
            vertex_upserts=vertex_upserts,
            outbox_op=outbox_op,
            revisions=pending_doc_revisions,
        )
        self.observability.inc("episodes_ingested", len(episodic_records))

        for trig_intent, wf_steps, res_summary in pending_playbooks:
            pb = await self.register_playbook(
                app_name=f"{ctx.tenant_id}:{ctx.app_name}",
                user_id=ctx.user_id,
                trigger_intent=trig_intent,
                workflow_steps=wf_steps,
                resolution_summary=res_summary,
                share_in_domain=share_playbooks_in_domain,
            )
            playbook_ids.append(pb.playbook_id)

        if self.sync_outbox_immediately and outbox_op is not None:
            await self.process_outbox_batch(batch_size=10)
        elif outbox_op is not None:
            self.background_tasks.notify_outbox()
        self.background_tasks.notify_write_activity(max(1, len(episodic_records)))

        self.observability.inc("documents_ingested")
        return DocumentIngestionReport(
            document_title=document_title,
            format_detected=fmt,
            sections_processed=len(entries),
            factual_memories_ingested=factual_cnt,
            procedural_playbooks_registered=len(playbook_ids),
            episode_ids=[ep.episode_id for ep in episodic_records],
            playbook_ids=playbook_ids,
        )

    # ========================================================================
    # ADK CONTRACT 4: Hybrid Read Path with Circuit Breaker & Token Budgeter
    # ========================================================================
    async def _match_playbooks_hybrid(
        self, ctx: PlatformTenantContext, query_text: str, query_vec: list[float]
    ) -> list[PlaybookRecord]:
        try:
            return await self.playbook_adapter.match_playbooks(
                ctx.tenant_id, ctx.read_namespaces, query_vec, query_text=query_text  # type: ignore[call-arg]
            )
        except TypeError:
            return await self.playbook_adapter.match_playbooks(
                ctx.tenant_id, ctx.read_namespaces, query_vec
            )

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        as_of_iso: str | None = None,
        max_hops: int = 2,
        query_mode: HarmonicQueryMode | str = HarmonicQueryMode.BOTH,
        retrieval_strategy: RetrievalStrategy | str = RetrievalStrategy.HARMONIC_RRF,
        max_policy_steps: int = 3,
        decompose_query: bool = False,
        enable_relevance_filter: bool = False,
        hydrate_parent_segments: bool = False,
        max_hydration_tokens: int | None = None,
        hydrate_session_window: bool = False,
        chronological_order: bool = False,
        topics: Sequence[str] | None = None,
        entities: Sequence[str] | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        session_id: str | None = None,
        recency_weight: float | None = None,
        recency_half_life_days: float | None = None,
        policy_llm_fn: Any = None,
        grpo_controller: Any = None,
        query_decomposer_llm_fn: Any = None,
        relevance_filter_llm_fn: Any = None,
    ) -> SearchMemoryResponse:
        resp, _trace = await self.search_memory_with_trace(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_iso,
            max_hops=max_hops,
            query_mode=query_mode,
            retrieval_strategy=retrieval_strategy,
            max_policy_steps=max_policy_steps,
            decompose_query=decompose_query,
            enable_relevance_filter=enable_relevance_filter,
            hydrate_parent_segments=hydrate_parent_segments,
            max_hydration_tokens=max_hydration_tokens,
            hydrate_session_window=hydrate_session_window,
            chronological_order=chronological_order,
            topics=topics,
            entities=entities,
            created_after=created_after,
            created_before=created_before,
            session_id=session_id,
            recency_weight=recency_weight,
            recency_half_life_days=recency_half_life_days,
            policy_llm_fn=policy_llm_fn,
            grpo_controller=grpo_controller,
            query_decomposer_llm_fn=query_decomposer_llm_fn,
            relevance_filter_llm_fn=relevance_filter_llm_fn,
        )
        return resp

    async def search_memory_with_trace(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        as_of_iso: str | None = None,
        max_hops: int = 2,
        query_mode: HarmonicQueryMode | str = HarmonicQueryMode.BOTH,
        retrieval_strategy: RetrievalStrategy | str = RetrievalStrategy.HARMONIC_RRF,
        max_policy_steps: int = 3,
        decompose_query: bool = False,
        enable_relevance_filter: bool = False,
        hydrate_parent_segments: bool = False,
        max_hydration_tokens: int | None = None,
        hydrate_session_window: bool = False,
        chronological_order: bool = False,
        topics: Sequence[str] | None = None,
        entities: Sequence[str] | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        session_id: str | None = None,
        recency_weight: float | None = None,
        recency_half_life_days: float | None = None,
        policy_llm_fn: Any = None,
        grpo_controller: Any = None,
        query_decomposer_llm_fn: Any = None,
        relevance_filter_llm_fn: Any = None,
    ) -> tuple[SearchMemoryResponse, list[PolicyRetrievalStep]]:
        import time as _time

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        q_mode = HarmonicQueryMode(query_mode)
        strategy = RetrievalStrategy(retrieval_strategy)
        q_vec = await self.embedder.embed(query)
        retrieval_trace: list[PolicyRetrievalStep] = []

        eff_policy_llm_fn = policy_llm_fn or self.policy_llm_fn
        eff_decomposer_llm_fn = query_decomposer_llm_fn or self.query_decomposer_llm_fn
        eff_filter_llm_fn = relevance_filter_llm_fn or self.relevance_filter_llm_fn

        # 1. Dual-Fidelity Episodic Retrieval (Single-Pass Weighted RRF OR Iterative / GRPO Policy)
        if strategy in (RetrievalStrategy.ITERATIVE_POLICY, RetrievalStrategy.GRPO_POLICY):
            eff_grpo = None
            if strategy == RetrievalStrategy.GRPO_POLICY:
                eff_grpo = grpo_controller or self.grpo_controller
                if eff_grpo is None:
                    from .grpo_policy import GRPORetrievalController

                    if self.grpo_controller is None:
                        self.grpo_controller = GRPORetrievalController()
                    eff_grpo = self.grpo_controller
            policy_retriever = IterativePolicyRetriever(
                seed_store=self.episodic_store,  # type: ignore[arg-type]
                embedder=self.embedder,
                max_steps=max_policy_steps,
                policy_llm_fn=eff_policy_llm_fn if eff_grpo is None else None,
                grpo_controller=eff_grpo,
            )
            (seeds, matched_playbooks), (episodes, retrieval_trace) = await asyncio.gather(
                asyncio.gather(
                    self.semantic_store.hybrid_seed_search(ctx, query, q_vec, limit=8),
                    self._match_playbooks_hybrid(ctx, query, q_vec),
                ),
                policy_retriever.retrieve(
                    ctx=ctx,
                    query=query,
                    query_mode=q_mode,
                    top_k=6,
                    decompose_query=decompose_query,
                    enable_relevance_filter=enable_relevance_filter,
                    hydrate_parent_segments=hydrate_parent_segments,
                    max_hydration_tokens=max_hydration_tokens,
                    collapse_covered_children=hydrate_parent_segments,
                    hydrate_session_window=hydrate_session_window,
                    chronological_order=chronological_order,
                    query_decomposer_llm_fn=eff_decomposer_llm_fn,
                    relevance_filter_llm_fn=eff_filter_llm_fn,
                ),
            )
            # Expand Tier-2 Graph seeds for any RE_QUERY pointer targets or decomposed sub-queries
            seen_seed_ids = {s.vertex_id for s in seeds}
            for step in retrieval_trace:
                if step.action == "RE_QUERY" and step.query and step.query != query:
                    rq_vec = await self.embedder.embed(step.query)
                    extra_seeds = await self.semantic_store.hybrid_seed_search(
                        ctx, step.query, rq_vec, limit=4
                    )
                    for es in extra_seeds:
                        if es.vertex_id not in seen_seed_ids:
                            seeds.append(es)
                            seen_seed_ids.add(es.vertex_id)
                elif step.action == "DECOMPOSE_QUERY" and "|" in step.query:
                    for sub_q in [s.strip() for s in step.query.split("|") if s.strip()]:
                        if sub_q != query:
                            sq_vec = await self.embedder.embed(sub_q)
                            extra_seeds = await self.semantic_store.hybrid_seed_search(
                                ctx, sub_q, sq_vec, limit=4
                            )
                            for es in extra_seeds:
                                if es.vertex_id not in seen_seed_ids:
                                    seeds.append(es)
                                    seen_seed_ids.add(es.vertex_id)
            self.observability.inc("policy_retrievals")
        else:
            plan: DecomposedQueryPlan | None = None
            if decompose_query:
                td = _time.perf_counter()
                plan = await HarmonicQueryDecomposer.decompose(
                    query, llm_fn=eff_decomposer_llm_fn
                )
                retrieval_trace.append(
                    PolicyRetrievalStep(
                        step=0,
                        action="DECOMPOSE_QUERY",
                        query=" | ".join(plan.sub_queries),
                        working_set_count=0,
                        frontier_size=0,
                        reason=f"Decomposed into {len(plan.sub_queries)} sub-queries and {len(plan.exact_phrases)} exact phrases",
                        duration_ms=round((_time.perf_counter() - td) * 1000.0, 2),
                    )
                )

            if plan is not None and (plan.is_compound or len(plan.sub_queries) > 1 or plan.exact_phrases):
                has_struct_filter = bool(topics or entities or created_after or created_before or session_id)
                ep_coro = HarmonicWeightedRRF.retrieve_multi_query(
                    ctx=ctx,
                    seed_store=self.episodic_store,
                    embedder=self.embedder,
                    plan=plan,
                    query_mode=q_mode,
                    limit=20 if has_struct_filter else 6,
                )
            else:
                has_struct_filter = bool(topics or entities or created_after or created_before or session_id)
                ep_coro = HarmonicWeightedRRF.retrieve_episodes(
                    ctx=ctx,
                    seed_store=self.episodic_store,
                    embedder=self.embedder,
                    query_text=query,
                    query_embedding=q_vec,
                    query_mode=q_mode,
                    limit=20 if has_struct_filter else 5,
                )

            seeds, episodes, matched_playbooks = await asyncio.gather(
                self.semantic_store.hybrid_seed_search(ctx, query, q_vec, limit=8),
                ep_coro,
                self._match_playbooks_hybrid(ctx, query, q_vec),
            )
            if plan is not None and len(plan.sub_queries) > 1:
                seen_seed_ids = {s.vertex_id for s in seeds}
                for sub_q in plan.sub_queries[:4]:
                    if sub_q != query:
                        sq_vec = await self.embedder.embed(sub_q)
                        extra_seeds = await self.semantic_store.hybrid_seed_search(
                            ctx, sub_q, sq_vec, limit=4
                        )
                        for es in extra_seeds:
                            if es.vertex_id not in seen_seed_ids:
                                seeds.append(es)
                                seen_seed_ids.add(es.vertex_id)

            if hydrate_parent_segments and episodes:
                th = _time.perf_counter()
                expander = HarmonicFrontierExpander(
                    seed_store=self.episodic_store, embedder=self.embedder
                )
                episodes, parent_ids = await expander.hydrate_parent_segments(
                    ctx,
                    episodes,
                    query=query,
                    max_hydration_tokens=max_hydration_tokens,
                    collapse_covered_children=True,
                )
                if parent_ids:
                    retrieval_trace.append(
                        PolicyRetrievalStep(
                            step=len(retrieval_trace),
                            action="HYDRATE_PARENTS",
                            query=query,
                            working_set_count=len(episodes),
                            frontier_size=0,
                            added_ids=parent_ids,
                            reason=f"Hydrated {len(parent_ids)} linked parent topical conversation segment(s)",
                            duration_ms=round((_time.perf_counter() - th) * 1000.0, 2),
                        )
                    )

            if enable_relevance_filter and episodes:
                tf = _time.perf_counter()
                before_cnt = len(episodes)
                episodes, dropped_cnt = await HarmonicRelevanceFilter.filter_and_rerank(
                    query=query,
                    episodes=episodes,
                    decomposed_plan=plan,
                    llm_fn=eff_filter_llm_fn,
                )
                retrieval_trace.append(
                    PolicyRetrievalStep(
                        step=len(retrieval_trace),
                        action="RELEVANCE_FILTER",
                        query=query,
                        working_set_count=len(episodes),
                        frontier_size=0,
                        reason=f"1-3 relevance filter kept {len(episodes)}/{before_cnt} memories (dropped {dropped_cnt} score=1 noise)",
                        duration_ms=round((_time.perf_counter() - tf) * 1000.0, 2),
                    )
                )
        self.last_retrieval_trace = retrieval_trace

        graph_facts: list[GraphFactReadResult] = []
        degraded_mode = False

        # 2. Circuit-Breaker Protected Graph Subgraph Traversal
        if seeds and self.circuit_breaker.allow_request():
            try:
                seed_ids = [s.vertex_id for s in seeds]
                graph_facts = await asyncio.wait_for(
                    self.graph.expand_active_subgraph(
                        ctx, seed_ids, as_of_iso=as_of_iso, max_hops=max_hops, limit=25
                    ),
                    timeout=self.graph_timeout_sec,
                )
                self.circuit_breaker.record_success()
            except Exception as exc:
                logger.error(
                    "Graph adapter failed or timed out; degrading to seed summaries: %s",
                    exc,
                )
                self.circuit_breaker.record_failure()
                degraded_mode = True
        elif seeds:
            degraded_mode = True

        # Edge Case: If Graph is down, synthesize fallback facts from Seed Index summaries
        if degraded_mode and seeds:
            graph_facts = [
                GraphFactReadResult(
                    source_name=s.canonical_name,
                    source_class=s.entity_class,
                    predicate="HAS_SUMMARY",
                    target_name=s.entity_class,
                    target_class=s.upper_class,
                    fact_summary=s.summary,
                    t_valid="SEED_CACHE",
                    t_invalid="ACTIVE",
                    namespace=s.namespace,
                    confidence=0.8,
                )
                for s in seeds
            ]

        # Filter out TTL-expired or superseded episodes, apply structured metadata/date/entity filters,
        # and blend exponential recency-decay scoring before token-budgeted serialization.
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        norm_topics = [t.strip().lower() for t in (topics or []) if t and t.strip()]
        norm_entities = [e.strip().lower() for e in (entities or []) if e and e.strip()]

        def _parse_iso_bound(val: str | None) -> datetime | None:
            if not val or not val.strip():
                return None
            raw_v = val.strip()
            if raw_v.endswith("Z"):
                raw_v = raw_v[:-1] + "+00:00"
            dt_v = datetime.fromisoformat(raw_v)
            return dt_v if dt_v.tzinfo is not None else dt_v.replace(tzinfo=timezone.utc)

        dt_after = _parse_iso_bound(created_after)
        dt_before = _parse_iso_bound(created_before)

        if norm_entities or dt_after or dt_before:
            filtered_facts: list[GraphFactReadResult] = []
            for gf in graph_facts:
                if norm_entities:
                    hay_f = f"{gf.source_name} {gf.target_name} {gf.fact_summary}".lower()
                    if not any(ne in hay_f for ne in norm_entities):
                        continue
                if (dt_after or dt_before) and gf.t_valid not in ("SEED_CACHE", ""):
                    try:
                        gf_dt = _parse_iso_bound(gf.t_valid)
                    except ValueError:
                        gf_dt = None
                    if gf_dt is not None:
                        if dt_after and gf_dt < dt_after:
                            continue
                        if dt_before and gf_dt > dt_before:
                            continue
                filtered_facts.append(gf)
            graph_facts = filtered_facts

        active_episodes: list[EpisodicRecord] = []
        for ep in episodes:
            if ep.metadata.get("reconciled_status") == "SUPERSEDED":
                continue
            exp_ts = ep.expires_at or ep.metadata.get("expires_at")
            if exp_ts and str(exp_ts) <= now_iso:
                continue
            if session_id and ep.session_id != session_id:
                continue
            ep_dt = (
                ep.created_at
                if ep.created_at.tzinfo is not None
                else ep.created_at.replace(tzinfo=timezone.utc)
            )
            if dt_after and ep_dt < dt_after:
                continue
            if dt_before and ep_dt > dt_before:
                continue
            if norm_topics:
                meta_topics = [str(t).lower() for t in (ep.metadata.get("topics") or [])]
                cues_low = " ".join(ep.cue_anchors).lower()
                hay_t = f"{' '.join(meta_topics)} {cues_low} {ep.primary_abstraction.lower()} {ep.content_text.lower()}"
                if not any(nt in hay_t for nt in norm_topics):
                    continue
            if norm_entities:
                meta_ents = [str(e).lower() for e in (ep.metadata.get("entities") or [])]
                cues_low = " ".join(ep.cue_anchors).lower()
                hay_e = f"{' '.join(meta_ents)} {cues_low} {ep.content_text.lower()}"
                if not any(ne in hay_e for ne in norm_entities):
                    continue
            active_episodes.append(ep)

        eff_recency_w = (
            float(recency_weight)
            if recency_weight is not None
            else (
                ctx.tbox.retention_policy.recency_boost_weight
                if ctx.tbox.retention_policy.enable_recency_decay and recency_half_life_days is not None
                else 0.0
            )
        )
        if recency_weight is not None and eff_recency_w > 0.0:
            eff_hl = (
                float(recency_half_life_days)
                if recency_half_life_days is not None
                else ctx.tbox.retention_policy.decay_half_life_days
            )
            scored_eps: list[tuple[float, int, EpisodicRecord]] = []
            for rank_idx, ep in enumerate(active_episodes):
                base_sem = ep.score if ep.score > 0.0 else max(0.15, 1.0 - (rank_idx * 0.1))
                if ep.metadata.get("pinned_cognitive"):
                    rec_factor = 1.0
                else:
                    ep_dt = (
                        ep.created_at
                        if ep.created_at.tzinfo is not None
                        else ep.created_at.replace(tzinfo=timezone.utc)
                    )
                    age_days = max(0.0, (now_dt - ep_dt).total_seconds() / 86400.0)
                    rec_factor = math.exp(-math.log(2.0) * age_days / max(0.001, eff_hl))
                blended = (base_sem * (1.0 - eff_recency_w)) + (rec_factor * eff_recency_w)
                ep.score = round(blended, 4)
                scored_eps.append((blended, -rank_idx, ep))
            if not chronological_order:
                scored_eps.sort(key=lambda item: (item[0], item[1]), reverse=True)
                active_episodes = [item[2] for item in scored_eps]

        # 3. Token-Budgeted Serialization
        graph_block, bounded_episodes = TokenBudgetSerializer.serialize(
            graph_facts,
            active_episodes,
            max_tokens=self.max_context_tokens,
            degraded_mode=degraded_mode,
        )

        entries: list[MemoryEntry] = []
        # Prepend Letta-style self-editable Working Memory Blocks if present
        user_blocks = await self.async_get_working_memory_blocks(
            f"{ctx.tenant_id}:{ctx.app_name}", ctx.user_id
        )
        if user_blocks:
            blk_lines = ["[WORKING_MEMORY_BLOCKS]"]
            for blk in user_blocks:
                blk_lines.append(f"- <{blk.label}>: {blk.value}")
            entries.append(
                MemoryEntry(
                    author="working_memory_blocks",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="\n".join(blk_lines))],
                    ),
                )
            )
        self.observability.inc("searches")
        if matched_playbooks:
            pb_lines = ["[MATCHED_PROCEDURAL_PLAYBOOKS]"]
            for pb in matched_playbooks:
                steps_str = " -> ".join(pb.workflow_steps)
                pb_lines.append(
                    f"- [{pb.namespace}] Intent='{pb.trigger_intent}' (verified={pb.success_count}x): "
                    f"Steps=[{steps_str}] | Resolution: {pb.resolution_summary}"
                )
            entries.append(
                MemoryEntry(
                    author="platform_playbook_cache",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="\n".join(pb_lines))],
                    ),
                )
            )
        if graph_block:
            entries.append(
                MemoryEntry(
                    author="platform_knowledge_graph",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=graph_block)],
                    ),
                )
            )

        for ep in bounded_episodes:
            entry_kwargs: dict[str, Any] = {
                "author": ep.author,
                "timestamp": ep.created_at.isoformat(),
                "content": types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=ep.content_text)],
                ),
            }
            if hasattr(MemoryEntry, "model_fields") and "id" in getattr(
                MemoryEntry, "model_fields", {}
            ):
                entry_kwargs["id"] = ep.episode_id
            elif not HAS_ADK:
                entry_kwargs["id"] = ep.episode_id
            entries.append(MemoryEntry(**entry_kwargs))

        return SearchMemoryResponse(memories=entries), retrieval_trace

    async def delete_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memory_id: str | None = None,
    ) -> None:
        """
        Google ADK 2.x `BaseMemoryService.delete_memory` contract:
        Deletes a single episodic memory by `memory_id` (`MemoryEntry.id`), or purges
        the user's memory lineage when `memory_id` is omitted.
        """
        if memory_id:
            await self.delete_user_memory(
                app_name=app_name,
                user_id=user_id,
                episode_id=memory_id,
                actor="adk_memory_service",
                reason="Deleted via ADK BaseMemoryService.delete_memory",
            )
        else:
            await self.purge_user_lineage(app_name=app_name, user_id=user_id)

    # ========================================================================
    # PLATFORM EXTENSIONS: Reasoning Traces, Transactional Outbox & GDPR Purge
    # ========================================================================
    async def record_decision_trace(
        self,
        *,
        app_name: str,
        user_id: str,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
    ) -> None:
        """Records Tier 3 Procedural Reasoning Trace (`AgentRun -> ToolCall -> Entity`)."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        await self.graph.record_reasoning_trace(ctx, run_id, session_id, steps)
        if steps:
            self._recorded_trace_history.append(
                {
                    "tenant_id": ctx.tenant_id,
                    "app_name": ctx.app_name,
                    "user_id": user_id,
                    "run_id": run_id,
                    "session_id": session_id,
                    "steps": [s.model_dump() for s in steps],
                }
            )
            if len(self._recorded_trace_history) > 500:
                self._recorded_trace_history = self._recorded_trace_history[-500:]
            self.background_tasks.notify_write_activity(1)

    async def register_playbook(
        self,
        *,
        app_name: str,
        user_id: str,
        trigger_intent: str,
        workflow_steps: list[str],
        resolution_summary: str,
        share_in_domain: bool = True,
    ) -> PlaybookRecord:
        """
        Caches a proven Tier 3 Agent Playbook in `RedisPlaybookAndWorkingAdapter`
        so future matching intents across the app or domain resolve with sub-5ms recall.
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        target_ns = ctx.write_namespace if share_in_domain else ctx.app_private_namespace
        clean_intent = PIIScrubber.scrub(trigger_intent)
        clean_res = PIIScrubber.scrub(resolution_summary)
        vec = await self.embedder.embed(clean_intent)
        pb = PlaybookRecord(
            tenant_id=ctx.tenant_id,
            namespace=target_ns,
            app_name=ctx.app_name,
            trigger_intent=clean_intent,
            workflow_steps=list(workflow_steps),
            resolution_summary=clean_res,
            embedding=vec,
        )
        return await self.playbook_adapter.upsert_playbook(pb)

    async def process_outbox_batch(self, batch_size: int = 25) -> int:
        """Idempotent background relay syncing pending graph mutations to the Graph Adapter."""
        ops = await self.episodic_store.fetch_pending_outbox(batch_size=batch_size)
        processed = 0
        for op in ops:
            try:
                if op.operation_type == "UPSERT_GRAPH_BATCH":
                    vertices = [
                        GraphVertexUpsert(**{**v, "embedding": []})
                        for v in op.payload.get("vertices", [])
                    ]
                    edges = [
                        GraphEdgeMutation(**e)
                        for e in op.payload.get("edges", [])
                    ]
                    await self.graph.upsert_vertices_and_bitemporal_edges(
                        op.tenant_id, vertices, edges
                    )
                await self.episodic_store.mark_outbox_processed(op.outbox_id)
                processed += 1
            except Exception as exc:
                logger.error("Outbox op %s failed: %s", op.outbox_id, exc)
                await self.episodic_store.mark_outbox_failed(op.outbox_id, str(exc))
        return processed

    async def start_outbox_worker(
        self, interval_sec: float = 2.0, batch_size: int = 25
    ) -> None:
        """Starts an asynchronous background worker task that continuously drains the transactional outbox."""
        if self._outbox_task is not None and not self._outbox_task.done():
            return
        self._outbox_stop_event = asyncio.Event()

        async def _worker_loop() -> None:
            while self._outbox_stop_event and not self._outbox_stop_event.is_set():
                try:
                    await self.process_outbox_batch(batch_size=batch_size)
                except Exception as exc:
                    logger.warning("Background outbox worker iteration error: %s", exc)
                try:
                    await asyncio.wait_for(
                        self._outbox_stop_event.wait(), timeout=interval_sec
                    )
                except asyncio.TimeoutError:
                    pass

        self._outbox_task = asyncio.create_task(_worker_loop())

    async def stop_outbox_worker(self) -> None:
        """Cleanly stops the background transactional outbox worker."""
        if self._outbox_stop_event is not None:
            self._outbox_stop_event.set()
        if self._outbox_task is not None:
            try:
                await asyncio.wait_for(self._outbox_task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._outbox_task.cancel()
            self._outbox_task = None

    @property
    def maintenance_worker_running(self) -> bool:
        """Returns True if the built-in background Sleep-Time / Auto-Dreaming Worker is active."""
        return (
            (self._maintenance_task is not None and not self._maintenance_task.done())
            or self.background_tasks.dream_scheduler_running
        )

    async def _run_maintenance_cycle_with_lock(
        self,
        *,
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
        advisory_lock_id: int = 8842102026,
    ) -> dict[str, int] | None:
        """
        Executes a single Sleep-Time Maintenance cycle protected by:
          1. In-process `asyncio.Lock` (prevents overlapping ticks in the same process).
          2. PostgreSQL non-blocking session advisory lock (`pg_try_advisory_lock`) when backed
             by PostgreSQL so multiple stateless API replicas never race on the same batch.
        """
        if self._maintenance_lock.locked():
            self.observability.inc("maintenance_lock_skipped")
            return None
        async with self._maintenance_lock:
            pg_conn = None
            pool = None
            acquired_pg_lock = False
            try:
                pg_lock_store = self._pg_lifecycle_store()
                if pg_lock_store is not None:
                    pool = await getattr(pg_lock_store, "_get_pool")()
                    pg_conn = await pool.acquire()
                    acquired_pg_lock = bool(
                        await pg_conn.fetchval(
                            "SELECT pg_try_advisory_lock($1)", advisory_lock_id
                        )
                    )
                    if not acquired_pg_lock:
                        self.observability.inc("maintenance_lock_skipped")
                        return None

                stats = await self.run_memory_maintenance(
                    min_episodes_to_compact=min_episodes_to_compact,
                    min_overflow_confidence=min_overflow_confidence,
                )
                self._maintenance_last_stats = dict(stats)
                self.observability.inc("maintenance_cycles_completed")
                return stats
            finally:
                if pg_conn is not None:
                    try:
                        if acquired_pg_lock:
                            await pg_conn.execute(
                                "SELECT pg_advisory_unlock($1)", advisory_lock_id
                            )
                    finally:
                        if pool is not None:
                            await pool.release(pg_conn)

    async def start_maintenance_worker(
        self,
        *,
        interval_sec: float = 300.0,
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
        run_immediately: bool = False,
        advisory_lock_id: int = 8842102026,
    ) -> None:
        """
        Starts an optional, multi-replica-safe background scheduler that periodically runs
        `run_memory_maintenance()` (Sleep-Time batch ontology extraction, TTL expiration sweep,
        ephemeral pruning, session compaction, and entity dossier synthesis).

        Ideal for single-node / embedded deployments or as an opt-in alternative to an
        external Kubernetes CronJob / Cloud Scheduler.
        """
        if self._maintenance_task is not None and not self._maintenance_task.done():
            return
        self._maintenance_stop_event = asyncio.Event()

        async def _maintenance_loop() -> None:
            first_tick = True
            while self._maintenance_stop_event and not self._maintenance_stop_event.is_set():
                if not (first_tick and not run_immediately):
                    try:
                        await self._run_maintenance_cycle_with_lock(
                            min_episodes_to_compact=min_episodes_to_compact,
                            min_overflow_confidence=min_overflow_confidence,
                            advisory_lock_id=advisory_lock_id,
                        )
                    except Exception as exc:
                        logger.warning("Background maintenance worker error: %s", exc)
                first_tick = False
                try:
                    await asyncio.wait_for(
                        self._maintenance_stop_event.wait(), timeout=interval_sec
                    )
                except asyncio.TimeoutError:
                    pass

        self._maintenance_task = asyncio.create_task(_maintenance_loop())

    async def stop_maintenance_worker(self) -> None:
        """Cleanly stops the built-in background Sleep-Time Maintenance Worker."""
        if self._maintenance_stop_event is not None:
            self._maintenance_stop_event.set()
        if self._maintenance_task is not None:
            try:
                await asyncio.wait_for(self._maintenance_task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._maintenance_task.cancel()
            self._maintenance_task = None

    async def purge_user_lineage(self, app_name: str, user_id: str) -> list[str]:
        """
        Complete GDPR Right-to-be-Forgotten deletion across ALL tiers:
        Episodic, Seed, Bi-Temporal Graph, Working Memory Blocks, and Memory Revision History
        (both in-memory and PostgreSQL).
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        purged_episode_ids = await self.episodic_store.purge_user_data(ctx)
        if hasattr(self.semantic_store, "purge_user_semantic_seeds"):
            await self.semantic_store.purge_user_semantic_seeds(ctx)
        await self.graph.purge_episode_lineage(
            ctx.tenant_id, purged_episode_ids, user_id
        )
        # Purge in-memory Working Memory Blocks & Memory Revisions for this (tenant_id, user_id)
        block_keys_to_remove = [
            k
            for k in self.working_memory_blocks
            if k[0] == ctx.tenant_id and k[2] == user_id
        ]
        for k in block_keys_to_remove:
            del self.working_memory_blocks[k]
        self.memory_revisions = [
            rev
            for rev in self.memory_revisions
            if not (rev.tenant_id == ctx.tenant_id and rev.user_id == user_id)
        ]
        # Purge PostgreSQL Working Memory Blocks & Memory Revisions if backed by Postgres
        pg_store = self._pg_lifecycle_store()
        if pg_store is not None:
            await self._ensure_pg_lifecycle_tables()
            pool = await getattr(pg_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", ctx.tenant_id
                    )
                    await conn.execute(
                        "DELETE FROM working_memory_blocks WHERE tenant_id = $1 AND user_id = $2",
                        ctx.tenant_id,
                        user_id,
                    )
                    await conn.execute(
                        "DELETE FROM memory_revisions WHERE tenant_id = $1 AND user_id = $2",
                        ctx.tenant_id,
                        user_id,
                    )
        await self.session_store.purge_user_sessions(ctx.tenant_id, "*", user_id)
        await self.semantic_cache.invalidate_scope(ctx.tenant_id, user_id=user_id)
        self._recent_content_hashes.pop((ctx.tenant_id, ctx.app_name, user_id), None)
        return purged_episode_ids

    async def run_memory_maintenance(
        self,
        *,
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
        tenant_filter: str | None = None,
    ) -> dict[str, int]:
        """
        Behind-the-scenes Auto-Summarization & Auto-Cleanup janitor cycle:
          1. Prunes ephemeral chitchat (`metadata.ephemeral == True`) and expired TTL episodes.
          2. Compacts verbose multi-turn session episodes (`>= min_episodes_to_compact`) into
             dense `[AUTO_SESSION_SUMMARY]` episodic records with fresh embeddings.
          3. Cleans up low-confidence quarantined overflow edges (`confidence < min_overflow_confidence`).
        """
        pruned_ephemeral = 0
        compacted_episodes = 0
        summaries_created = 0
        pruned_overflow_edges = 0
        sleep_time_extracted_batches = 0
        sleep_time_extracted_episodes = 0

        # Supports InMemoryUnifiedAdapter directly and PostgresPgVectorAdapter via SQL maintenance
        if hasattr(self.seed_store, "episodes"):
            from collections import defaultdict

            episodes_list: list[EpisodicRecord] = getattr(self.seed_store, "episodes")

            # Step 0: Sleep-Time Batch Ontology Extraction for deferred hot-path episodes!
            pending_by_session: dict[tuple[str, str, str, str], list[EpisodicRecord]] = (
                defaultdict(list)
            )
            for ep in episodes_list:
                if ep.metadata.get("extraction_pending") is True and not ep.metadata.get(
                    "ephemeral"
                ):
                    pending_by_session[
                        (ep.tenant_id, ep.app_name, ep.user_id, ep.session_id)
                    ].append(ep)

            for (t_id, a_name, u_id, _s_id), pending_eps in pending_by_session.items():
                ctx = await self.registry.resolve_context(t_id, a_name, u_id)
                batch_transcript = [
                    f"{e.author}: {e.content_text}" for e in pending_eps
                ]
                v_upserts, e_mutations = await self._extract_entities_and_edges(
                    ctx=ctx,
                    sanitized_transcript=batch_transcript,
                    source_ep_id=pending_eps[-1].episode_id,
                    target_episodes=pending_eps,
                )
                outbox_op = None
                if v_upserts or e_mutations:
                    outbox_op = OutboxOperation(
                        tenant_id=ctx.tenant_id,
                        operation_type="UPSERT_GRAPH_BATCH",
                        payload={
                            "vertices": [
                                v.model_dump(exclude={"embedding"}) for v in v_upserts
                            ],
                            "edges": [e.model_dump() for e in e_mutations],
                        },
                    )
                if self.semantic_store is not self.episodic_store and v_upserts:
                    await self.semantic_store.upsert_semantic_seeds(ctx, v_upserts)
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], [], outbox_op
                    )
                else:
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], v_upserts, outbox_op
                    )
                if self.sync_outbox_immediately and outbox_op is not None:
                    await self.process_outbox_batch(batch_size=10)
                for ep in pending_eps:
                    ep.metadata.pop("extraction_pending", None)
                sleep_time_extracted_batches += 1
                sleep_time_extracted_episodes += len(pending_eps)

            kept_episodes: list[EpisodicRecord] = []
            for ep in episodes_list:
                if ep.metadata.get("ephemeral") is True:
                    pruned_ephemeral += 1
                else:
                    kept_episodes.append(ep)

            # Group non-summary episodes by (tenant_id, app_name, user_id, session_id)
            from collections import defaultdict

            groups: dict[tuple[str, str, str, str], list[EpisodicRecord]] = defaultdict(list)
            passthrough: list[EpisodicRecord] = []
            for ep in kept_episodes:
                if (
                    ep.metadata.get("is_summary")
                    or ep.metadata.get("pinned_cognitive")
                    or ep.namespace.startswith("user:")
                ):
                    passthrough.append(ep)
                else:
                    groups[(ep.tenant_id, ep.app_name, ep.user_id, ep.session_id)].append(ep)

            final_episodes: list[EpisodicRecord] = list(passthrough)
            for (t_id, a_name, u_id, s_id), group in groups.items():
                if len(group) >= min_episodes_to_compact:
                    bullet_points = " | ".join(
                        f"{e.author}: {e.content_text.strip()}" for e in group
                    )
                    summary_text = f"[AUTO_SESSION_SUMMARY ({len(group)} turns)]: {bullet_points[:600]}"
                    sum_vec = await self.embedder.embed(summary_text)
                    summary_ep = EpisodicRecord(
                        tenant_id=t_id,
                        app_name=a_name,
                        user_id=u_id,
                        session_id=s_id,
                        namespace=group[0].namespace,
                        author="memory_compactor",
                        content_text=summary_text,
                        embedding=sum_vec,
                        metadata={
                            "is_summary": True,
                            "compacted_count": len(group),
                            "source_episode_ids": [e.episode_id for e in group],
                        },
                    )
                    final_episodes.append(summary_ep)
                    compacted_episodes += len(group)
                    summaries_created += 1
                else:
                    final_episodes.extend(group)

            setattr(self.episodic_store, "episodes", final_episodes)
        elif hasattr(self.episodic_store, "_get_pool"):
            from collections import defaultdict

            principal = get_current_principal()
            if principal is not None and not (
                principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
            ):
                rls_sweep_tenant = principal.tenant_id
            else:
                rls_sweep_tenant = tenant_filter or "*"

            pool = await getattr(self.episodic_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_sweep_tenant
                    )
                    await conn.execute(
                        "SELECT set_config('app.maintenance_sweep', 'true', true)"
                    )
                    # 1. Prune ephemeral chitchat in PostgreSQL
                    del_rows = await conn.fetch(
                        """
                        DELETE FROM episodic_memories
                        WHERE custom_metadata->>'ephemeral' = 'true'
                        RETURNING episode_id::text
                        """
                    )
                    pruned_ephemeral += len(del_rows)

                    # 2. Fetch pending Sleep-Time episodes in PostgreSQL
                    pending_rows = await conn.fetch(
                        """
                        SELECT episode_id::text, tenant_id, app_name, user_id, session_id,
                               namespace, author, content_text, custom_metadata
                        FROM episodic_memories
                        WHERE custom_metadata->>'extraction_pending' = 'true'
                        ORDER BY created_at ASC
                        """
                    )
                pg_pending: dict[tuple[str, str, str, str], list[Any]] = defaultdict(list)
                for r in pending_rows:
                    pg_pending[
                        (r["tenant_id"], r["app_name"], r["user_id"], r["session_id"])
                    ].append(r)

            for (t_id, a_name, u_id, _s_id), rows_group in pg_pending.items():
                ctx = await self.registry.resolve_context(t_id, a_name, u_id)
                batch_transcript = [
                    f"{r['author']}: {r['content_text']}" for r in rows_group
                ]
                v_upserts, e_mutations = await self._extract_entities_and_edges(
                    ctx=ctx,
                    sanitized_transcript=batch_transcript,
                    source_ep_id=rows_group[-1]["episode_id"],
                )
                outbox_op = None
                if v_upserts or e_mutations:
                    outbox_op = OutboxOperation(
                        tenant_id=ctx.tenant_id,
                        operation_type="UPSERT_GRAPH_BATCH",
                        payload={
                            "vertices": [
                                v.model_dump(exclude={"embedding"}) for v in v_upserts
                            ],
                            "edges": [e.model_dump() for e in e_mutations],
                        },
                    )
                if self.semantic_store is not self.episodic_store and v_upserts:
                    await self.semantic_store.upsert_semantic_seeds(ctx, v_upserts)
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], [], outbox_op
                    )
                else:
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [], v_upserts, outbox_op
                    )
                if self.sync_outbox_immediately and outbox_op is not None:
                    await self.process_outbox_batch(batch_size=10)
                async with pool.acquire() as conn:
                    async with conn.transaction():
                        await conn.execute(
                            "SELECT set_config('app.tenant_id', $1, true)", t_id
                        )
                        await conn.execute(
                            "SELECT set_config('app.maintenance_sweep', 'true', true)"
                        )
                        await conn.execute(
                            """
                            UPDATE episodic_memories
                            SET custom_metadata = custom_metadata - 'extraction_pending'
                            WHERE tenant_id = $1 AND episode_id = ANY($2::uuid[])
                            """,
                            t_id,
                            [r["episode_id"] for r in rows_group],
                        )
                sleep_time_extracted_batches += 1
                sleep_time_extracted_episodes += len(rows_group)

            # 3. Compact verbose multi-turn sessions in PostgreSQL
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_sweep_tenant
                    )
                    await conn.execute(
                        "SELECT set_config('app.maintenance_sweep', 'true', true)"
                    )
                    non_sum_rows = await conn.fetch(
                        """
                        SELECT episode_id::text, tenant_id, app_name, user_id, session_id,
                               namespace, author, content_text, custom_metadata
                        FROM episodic_memories
                        WHERE COALESCE(custom_metadata->>'is_summary', 'false') != 'true'
                          AND COALESCE(custom_metadata->>'pinned_cognitive', 'false') != 'true'
                          AND namespace NOT LIKE 'user:%'
                        ORDER BY created_at ASC
                        """
                    )
            pg_groups: dict[tuple[str, str, str, str], list[Any]] = defaultdict(list)
            for r in non_sum_rows:
                pg_groups[
                    (r["tenant_id"], r["app_name"], r["user_id"], r["session_id"])
                ].append(r)

            for (t_id, a_name, u_id, s_id), group in pg_groups.items():
                if len(group) >= min_episodes_to_compact:
                    bullet_points = " | ".join(
                        f"{r['author']}: {str(r['content_text']).strip()}"
                        for r in group
                    )
                    summary_text = f"[AUTO_SESSION_SUMMARY ({len(group)} turns)]: {bullet_points[:600]}"
                    sum_vec = await self.embedder.embed(summary_text)
                    summary_ep = EpisodicRecord(
                        tenant_id=t_id,
                        app_name=a_name,
                        user_id=u_id,
                        session_id=s_id,
                        namespace=group[0]["namespace"],
                        author="memory_compactor",
                        content_text=summary_text,
                        embedding=sum_vec,
                        metadata={
                            "is_summary": True,
                            "compacted_count": len(group),
                            "source_episode_ids": [r["episode_id"] for r in group],
                        },
                    )
                    ctx = await self.registry.resolve_context(t_id, a_name, u_id)
                    await self.episodic_store.commit_episodes_and_outbox(
                        ctx, [summary_ep], [], None
                    )
                    async with pool.acquire() as conn:
                        async with conn.transaction():
                            await conn.execute(
                                "SELECT set_config('app.tenant_id', $1, true)", t_id
                            )
                            await conn.execute(
                                "SELECT set_config('app.maintenance_sweep', 'true', true)"
                            )
                            await conn.execute(
                                """
                                DELETE FROM episodic_memories
                                WHERE tenant_id = $1 AND episode_id = ANY($2::uuid[])
                                """,
                                t_id,
                                [r["episode_id"] for r in group],
                            )
                    compacted_episodes += len(group)
                    summaries_created += 1

        if hasattr(self.graph, "edges"):
            edges_list: list[dict[str, Any]] = getattr(self.graph, "edges")
            kept_edges: list[dict[str, Any]] = []
            for edge in edges_list:
                is_app_overflow = str(edge.get("namespace", "")).startswith("app:") and edge.get("predicate") == "RELATED_TO"
                if is_app_overflow and float(edge.get("confidence", 1.0)) < min_overflow_confidence:
                    pruned_overflow_edges += 1
                else:
                    kept_edges.append(edge)
            setattr(self.graph, "edges", kept_edges)
        elif hasattr(self.graph, "_run_cypher"):
            pruned_rows = await getattr(self.graph, "_run_cypher")(
                self.default_tenant_id,
                """
                MATCH ()-[r:RELATES]->()
                WHERE r.namespace STARTS WITH 'app:'
                  AND r.predicate = 'RELATED_TO'
                  AND coalesce(r.confidence, 1.0) < $min_conf
                WITH r
                DELETE r
                RETURN count(*) AS pruned
                """,
                {"min_conf": min_overflow_confidence},
            )
            if pruned_rows:
                pruned_overflow_edges += int(pruned_rows[0].get("pruned", 0))

        # Step 4 (Graphiti Gc / Letta Sleep-Time Compute): Synthesize Layer 3 Entity Dossiers
        # Enriches each semantic seed vertex's summary with its active 1-hop relational neighborhood
        synthesized_dossiers = 0
        if hasattr(self.semantic_store, "seeds") and hasattr(self.graph, "edges"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            edges_list = getattr(self.graph, "edges")
            from collections import defaultdict

            active_rels_by_vid: dict[tuple[str, str], list[str]] = defaultdict(list)
            for edge in edges_list:
                if edge.get("t_invalid") != "ACTIVE":
                    continue
                t_id = str(edge.get("tenant_id", ""))
                src_vid = str(edge.get("source_vertex_id", ""))
                tgt_vid = str(edge.get("target_vertex_id", ""))
                tgt_seed = seeds_dict.get((t_id, tgt_vid))
                if tgt_seed:
                    active_rels_by_vid[(t_id, src_vid)].append(
                        f"{edge['predicate']}->{tgt_seed.canonical_name}"
                    )

            for (t_id, vid), rel_strs in active_rels_by_vid.items():
                seed = seeds_dict.get((t_id, vid))
                if seed and rel_strs:
                    base_summary = seed.summary.split(" [Dossier:")[0].strip()
                    dossier_str = ", ".join(dict.fromkeys(rel_strs[:5]))
                    new_sum = f"{base_summary} [Dossier: {dossier_str}]"
                    d_vec = await self.embedder.embed(f"{seed.canonical_name}: {new_sum}")
                    await self.semantic_store.update_seed_dossier(
                        t_id, vid, new_sum, embedding=d_vec
                    )
                    synthesized_dossiers += 1
        elif hasattr(self.graph, "_run_cypher") and hasattr(
            self.semantic_store, "update_seed_dossier"
        ):
            from collections import defaultdict

            cypher_rels = await getattr(self.graph, "_run_cypher")(
                self.default_tenant_id,
                """
                MATCH (s:Entity)-[r:RELATES {t_invalid: 'ACTIVE'}]->(t:Entity)
                RETURN s.tenant_id AS tenant_id,
                       s.`~id` AS src_vid,
                       coalesce(s.canonical_name, '') AS src_name,
                       coalesce(s.summary, '') AS src_summary,
                       r.predicate AS pred,
                       t.canonical_name AS tgt_name
                """,
                {},
            )
            rels_by_vid: dict[tuple[str, str], list[str]] = defaultdict(list)
            base_by_vid: dict[tuple[str, str], tuple[str, str]] = {}
            for row in cypher_rels:
                if row.get("tenant_id") and row.get("src_vid") and row.get("tgt_name"):
                    key_vid = (str(row["tenant_id"]), str(row["src_vid"]))
                    rels_by_vid[key_vid].append(f"{row['pred']}->{row['tgt_name']}")
                    base_by_vid.setdefault(
                        key_vid,
                        (str(row.get("src_name") or ""), str(row.get("src_summary") or "")),
                    )
            for (t_id, vid), rel_strs in rels_by_vid.items():
                src_name, src_sum = base_by_vid.get((t_id, vid), ("", ""))
                base_summary = src_sum.split(" [Dossier:")[0].strip()
                dossier_str = ", ".join(dict.fromkeys(rel_strs[:5]))
                new_summary = (
                    f"{base_summary} [Dossier: {dossier_str}]"
                    if base_summary
                    else f"[Dossier: {dossier_str}]"
                )
                d_vec = await self.embedder.embed(f"{src_name}: {new_summary}")
                updated = await self.semantic_store.update_seed_dossier(
                    t_id, vid, new_summary, embedding=d_vec
                )
                if updated:
                    synthesized_dossiers += 1

        # Step 5: TTL Expiration Sweep (InMemory & PostgreSQL)
        expired_memories = 0
        now_iso_maint = datetime.now(timezone.utc).isoformat()
        if hasattr(self.seed_store, "episodes"):
            eps_list_exp: list[EpisodicRecord] = getattr(self.seed_store, "episodes")
            unexpired_eps: list[EpisodicRecord] = []
            for ep in eps_list_exp:
                exp_ts = ep.expires_at or ep.metadata.get("expires_at")
                if exp_ts and str(exp_ts) <= now_iso_maint:
                    expired_memories += 1
                    self.memory_revisions.append(
                        MemoryRevisionRecord(
                            tenant_id=ep.tenant_id,
                            app_name=ep.app_name,
                            user_id=ep.user_id,
                            memory_id=ep.episode_id,
                            action="EXPIRE",
                            previous_content=ep.content_text,
                            reason=f"TTL expired at {exp_ts}",
                            actor="retention_policy_sweeper",
                        )
                    )
                else:
                    unexpired_eps.append(ep)
            setattr(self.seed_store, "episodes", unexpired_eps)
        elif hasattr(self.episodic_store, "_get_pool"):
            principal_exp = get_current_principal()
            if principal_exp is not None and not (
                principal_exp.has_role(MemoryRole.PLATFORM_ADMIN)
                and principal_exp.tenant_id == "*"
            ):
                rls_exp_tenant = principal_exp.tenant_id
            else:
                rls_exp_tenant = tenant_filter or "*"
            pool = await getattr(self.episodic_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_exp_tenant
                    )
                    await conn.execute(
                        "SELECT set_config('app.maintenance_sweep', 'true', true)"
                    )
                    exp_rows = await conn.fetch(
                        """
                        DELETE FROM episodic_memories
                        WHERE custom_metadata ? 'expires_at'
                          AND (custom_metadata->>'expires_at') <= $1
                        RETURNING episode_id::text, tenant_id, app_name, user_id, content_text
                        """,
                        now_iso_maint,
                    )
                expired_memories += len(exp_rows)
                for er in exp_rows:
                    await self._persist_revision(
                        MemoryRevisionRecord(
                            tenant_id=er["tenant_id"],
                            app_name=er["app_name"],
                            user_id=er["user_id"],
                            memory_id=er["episode_id"],
                            action="EXPIRE",
                            previous_content=er["content_text"],
                            reason="TTL expired in PostgreSQL",
                            actor="retention_policy_sweeper",
                        )
                    )
        if expired_memories:
            self.observability.inc("expired_memories", expired_memories)

        return {
            "sleep_time_extracted_batches": sleep_time_extracted_batches,
            "sleep_time_extracted_episodes": sleep_time_extracted_episodes,
            "pruned_ephemeral_episodes": pruned_ephemeral,
            "expired_memories": expired_memories,
            "compacted_raw_episodes": compacted_episodes,
            "summaries_created": summaries_created,
            "pruned_low_confidence_overflow_edges": pruned_overflow_edges,
            "synthesized_entity_dossiers": synthesized_dossiers,
        }

    async def evolve_app_ontology_from_overflow(
        self,
        app_name: str,
        *,
        min_confidence_to_promote: float = 0.75,
        min_support_count: int = 1,
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> OntologyAuditLogEntry:
        """
        Bottom-Up Automated Schema Evolution:
          1. Scans quarantined overflow vertices (`p:CandidateConcept` with `[ProposedClass=...]`)
             and overflow edges (`RELATED_TO` with `[ProposedPredicate=...]`) in `app:{tenant}:{app}`.
          2. Canonicalizes candidate class names (`PascalCase` singular) and predicate names (`UPPER_SNAKE_CASE`)
             and aggregates support counts across occurrences (`min_support_count`).
          3. Evaluates candidate classes and predicates using `PlatformOntologyRegistrar` intelligence
             (anchoring classes to Layer 0 `UpperConceptType` and inferring functional/transitive flags
             from both lexical rules and empirical ABox graph cardinality).
          4. Modifies the app's live `CompiledTBox` in the registry (bumping `tbox.version`).
          5. Promotes the quarantined vertices and edges into `ctx.write_namespace` while keeping
             all original `source_episode_id`, `t_valid`, `t_created`, and `user_id` provenance intact!
          6. Appends an immutable `OntologyAuditLogEntry` with `source_episode_ids`.
        """
        from collections import defaultdict
        import re

        tenant_id, clean_app = self._split_tenant_app(app_name)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, "ontology_steward")
        tbox = ctx.tbox.model_copy(deep=True)
        prev_ver = tbox.version

        promoted_classes: dict[str, str] = {}
        promoted_relations: dict[str, dict[str, Any]] = {}
        modifications: list[str] = []
        source_ep_ids: set[str] = set()

        class_support: dict[str, int] = defaultdict(int)
        pred_support: dict[str, int] = defaultdict(int)
        pred_pairs: dict[str, list[tuple[str, str]]] = defaultdict(list)

        # 1. Inspect quarantined candidate vertices across any `SemanticStoreAdapter`
        if hasattr(self.semantic_store, "seeds"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            matching_seeds: list[tuple[GraphVertexUpsert, str, str]] = []
            for (t_id, _vid), seed in seeds_dict.items():
                if t_id != tenant_id or seed.namespace != ctx.app_private_namespace:
                    continue
                m = re.search(r"\[ProposedClass=([^\]]+)\]\s*(.*)", seed.summary)
                if m:
                    cand_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                        m.group(1).strip()
                    )
                    clean_sum = m.group(2).strip()
                    class_support[cand_cls] += 1
                    matching_seeds.append((seed, cand_cls, clean_sum))

            # Also count class support from high-confidence overflow edges before promoting vertices
            if hasattr(self.graph, "edges"):
                for edge in getattr(self.graph, "edges"):
                    if (
                        edge.get("tenant_id") == tenant_id
                        and edge.get("namespace") == ctx.app_private_namespace
                        and float(edge.get("confidence", 0.0)) >= min_confidence_to_promote
                    ):
                        me = re.search(
                            r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]",
                            str(edge.get("fact_summary", "")),
                        )
                        if me:
                            p_norm = PlatformOntologyRegistrar.canonicalize_predicate_name(
                                me.group(1)
                            )
                            d_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                                me.group(2)
                            )
                            r_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                                me.group(3)
                            )
                            pred_support[p_norm] += 1
                            pred_pairs[p_norm].append(
                                (
                                    str(edge.get("source_vertex_id", "")),
                                    str(edge.get("target_vertex_id", "")),
                                )
                            )
                            for c_ref in (d_cls, r_cls):
                                if c_ref and c_ref != "owl:Thing":
                                    class_support[c_ref] += 1

            for seed, cand_cls, clean_sum in matching_seeds:
                if class_support[cand_cls] < min_support_count:
                    continue
                if cand_cls not in tbox.classes:
                    parent_upper = PlatformOntologyRegistrar.infer_upper_concept_parent(
                        cand_cls
                    )
                    tbox.classes[cand_cls] = parent_upper
                    promoted_classes[cand_cls] = parent_upper
                    modifications.append(
                        f"Promoted emergent class '{cand_cls}' -> '{parent_upper}' from quarantined overflow (support={class_support[cand_cls]})"
                    )
                seed.entity_class = cand_cls
                seed.upper_class = tbox.resolve_upper_class(cand_cls)
                seed.summary = clean_sum
                seed.namespace = ctx.write_namespace
        elif hasattr(self.semantic_store, "_get_pool"):
            pool = await getattr(self.semantic_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    await conn.execute(
                        "SELECT set_config('app.app_name', $1, true)", ctx.app_name
                    )
                    await conn.execute(
                        "SELECT set_config('app.user_id', $1, true)", ctx.user_id
                    )
                    await conn.execute(
                        "SELECT set_config('app.read_namespaces', $1, true)",
                        ",".join(ctx.read_namespaces),
                    )
                    await conn.execute(
                        "SELECT set_config('app.write_namespace', $1, true)",
                        ctx.write_namespace,
                    )
                    rows = await conn.fetch(
                        """
                        SELECT neptune_vertex_id, summary_text
                        FROM graph_seed_index
                        WHERE tenant_id = $1 AND namespace = $2 AND summary_text LIKE '[ProposedClass=%'
                        """,
                        tenant_id,
                        ctx.app_private_namespace,
                    )
                    pg_matches: list[tuple[Any, str, str]] = []
                    for r in rows:
                        m = re.search(
                            r"\[ProposedClass=([^\]]+)\]\s*(.*)", r["summary_text"]
                        )
                        if m:
                            cand_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                                m.group(1).strip()
                            )
                            clean_sum = m.group(2).strip()
                            class_support[cand_cls] += 1
                            pg_matches.append((r, cand_cls, clean_sum))

                    for r, cand_cls, clean_sum in pg_matches:
                        if class_support[cand_cls] < min_support_count:
                            continue
                        if cand_cls not in tbox.classes:
                            parent_upper = PlatformOntologyRegistrar.infer_upper_concept_parent(
                                cand_cls
                            )
                            tbox.classes[cand_cls] = parent_upper
                            promoted_classes[cand_cls] = parent_upper
                            modifications.append(
                                f"Promoted emergent class '{cand_cls}' -> '{parent_upper}' from PostgreSQL quarantined overflow (support={class_support[cand_cls]})"
                            )
                        upper_c = tbox.resolve_upper_class(cand_cls)
                        await conn.execute(
                            """
                            UPDATE graph_seed_index
                            SET entity_class = $3, upper_class = $4, summary_text = $5, namespace = $6
                            WHERE tenant_id = $1 AND neptune_vertex_id = $2
                            """,
                            tenant_id,
                            r["neptune_vertex_id"],
                            cand_cls,
                            upper_c,
                            clean_sum,
                            ctx.write_namespace,
                        )
                        if hasattr(self.graph, "_run_cypher"):
                            await getattr(self.graph, "_run_cypher")(
                                tenant_id,
                                """
                                MATCH (n:Entity {`~id`: $vid, tenant_id: $tenant_id})
                                SET n.entity_class = $cls, n.upper_class = $ucls, n.summary = $sum, n.namespace = $ns
                                """,
                                {
                                    "vid": r["neptune_vertex_id"],
                                    "tenant_id": tenant_id,
                                    "cls": cand_cls,
                                    "ucls": upper_c,
                                    "sum": clean_sum,
                                    "ns": ctx.write_namespace,
                                },
                            )
        elif hasattr(self.semantic_store, "list_namespace_seeds") and hasattr(
            self.semantic_store, "upsert_semantic_seeds"
        ):
            ext_seeds = await self.semantic_store.list_namespace_seeds(
                ctx, ctx.app_private_namespace, limit=200
            )
            ext_matches: list[tuple[GraphVertexUpsert, str, str]] = []
            for s in ext_seeds:
                m = re.search(r"\[ProposedClass=([^\]]+)\]\s*(.*)", s.summary)
                if m:
                    cand_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                        m.group(1).strip()
                    )
                    clean_sum = m.group(2).strip()
                    class_support[cand_cls] += 1
                    ext_matches.append((s, cand_cls, clean_sum))
            promoted_seed_upserts: list[GraphVertexUpsert] = []
            for s, cand_cls, clean_sum in ext_matches:
                if class_support[cand_cls] < min_support_count:
                    continue
                if cand_cls not in tbox.classes:
                    parent_upper = PlatformOntologyRegistrar.infer_upper_concept_parent(
                        cand_cls
                    )
                    tbox.classes[cand_cls] = parent_upper
                    promoted_classes[cand_cls] = parent_upper
                    modifications.append(
                        f"Promoted emergent class '{cand_cls}' -> '{parent_upper}' from SemanticStoreAdapter overflow"
                    )
                upper_c = tbox.resolve_upper_class(cand_cls)
                s_vec = await self.embedder.embed(f"{s.canonical_name}: {clean_sum}")
                promoted_seed_upserts.append(
                    s.model_copy(
                        update={
                            "entity_class": cand_cls,
                            "upper_class": upper_c,
                            "summary": clean_sum,
                            "namespace": ctx.write_namespace,
                            "embedding": s_vec,
                        }
                    )
                )
            if promoted_seed_upserts:
                await self.semantic_store.upsert_semantic_seeds(ctx, promoted_seed_upserts)

        # 2. Inspect quarantined candidate edges (InMemory OR Neo4j Cypher)
        if hasattr(self.graph, "edges"):
            edges_list: list[dict[str, Any]] = getattr(self.graph, "edges")
            for edge in edges_list:
                if (
                    edge.get("tenant_id") != tenant_id
                    or edge.get("namespace") != ctx.app_private_namespace
                    or float(edge.get("confidence", 0.0)) < min_confidence_to_promote
                ):
                    continue
                m = re.search(
                    r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                    str(edge.get("fact_summary", "")),
                )
                if m:
                    raw_pred, dom_raw, rng_raw, clean_fact = (
                        m.group(1).strip(),
                        m.group(2).strip(),
                        m.group(3).strip(),
                        m.group(4).strip(),
                    )
                    norm_pred = PlatformOntologyRegistrar.canonicalize_predicate_name(
                        raw_pred
                    )
                    if pred_support[norm_pred] < min_support_count:
                        continue
                    dom_cls = PlatformOntologyRegistrar.canonicalize_class_name(dom_raw)
                    rng_cls = PlatformOntologyRegistrar.canonicalize_class_name(rng_raw)
                    for c_name in (dom_cls, rng_cls):
                        if c_name not in tbox.classes and c_name != "owl:Thing":
                            p_up = PlatformOntologyRegistrar.infer_upper_concept_parent(
                                c_name
                            )
                            tbox.classes[c_name] = p_up
                            promoted_classes[c_name] = p_up

                    if norm_pred not in tbox.relations:
                        is_func, is_trans = PlatformOntologyRegistrar.infer_relation_flags(
                            norm_pred, observed_pairs=pred_pairs[norm_pred]
                        )
                        rule = RelationRule(
                            predicate=norm_pred,
                            domain_class=dom_cls if dom_cls in tbox.classes else "owl:Thing",
                            range_class=rng_cls if rng_cls in tbox.classes else "owl:Thing",
                            is_functional=is_func,
                            is_transitive=is_trans,
                            description="Auto-promoted from emergent runtime overflow",
                        )
                        tbox.relations[norm_pred] = rule
                        promoted_relations[norm_pred] = rule.model_dump()
                        modifications.append(
                            f"Promoted emergent relation '{norm_pred}' ({dom_cls} -> {rng_cls}, functional={is_func}, support={pred_support[norm_pred]})"
                        )

                    # Promote edge in-place while keeping source_episode_id, t_valid, t_created intact!
                    edge["predicate"] = norm_pred
                    edge["fact_summary"] = clean_fact
                    edge["namespace"] = ctx.write_namespace
                    if edge.get("source_episode_id"):
                        source_ep_ids.add(str(edge["source_episode_id"]))
        elif hasattr(self.graph, "_run_cypher"):
            cypher_rows = await getattr(self.graph, "_run_cypher")(
                tenant_id,
                """
                MATCH (s:Entity)-[r:RELATES {tenant_id: $tenant_id, namespace: $ns}]->(t:Entity)
                WHERE r.confidence >= $min_conf AND r.fact_summary STARTS WITH '[ProposedPredicate='
                RETURN r.edge_id AS edge_id, r.fact_summary AS fact_summary, r.source_episode_id AS ep_id,
                       coalesce(s.vertex_id, s.`~id`) AS src_id, coalesce(t.vertex_id, t.`~id`) AS tgt_id
                """,
                {
                    "tenant_id": tenant_id,
                    "ns": ctx.app_private_namespace,
                    "min_conf": min_confidence_to_promote,
                },
            )
            for r in cypher_rows:
                m = re.search(
                    r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                    str(r.get("fact_summary", "")),
                )
                if m:
                    p_norm = PlatformOntologyRegistrar.canonicalize_predicate_name(
                        m.group(1)
                    )
                    pred_support[p_norm] += 1
                    pred_pairs[p_norm].append(
                        (str(r.get("src_id", "")), str(r.get("tgt_id", "")))
                    )

            for r in cypher_rows:
                m = re.search(
                    r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                    str(r.get("fact_summary", "")),
                )
                if m:
                    raw_pred, dom_raw, rng_raw, clean_fact = (
                        m.group(1).strip(),
                        m.group(2).strip(),
                        m.group(3).strip(),
                        m.group(4).strip(),
                    )
                    norm_pred = PlatformOntologyRegistrar.canonicalize_predicate_name(
                        raw_pred
                    )
                    if pred_support[norm_pred] < min_support_count:
                        continue
                    dom_cls = PlatformOntologyRegistrar.canonicalize_class_name(dom_raw)
                    rng_cls = PlatformOntologyRegistrar.canonicalize_class_name(rng_raw)
                    for c_name in (dom_cls, rng_cls):
                        if c_name not in tbox.classes and c_name != "owl:Thing":
                            p_up = PlatformOntologyRegistrar.infer_upper_concept_parent(
                                c_name
                            )
                            tbox.classes[c_name] = p_up
                            promoted_classes[c_name] = p_up
                    if norm_pred not in tbox.relations:
                        is_func, is_trans = PlatformOntologyRegistrar.infer_relation_flags(
                            norm_pred, observed_pairs=pred_pairs[norm_pred]
                        )
                        rule = RelationRule(
                            predicate=norm_pred,
                            domain_class=dom_cls if dom_cls in tbox.classes else "owl:Thing",
                            range_class=rng_cls if rng_cls in tbox.classes else "owl:Thing",
                            is_functional=is_func,
                            is_transitive=is_trans,
                            description="Auto-promoted from Neo4j emergent runtime overflow",
                        )
                        tbox.relations[norm_pred] = rule
                        promoted_relations[norm_pred] = rule.model_dump()
                        modifications.append(
                            f"Promoted emergent relation '{norm_pred}' ({dom_cls} -> {rng_cls}, functional={is_func}, support={pred_support[norm_pred]})"
                        )
                    await getattr(self.graph, "_run_cypher")(
                        tenant_id,
                        """
                        MATCH ()-[r:RELATES {tenant_id: $tenant_id, edge_id: $edge_id}]->()
                        SET r.predicate = $pred, r.fact_summary = $sum, r.namespace = $ns
                        """,
                        {
                            "tenant_id": tenant_id,
                            "edge_id": r["edge_id"],
                            "pred": norm_pred,
                            "sum": clean_fact,
                            "ns": ctx.write_namespace,
                        },
                    )
                    if r.get("ep_id"):
                        source_ep_ids.add(str(r["ep_id"]))

        if promoted_classes or promoted_relations:
            parts = (prev_ver.split(".") + ["0", "0"])[:3]
            try:
                parts[1] = str(int(parts[1]) + 1)
                tbox.version = ".".join(parts)
            except ValueError:
                tbox.version = f"{prev_ver}-evolved"

            # Persist updated TBox to Registry
            clean_read_ns = [
                ns for ns in ctx.read_namespaces if not ns.startswith("user:")
            ]
            await self.registry.register_app(
                tenant_id=tenant_id,
                app_name=clean_app,
                read_namespaces=clean_read_ns,
                write_namespace=ctx.write_namespace,
                tbox=tbox,
            )

        audit_entry = OntologyAuditLogEntry(
            tenant_id=tenant_id,
            target_id=clean_app,
            action="AUTO_EVOLVE_FROM_OVERFLOW",
            previous_version=prev_ver,
            new_version=tbox.version,
            added_or_modified_classes=promoted_classes,
            added_or_modified_relations=promoted_relations,
            modifications_summary=modifications or ["No eligible overflow candidates met promotion threshold"],
            triggered_by="overflow_auto_evolution_steward",
            source_episode_ids=sorted(source_ep_ids),
        )
        if registrar is not None:
            registrar.audit_log.append(audit_entry)
        return audit_entry

    async def induce_domain_pack(
        self,
        domain_name: str,
        *,
        transcripts: list[str] | None = None,
        app_name: str | None = None,
        version: str = "1.0.0",
        min_support_count: int = 1,
        min_confidence: float = 0.70,
        auto_register: bool = True,
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> tuple[DomainPackSpec, OntologyAuditLogEntry, dict[str, Any]]:
        """
        Cold-Start Autonomous Ontology Induction:
        Synthesizes a complete Layer-1 `DomainPackSpec` (classes anchored under Layer 0 Upper Ontology,
        typed domain/range relations, and empirical + lexical `is_functional` / `is_transitive` rules)
        from either:
          1. A provided list of raw `transcripts` (conversations, incident logs, tickets, or docs), OR
          2. Stored episodic memories for `app_name` when `transcripts` is omitted.
        """
        ont_registrar = registrar or PlatformOntologyRegistrar(self.registry)
        corpus: list[str] = list(transcripts or [])
        tenant_id = "platform"

        if not corpus and app_name:
            tenant_id, clean_app = self._split_tenant_app(app_name)
            if hasattr(self.seed_store, "episodes"):
                for ep in getattr(self.seed_store, "episodes"):
                    if ep.tenant_id == tenant_id and ep.app_name == clean_app:
                        corpus.append(ep.content_text)
            elif hasattr(self.seed_store, "_get_pool"):
                pool = await getattr(self.seed_store, "_get_pool")()
                async with pool.acquire() as conn:
                    rows = await conn.fetch(
                        """
                        SELECT content_text FROM episodic_memories
                        WHERE tenant_id = $1 AND app_name = $2
                        ORDER BY created_at DESC LIMIT 100
                        """,
                        tenant_id,
                        clean_app,
                    )
                    corpus.extend(r["content_text"] for r in rows)

        discovery_tbox = CompiledTBox(allow_emergent_overflow=True)
        payloads: list[ExtractionPayload] = []
        for text in corpus:
            extracted = await self.extractor.extract(text, discovery_tbox)
            if not extracted.entities and not extracted.facts:
                extracted = PlatformOntologyRegistrar.heuristic_extract_from_transcript(
                    text
                )
            payloads.append(extracted)

        return ont_registrar.induce_domain_pack_from_payloads(
            domain_name=domain_name,
            payloads=payloads,
            version=version,
            min_support_count=min_support_count,
            min_confidence=min_confidence,
            tenant_id=tenant_id,
            auto_register=auto_register,
        )

    async def check_answerable(
        self,
        app_name: str,
        user_id: str,
        query: str,
        *,
        as_of_iso: str | None = None,
        max_hops: int = 2,
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> dict[str, Any]:
        """
        Pre-flight Ontology & 3-Tier Memory Answerability / Coverage Check:
        Evaluates whether the app's governed `CompiledTBox` (classes, predicates, synonyms)
        and 3-Tier Memory (Bi-Temporal Graph ABox, Episodic Seed Store, and Procedural Playbooks)
        cover every domain concept and entity in `query` before the agent attempts an answer.
        """
        import re

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        tbox = ctx.tbox
        q_vec = await self.embedder.embed(query)

        seeds, episodes, matched_playbooks = await asyncio.gather(
            self.semantic_store.hybrid_seed_search(ctx, query, q_vec, limit=8),
            self.episodic_store.search_episodes(ctx, q_vec, limit=4),
            self.playbook_adapter.match_playbooks(
                ctx.tenant_id, ctx.read_namespaces, q_vec
            ),
        )
        graph_facts: list[GraphFactReadResult] = []
        if seeds and self.circuit_breaker.allow_request():
            try:
                graph_facts = await asyncio.wait_for(
                    self.graph.expand_active_subgraph(
                        ctx,
                        [s.vertex_id for s in seeds],
                        as_of_iso=as_of_iso,
                        max_hops=max_hops,
                        limit=25,
                    ),
                    timeout=self.graph_timeout_sec,
                )
            except Exception:
                graph_facts = []

        # Build vocabulary from TBox classes, predicates, DomainPack synonyms, and recalled ABox/Episodic evidence
        upper_defaults = {
            "p:Actor",
            "p:Object",
            "p:Event",
            "p:Concept",
            "p:CandidateConcept",
            "p:UserPreference",
            "owl:Thing",
        }
        domain_classes = [c for c in tbox.classes if c not in upper_defaults]

        tbox_token_to_class: dict[str, str] = {}
        for cls_name in domain_classes:
            spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cls_name).lower()
            tbox_token_to_class[spaced] = cls_name
            for w in spaced.split():
                if len(w) >= 3:
                    tbox_token_to_class[w] = cls_name
                    if w.endswith("s") and len(w) > 4:
                        tbox_token_to_class[w[:-1]] = cls_name
                    else:
                        tbox_token_to_class[w + "s"] = cls_name

        if registrar is not None:
            for pack in registrar._domain_packs.values():
                for cls_name, syns in pack.synonyms.items():
                    for syn in syns:
                        syn_low = syn.lower().strip()
                        tbox_token_to_class[syn_low] = cls_name
                        for w in re.split(r"[\s_\-]+", syn_low):
                            if len(w) >= 3:
                                tbox_token_to_class[w] = cls_name

        tbox_token_to_pred: dict[str, str] = {}
        for pred_name in tbox.relations:
            for w in pred_name.lower().split("_"):
                if len(w) >= 4 and w not in ("from", "with", "into", "over", "primary"):
                    tbox_token_to_pred[w] = pred_name

        evidence_blob_parts: list[str] = []
        matched_entities: list[str] = []
        for s in seeds:
            evidence_blob_parts.append(f"{s.canonical_name} {s.entity_class} {s.summary}")
            if s.canonical_name.lower() in query.lower() and s.canonical_name not in matched_entities:
                matched_entities.append(s.canonical_name)
        for gf in graph_facts:
            evidence_blob_parts.append(
                f"{gf.source_name} {gf.predicate} {gf.target_name} {gf.fact_summary}"
            )
            for ename in (gf.source_name, gf.target_name):
                if ename.lower() in query.lower() and ename not in matched_entities:
                    matched_entities.append(ename)
        for ep in episodes:
            evidence_blob_parts.append(ep.content_text)
        for pb in matched_playbooks:
            evidence_blob_parts.append(
                f"{pb.trigger_intent} {' '.join(pb.workflow_steps)} {pb.resolution_summary}"
            )
        evidence_text_low = " ".join(evidence_blob_parts).lower()

        # Extract candidate concepts & entities from the query
        q_low = query.lower()
        extracted_concepts: list[str] = []
        consumed_spans: list[tuple[int, int]] = []

        # 1. Explicit typed identifiers (ORD-88410, payment-router-01, us-east-1, SKU-9901, etc.)
        id_regex = re.compile(
            r"\b(?:[A-Z]{2,5}-[A-Za-z0-9\-]+|(?:us|eu|ap)-(?:east|west|central|south|north)-\d|[a-z0-9]+-(?:service|api|router|gateway|db|cluster|worker)(?:-\d+)?)\b"
        )
        for m in id_regex.finditer(query):
            val = m.group(0)
            if val not in extracted_concepts:
                extracted_concepts.append(val)
            consumed_spans.append((m.start(), m.end()))

        # 2. Multi-word business / technical domain phrases (e.g., 'return on ad spend', 'ad spend', 'loyalty tier')
        phrase_patterns = [
            "return on ad spend",
            "advertising spend",
            "ad spend",
            "marketing attribution",
            "customer acquisition cost",
            "churn prediction",
            "payroll tax",
            "carbon footprint",
            "loyalty tier",
            "fulfillment center",
            "delivery preference",
            "shipping carrier",
        ]
        for ph in phrase_patterns:
            idx = q_low.find(ph)
            if idx != -1:
                if not any(
                    not (idx + len(ph) <= s or idx >= e) for s, e in consumed_spans
                ):
                    extracted_concepts.append(ph)
                    consumed_spans.append((idx, idx + len(ph)))

        # 3. Remaining content words (excluding stopwords, calendar months, and pure numbers)
        stopwords = {
            "what",
            "was",
            "were",
            "for",
            "the",
            "and",
            "or",
            "in",
            "on",
            "at",
            "to",
            "from",
            "by",
            "with",
            "of",
            "is",
            "are",
            "be",
            "been",
            "how",
            "where",
            "when",
            "who",
            "which",
            "why",
            "did",
            "does",
            "do",
            "can",
            "could",
            "would",
            "should",
            "tell",
            "me",
            "about",
            "show",
            "find",
            "get",
            "give",
            "list",
            "check",
            "compute",
            "calculate",
            "current",
            "primary",
            "active",
            "status",
            "latest",
            "recent",
            "history",
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "today",
            "yesterday",
            "shipping",
            "shipped",
            "deployed",
            "running",
            "located",
            "assigned",
            "owned",
            "using",
            "used",
        }
        for m in re.finditer(r"\b[A-Za-z][A-Za-z0-9_]{2,}\b", query):
            if any(not (m.end() <= s or m.start() >= e) for s, e in consumed_spans):
                continue
            word = m.group(0)
            w_low = word.lower()
            if w_low in stopwords or w_low.isdigit():
                continue
            if w_low not in [c.lower() for c in extracted_concepts]:
                extracted_concepts.append(word)

        covered_concepts: list[str] = []
        unmatched_concepts: list[str] = []
        matched_tbox_classes: set[str] = set()
        matched_tbox_predicates: set[str] = set()

        for concept in extracted_concepts:
            c_low = concept.lower()
            in_tbox_cls = tbox_token_to_class.get(c_low)
            in_tbox_pred = tbox_token_to_pred.get(c_low)
            content_toks = [
                tok
                for tok in re.split(r"[\s_\-]+", c_low)
                if len(tok) >= 2 and tok not in stopwords
            ]
            if not in_tbox_cls and content_toks and all(
                tok in tbox_token_to_class for tok in content_toks
            ):
                in_tbox_cls = tbox_token_to_class[content_toks[-1]]
            if not in_tbox_pred and content_toks and all(
                tok in tbox_token_to_pred for tok in content_toks
            ):
                in_tbox_pred = tbox_token_to_pred[content_toks[-1]]

            in_evidence = c_low in evidence_text_low
            if in_tbox_cls:
                matched_tbox_classes.add(in_tbox_cls)
            if in_tbox_pred:
                matched_tbox_predicates.add(in_tbox_pred)

            if in_tbox_cls or in_tbox_pred or in_evidence:
                covered_concepts.append(concept)
            else:
                unmatched_concepts.append(concept)

        total_concepts = len(covered_concepts) + len(unmatched_concepts)
        has_any_evidence = bool(
            graph_facts or episodes or matched_playbooks or matched_entities
        )
        if total_concepts == 0:
            coverage_score = 1.0 if has_any_evidence else 0.0
        else:
            coverage_score = round(len(covered_concepts) / total_concepts, 2)

        if coverage_score >= 0.75 and not unmatched_concepts and has_any_evidence:
            status = "ANSWERABLE"
            answerable = True
            clarification_hint = (
                f"Query is fully covered by ontology and memory (coverage={coverage_score:.2f})."
            )
        elif coverage_score > 0.0 and (covered_concepts or has_any_evidence):
            status = "PARTIAL"
            answerable = False
            clarification_hint = (
                f"Partial coverage ({coverage_score:.2f}): ontology and memory cover {covered_concepts}, "
                f"but no ontology term or memory record covers {unmatched_concepts}. "
                "Ask the user to clarify or connect a Domain Pack for the missing concepts."
            )
        else:
            status = "UNANSWERABLE"
            answerable = False
            clarification_hint = (
                f"Unanswerable from current ontology and memory (coverage=0.00): "
                f"no ontology terms or stored memories match {unmatched_concepts or [query]}."
            )

        return {
            "query": query,
            "answerable": answerable,
            "status": status,
            "coverage_score": coverage_score,
            "covered_concepts": covered_concepts,
            "unmatched_concepts": unmatched_concepts,
            "matched_tbox_classes": sorted(matched_tbox_classes),
            "matched_tbox_predicates": sorted(matched_tbox_predicates),
            "matched_entities": matched_entities,
            "evidence_counts": {
                "graph_facts": len(graph_facts),
                "episodic_records": len(episodes),
                "playbooks": len(matched_playbooks),
            },
            "clarification_hint": clarification_hint,
        }

    # ========================================================================
    # COGNITIVE LIFECYCLE, MEMORY REVISIONS, MANUAL EDIT & WORKING BLOCKS
    # ========================================================================
    async def _fetch_user_episodes_for_reconciliation(
        self, ctx: PlatformTenantContext, limit: int = 250
    ) -> list[EpisodicRecord]:
        if hasattr(self.seed_store, "episodes"):
            eps_list: list[EpisodicRecord] = getattr(self.seed_store, "episodes")
            return [
                ep
                for ep in eps_list
                if ep.tenant_id == ctx.tenant_id
                and ep.user_id == ctx.user_id
                and ep.app_name == ctx.app_name
            ][-limit:]
        if hasattr(self.seed_store, "_get_pool"):
            import json as _json

            pool = await getattr(self.seed_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", ctx.tenant_id)
                    await conn.execute("SELECT set_config('app.app_name', $1, true)", ctx.app_name)
                    await conn.execute("SELECT set_config('app.user_id', $1, true)", ctx.user_id)
                    rows = await conn.fetch(
                        """
                        SELECT episode_id::text, tenant_id, app_name, user_id, session_id,
                               namespace, author, content_text, created_at, custom_metadata
                        FROM episodic_memories
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                        ORDER BY created_at DESC
                        LIMIT $4
                        """,
                        ctx.tenant_id,
                        ctx.app_name,
                        ctx.user_id,
                        limit,
                    )
            out: list[EpisodicRecord] = []
            for r in rows:
                meta = r["custom_metadata"]
                if isinstance(meta, str):
                    meta = _json.loads(meta)
                out.append(
                    EpisodicRecord(
                        episode_id=r["episode_id"],
                        tenant_id=r["tenant_id"],
                        app_name=r["app_name"],
                        user_id=r["user_id"],
                        session_id=r["session_id"],
                        namespace=r["namespace"],
                        author=r["author"],
                        content_text=r["content_text"],
                        primary_abstraction=str((meta or {}).get("primary_abstraction", "") or ""),
                        cue_anchors=list((meta or {}).get("cue_anchors") or []),
                        created_at=r["created_at"],
                        expires_at=(meta or {}).get("expires_at"),
                        metadata=dict(meta or {}),
                    )
                )
            return out
        if hasattr(self.seed_store, "list_user_episodes"):
            return await getattr(self.seed_store, "list_user_episodes")(ctx, limit=limit)
        return []

    async def _apply_reconciliation_to_target(
        self,
        ctx: PlatformTenantContext,
        target_episode_id: str,
        action: str,
        reason: str,
        new_content: str,
    ) -> None:
        status_val = "SUPERSEDED" if action == "UPDATE" else "RESOLVED"
        exp_iso = (
            datetime.now(timezone.utc)
            + timedelta(days=ctx.tbox.retention_policy.completed_goal_ttl_days)
        ).isoformat()
        prev_text: str | None = None
        if hasattr(self.seed_store, "episodes"):
            for ep in getattr(self.seed_store, "episodes"):
                if ep.episode_id == target_episode_id and ep.tenant_id == ctx.tenant_id:
                    prev_text = ep.content_text
                    ep.metadata["reconciled_status"] = status_val
                    if action == "RESOLVE":
                        ep.expires_at = exp_iso
                        ep.metadata["expires_at"] = exp_iso
                    break
        elif hasattr(self.seed_store, "_get_pool"):
            import json as _json

            pool = await getattr(self.seed_store, "_get_pool")()
            patch: dict[str, Any] = {"reconciled_status": status_val}
            if action == "RESOLVE":
                patch["expires_at"] = exp_iso
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", ctx.tenant_id)
                    await conn.execute("SELECT set_config('app.app_name', $1, true)", ctx.app_name)
                    await conn.execute("SELECT set_config('app.user_id', $1, true)", ctx.user_id)
                    row = await conn.fetchrow(
                        """
                        UPDATE episodic_memories
                        SET custom_metadata = COALESCE(custom_metadata, '{}'::jsonb) || $3::jsonb
                        WHERE tenant_id = $1 AND episode_id = $2::uuid
                        RETURNING content_text
                        """,
                        ctx.tenant_id,
                        target_episode_id,
                        _json.dumps(patch),
                    )
                if row:
                    prev_text = row["content_text"]
        elif hasattr(self.seed_store, "patch_episode_metadata"):
            patch_meta: dict[str, Any] = {"reconciled_status": status_val}
            if action == "RESOLVE":
                patch_meta["expires_at"] = exp_iso
            prev_text = await getattr(self.seed_store, "patch_episode_metadata")(
                ctx, target_episode_id, patch_meta
            )

        if action == "UPDATE" and hasattr(self.seed_store, "unlink_episodes_from_cues"):
            await getattr(self.seed_store, "unlink_episodes_from_cues")(ctx, [target_episode_id])

        await self._persist_revision(
            MemoryRevisionRecord(
                tenant_id=ctx.tenant_id,
                app_name=ctx.app_name,
                user_id=ctx.user_id,
                memory_id=target_episode_id,
                action="UPDATE" if action == "UPDATE" else "RESOLVE",
                previous_content=prev_text,
                new_content=new_content,
                reason=reason,
                actor="memory_reconciliation_engine",
            )
        )

    async def list_user_memories(
        self,
        app_name: str,
        user_id: str,
        *,
        include_expired: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Lists stored episodic memories for inspection in the Console UI or API."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        eps = await self._fetch_user_episodes_for_reconciliation(ctx, limit=limit)
        now_iso = datetime.now(timezone.utc).isoformat()
        results: list[dict[str, Any]] = []
        for ep in eps:
            exp_ts = ep.expires_at or ep.metadata.get("expires_at")
            is_expired = bool(exp_ts and str(exp_ts) <= now_iso)
            if is_expired and not include_expired:
                continue
            results.append(
                {
                    "episode_id": ep.episode_id,
                    "tenant_id": ep.tenant_id,
                    "app_name": ep.app_name,
                    "user_id": ep.user_id,
                    "session_id": ep.session_id,
                    "namespace": ep.namespace,
                    "author": ep.author,
                    "content_text": ep.content_text,
                    "primary_abstraction": ep.primary_abstraction
                    or ep.metadata.get("primary_abstraction", ""),
                    "cue_anchors": ep.cue_anchors or list(ep.metadata.get("cue_anchors") or []),
                    "created_at": ep.created_at.isoformat(),
                    "expires_at": exp_ts,
                    "metadata": ep.metadata,
                }
            )
        return results

    async def edit_user_memory(
        self,
        app_name: str,
        user_id: str,
        episode_id: str,
        new_content: str,
        *,
        actor: str = "operator",
        reason: str = "Manual edit via Console/API",
    ) -> dict[str, Any]:
        """Manually edits a stored memory, re-embeds it, and records an immutable MemoryRevisionRecord."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        clean_new = PIIScrubber.scrub(new_content)
        new_vec = await self.embedder.embed(clean_new)
        prev_text: str | None = None
        found = False
        if hasattr(self.seed_store, "episodes"):
            for ep in getattr(self.seed_store, "episodes"):
                if (
                    ep.episode_id == episode_id
                    and ep.tenant_id == tenant_id
                    and ep.user_id == user_id
                ):
                    prev_text = ep.content_text
                    ep.content_text = clean_new
                    ep.embedding = new_vec
                    ep.metadata["manually_edited"] = True
                    found = True
                    break
        elif hasattr(self.seed_store, "_get_pool"):
            pool = await getattr(self.seed_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                    await conn.execute("SELECT set_config('app.app_name', $1, true)", clean_app)
                    await conn.execute("SELECT set_config('app.user_id', $1, true)", user_id)
                    row = await conn.fetchrow(
                        """
                        SELECT content_text FROM episodic_memories
                        WHERE tenant_id = $1 AND user_id = $2 AND episode_id = $3::uuid
                        """,
                        tenant_id,
                        user_id,
                        episode_id,
                    )
                    if row:
                        prev_text = row["content_text"]
                        await conn.execute(
                            """
                            UPDATE episodic_memories
                            SET content_text = $4,
                                embedding = $5::vector,
                                custom_metadata = COALESCE(custom_metadata, '{}'::jsonb) || '{"manually_edited": true}'::jsonb
                            WHERE tenant_id = $1 AND user_id = $2 AND episode_id = $3::uuid
                            """,
                            tenant_id,
                            user_id,
                            episode_id,
                            clean_new,
                            str(new_vec),
                        )
                        found = True
        elif hasattr(self.seed_store, "update_user_episode"):
            ctx_edit = await self.registry.resolve_context(tenant_id, clean_app, user_id)
            prev_res = await getattr(self.seed_store, "update_user_episode")(
                ctx_edit,
                episode_id,
                clean_new,
                new_vec,
                {"manually_edited": True},
            )
            if prev_res is not None:
                prev_text = prev_res
                found = True

        if not found:
            raise ValueError(f"Episode '{episode_id}' not found for user '{user_id}'")

        rev = MemoryRevisionRecord(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            memory_id=episode_id,
            action="MANUAL_EDIT",
            previous_content=prev_text,
            new_content=clean_new,
            reason=reason,
            actor=actor,
        )
        await self._persist_revision(rev)
        self.observability.inc("manual_edits")
        return {"status": "updated", "episode_id": episode_id, "revision": rev.model_dump()}

    async def delete_user_memory(
        self,
        app_name: str,
        user_id: str,
        episode_id: str,
        *,
        actor: str = "operator",
        reason: str = "Manual delete via Console/API",
    ) -> dict[str, Any]:
        """Deletes a single memory record and logs an immutable DELETE MemoryRevisionRecord."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        prev_text: str | None = None
        found = False
        if hasattr(self.seed_store, "episodes"):
            eps_list: list[EpisodicRecord] = getattr(self.seed_store, "episodes")
            kept: list[EpisodicRecord] = []
            for ep in eps_list:
                if (
                    ep.episode_id == episode_id
                    and ep.tenant_id == tenant_id
                    and ep.user_id == user_id
                ):
                    prev_text = ep.content_text
                    found = True
                else:
                    kept.append(ep)
            setattr(self.seed_store, "episodes", kept)
        elif hasattr(self.seed_store, "_get_pool"):
            pool = await getattr(self.seed_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                    await conn.execute("SELECT set_config('app.app_name', $1, true)", clean_app)
                    await conn.execute("SELECT set_config('app.user_id', $1, true)", user_id)
                    row = await conn.fetchrow(
                        """
                        DELETE FROM episodic_memories
                        WHERE tenant_id = $1 AND user_id = $2 AND episode_id = $3::uuid
                        RETURNING content_text
                        """,
                        tenant_id,
                        user_id,
                        episode_id,
                    )
                if row:
                    prev_text = row["content_text"]
                    found = True
        elif hasattr(self.seed_store, "delete_user_episode"):
            ctx_del = await self.registry.resolve_context(tenant_id, clean_app, user_id)
            prev_res = await getattr(self.seed_store, "delete_user_episode")(ctx_del, episode_id)
            if prev_res is not None:
                prev_text = prev_res
                found = True

        if not found:
            raise ValueError(f"Episode '{episode_id}' not found for user '{user_id}'")

        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        if hasattr(self.seed_store, "unlink_episodes_from_cues"):
            await getattr(self.seed_store, "unlink_episodes_from_cues")(ctx, [episode_id])

        rev = MemoryRevisionRecord(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            memory_id=episode_id,
            action="DELETE",
            previous_content=prev_text,
            reason=reason,
            actor=actor,
        )
        await self._persist_revision(rev)
        await self.semantic_cache.bump_mutation_watermark(tenant_id, user_id=user_id)
        self.observability.inc("manual_deletes")
        return {"status": "deleted", "episode_id": episode_id, "revision": rev.model_dump()}

    def get_memory_revisions(
        self,
        app_name: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[MemoryRevisionRecord]:
        """Returns immutable memory revision audit records (Vertex AI Memory Bank Revisions parity)."""
        tenant_filter: str | None = None
        app_filter: str | None = None
        if app_name:
            tenant_filter, app_filter = self._split_tenant_app(app_name)
        principal = get_current_principal()
        if principal is not None:
            is_global_admin = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
            )
            if not is_global_admin:
                # Always scope unfiltered queries to the authenticated caller's tenant
                tenant_filter = principal.tenant_id
                if principal.allowed_users is not None and user_id and user_id not in principal.allowed_users:
                    raise PermissionError(
                        f"User scope violation: principal '{principal.subject}' not allowed on user '{user_id}'"
                    )
        out: list[MemoryRevisionRecord] = []
        for rev in reversed(self.memory_revisions):
            if tenant_filter and rev.tenant_id != tenant_filter:
                continue
            if app_filter and rev.app_name != app_filter:
                continue
            if user_id and rev.user_id != user_id:
                continue
            if (
                principal is not None
                and principal.allowed_users is not None
                and rev.user_id not in principal.allowed_users
            ):
                continue
            out.append(rev)
            if len(out) >= limit:
                break
        return out

    def get_working_memory_blocks(
        self, app_name: str, user_id: str
    ) -> list[WorkingMemoryBlock]:
        """Returns all Letta-style self-editable Core Working Memory Blocks for this user/app."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return [
            blk
            for (t, a, u, _lbl), blk in self.working_memory_blocks.items()
            if t == tenant_id and a == clean_app and u == user_id
        ]

    def upsert_working_memory_block(
        self,
        *,
        app_name: str,
        user_id: str,
        label: str,
        value: str,
        mode: str = "replace",
        max_chars: int = 2000,
        actor: str = "agent",
    ) -> WorkingMemoryBlock:
        """
        Letta / MemGPT-style self-editing Core Working Memory Block (`replace` or `append`).
        Automatically PII-scrubs the block value and bounds it to `max_chars`.
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        clean_val = PIIScrubber.scrub(value)
        key = (tenant_id, clean_app, user_id, label)
        existing = self.working_memory_blocks.get(key)
        prev_val = existing.value if existing else None
        if existing and mode == "append":
            combined = f"{existing.value}\n{clean_val}".strip() if existing.value else clean_val
        else:
            combined = clean_val
        bounded = combined[:max_chars]
        blk = WorkingMemoryBlock(
            block_id=existing.block_id if existing else f"blk_{uuid.uuid4().hex[:10]}",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            label=label,
            value=bounded,
            max_chars=max_chars,
            updated_by=actor,
        )
        self.working_memory_blocks[key] = blk
        self.memory_revisions.append(
            MemoryRevisionRecord(
                tenant_id=tenant_id,
                app_name=clean_app,
                user_id=user_id,
                memory_id=f"block:{label}",
                action="UPDATE" if existing else "ADD",
                previous_content=prev_val,
                new_content=bounded,
                reason=f"Working memory block '{label}' ({mode})",
                actor=actor,
            )
        )
        self.observability.inc("working_blocks_updated")
        return blk

    async def _ensure_pg_lifecycle_tables(self) -> None:
        """Idempotently ensures durable `memory_revisions` and `working_memory_blocks` tables exist on Postgres."""
        pg_store = self._pg_lifecycle_store()
        if self._pg_lifecycle_tables_ready or pg_store is None:
            return
        pool = await getattr(pg_store, "_get_pool")()
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_revisions (
                        revision_id      TEXT PRIMARY KEY,
                        tenant_id        TEXT NOT NULL,
                        app_name         TEXT NOT NULL,
                        user_id          TEXT NOT NULL,
                        memory_id        TEXT NOT NULL,
                        action           TEXT NOT NULL,
                        previous_content TEXT,
                        new_content      TEXT,
                        reason           TEXT NOT NULL DEFAULT '',
                        actor            TEXT NOT NULL DEFAULT 'memory_service',
                        timestamp_iso    TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS working_memory_blocks (
                        tenant_id   TEXT NOT NULL,
                        app_name    TEXT NOT NULL,
                        user_id     TEXT NOT NULL,
                        label       TEXT NOT NULL,
                        block_id    TEXT NOT NULL,
                        value       TEXT NOT NULL DEFAULT '',
                        max_chars   INTEGER NOT NULL DEFAULT 2000,
                        updated_by  TEXT NOT NULL DEFAULT 'agent',
                        updated_at  TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, app_name, user_id, label)
                    );
                    """
                )
        except Exception:
            # Non-superuser role (`platform_app_user`) relies on pre-provisioned tables from `init-db`
            pass
        self._pg_lifecycle_tables_ready = True

    async def _persist_pg_revision_only(self, rev: MemoryRevisionRecord) -> None:
        pg_store = self._pg_lifecycle_store()
        if pg_store is None:
            return
        await self._ensure_pg_lifecycle_tables()
        pool = await getattr(pg_store, "_get_pool")()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", rev.tenant_id
                )
                await conn.execute(
                    """
                    INSERT INTO memory_revisions
                        (revision_id, tenant_id, app_name, user_id, memory_id, action,
                         previous_content, new_content, reason, actor, timestamp_iso)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    ON CONFLICT (revision_id) DO NOTHING
                    """,
                    rev.revision_id,
                    rev.tenant_id,
                    rev.app_name,
                    rev.user_id,
                    rev.memory_id,
                    rev.action,
                    rev.previous_content,
                    rev.new_content,
                    rev.reason,
                    rev.actor,
                    rev.timestamp,
                )

    async def _persist_revision(self, rev: MemoryRevisionRecord) -> None:
        """Appends a MemoryRevisionRecord in memory AND persists it to PostgreSQL when available."""
        self.memory_revisions.append(rev)
        await self._persist_pg_revision_only(rev)

    async def async_get_memory_revisions(
        self,
        app_name: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[MemoryRevisionRecord]:
        """Reads durable memory revisions from PostgreSQL when available, else in-memory."""
        pg_store = self._pg_lifecycle_store()
        if pg_store is not None:
            await self._ensure_pg_lifecycle_tables()
            tenant_filter: str | None = None
            app_filter: str | None = None
            if app_name:
                tenant_filter, app_filter = self._split_tenant_app(app_name)
            principal = get_current_principal()
            if principal is not None:
                is_global_admin = (
                    principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
                )
                if not is_global_admin:
                    tenant_filter = principal.tenant_id
                    if principal.allowed_users is not None and user_id and user_id not in principal.allowed_users:
                        raise PermissionError(
                            f"User scope violation: principal '{principal.subject}' not allowed on user '{user_id}'"
                        )
            pool = await getattr(pg_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    rls_tenant = tenant_filter if tenant_filter else "*"
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_tenant
                    )
                    clauses: list[str] = []
                    params: list[Any] = []
                    if tenant_filter:
                        params.append(tenant_filter)
                        clauses.append(f"tenant_id = ${len(params)}")
                    if app_filter:
                        params.append(app_filter)
                        clauses.append(f"app_name = ${len(params)}")
                    if user_id:
                        params.append(user_id)
                        clauses.append(f"user_id = ${len(params)}")
                    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
                    params.append(limit)
                    rows = await conn.fetch(
                        f"""
                        SELECT revision_id, tenant_id, app_name, user_id, memory_id, action,
                               previous_content, new_content, reason, actor, timestamp_iso
                        FROM memory_revisions
                        {where_sql}
                        ORDER BY timestamp_iso DESC
                        LIMIT ${len(params)}
                        """,
                        *params,
                    )
            return [
                MemoryRevisionRecord(
                    revision_id=r["revision_id"],
                    tenant_id=r["tenant_id"],
                    app_name=r["app_name"],
                    user_id=r["user_id"],
                    memory_id=r["memory_id"],
                    action=r["action"],
                    previous_content=r["previous_content"],
                    new_content=r["new_content"],
                    reason=r["reason"],
                    actor=r["actor"],
                    timestamp=r["timestamp_iso"],
                )
                for r in rows
            ]
        return self.get_memory_revisions(app_name=app_name, user_id=user_id, limit=limit)

    async def async_get_working_memory_blocks(
        self, app_name: str, user_id: str
    ) -> list[WorkingMemoryBlock]:
        """Reads durable Working Memory Blocks from PostgreSQL when available, else in-memory."""
        pg_store = self._pg_lifecycle_store()
        if pg_store is not None:
            await self._ensure_pg_lifecycle_tables()
            tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
            pool = await getattr(pg_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    rows = await conn.fetch(
                        """
                        SELECT block_id, tenant_id, app_name, user_id, label, value,
                               max_chars, updated_by, updated_at
                        FROM working_memory_blocks
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                        ORDER BY label ASC
                        """,
                        tenant_id,
                        clean_app,
                        user_id,
                    )
            return [
                WorkingMemoryBlock(
                    block_id=r["block_id"],
                    tenant_id=r["tenant_id"],
                    app_name=r["app_name"],
                    user_id=r["user_id"],
                    label=r["label"],
                    value=r["value"],
                    max_chars=r["max_chars"],
                    updated_by=r["updated_by"],
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]
        return self.get_working_memory_blocks(app_name, user_id)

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
    ) -> WorkingMemoryBlock:
        """Persists a Letta-style Core Working Memory Block in memory AND PostgreSQL when available."""
        blk = self.upsert_working_memory_block(
            app_name=app_name,
            user_id=user_id,
            label=label,
            value=value,
            mode=mode,
            max_chars=max_chars,
            actor=actor,
        )
        pg_store = self._pg_lifecycle_store()
        if pg_store is not None:
            await self._ensure_pg_lifecycle_tables()
            pool = await getattr(pg_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", blk.tenant_id
                    )
                    await conn.execute(
                        """
                        INSERT INTO working_memory_blocks
                            (tenant_id, app_name, user_id, label, block_id, value,
                             max_chars, updated_by, updated_at)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                        ON CONFLICT (tenant_id, app_name, user_id, label) DO UPDATE
                        SET value = EXCLUDED.value,
                            max_chars = EXCLUDED.max_chars,
                            updated_by = EXCLUDED.updated_by,
                            updated_at = EXCLUDED.updated_at
                        """,
                        blk.tenant_id,
                        blk.app_name,
                        blk.user_id,
                        blk.label,
                        blk.block_id,
                        blk.value,
                        blk.max_chars,
                        blk.updated_by,
                        blk.updated_at,
                    )
            if self.memory_revisions:
                await self._persist_revision(self.memory_revisions[-1])
        await self.semantic_cache.bump_mutation_watermark(blk.tenant_id, user_id=user_id)
        return blk

    # ========================================================================
    # ENTERPRISE HUMAN-IN-THE-LOOP PLATFORM & GRAPH GOVERNANCE OPERATIONS
    # ========================================================================
    def get_platform_topology(
        self,
        registrar: PlatformOntologyRegistrar | None = None,
        *,
        auth_enabled: bool = False,
    ) -> dict[str, Any]:
        """Returns live adapter wiring per hexagonal storage port, worker status, and catalog summary."""
        packs = (
            sorted({p.pack_id for p in registrar._domain_packs.values()})
            if registrar is not None
            else []
        )
        return {
            "adapters": {
                "registry_adapter": type(self.registry).__name__,
                "episodic_adapter": type(self.episodic_store).__name__,
                "semantic_adapter": type(self.semantic_store).__name__,
                "seed_store_adapter": type(self.episodic_store).__name__,
                "graph_adapter": type(self.graph).__name__,
                "playbook_adapter": type(self.playbook_adapter).__name__,
                "session_adapter": type(self.session_store).__name__,
                "embedding_adapter": type(self.embedder).__name__,
                "extractor_adapter": type(self.extractor).__name__,
                "split_episodic_and_semantic": self.episodic_store is not self.semantic_store,
            },
            "workers": {
                "outbox_worker_running": bool(
                    (self._outbox_task is not None and not self._outbox_task.done())
                    or self.background_tasks.outbox_worker_running
                ),
                "maintenance_worker_running": self.maintenance_worker_running,
                "auto_dream_scheduler_running": self.background_tasks.dream_scheduler_running,
                "background_queue_workers_running": self.background_tasks.queue_workers_running,
                "pending_queue_depth": self.background_tasks.pending_queue_depth,
                "sync_outbox_immediately": self.sync_outbox_immediately,
            },
            "security": {
                "auth_enabled": auth_enabled,
                "postgres_rls_backed": self._pg_lifecycle_store() is not None,
            },
            "circuit_breaker_state": self.circuit_breaker.state,
            "default_extraction_mode": self.default_extraction_mode.value,
            "registered_domain_packs": packs,
        }

    async def list_registered_apps(
        self, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Lists onboarded agent applications (`AppMemoryManifest` / `CompiledTBox`) scoped strictly
        to the authenticated caller's tenant (unless global `PLATFORM_ADMIN` with `tenant_id='*'`).
        """
        principal = get_current_principal()
        effective_tenant = tenant_id
        allowed_apps: set[str] | None = None
        if principal is not None:
            is_global_admin = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
            )
            if not is_global_admin:
                if tenant_id and tenant_id != principal.tenant_id:
                    raise PermissionError(
                        f"Tenant isolation violation: principal '{principal.subject}' cannot list apps for tenant '{tenant_id}'"
                    )
                effective_tenant = principal.tenant_id
                if principal.allowed_apps is not None:
                    allowed_apps = {a.split(":", 1)[-1] for a in principal.allowed_apps}

        apps_out: list[dict[str, Any]] = []
        if hasattr(self.registry, "registry") and isinstance(
            getattr(self.registry, "registry"), dict
        ):
            reg_map: dict[tuple[str, str], tuple[list[str], str, CompiledTBox]] = getattr(
                self.registry, "registry"
            )
            for (t_id, a_name), (read_ns, write_ns, tbox) in sorted(reg_map.items()):
                if effective_tenant and t_id != effective_tenant:
                    continue
                if allowed_apps is not None and a_name not in allowed_apps:
                    continue
                apps_out.append(
                    {
                        "tenant_id": t_id,
                        "app_name": a_name,
                        "read_namespaces": list(read_ns),
                        "write_namespace": write_ns,
                        "tbox_version": tbox.version,
                        "classes_count": len(tbox.classes),
                        "relations_count": len(tbox.relations),
                        "extraction_mode": tbox.extraction_mode.value,
                    }
                )
            return apps_out

        if hasattr(self.registry, "_get_pool"):
            import json as _json

            pool = await getattr(self.registry, "_get_pool")()
            async with pool.acquire() as conn:
                if effective_tenant:
                    rows = await conn.fetch(
                        """
                        SELECT tenant_id, app_name, read_namespaces, write_namespace,
                               ontology_schema, max_rpm, updated_at
                        FROM platform_app_registry
                        WHERE tenant_id = $1
                        ORDER BY tenant_id ASC, app_name ASC
                        """,
                        effective_tenant,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT tenant_id, app_name, read_namespaces, write_namespace,
                               ontology_schema, max_rpm, updated_at
                        FROM platform_app_registry
                        ORDER BY tenant_id ASC, app_name ASC
                        """
                    )
            for r in rows:
                a_name = str(r["app_name"])
                if allowed_apps is not None and a_name not in allowed_apps:
                    continue
                raw_ont = r["ontology_schema"]
                if isinstance(raw_ont, str):
                    raw_ont = _json.loads(raw_ont)
                tbox_dict = raw_ont if isinstance(raw_ont, dict) else {}
                apps_out.append(
                    {
                        "tenant_id": str(r["tenant_id"]),
                        "app_name": a_name,
                        "read_namespaces": list(r["read_namespaces"] or []),
                        "write_namespace": str(r["write_namespace"]),
                        "tbox_version": str(tbox_dict.get("version", "1.0.0")),
                        "classes_count": len(tbox_dict.get("classes") or {}),
                        "relations_count": len(tbox_dict.get("relations") or {}),
                        "extraction_mode": str(tbox_dict.get("extraction_mode", "hot")),
                        "max_rpm": int(r["max_rpm"]),
                        "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                    }
                )
            return apps_out

        if hasattr(self.registry, "_get_redis"):
            import json as _json

            r_client = await getattr(self.registry, "_get_redis")()
            prefix = getattr(self.registry, "key_prefix", "adk_memory")
            pattern = (
                f"{prefix}:registry:{effective_tenant}:*"
                if effective_tenant
                else f"{prefix}:registry:*"
            )
            keys = [k async for k in r_client.scan_iter(match=pattern)]
            for k in sorted(keys):
                raw_val = await r_client.get(k)
                if not raw_val:
                    continue
                parsed = _json.loads(raw_val)
                parts = str(k).split(":")
                t_id = parts[-2] if len(parts) >= 2 else (effective_tenant or self.default_tenant_id)
                a_name = parts[-1]
                if allowed_apps is not None and a_name not in allowed_apps:
                    continue
                tbox_dict = parsed.get("tbox") or {}
                apps_out.append(
                    {
                        "tenant_id": t_id,
                        "app_name": a_name,
                        "read_namespaces": list(parsed.get("read_namespaces") or []),
                        "write_namespace": str(parsed.get("write_namespace", "")),
                        "tbox_version": str(tbox_dict.get("version", "1.0.0")),
                        "classes_count": len(tbox_dict.get("classes") or {}),
                        "relations_count": len(tbox_dict.get("relations") or {}),
                        "extraction_mode": str(tbox_dict.get("extraction_mode", "hot")),
                    }
                )
        return apps_out

    async def inspect_app_ontology_overflow(self, app_name: str) -> dict[str, Any]:
        """
        Human Steward Inspection Queue (`Bucket-2` Overflow):
        Returns all quarantined novel candidate classes (`[ProposedClass=...]`) and predicates
        (`[ProposedPredicate=...]`) in `app:{tenant}:{app}` before promoting via `evolve_app_ontology_from_overflow`.
        """
        from collections import defaultdict
        import re

        tenant_id, clean_app = self._split_tenant_app(app_name)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, "ontology_steward")

        class_counts: dict[str, int] = defaultdict(int)
        class_examples: dict[str, list[str]] = defaultdict(list)
        pred_counts: dict[str, int] = defaultdict(int)
        pred_meta: dict[str, dict[str, Any]] = {}

        # 1. Inspect quarantined seed vertices via `SemanticStoreAdapter`
        seed_rows: list[tuple[str, str]] = []
        if hasattr(self.semantic_store, "list_namespace_seeds"):
            ns_seeds = await self.semantic_store.list_namespace_seeds(
                ctx, ctx.app_private_namespace, limit=200
            )
            seed_rows = [(s.canonical_name, s.summary) for s in ns_seeds]
        elif hasattr(self.semantic_store, "seeds"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            for (t_id, _vid), seed in seeds_dict.items():
                if t_id == tenant_id and seed.namespace == ctx.app_private_namespace:
                    seed_rows.append((seed.canonical_name, seed.summary))

        for cname, summary in seed_rows:
            m = re.search(r"\[ProposedClass=([^\]]+)\]\s*(.*)", summary)
            if m:
                cand_cls = PlatformOntologyRegistrar.canonicalize_class_name(m.group(1).strip())
                class_counts[cand_cls] += 1
                if cname and cname not in class_examples[cand_cls] and len(class_examples[cand_cls]) < 5:
                    class_examples[cand_cls].append(cname)

        # 2. Inspect quarantined overflow edges across InMemory, Neo4j/Neptune openCypher, or PostgresGraphAdapter
        edge_rows: list[tuple[str, float, str]] = []
        if hasattr(self.graph, "edges"):
            for edge in getattr(self.graph, "edges"):
                if (
                    edge.get("tenant_id") == tenant_id
                    and edge.get("namespace") == ctx.app_private_namespace
                    and edge.get("t_invalid") == "ACTIVE"
                ):
                    edge_rows.append(
                        (
                            str(edge.get("fact_summary", "")),
                            float(edge.get("confidence", 1.0)),
                            str(edge.get("source_episode_id", "")),
                        )
                    )
        elif hasattr(self.graph, "_run_cypher"):
            c_rows = await getattr(self.graph, "_run_cypher")(
                tenant_id,
                """
                MATCH (s:Entity)-[r:RELATES {tenant_id: $tid, namespace: $ns, t_invalid: 'ACTIVE'}]->(t:Entity)
                WHERE r.fact_summary STARTS WITH '[ProposedPredicate='
                RETURN r.fact_summary AS summary,
                       coalesce(r.confidence, 1.0) AS conf,
                       coalesce(r.source_episode_id, '') AS ep_id
                LIMIT 200
                """,
                {"tid": tenant_id, "ns": ctx.app_private_namespace},
            )
            edge_rows = [
                (str(r["summary"]), float(r.get("conf", 1.0)), str(r.get("ep_id", "")))
                for r in c_rows
            ]
        elif hasattr(self.graph, "_get_pool"):
            pool = await getattr(self.graph, "_get_pool")()
            async with pool.acquire() as conn:
                p_rows = await conn.fetch(
                    """
                    SELECT fact_summary, confidence, source_episode_id
                    FROM platform_graph_edges
                    WHERE tenant_id = $1 AND namespace = $2 AND t_invalid = 'ACTIVE'
                      AND fact_summary LIKE '[ProposedPredicate=%'
                    LIMIT 200
                    """,
                    tenant_id,
                    ctx.app_private_namespace,
                )
            edge_rows = [
                (str(r["fact_summary"]), float(r["confidence"]), str(r["source_episode_id"]))
                for r in p_rows
            ]

        for f_sum, conf, ep_id in edge_rows:
            me = re.search(
                r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                f_sum,
            )
            if me:
                p_norm = PlatformOntologyRegistrar.canonicalize_predicate_name(me.group(1))
                d_cls = PlatformOntologyRegistrar.canonicalize_class_name(me.group(2))
                r_cls = PlatformOntologyRegistrar.canonicalize_class_name(me.group(3))
                clean_fact = me.group(4).strip()
                pred_counts[p_norm] += 1
                entry = pred_meta.setdefault(
                    p_norm,
                    {
                        "proposed_predicate": p_norm,
                        "proposed_domain": d_cls,
                        "proposed_range": r_cls,
                        "max_confidence": conf,
                        "sample_facts": [],
                        "source_episode_ids": [],
                    },
                )
                entry["max_confidence"] = max(float(entry["max_confidence"]), conf)
                if clean_fact and clean_fact not in entry["sample_facts"] and len(entry["sample_facts"]) < 5:
                    entry["sample_facts"].append(clean_fact)
                if ep_id and ep_id not in entry["source_episode_ids"]:
                    entry["source_episode_ids"].append(ep_id)

        candidate_classes = [
            {
                "proposed_class": cls_name,
                "inferred_upper_class": PlatformOntologyRegistrar.infer_upper_concept_parent(cls_name),
                "already_in_tbox": cls_name in ctx.tbox.classes,
                "support_count": count,
                "sample_entities": class_examples[cls_name],
            }
            for cls_name, count in sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        candidate_relations = [
            {
                **pred_meta[p_name],
                "already_in_tbox": p_name in ctx.tbox.relations,
                "support_count": count,
            }
            for p_name, count in sorted(pred_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        return {
            "tenant_id": tenant_id,
            "app_name": clean_app,
            "quarantine_namespace": ctx.app_private_namespace,
            "target_governed_namespace": ctx.write_namespace,
            "candidate_classes_count": len(candidate_classes),
            "candidate_relations_count": len(candidate_relations),
            "candidate_classes": candidate_classes,
            "candidate_relations": candidate_relations,
        }

    async def query_graph_facts(
        self,
        app_name: str,
        user_id: str = "inspector",
        *,
        query: str = "",
        as_of_iso: str | None = None,
        max_hops: int = 2,
        limit: int = 50,
        include_historical: bool = False,
    ) -> list[GraphFactReadResult]:
        """
        Queries structured Tier-2 Bi-Temporal Knowledge Graph facts (`GraphFactReadResult`)
        for human stewards, debugging, and audit UIs (supports semantic `query`, unfiltered
        namespace listing, `as_of_iso` time-travel, or `include_historical=True`).
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)

        if query.strip() and not include_historical:
            q_vec = await self.embedder.embed(query)
            seeds = await self.semantic_store.hybrid_seed_search(ctx, query, q_vec, limit=8)
            seed_ids = [s.vertex_id for s in seeds]
            if seed_ids:
                return await self.graph.expand_active_subgraph(
                    ctx,
                    seed_ids,
                    as_of_iso=as_of_iso,
                    max_hops=max_hops,
                    limit=limit,
                )

        # Direct namespace-scoped graph inspection (active, point-in-time `as_of_iso`, or full bi-temporal history)
        out: list[GraphFactReadResult] = []
        q_low = query.strip().lower()
        if hasattr(self.graph, "edges") and hasattr(self.semantic_store, "seeds"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            for r in getattr(self.graph, "edges"):
                if r.get("tenant_id") != tenant_id or r.get("namespace") not in ctx.read_namespaces:
                    continue
                t_val = str(r.get("t_valid", ""))
                t_inv = str(r.get("t_invalid", "ACTIVE"))
                if not include_historical:
                    if as_of_iso is None:
                        if t_inv != "ACTIVE":
                            continue
                    elif not (t_val <= as_of_iso and (t_inv == "ACTIVE" or t_inv > as_of_iso)):
                        continue
                s_seed = seeds_dict.get((tenant_id, str(r.get("source_vertex_id", ""))))
                t_seed = seeds_dict.get((tenant_id, str(r.get("target_vertex_id", ""))))
                s_name = s_seed.canonical_name if s_seed else str(r.get("source_vertex_id", ""))
                t_name = t_seed.canonical_name if t_seed else str(r.get("target_vertex_id", ""))
                f_sum = str(r.get("fact_summary", ""))
                pred = str(r.get("predicate", ""))
                if q_low and not any(
                    q_low in fld.lower() for fld in (s_name, t_name, pred, f_sum)
                ):
                    continue
                out.append(
                    GraphFactReadResult(
                        source_name=s_name,
                        source_class=s_seed.entity_class if s_seed else "p:Concept",
                        predicate=pred,
                        target_name=t_name,
                        target_class=t_seed.entity_class if t_seed else "p:Concept",
                        fact_summary=f_sum,
                        t_valid=t_val,
                        t_invalid=t_inv,
                        namespace=str(r.get("namespace", "")),
                        source_episode_id=str(r.get("source_episode_id", "")),
                        confidence=float(r.get("confidence", 1.0)),
                    )
                )
                if len(out) >= limit:
                    break
            return out

        if hasattr(self.graph, "_run_cypher"):
            if include_historical:
                temp_clause = "true"
            elif as_of_iso is None:
                temp_clause = "r.t_invalid = 'ACTIVE'"
            else:
                temp_clause = "r.t_valid <= $as_of AND (r.t_invalid = 'ACTIVE' OR r.t_invalid > $as_of)"
            rows = await getattr(self.graph, "_run_cypher")(
                tenant_id,
                f"""
                MATCH (s:Entity)-[r:RELATES]->(t:Entity)
                WHERE s.tenant_id = $tid
                  AND t.tenant_id = $tid
                  AND r.namespace IN $read_ns
                  AND {temp_clause}
                RETURN s.canonical_name AS src,
                       coalesce(s.entity_class, 'p:Concept') AS src_cls,
                       r.predicate AS pred,
                       t.canonical_name AS tgt,
                       coalesce(t.entity_class, 'p:Concept') AS tgt_cls,
                       r.fact_summary AS summary,
                       r.t_valid AS t_valid,
                       r.t_invalid AS t_invalid,
                       r.namespace AS ns,
                       coalesce(r.source_episode_id, '') AS ep_id,
                       coalesce(r.confidence, 1.0) AS conf
                ORDER BY r.t_valid DESC
                LIMIT $limit
                """,
                {
                    "tid": tenant_id,
                    "read_ns": ctx.read_namespaces,
                    "as_of": as_of_iso or "",
                    "limit": limit * 2 if q_low else limit,
                },
            )
            for r in rows:
                if q_low and not any(
                    q_low in str(r.get(k, "")).lower()
                    for k in ("src", "tgt", "pred", "summary")
                ):
                    continue
                out.append(
                    GraphFactReadResult(
                        source_name=str(r["src"]),
                        source_class=str(r.get("src_cls", "p:Concept")),
                        predicate=str(r["pred"]),
                        target_name=str(r["tgt"]),
                        target_class=str(r.get("tgt_cls", "p:Concept")),
                        fact_summary=str(r["summary"]),
                        t_valid=str(r["t_valid"]),
                        t_invalid=str(r["t_invalid"]),
                        namespace=str(r["ns"]),
                        source_episode_id=str(r.get("ep_id", "")),
                        confidence=float(r.get("conf", 1.0)),
                    )
                )
                if len(out) >= limit:
                    break
            return out

        if hasattr(self.graph, "_get_pool"):
            pool = await getattr(self.graph, "_get_pool")()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT sv.canonical_name AS src, sv.entity_class AS src_cls,
                           e.predicate AS pred, tv.canonical_name AS tgt, tv.entity_class AS tgt_cls,
                           e.fact_summary AS summary, e.t_valid, e.t_invalid, e.namespace AS ns,
                           e.source_episode_id AS ep_id, e.confidence AS conf
                    FROM platform_graph_edges e
                    JOIN platform_graph_vertices sv
                      ON sv.tenant_id = e.tenant_id AND sv.vertex_id = e.source_vertex_id
                    JOIN platform_graph_vertices tv
                      ON tv.tenant_id = e.tenant_id AND tv.vertex_id = e.target_vertex_id
                    WHERE e.tenant_id = $1 AND e.namespace = ANY($2::text[])
                    ORDER BY e.t_valid DESC
                    LIMIT $3
                    """,
                    tenant_id,
                    ctx.read_namespaces,
                    limit * 3,
                )
            for r in rows:
                t_val = str(r["t_valid"])
                t_inv = str(r["t_invalid"])
                if not include_historical:
                    if as_of_iso is None and t_inv != "ACTIVE":
                        continue
                    if as_of_iso is not None and not (
                        t_val <= as_of_iso and (t_inv == "ACTIVE" or t_inv > as_of_iso)
                    ):
                        continue
                if q_low and not any(
                    q_low in str(r[k]).lower() for k in ("src", "tgt", "pred", "summary")
                ):
                    continue
                out.append(
                    GraphFactReadResult(
                        source_name=str(r["src"]),
                        source_class=str(r["src_cls"]),
                        predicate=str(r["pred"]),
                        target_name=str(r["tgt"]),
                        target_class=str(r["tgt_cls"]),
                        fact_summary=str(r["summary"]),
                        t_valid=t_val,
                        t_invalid=t_inv,
                        namespace=str(r["ns"]),
                        source_episode_id=str(r["ep_id"] or ""),
                        confidence=float(r["conf"]),
                    )
                )
                if len(out) >= limit:
                    break
        return out

    async def invalidate_graph_fact(
        self,
        *,
        app_name: str,
        source_name: str,
        predicate: str,
        target_name: str,
        user_id: str = "steward",
        invalidated_at_iso: str | None = None,
        actor: str = "ontology_steward",
        reason: str = "Manual human steward invalidation",
    ) -> dict[str, Any]:
        """
        Human-in-the-Loop Graph Correction:
        Closes `t_invalid` on matching active `(source_name, predicate, target_name)` edge(s)
        within the app's readable namespaces across InMemory, Neo4j, Amazon Neptune, or PostgreSQL,
        and logs an immutable `MemoryRevisionRecord(action='GRAPH_FACT_INVALIDATE')`.
        """
        principal = get_current_principal()
        if principal is not None and not (
            principal.has_role(MemoryRole.ONTOLOGY_STEWARD)
            or principal.has_role(MemoryRole.COMPLIANCE_ADMIN)
        ):
            raise PermissionError(
                f"Forbidden: manual graph fact invalidation requires ONTOLOGY_STEWARD or COMPLIANCE_ADMIN (caller '{principal.subject}')"
            )

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        inv_ts = invalidated_at_iso or datetime.now(timezone.utc).isoformat()
        s_norm = source_name.strip().lower()
        p_norm = predicate.strip().upper()
        t_norm = target_name.strip().lower()
        invalidated_count = 0

        if hasattr(self.graph, "edges") and hasattr(self.semantic_store, "seeds"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            for edge in getattr(self.graph, "edges"):
                if (
                    edge.get("tenant_id") != tenant_id
                    or edge.get("namespace") not in ctx.read_namespaces
                    or edge.get("t_invalid") != "ACTIVE"
                    or str(edge.get("predicate", "")).upper() != p_norm
                ):
                    continue
                s_seed = seeds_dict.get((tenant_id, str(edge.get("source_vertex_id", ""))))
                t_seed = seeds_dict.get((tenant_id, str(edge.get("target_vertex_id", ""))))
                if (
                    s_seed
                    and t_seed
                    and s_seed.canonical_name.strip().lower() == s_norm
                    and t_seed.canonical_name.strip().lower() == t_norm
                ):
                    edge["t_invalid"] = inv_ts
                    invalidated_count += 1
        elif hasattr(self.graph, "_run_cypher"):
            rows = await getattr(self.graph, "_run_cypher")(
                tenant_id,
                """
                MATCH (s:Entity {tenant_id: $tid})-[r:RELATES {t_invalid: 'ACTIVE'}]->(t:Entity {tenant_id: $tid})
                WHERE r.namespace IN $read_ns
                  AND toLower(s.canonical_name) = $src
                  AND toUpper(r.predicate) = $pred
                  AND toLower(t.canonical_name) = $tgt
                SET r.t_invalid = $inv_ts
                RETURN count(r) AS cnt
                """,
                {
                    "tid": tenant_id,
                    "read_ns": ctx.read_namespaces,
                    "src": s_norm,
                    "pred": p_norm,
                    "tgt": t_norm,
                    "inv_ts": inv_ts,
                },
            )
            if rows:
                invalidated_count = int(rows[0].get("cnt", 0))
        elif hasattr(self.graph, "_get_pool"):
            pool = await getattr(self.graph, "_get_pool")()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    UPDATE platform_graph_edges e
                    SET t_invalid = $6
                    FROM platform_graph_vertices sv, platform_graph_vertices tv
                    WHERE e.tenant_id = $1
                      AND sv.tenant_id = $1 AND sv.vertex_id = e.source_vertex_id
                      AND tv.tenant_id = $1 AND tv.vertex_id = e.target_vertex_id
                      AND e.namespace = ANY($2::text[])
                      AND e.t_invalid = 'ACTIVE'
                      AND LOWER(sv.canonical_name) = $3
                      AND UPPER(e.predicate) = $4
                      AND LOWER(tv.canonical_name) = $5
                    RETURNING e.edge_id
                    """,
                    tenant_id,
                    ctx.read_namespaces,
                    s_norm,
                    p_norm,
                    t_norm,
                    inv_ts,
                )
                invalidated_count = len(rows)

        if invalidated_count == 0:
            raise ValueError(
                f"No active graph fact matching ({source_name})-[:{p_norm}]->({target_name}) found in tenant '{tenant_id}'."
            )

        rev = MemoryRevisionRecord(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            memory_id=f"graph:{source_name.strip()}:{p_norm}:{target_name.strip()}",
            action="GRAPH_FACT_INVALIDATE",
            previous_content=f"({source_name.strip()})-[:{p_norm} {{t_invalid='ACTIVE'}}]->({target_name.strip()})",
            new_content=f"t_invalid={inv_ts}",
            reason=reason,
            actor=actor,
        )
        await self._persist_revision(rev)
        await self.semantic_cache.bump_mutation_watermark(
            tenant_id, entity_names=[source_name, target_name]
        )
        return {
            "status": "invalidated",
            "invalidated_count": invalidated_count,
            "invalidated_at_iso": inv_ts,
            "revision": rev.model_dump(),
        }

    # ========================================================================
    # ACTIVE SESSION MANAGEMENT, COMPACTION, SEMANTIC CACHE, ROUTER & PROMPT HYDRATION
    # ========================================================================
    async def create_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: dict[str, Any] | None = None,
        session_id: str | None = None,
        ttl_seconds: int | None = None,
    ) -> ManagedSessionRecord:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        persisted_user_state = await self.session_store.get_user_state(
            tenant_id, clean_app, user_id
        )
        merged_state: dict[str, Any] = {
            f"user:{k}": v for k, v in persisted_user_state.items()
        }
        user_patch: dict[str, Any] = {}
        for k, v in (state or {}).items():
            merged_state[k] = v
            if k.startswith("user:"):
                user_patch[k[5:]] = v
        if user_patch:
            await self.session_store.upsert_user_state(
                tenant_id, clean_app, user_id, user_patch
            )
        now = time.time()
        rec = ManagedSessionRecord(
            session_id=session_id or f"sess_{uuid.uuid4().hex[:14]}",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            state=merged_state,
            events=[],
            created_at=now,
            last_update_time=now,
        )
        return await self.session_store.upsert_session(
            tenant_id, rec, ttl_seconds=ttl_seconds
        )

    async def get_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> ManagedSessionRecord | None:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return await self.session_store.get_session(
            tenant_id, clean_app, user_id, session_id
        )

    async def list_managed_sessions(
        self,
        *,
        app_name: str,
        user_id: str | None = None,
    ) -> list[ManagedSessionRecord]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        principal = get_current_principal()
        sessions = await self.session_store.list_sessions(
            tenant_id, clean_app, user_id=user_id
        )
        if principal is not None and principal.allowed_users is not None:
            sessions = [s for s in sessions if s.user_id in principal.allowed_users]
        return sessions

    async def get_managed_user_state(
        self, *, app_name: str, user_id: str
    ) -> dict[str, Any]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return await self.session_store.get_user_state(tenant_id, clean_app, user_id)

    async def upsert_managed_user_state(
        self, *, app_name: str, user_id: str, state_patch: dict[str, Any]
    ) -> dict[str, Any]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return await self.session_store.upsert_user_state(
            tenant_id, clean_app, user_id, state_patch
        )

    @staticmethod
    def _build_rolling_window_summary(
        existing_summary: str, turns_to_compact: Sequence[ActiveSessionTurn], max_chars: int = 1200
    ) -> str:
        lines: list[str] = []
        if existing_summary.strip():
            lines.append(existing_summary.strip())
        for t in turns_to_compact:
            clean_txt = " ".join(PIIScrubber.scrub(t.text).split())
            if clean_txt:
                lines.append(f"{t.author}: {clean_txt[:220]}")
        joined = " | ".join(lines)
        if len(joined) > max_chars:
            joined = "..." + joined[-(max_chars - 3) :]
        return joined

    async def append_managed_session_turn(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        turn: ActiveSessionTurn,
        state_update: dict[str, Any] | None = None,
        max_verbatim_events: int = 12,
        max_window_tokens: int = 2400,
        auto_consolidate_every_n: int = 4,
        consolidate_in_background: bool = False,
        ttl_seconds: int | None = None,
        summarizer_llm_fn: Any = None,
        max_cas_retries: int = 128,
    ) -> ManagedSessionRecord:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        scope_lock_key = (tenant_id, clean_app, user_id, session_id)
        if len(self._session_write_locks) > 4096 and scope_lock_key not in self._session_write_locks:
            unlocked = [k for k, lk in self._session_write_locks.items() if not lk.locked()]
            for k in unlocked[:2048]:
                self._session_write_locks.pop(k, None)
        in_proc_lock = self._session_write_locks.setdefault(scope_lock_key, asyncio.Lock())

        clean_turn = turn.model_copy(update={"text": PIIScrubber.scrub(turn.text)})
        combined_delta = {**clean_turn.state_delta, **(state_update or {})}
        user_patch: dict[str, Any] = {
            k[5:]: v
            for k, v in combined_delta.items()
            if not k.startswith("temp:") and k.startswith("user:")
        }
        if user_patch:
            await self.session_store.upsert_user_state(
                tenant_id, clean_app, user_id, user_patch
            )

        saved: ManagedSessionRecord | None = None
        delta_turns_to_promote: list[ActiveSessionTurn] = []
        compacted_this_write = False

        async with in_proc_lock:
            for attempt in range(max(1, max_cas_retries)):
                rec = await self.session_store.get_session(
                    tenant_id, clean_app, user_id, session_id
                )
                if rec is None:
                    persisted_user_state = await self.session_store.get_user_state(
                        tenant_id, clean_app, user_id
                    )
                    now_init = time.time()
                    rec = ManagedSessionRecord(
                        session_id=session_id,
                        tenant_id=tenant_id,
                        app_name=clean_app,
                        user_id=user_id,
                        state={f"user:{k}": v for k, v in persisted_user_state.items()},
                        events=[],
                        revision=0,
                        created_at=now_init,
                        last_update_time=now_init,
                    )
                base_rev = rec.revision
                rec.events.append(clean_turn)
                rec.last_update_time = time.time()
                for k, v in combined_delta.items():
                    if not k.startswith("temp:"):
                        rec.state[k] = v

                compacted_this_write = False
                uncompacted = rec.events[rec.compacted_event_count :]
                est_window_tokens = sum(max(1, len(t.text) // 4) for t in uncompacted)
                if (
                    max_verbatim_events > 0
                    and len(uncompacted) > max_verbatim_events
                ) or (
                    max_window_tokens > 0
                    and est_window_tokens > max_window_tokens
                    and len(uncompacted) > 2
                ):
                    keep_count = max(2, min(max_verbatim_events, len(uncompacted) // 2))
                    cut_idx = len(rec.events) - keep_count
                    if cut_idx > rec.compacted_event_count:
                        newly_compacted = rec.events[rec.compacted_event_count : cut_idx]
                        if summarizer_llm_fn is not None:
                            prompt = (
                                "Update the concise factual rolling session summary with these turns:\n"
                                f"Existing summary: {rec.rolling_summary or '(none)'}\n"
                                + "\n".join(f"{t.author}: {t.text}" for t in newly_compacted)
                            )
                            rec.rolling_summary = PIIScrubber.scrub(
                                str(await summarizer_llm_fn(prompt)).strip()
                            )[:1500]
                        else:
                            rec.rolling_summary = self._build_rolling_window_summary(
                                rec.rolling_summary, newly_compacted
                            )
                        rec.compacted_event_count = cut_idx
                        compacted_this_write = True

                delta_turns_to_promote = []
                unconsolidated = len(rec.events) - rec.consolidated_event_count
                if auto_consolidate_every_n > 0 and unconsolidated >= auto_consolidate_every_n:
                    delta_turns_to_promote = list(rec.events[rec.consolidated_event_count :])
                    rec.consolidated_event_count = len(rec.events)

                try:
                    saved = await self.session_store.upsert_session(
                        tenant_id,
                        rec,
                        ttl_seconds=ttl_seconds,
                        expected_revision=base_rev,
                    )
                    break
                except StaleSessionRevisionError:
                    self.observability.inc("session_cas_retries")
                    if attempt + 1 >= max_cas_retries:
                        raise
                    import random as _random

                    await asyncio.sleep(_random.uniform(0.001, min(0.04, 0.0015 * (attempt + 1))))

        assert saved is not None
        if compacted_this_write:
            self.observability.inc("session_windows_compacted")

        # Promote claimed delta turns AFTER winning the CAS commit so concurrent retries never double-promote!
        if delta_turns_to_promote:
            adk_events = [
                Event(
                    author=dt.author,
                    content=types.Content(
                        role=dt.role or "user",
                        parts=[types.Part.from_text(text=dt.text)],
                    ),
                )
                for dt in delta_turns_to_promote
                if dt.text.strip()
            ]
            if adk_events:
                if consolidate_in_background:
                    await self.enqueue_events_to_memory(
                        app_name=f"{tenant_id}:{clean_app}",
                        user_id=user_id,
                        events=adk_events,
                        session_id=session_id,
                    )
                else:
                    await self.add_events_to_memory(
                        app_name=f"{tenant_id}:{clean_app}",
                        user_id=user_id,
                        events=adk_events,
                        session_id=session_id,
                    )
                self.observability.inc("session_auto_consolidations")

        return saved

    async def consolidate_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        background: bool = False,
        max_cas_retries: int = 64,
    ) -> dict[str, Any]:
        """Flushes any remaining unconsolidated session turns into 4-Tier Long-Term Memory using CAS watermark claiming."""
        import random as _random

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        scope_lock_key = (tenant_id, clean_app, user_id, session_id)
        in_proc_lock = self._session_write_locks.setdefault(scope_lock_key, asyncio.Lock())

        delta_turns: list[ActiveSessionTurn] = []
        claimed_watermark = 0
        async with in_proc_lock:
            for attempt in range(max(1, max_cas_retries)):
                rec = await self.session_store.get_session(
                    tenant_id, clean_app, user_id, session_id
                )
                if rec is None:
                    raise ValueError(f"Session '{session_id}' not found for user '{user_id}'")
                delta_turns = list(rec.events[rec.consolidated_event_count :])
                claimed_watermark = len(rec.events)
                if not delta_turns:
                    break
                base_rev = rec.revision
                rec.consolidated_event_count = claimed_watermark
                try:
                    await self.session_store.upsert_session(
                        tenant_id, rec, expected_revision=base_rev
                    )
                    break
                except StaleSessionRevisionError:
                    self.observability.inc("session_cas_retries")
                    if attempt + 1 >= max_cas_retries:
                        raise
                    await asyncio.sleep(_random.uniform(0.001, min(0.04, 0.0015 * (attempt + 1))))

        adk_events = [
            Event(
                author=dt.author,
                content=types.Content(
                    role=dt.role or "user",
                    parts=[types.Part.from_text(text=dt.text)],
                ),
            )
            for dt in delta_turns
            if dt.text.strip()
        ]
        task_id: str | None = None
        if adk_events:
            if background:
                bg_rec = await self.enqueue_events_to_memory(
                    app_name=f"{tenant_id}:{clean_app}",
                    user_id=user_id,
                    events=adk_events,
                    session_id=session_id,
                )
                task_id = bg_rec.task_id
            else:
                await self.add_events_to_memory(
                    app_name=f"{tenant_id}:{clean_app}",
                    user_id=user_id,
                    events=adk_events,
                    session_id=session_id,
                )
            self.observability.inc("session_auto_consolidations")
        return {
            "session_id": session_id,
            "promoted_events": len(adk_events),
            "consolidated_event_count": claimed_watermark,
            "background": background,
            "task_id": task_id,
        }

    async def delete_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        consolidate_before_delete: bool = True,
    ) -> bool:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        if consolidate_before_delete:
            existing = await self.session_store.get_session(
                tenant_id, clean_app, user_id, session_id
            )
            if existing is not None and len(existing.events) > existing.consolidated_event_count:
                await self.consolidate_managed_session(
                    app_name=f"{tenant_id}:{clean_app}",
                    user_id=user_id,
                    session_id=session_id,
                )
        return await self.session_store.delete_session(
            tenant_id, clean_app, user_id, session_id
        )

    async def register_intent_route(
        self,
        *,
        app_name: str,
        intent_name: str,
        utterances: list[str],
        target_handler: str,
        min_similarity: float = 0.72,
        metadata: dict[str, Any] | None = None,
    ) -> IntentRouteSpec:
        tenant_id, clean_app = self._split_tenant_app(app_name)
        spec = IntentRouteSpec(
            tenant_id=tenant_id,
            app_name=clean_app,
            intent_name=intent_name,
            utterances=utterances,
            target_handler=target_handler,
            min_similarity=min_similarity,
            metadata=dict(metadata or {}),
        )
        return await self.intent_router.register_route(spec)

    async def store_semantic_cache(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        response_text: str,
        referenced_entities: Sequence[str] = (),
        ttl_seconds: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SemanticCacheEntry:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        return await self.semantic_cache.store(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            query=query,
            response_text=response_text,
            referenced_entities=referenced_entities,
            ttl_seconds=ttl_seconds,
            metadata=metadata,
        )

    async def lookup_semantic_cache(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        similarity_threshold: float | None = None,
    ) -> dict[str, Any]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        hit, sim, stale_evicted = await self.semantic_cache.lookup(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            query=query,
            similarity_threshold=similarity_threshold,
        )
        return {
            "hit": hit is not None,
            "similarity": sim,
            "stale_evicted": stale_evicted,
            "entry": hit.model_dump() if hit is not None else None,
        }

    async def invalidate_semantic_cache(
        self,
        *,
        app_name: str,
        user_id: str | None = None,
        entity_names: Sequence[str] = (),
    ) -> dict[str, Any]:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        evicted = await self.semantic_cache.invalidate_scope(
            tenant_id,
            app_name=clean_app,
            user_id=user_id,
            entity_names=entity_names,
        )
        return {"status": "invalidated", "evicted_entries": evicted}

    async def classify_intent_and_cache(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        check_cache: bool = True,
        playbook_threshold: float = 0.65,
        cache_threshold: float | None = None,
    ) -> IntentRouteDecision:
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        return await self.intent_router.classify(
            tenant_id=ctx.tenant_id,
            app_name=ctx.app_name,
            user_id=user_id,
            read_namespaces=ctx.read_namespaces,
            query=query,
            playbook_adapter=self.playbook_adapter,
            check_cache=check_cache,
            playbook_threshold=playbook_threshold,
            cache_threshold=cache_threshold,
        )

    async def hydrate_session_prompt(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        session_id: str | None = None,
        max_tokens: int = 2000,
        max_recent_turns: int = 8,
        base_system_prompt: str = "You are a helpful enterprise assistant grounded in verified memory.",
        check_semantic_cache: bool = True,
        retrieval_strategy: RetrievalStrategy | str = RetrievalStrategy.HARMONIC_RRF,
        topics: Sequence[str] | None = None,
        entities: Sequence[str] | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        recency_weight: float | None = None,
    ) -> HydratedPromptResponse:
        """
        Single-Call Token-Budgeted Prompt Hydration (`/v1/memory/prompt`):
        Packs all 5 context layers under a deterministic `max_tokens` budget (~4 chars/token)
        and propagates an explicit `truncated` flag when budget limits are reached:
          1. Core Working Memory Blocks (`[WORKING_MEMORY_BLOCKS]`)
          2. Matched Procedural Playbooks (`[MATCHED_PROCEDURAL_PLAYBOOKS]`)
          3. Active Bi-Temporal Knowledge Graph & User-Global Preferences (`[COMPOSITE_MEMORY_CONTEXT]`)
          4. Dual-Fidelity + Recency-Weighted Episodic Context (`[RECALLED_EPISODES]`)
          5. Rolling Session Summary + Active Verbatim Session Window (`messages`)
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        route_dec = await self.classify_intent_and_cache(
            app_name=f"{tenant_id}:{clean_app}",
            user_id=user_id,
            query=query,
            check_cache=check_semantic_cache,
        )

        search_resp = await self.search_memory(
            app_name=f"{tenant_id}:{clean_app}",
            user_id=user_id,
            query=query,
            retrieval_strategy=retrieval_strategy,
            topics=topics,
            entities=entities,
            created_after=created_after,
            created_before=created_before,
            recency_weight=recency_weight,
        )

        session_rec: ManagedSessionRecord | None = None
        if session_id:
            session_rec = await self.session_store.get_session(
                tenant_id, clean_app, user_id, session_id
            )

        max_chars = max(256, max_tokens * 4)
        used_chars = len(base_system_prompt) + len(query)
        truncated = False
        layers_included: list[str] = []
        sys_sections: list[str] = [base_system_prompt.strip()]

        # Reserve ~35% of budget for active session conversation turns when a session exists
        ltm_char_budget = int(max_chars * 0.68) if session_rec and session_rec.events else max_chars

        ep_snippets: list[str] = []
        for m in search_resp.memories:
            author = getattr(m, "author", None) or "memory"
            txt = ""
            if getattr(m, "content", None) and getattr(m.content, "parts", None):
                txt = "\n".join(p.text for p in m.content.parts if getattr(p, "text", None))
            if not txt.strip():
                continue
            if author == "working_memory_blocks":
                layer_name = "working_memory_blocks"
                block_txt = txt
            elif author == "platform_playbook_cache":
                layer_name = "procedural_playbooks"
                block_txt = txt
            elif author == "platform_knowledge_graph":
                layer_name = "bitemporal_knowledge_graph"
                block_txt = txt
            else:
                ep_snippets.append(f"- ({author}): {txt}")
                continue

            if used_chars + len(block_txt) + 2 <= ltm_char_budget:
                sys_sections.append(block_txt)
                used_chars += len(block_txt) + 2
                if layer_name not in layers_included:
                    layers_included.append(layer_name)
            else:
                rem = ltm_char_budget - used_chars
                if rem > 100:
                    sys_sections.append(block_txt[:rem] + "...[truncated]")
                    used_chars += rem
                    if layer_name not in layers_included:
                        layers_included.append(layer_name)
                truncated = True

        if ep_snippets:
            ep_block = "[RECALLED_EPISODES]\n" + "\n".join(ep_snippets)
            if used_chars + len(ep_block) + 2 <= ltm_char_budget:
                sys_sections.append(ep_block)
                used_chars += len(ep_block) + 2
                layers_included.append("episodic_memories")
            else:
                rem = ltm_char_budget - used_chars
                if rem > 80:
                    sys_sections.append(ep_block[:rem] + "...[truncated]")
                    used_chars += rem
                    layers_included.append("episodic_memories")
                truncated = True

        if session_rec and session_rec.rolling_summary.strip():
            sum_sec = f"[ACTIVE_SESSION_ROLLING_SUMMARY]\n{session_rec.rolling_summary.strip()}"
            if used_chars + len(sum_sec) + 2 <= max_chars:
                sys_sections.append(sum_sec)
                used_chars += len(sum_sec) + 2
                layers_included.append("rolling_session_summary")
            else:
                truncated = True

        messages: list[dict[str, str]] = []
        if session_rec and session_rec.events:
            active_turns = session_rec.events[session_rec.compacted_event_count :]
            if max_recent_turns > 0 and len(active_turns) > max_recent_turns:
                active_turns = active_turns[-max_recent_turns:]
                truncated = True
            kept_turn_msgs: list[dict[str, str]] = []
            # Walk newest-first so most recent verbatim turns always fit under budget
            for t in reversed(active_turns):
                role_norm = (
                    "assistant"
                    if t.author.lower() in ("agent", "assistant", "model", "ai")
                    or t.role.lower() in ("assistant", "model", "ai")
                    else "user"
                )
                if used_chars + len(t.text) <= max_chars:
                    kept_turn_msgs.append({"role": role_norm, "content": t.text})
                    used_chars += len(t.text)
                else:
                    truncated = True
                    break
            if kept_turn_msgs:
                kept_turn_msgs.reverse()
                messages.extend(kept_turn_msgs)
                layers_included.append("active_session_window")

        messages.append({"role": "user", "content": query})
        system_instruction = "\n\n".join(sys_sections)
        est_tokens = max(1, (len(system_instruction) + sum(len(m["content"]) for m in messages)) // 4)

        return HydratedPromptResponse(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            session_id=session_id,
            query=query,
            system_instruction=system_instruction,
            messages=messages,
            estimated_tokens=est_tokens,
            token_budget=max_tokens,
            truncated=truncated,
            layers_included=layers_included,
            cache_hit=route_dec.cache_hit,
            route_decision=route_dec,
        )

    async def list_playbooks(
        self, app_name: str, user_id: str = "inspector"
    ) -> list[PlaybookRecord]:
        """Lists active Tier-3 Procedural Playbooks visible to `app_name` across InMemory, Redis, or Postgres."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)

        if hasattr(self.playbook_adapter, "playbooks") and isinstance(
            getattr(self.playbook_adapter, "playbooks"), dict
        ):
            pb_map: dict[tuple[str, str], PlaybookRecord] = getattr(
                self.playbook_adapter, "playbooks"
            )
            return [
                pb
                for (t_id, _pid), pb in pb_map.items()
                if t_id == tenant_id and pb.namespace in ctx.read_namespaces
            ]

        if hasattr(self.playbook_adapter, "_get_redis"):
            r_client = await getattr(self.playbook_adapter, "_get_redis")()
            if r_client is not None:
                rkey = f"{getattr(self.playbook_adapter, 'key_prefix')}:{tenant_id}"
                raw_map = await r_client.hgetall(rkey)
                out_pbs: list[PlaybookRecord] = []
                for raw_json in raw_map.values():
                    pb = PlaybookRecord.model_validate_json(raw_json)
                    if pb.namespace in ctx.read_namespaces:
                        out_pbs.append(pb)
                return sorted(out_pbs, key=lambda p: (-p.success_count, p.playbook_id))
            local_pbs: dict[tuple[str, str], PlaybookRecord] = getattr(
                self.playbook_adapter, "_local_playbooks", {}
            )
            return [
                pb
                for (t_id, _pid), pb in local_pbs.items()
                if t_id == tenant_id and pb.namespace in ctx.read_namespaces
            ]

        if hasattr(self.playbook_adapter, "_get_pool"):
            import json as _json

            pool = await getattr(self.playbook_adapter, "_get_pool")()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT playbook_id, namespace, app_name, trigger_intent,
                           workflow_steps, resolution_summary, success_count
                    FROM platform_playbooks
                    WHERE tenant_id = $1 AND namespace = ANY($2::text[])
                    ORDER BY success_count DESC, updated_at DESC
                    """,
                    tenant_id,
                    ctx.read_namespaces,
                )
            return [
                PlaybookRecord(
                    playbook_id=str(r["playbook_id"]),
                    tenant_id=tenant_id,
                    namespace=str(r["namespace"]),
                    app_name=str(r["app_name"]),
                    trigger_intent=str(r["trigger_intent"]),
                    workflow_steps=_json.loads(r["workflow_steps"])
                    if isinstance(r["workflow_steps"], str)
                    else list(r["workflow_steps"]),
                    resolution_summary=str(r["resolution_summary"]),
                    success_count=int(r["success_count"]),
                )
                for r in rows
            ]
        return []

    async def delete_playbook(
        self,
        app_name: str,
        playbook_id: str,
        *,
        user_id: str = "steward",
        actor: str = "ontology_steward",
        reason: str = "Manual playbook retirement",
    ) -> dict[str, Any]:
        """Retires/deletes a Tier-3 Procedural Playbook after verifying tenant & namespace visibility."""
        principal = get_current_principal()
        if principal is not None and not (
            principal.has_role(MemoryRole.ONTOLOGY_STEWARD)
            or principal.has_role(MemoryRole.COMPLIANCE_ADMIN)
        ):
            raise PermissionError(
                f"Forbidden: playbook deletion requires ONTOLOGY_STEWARD or COMPLIANCE_ADMIN (caller '{principal.subject}')"
            )

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        prev_intent: str | None = None

        if hasattr(self.playbook_adapter, "playbooks") and isinstance(
            getattr(self.playbook_adapter, "playbooks"), dict
        ):
            pb_map: dict[tuple[str, str], PlaybookRecord] = getattr(
                self.playbook_adapter, "playbooks"
            )
            target = pb_map.get((tenant_id, playbook_id))
            if target and target.namespace in ctx.read_namespaces:
                prev_intent = target.trigger_intent
                del pb_map[(tenant_id, playbook_id)]
        elif hasattr(self.playbook_adapter, "_get_redis"):
            r_client = await getattr(self.playbook_adapter, "_get_redis")()
            if r_client is not None:
                rkey = f"{getattr(self.playbook_adapter, 'key_prefix')}:{tenant_id}"
                raw_json = await r_client.hget(rkey, playbook_id)
                if raw_json:
                    cand = PlaybookRecord.model_validate_json(raw_json)
                    if cand.namespace in ctx.read_namespaces:
                        prev_intent = cand.trigger_intent
                        await r_client.hdel(rkey, playbook_id)
            else:
                local_pbs: dict[tuple[str, str], PlaybookRecord] = getattr(
                    self.playbook_adapter, "_local_playbooks", {}
                )
                target = local_pbs.get((tenant_id, playbook_id))
                if target and target.namespace in ctx.read_namespaces:
                    prev_intent = target.trigger_intent
                    del local_pbs[(tenant_id, playbook_id)]
        elif hasattr(self.playbook_adapter, "_get_pool"):
            pool = await getattr(self.playbook_adapter, "_get_pool")()
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    DELETE FROM platform_playbooks
                    WHERE tenant_id = $1 AND playbook_id = $2 AND namespace = ANY($3::text[])
                    RETURNING trigger_intent
                    """,
                    tenant_id,
                    playbook_id,
                    ctx.read_namespaces,
                )
                if row:
                    prev_intent = str(row["trigger_intent"])

        if prev_intent is None:
            raise ValueError(
                f"Playbook '{playbook_id}' not found in tenant '{tenant_id}' for app '{clean_app}'."
            )

        rev = MemoryRevisionRecord(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            memory_id=f"playbook:{playbook_id}",
            action="PLAYBOOK_DELETE",
            previous_content=prev_intent,
            reason=reason,
            actor=actor,
        )
        await self._persist_revision(rev)
        return {"status": "deleted", "playbook_id": playbook_id, "revision": rev.model_dump()}

    async def get_outbox_status(self, batch_size: int = 50) -> dict[str, Any]:
        """Inspects transactional outbox counts and pending graph relay items (requires global PLATFORM_ADMIN)."""
        principal = get_current_principal()
        if principal is not None and not (
            principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
        ):
            raise PermissionError(
                "Forbidden: global transactional outbox status requires PLATFORM_ADMIN with tenant_id='*'"
            )

        pending_ops = await self.episodic_store.fetch_pending_outbox(batch_size=batch_size)
        counts_by_status: dict[str, int] = {"PENDING_OR_RETRY": len(pending_ops)}
        if hasattr(self.episodic_store, "_get_pool"):
            pool = await getattr(self.episodic_store, "_get_pool")()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT status, COUNT(*)::int AS cnt
                    FROM graph_transactional_outbox
                    GROUP BY status
                    """
                )
            counts_by_status = {str(r["status"]): int(r["cnt"]) for r in rows}

        return {
            "counts_by_status": counts_by_status,
            "pending_preview_count": len(pending_ops),
            "pending_preview": [
                {
                    "outbox_id": op.outbox_id,
                    "tenant_id": op.tenant_id,
                    "operation_type": op.operation_type,
                    "attempts": op.attempts,
                }
                for op in pending_ops
            ],
        }

    # ========================================================================
    # APP-MANAGED BACKGROUND TASK SUPERVISOR & 7-STAGE AUTO-DREAMING ENGINE
    # ========================================================================
    async def start_background_workers(
        self,
        *,
        enable_queue_workers: bool = True,
        enable_outbox_relay: bool = True,
        enable_auto_dream: bool | None = None,
        run_dream_immediately: bool = False,
    ) -> dict[str, Any]:
        """Starts the app-managed background queue workers, outbox relay, and Auto-Dreaming scheduler."""
        return await self.background_tasks.start(
            enable_queue_workers=enable_queue_workers,
            enable_outbox_relay=enable_outbox_relay,
            enable_auto_dream=enable_auto_dream,
            run_dream_immediately=run_dream_immediately,
        )

    async def stop_background_workers(
        self, *, drain: bool = True, timeout_sec: float = 10.0
    ) -> None:
        """Gracefully drains in-flight background jobs and stops all managed daemons."""
        await self.background_tasks.stop(drain=drain, timeout_sec=timeout_sec)
        await self.stop_outbox_worker()
        await self.stop_maintenance_worker()

    async def drain_background_tasks(self, timeout_sec: float = 15.0) -> bool:
        """Blocks until all queued background ingestion, trace, and dreaming tasks complete."""
        return await self.background_tasks.drain(timeout_sec=timeout_sec)

    async def enqueue_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: dict[str, Any] | None = None,
        defer_extraction: bool | None = None,
        extraction_mode: ExtractionMode | str | None = None,
        segment_topically: bool = False,
        extract_atomic_facts: bool = False,
    ) -> BackgroundTaskRecord:
        """
        Enqueues turn ingestion onto the app-managed `BackgroundTaskManager` queue with
        captured `AuthPrincipal` security context, exponential-backoff retries, and tracking.
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        events_snapshot = list(events)
        meta_snapshot = dict(custom_metadata or {})

        async def _run() -> dict[str, Any]:
            await self.add_events_to_memory(
                app_name=f"{tenant_id}:{clean_app}",
                user_id=user_id,
                events=events_snapshot,
                session_id=session_id,
                custom_metadata=meta_snapshot,
                defer_extraction=defer_extraction,
                extraction_mode=extraction_mode,
                segment_topically=segment_topically,
                extract_atomic_facts=extract_atomic_facts,
            )
            return {
                "events_ingested": len(events_snapshot),
                "session_id": session_id or "default_session",
                "segment_topically": segment_topically,
                "extract_atomic_facts": extract_atomic_facts,
            }

        return await self.background_tasks.submit_job(
            task_type="INGEST_EVENTS",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            payload_summary={
                "events_count": len(events_snapshot),
                "session_id": session_id or "default_session",
                "extraction_mode": str(
                    extraction_mode.value
                    if isinstance(extraction_mode, ExtractionMode)
                    else (extraction_mode or self.default_extraction_mode.value)
                ),
            },
            runner_factory=_run,
        )

    async def enqueue_document_ingestion(
        self,
        *,
        app_name: str,
        user_id: str,
        content: str | bytes = "",
        content_base64: str | None = None,
        document_title: str = "Document",
        filename: str = "",
        mime_type: str = "",
        session_id: str | None = None,
        extract_ontology: bool = True,
        register_playbooks: bool = True,
        share_playbooks_in_domain: bool = True,
    ) -> BackgroundTaskRecord:
        """Enqueues multi-format document/SOP ingestion onto the managed background queue."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)

        async def _run() -> dict[str, Any]:
            rep = await self.ingest_document(
                app_name=f"{tenant_id}:{clean_app}",
                user_id=user_id,
                content=content,
                content_base64=content_base64,
                document_title=document_title,
                filename=filename,
                mime_type=mime_type,
                session_id=session_id,
                extract_ontology=extract_ontology,
                register_playbooks=register_playbooks,
                share_playbooks_in_domain=share_playbooks_in_domain,
            )
            return rep.model_dump()

        return await self.background_tasks.submit_job(
            task_type="INGEST_DOCUMENT",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            payload_summary={"document_title": document_title, "filename": filename},
            runner_factory=_run,
        )

    async def enqueue_decision_trace(
        self,
        *,
        app_name: str,
        user_id: str,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
    ) -> BackgroundTaskRecord:
        """Enqueues Tier-3 procedural tool-trace persistence onto the managed background queue."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        steps_snapshot = list(steps)

        async def _run() -> dict[str, Any]:
            await self.record_decision_trace(
                app_name=f"{tenant_id}:{clean_app}",
                user_id=user_id,
                run_id=run_id,
                session_id=session_id,
                steps=steps_snapshot,
            )
            return {"run_id": run_id, "steps_recorded": len(steps_snapshot)}

        return await self.background_tasks.submit_job(
            task_type="RECORD_TRACE",
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            payload_summary={"run_id": run_id, "steps_count": len(steps_snapshot)},
            runner_factory=_run,
        )

    async def enqueue_auto_dream(
        self,
        *,
        app_name: str | None = None,
        tenant_id: str | None = None,
        triggered_by: str = "api_async",
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> BackgroundTaskRecord:
        """Enqueues an asynchronous 7-Stage Auto-Dreaming consolidation cycle."""
        principal = get_current_principal()
        resolved_tenant = tenant_id
        resolved_app = "*"
        if app_name:
            resolved_tenant, resolved_app = self._split_tenant_app(app_name)
        elif principal is not None and principal.tenant_id != "*":
            resolved_tenant = principal.tenant_id
        eff_tenant = resolved_tenant or self.default_tenant_id

        async def _run() -> dict[str, Any]:
            rep = await self.background_tasks.run_dream_with_distributed_lock(
                triggered_by=triggered_by,
                tenant_id=resolved_tenant,
                app_name=None if resolved_app == "*" else resolved_app,
                registrar=registrar,
            )
            return rep.model_dump()

        return await self.background_tasks.submit_job(
            task_type="AUTO_DREAM_CYCLE",
            tenant_id=eff_tenant,
            app_name=resolved_app,
            user_id=principal.subject if principal is not None else "dream_scheduler",
            payload_summary={"triggered_by": triggered_by, "app_filter": resolved_app},
            runner_factory=_run,
        )

    async def _synthesize_playbooks_from_recurring_traces(
        self,
        *,
        min_support: int = 2,
        tenant_filter: str | None = None,
        app_filter: str | None = None,
    ) -> int:
        """
        Stage 5 (Procedural Dreaming):
        Discovers recurring multi-step tool trajectories (`>= min_support` runs with `>= 2` steps)
        across recorded decision traces (both in-process & Neo4j/Neptune `:AgentRun -> :ToolCall`)
        and synthesizes reusable Tier-3 `PlaybookRecord` SOPs into `self.playbook_adapter`.
        """
        from collections import defaultdict

        trajectories: list[tuple[str, str, tuple[str, ...], str]] = []
        seen_runs: set[tuple[str, str]] = set()

        for tr in self._recorded_trace_history:
            t_id = str(tr["tenant_id"])
            a_name = str(tr["app_name"])
            r_id = str(tr["run_id"])
            if tenant_filter and t_id != tenant_filter:
                continue
            if app_filter and a_name != app_filter:
                continue
            seen_runs.add((t_id, r_id))
            ordered_steps = sorted(
                tr.get("steps") or [], key=lambda s: int(s.get("step_index", 0))
            )
            tool_seq = tuple(
                str(s["tool_name"]).strip()
                for s in ordered_steps
                if str(s.get("tool_name", "")).strip()
            )
            if len(tool_seq) >= 2:
                first_in = str(ordered_steps[0].get("tool_input_summary") or "")[:100]
                trajectories.append((t_id, a_name, tool_seq, first_in))

        if hasattr(self.graph, "_run_cypher"):
            c_tid = tenant_filter or self.default_tenant_id
            cypher_runs = await getattr(self.graph, "_run_cypher")(
                c_tid,
                """
                MATCH (run:AgentRun)-[es:EXECUTED_STEP]->(tc:ToolCall)
                RETURN run.tenant_id AS tenant_id,
                       coalesce(run.app_name, 'agent') AS app_name,
                       run.`~id` AS run_id,
                       es.step_index AS step_index,
                       tc.tool_name AS tool_name,
                       coalesce(tc.input_summary, '') AS input_summary
                ORDER BY run.`~id` ASC, es.step_index ASC
                LIMIT 400
                """,
                {},
            )
            by_run: dict[tuple[str, str, str], list[tuple[int, str, str]]] = defaultdict(list)
            for r in cypher_runs:
                t_id = str(r.get("tenant_id") or "")
                a_name = str(r.get("app_name") or "agent")
                r_id = str(r.get("run_id") or "")
                if not t_id or not r_id or (t_id, r_id) in seen_runs:
                    continue
                if tenant_filter and t_id != tenant_filter:
                    continue
                if app_filter and a_name != app_filter:
                    continue
                by_run[(t_id, a_name, r_id)].append(
                    (
                        int(r.get("step_index") or 0),
                        str(r.get("tool_name") or ""),
                        str(r.get("input_summary") or ""),
                    )
                )
            for (t_id, a_name, _r_id), st_list in by_run.items():
                st_list.sort(key=lambda x: x[0])
                tool_seq = tuple(t for (_idx, t, _inp) in st_list if t)
                if len(tool_seq) >= 2:
                    trajectories.append((t_id, a_name, tool_seq, st_list[0][2][:100]))

        grouped: dict[tuple[str, str, tuple[str, ...]], list[str]] = defaultdict(list)
        for t_id, a_name, seq, sample_in in trajectories:
            grouped[(t_id, a_name, seq)].append(sample_in)

        synthesized = 0
        for (t_id, a_name, seq), inputs in grouped.items():
            if len(inputs) < min_support:
                continue
            existing_pbs = await self.list_playbooks(f"{t_id}:{a_name}", user_id="auto_dreamer")
            if any(tuple(pb.workflow_steps) == seq for pb in existing_pbs):
                continue
            readable_chain = " -> ".join(seq)
            intent_str = f"[AUTO_DREAM_SOP] {a_name} workflow: {readable_chain}"
            sample_hint = next((s for s in inputs if s.strip()), "")
            summary_str = (
                f"Auto-synthesized during Dream Consolidation from {len(inputs)} recurring "
                f"executions ({readable_chain}). Sample trigger context: {sample_hint or 'standard run'}."
            )
            pb = await self.register_playbook(
                app_name=f"{t_id}:{a_name}",
                user_id="auto_dreamer",
                trigger_intent=intent_str,
                workflow_steps=list(seq),
                resolution_summary=summary_str,
                share_in_domain=True,
            )
            await self._persist_revision(
                MemoryRevisionRecord(
                    tenant_id=t_id,
                    app_name=a_name,
                    user_id="auto_dreamer",
                    memory_id=f"playbook:{pb.playbook_id}",
                    action="AUTO_DREAM_PLAYBOOK",
                    new_content=intent_str,
                    reason=f"Synthesized from {len(inputs)} recurring tool traces during Auto-Dreaming",
                    actor="auto_dream_engine",
                )
            )
            synthesized += 1
        return synthesized

    async def run_auto_dream_cycle(
        self,
        *,
        triggered_by: str = "manual",
        tenant_id: str | None = None,
        app_name: str | None = None,
        config: AutoDreamConfig | None = None,
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> AutoDreamReport:
        """
        Executes the full 7-Stage Auto-Dreaming Cognitive Consolidation Pipeline:
          1. Sleep-Time Deferred Ontology Extraction (& optional Atomic-Fact Distillation)
          2. Transactional Graph Outbox Relay Drain
          3. Ephemeral Chitchat & Expired TTL Memory Sweep
          4. Verbose Multi-Turn Session Compaction (`[AUTO_SESSION_SUMMARY]`)
          5. Procedural Dreaming: Implicit Playbook Synthesis from Recurring Tool Traces
          6. Ontology Dreaming: Bucket-2 Overflow Consensus Scan (Recommend or Auto-Promote)
          7. Semantic Dreaming: Layer-3 Relational Entity Dossier Synthesis & Re-Embedding
        """
        principal = get_current_principal()
        if principal is not None:
            is_global = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN)
                and principal.tenant_id == "*"
            )
            if not is_global:
                if not (
                    principal.has_role(MemoryRole.ONTOLOGY_STEWARD)
                    or principal.has_role(MemoryRole.PLATFORM_ADMIN)
                    or principal.has_role(MemoryRole.AGENT)
                ):
                    raise PermissionError(
                        f"Forbidden: Auto-Dreaming requires AGENT, ONTOLOGY_STEWARD, or PLATFORM_ADMIN (caller '{principal.subject}')"
                    )
                if tenant_id and tenant_id != principal.tenant_id:
                    raise PermissionError(
                        f"Tenant isolation violation: principal '{principal.subject}' cannot trigger Auto-Dreaming for tenant '{tenant_id}'"
                    )
                tenant_id = principal.tenant_id

        clean_app = app_name.split(":", 1)[-1] if app_name else None
        if app_name and ":" in app_name and not tenant_id:
            tenant_id = app_name.split(":", 1)[0]

        cfg = config or self.background_tasks.dream_config
        t0 = time.perf_counter()

        # Stage 2 pre-drain + Stages 1, 3, 4, 7 via core maintenance & semantic dossier pass
        outbox_flushed = await self.process_outbox_batch(batch_size=50)
        maint = await self.run_memory_maintenance(
            min_episodes_to_compact=cfg.min_episodes_to_compact,
            min_overflow_confidence=cfg.min_overflow_confidence,
            tenant_filter=tenant_id,
        )
        outbox_flushed += await self.process_outbox_batch(batch_size=50)

        # Stage 5: Procedural Dreaming — Synthesize Playbooks from Recurring Multi-Step Tool Traces
        synthesized_pbs = 0
        if cfg.synthesize_playbooks_from_traces:
            synthesized_pbs = await self._synthesize_playbooks_from_recurring_traces(
                min_support=cfg.min_trace_support_for_playbook,
                tenant_filter=tenant_id,
                app_filter=clean_app,
            )

        # Stage 6: Ontology Dreaming — Scan Bucket-2 Overflow across registered apps
        auto_evolved_apps: list[str] = []
        overflow_recommendations: list[dict[str, Any]] = []
        registered_apps = await self.list_registered_apps(tenant_id=tenant_id)
        for app_row in registered_apps:
            t_id = str(app_row["tenant_id"])
            a_name = str(app_row["app_name"])
            if clean_app and a_name != clean_app:
                continue
            ov = await self.inspect_app_ontology_overflow(f"{t_id}:{a_name}")
            qualifying_classes = [
                c
                for c in ov.get("candidate_classes", [])
                if int(c.get("support_count", 0)) >= cfg.auto_evolve_min_support
                and not c.get("already_in_tbox")
            ]
            qualifying_rels = [
                r
                for r in ov.get("candidate_relations", [])
                if int(r.get("support_count", 0)) >= cfg.auto_evolve_min_support
                and float(r.get("max_confidence", 0.0)) >= cfg.auto_evolve_min_confidence
                and not r.get("already_in_tbox")
            ]
            if qualifying_classes or qualifying_rels:
                if cfg.auto_evolve_overflow:
                    await self.evolve_app_ontology_from_overflow(
                        f"{t_id}:{a_name}",
                        min_confidence_to_promote=cfg.auto_evolve_min_confidence,
                        min_support_count=cfg.auto_evolve_min_support,
                        registrar=registrar,
                    )
                    auto_evolved_apps.append(f"{t_id}:{a_name}")
                else:
                    overflow_recommendations.append(
                        {
                            "app_name": f"{t_id}:{a_name}",
                            "recommended_classes": [
                                c["proposed_class"] for c in qualifying_classes
                            ],
                            "recommended_relations": [
                                r["proposed_predicate"] for r in qualifying_rels
                            ],
                        }
                    )

        return AutoDreamReport(
            triggered_by=triggered_by,
            tenant_filter=tenant_id,
            app_filter=clean_app,
            sleep_time_extracted_batches=int(maint.get("sleep_time_extracted_batches", 0)),
            sleep_time_extracted_episodes=int(maint.get("sleep_time_extracted_episodes", 0)),
            outbox_flushed=outbox_flushed,
            pruned_ephemeral_episodes=int(maint.get("pruned_ephemeral_episodes", 0)),
            expired_ttl_episodes=int(maint.get("expired_memories", 0)),
            compacted_raw_episodes=int(maint.get("compacted_raw_episodes", 0)),
            summaries_created=int(maint.get("summaries_created", 0)),
            pruned_low_confidence_overflow_edges=int(
                maint.get("pruned_low_confidence_overflow_edges", 0)
            ),
            synthesized_playbooks=synthesized_pbs,
            auto_evolved_apps=auto_evolved_apps,
            overflow_recommendations=overflow_recommendations,
            synthesized_entity_dossiers=int(maint.get("synthesized_entity_dossiers", 0)),
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
