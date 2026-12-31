from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import math
import os
import time
import uuid
from typing import Any, Mapping, Sequence


from ._adk_types import (
    BaseMemoryService,
    Event,
    HAS_ADK,
    MemoryEntry,
    SearchMemoryResponse,
    Session,
    types,
)
from .act_r import ActRActivationEngine

from .adapters.redis_playbook import RedisPlaybookAndWorkingAdapter
from .adapters.session_stores import (
    InMemorySessionStoreAdapter,
    PostgresSessionStoreAdapter,
    RedisSessionStoreAdapter,
)
from .governance import (
    AsyncCircuitBreaker,
    MemoryReconciliationEngine,
    PIIScrubber,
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
    AutoDreamConfig,
    DecomposedQueryPlan,
    DocumentIngestionReport,
    EpisodicRecord,
    ExtractionMode,
    ExtractionProfile,
    GraphEdgeMutation,
    GraphFactReadResult,
    GraphVertexUpsert,
    HarmonicCueAnchorRecord,
    HarmonicQueryMode,
    MemoryRevisionRecord,
    MemoryScope,
    OutboxOperation,
    PlatformTenantContext,
    PlaybookRecord,
    PolicyRetrievalStep,
    ReasoningTraceStep,
    RetrievalStrategy,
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

from .service_governance import OntologyAndGraphGovernanceMixin
from .service_maintenance import MemoryMaintenanceAndLifecycleMixin
from .service_sessions import SessionCacheAndMemoryCrudMixin

logger = logging.getLogger(__name__)


class CompositeMemoryService(
    MemoryMaintenanceAndLifecycleMixin,
    OntologyAndGraphGovernanceMixin,
    SessionCacheAndMemoryCrudMixin,
    BaseMemoryService,
):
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
        dlp_scrubber_fn: Any = None,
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
        self.dlp_scrubber_fn = dlp_scrubber_fn
        self.grpo_controller = grpo_controller
        eff_grpo_ckpt = grpo_checkpoint_path or os.environ.get("ADK_GRPO_CHECKPOINT_PATH")
        if self.grpo_controller is None and eff_grpo_ckpt:
            try:
                from .grpo_policy import GRPORetrievalController
            except ImportError as exc:
                raise ImportError(
                    "PyTorch is required to load a GRPO neural retrieval checkpoint. "
                    "Install with: pip install 'agentic-composite-memory[rl]'"
                ) from exc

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
                (ent, target_ns, self._scrub_text(ent.summary))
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
                        fact_summary=self._scrub_text(fact.fact_summary),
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

    def _scrub_text(self, text: str) -> str:
        return PIIScrubber.scrub(text, extra_scrubber=self.dlp_scrubber_fn)

    def _scrub_value(self, value: Any) -> Any:
        return PIIScrubber.scrub_value(value, extra_scrubber=self.dlp_scrubber_fn)

    @staticmethod
    def _is_named_dialogue_author(author: str | None) -> bool:
        return bool(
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

    @staticmethod
    def _compute_turn_content_sha256(
        tenant_id: str,
        app_name: str,
        user_id: str,
        author: str,
        clean_text: str,
    ) -> str:
        norm_turn = " ".join(clean_text.strip().lower().split())
        return hashlib.sha256(
            f"{tenant_id}:{app_name}:{user_id}:{(author or 'agent').lower()}:{norm_turn}".encode(
                "utf-8"
            )
        ).hexdigest()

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
    async def add_events_to_memory(  # type: ignore[override]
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
        hash_to_episode_id: dict[str, str] = {}
        rehearsed_noop_ids: list[str] = []
        reconcile_total_ms = 0.0
        reconcile_noop_count = 0
        reconcile_updated_count = 0
        ingested_turn_count = 0
        hash_scope_key = (ctx.tenant_id, ctx.app_name, ctx.user_id)
        if (
            len(self._recent_content_hashes) >= 4096
            and hash_scope_key not in self._recent_content_hashes
        ):
            oldest_key = next(iter(self._recent_content_hashes), None)
            if oldest_key is not None:
                self._recent_content_hashes.pop(oldest_key, None)
        seen_hashes = self._recent_content_hashes.setdefault(hash_scope_key, set())
        sanitized_custom_meta: dict[str, Any] = (
            self._scrub_value(dict(custom_metadata)) if custom_metadata else {}
        )

        # 1. Scrub PII/Secrets, SHA-256 content-hash pre-dedup, and embed raw episodic chunks
        prev_text: str | None = None
        session_turn_idx = 0
        for ev in events:
            ev_content = getattr(ev, "content", None)
            ev_parts = getattr(ev_content, "parts", None) if ev_content is not None else None
            if not ev_parts:
                continue
            raw_text = "\n".join(
                str(p.text) for p in ev_parts if getattr(p, "text", None)
            )
            if not raw_text.strip():
                continue

            clean_text = self._scrub_text(raw_text)
            author = getattr(ev, "author", None) or "agent"
            is_ephemeral = SmartMemoryClassifier.is_ephemeral_turn(
                clean_text, preceding_text=prev_text
            )
            prev_text = clean_text

            content_sha256 = self._compute_turn_content_sha256(
                ctx.tenant_id, ctx.app_name, ctx.user_id, author, clean_text
            )

            # Zero-cost SHA-256 Pre-Dedup BEFORE calling embedder or LLM extractor
            if not is_ephemeral and ctx.tbox.enable_content_hash_dedup:
                if reconciliation_pool is None:
                    now_iso_dedup = datetime.now(timezone.utc).isoformat()
                    fetched_eps = await self._fetch_user_episodes_for_reconciliation(ctx)
                    reconciliation_pool = [
                        ep.model_copy(update={"metadata": dict(ep.metadata)})
                        for ep in fetched_eps
                    ]
                    self.observability.inc("reconciliation_db_fetches")
                    for existing_ep in reconciliation_pool:
                        ex_exp = existing_ep.expires_at or existing_ep.metadata.get("expires_at")
                        is_inactive = (
                            existing_ep.metadata.get("reconciled_status")
                            in ("SUPERSEDED", "RESOLVED", "ARCHIVED_ACT_R")
                            or bool(existing_ep.metadata.get("archived_at"))
                            or bool(ex_exp and str(ex_exp) <= now_iso_dedup)
                        )
                        if is_inactive:
                            stale_h = existing_ep.metadata.get("content_sha256")
                            if stale_h:
                                seen_hashes.discard(str(stale_h))
                            continue
                        ex_hash = existing_ep.metadata.get("content_sha256")
                        if ex_hash:
                            seen_hashes.add(str(ex_hash))
                            hash_to_episode_id[str(ex_hash)] = existing_ep.episode_id
                if content_sha256 in hash_to_episode_id:
                    rehearsed_noop_ids.append(hash_to_episode_id[content_sha256])
                    self.observability.inc("content_hash_dedup_hits")
                    reconcile_noop_count += 1
                    continue
                seen_hashes.discard(content_sha256)

            ep_meta = dict(sanitized_custom_meta)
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
            is_named_dialogue = self._is_named_dialogue_author(author)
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
                    if reconcile_decision.target_episode_id:
                        rehearsed_noop_ids.append(reconcile_decision.target_episode_id)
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
                            stale_target_hash = pool_ep.metadata.get("content_sha256")
                            if stale_target_hash:
                                seen_hashes.discard(str(stale_target_hash))
                                if hash_to_episode_id.get(str(stale_target_hash)) == target_id:
                                    hash_to_episode_id.pop(str(stale_target_hash), None)
                            if action_val == "RESOLVE":
                                pool_ep.expires_at = exp_iso
                                pool_ep.metadata["expires_at"] = exp_iso
                            break
                    for hk, mapped_eid in list(hash_to_episode_id.items()):
                        if mapped_eid == target_id:
                            hash_to_episode_id.pop(hk, None)
                            seen_hashes.discard(hk)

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
                hash_to_episode_id[content_sha256] = ep.episode_id
                sanitized_transcript.append(f"{author}: {clean_text}")

        if reconciliation_pool is not None:
            self.observability.observe_latency("reconciliation_ms", reconcile_total_ms)
        if reconcile_noop_count:
            self.observability.inc("reconcile_noop", reconcile_noop_count)

        if not episodic_records:
            if rehearsed_noop_ids and hasattr(self.episodic_store, "record_episode_access"):
                unique_rehearsed = list(dict.fromkeys(rehearsed_noop_ids))
                await getattr(self.episodic_store, "record_episode_access")(
                    ctx, unique_rehearsed
                )
                self.observability.inc("act_r_rehearsals", len(unique_rehearsed))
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
                            **sanitized_custom_meta,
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
                            clean_idx = self._scrub_text(f_item.index)
                            clean_ft = self._scrub_text(f_item.fact_text)
                            clean_cues = [self._scrub_text(c) for c in f_item.cues if c.strip()]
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
                                    **sanitized_custom_meta,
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
                    **sanitized_custom_meta,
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
        with self.observability.observe_span(
            "add_events_commit",
            attributes={
                "tenant_id": ctx.tenant_id,
                "app_name": ctx.app_name,
                "turns": ingested_turn_count,
            },
        ):
            await self._commit_ingestion_transaction(
                ctx=ctx,
                episodic_records=episodic_records,
                vertex_upserts=vertex_upserts,
                outbox_op=outbox_op,
                reconciliation_patches=pending_reconciliation_patches,
                revisions=pending_revisions,
            )
        self.observability.inc("episodes_ingested", ingested_turn_count)
        if rehearsed_noop_ids and hasattr(self.episodic_store, "record_episode_access"):
            unique_rehearsed = list(dict.fromkeys(rehearsed_noop_ids))
            await getattr(self.episodic_store, "record_episode_access")(
                ctx, unique_rehearsed
            )
            self.observability.inc("act_r_rehearsals", len(unique_rehearsed))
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
        for ep in episodic_records:
            ActRActivationEngine.initialize_episode_state(ep)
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
            if len(self.memory_revisions) > 2000:
                self.memory_revisions = self.memory_revisions[-2000:]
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
        custom_metadata: Mapping[str, Any] | None = None,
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
            custom_metadata=dict(custom_metadata) if custom_metadata is not None else None,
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
            document_title=self._scrub_text(document_title),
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
            clean_body = self._scrub_text(entry.content_text)
            clean_abs = self._scrub_text(entry.primary_abstraction)
            clean_cues = [self._scrub_text(c) for c in entry.cue_anchors if c.strip()]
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
                            self._scrub_text(entry.hierarchy_path),
                            [self._scrub_text(s) for s in entry.workflow_steps],
                            self._scrub_text(entry.summary),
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

        with self.observability.observe_span(
            "ingest_document",
            attributes={
                "tenant_id": ctx.tenant_id,
                "app_name": ctx.app_name,
                "sections": len(episodic_records),
                "format": fmt,
            },
        ):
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
        await self.semantic_cache.bump_mutation_watermark(
            ctx.tenant_id,
            user_id=ctx.user_id,
            app_name=ctx.app_name,
            entity_names=[v.canonical_name for v in vertex_upserts],
        )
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
            decay_mode=decay_mode,
            record_rehearsal=record_rehearsal,
            policy_llm_fn=policy_llm_fn,
            grpo_controller=grpo_controller,
            query_decomposer_llm_fn=query_decomposer_llm_fn,
            relevance_filter_llm_fn=relevance_filter_llm_fn,
            preset=preset,
        )
        return resp

    @staticmethod
    def _apply_retrieval_preset(
        preset: str | None,
        *,
        max_hops: int,
        query_mode: HarmonicQueryMode | str,
        retrieval_strategy: RetrievalStrategy | str,
        max_policy_steps: int,
        decompose_query: bool,
        enable_relevance_filter: bool,
        hydrate_parent_segments: bool,
        max_hydration_tokens: int | str | None,
        hydrate_session_window: bool,
    ) -> tuple[
        int,
        HarmonicQueryMode | str,
        RetrievalStrategy | str,
        int,
        bool,
        bool,
        bool,
        int | str | None,
        bool,
    ]:
        if not preset:
            return (
                max_hops,
                query_mode,
                retrieval_strategy,
                max_policy_steps,
                decompose_query,
                enable_relevance_filter,
                hydrate_parent_segments,
                max_hydration_tokens,
                hydrate_session_window,
            )
        norm = preset.strip().lower()
        if norm == "fast":
            return (
                1,
                HarmonicQueryMode.PRIMARY_ONLY,
                RetrievalStrategy.HARMONIC_RRF,
                1,
                False,
                False,
                False,
                None,
                False,
            )
        if norm == "balanced":
            return (
                2,
                HarmonicQueryMode.BOTH,
                RetrievalStrategy.HARMONIC_RRF,
                max_policy_steps,
                decompose_query,
                enable_relevance_filter,
                True,
                max_hydration_tokens or "auto",
                hydrate_session_window,
            )
        if norm == "deep_multihop":
            return (
                max(max_hops, 3),
                HarmonicQueryMode.BOTH,
                RetrievalStrategy.ITERATIVE_POLICY,
                max(max_policy_steps, 4),
                True,
                enable_relevance_filter,
                True,
                max_hydration_tokens or "auto",
                True,
            )
        raise ValueError(
            f"Unsupported search preset '{preset}'. Choose from: fast, balanced, deep_multihop."
        )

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
    ) -> tuple[SearchMemoryResponse, list[PolicyRetrievalStep]]:
        (
            max_hops,
            query_mode,
            retrieval_strategy,
            max_policy_steps,
            decompose_query,
            enable_relevance_filter,
            hydrate_parent_segments,
            max_hydration_tokens,
            hydrate_session_window,
        ) = self._apply_retrieval_preset(
            preset,
            max_hops=max_hops,
            query_mode=query_mode,
            retrieval_strategy=retrieval_strategy,
            max_policy_steps=max_policy_steps,
            decompose_query=decompose_query,
            enable_relevance_filter=enable_relevance_filter,
            hydrate_parent_segments=hydrate_parent_segments,
            max_hydration_tokens=max_hydration_tokens,
            hydrate_session_window=hydrate_session_window,
        )
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        with self.observability.observe_span(
            "search_memory",
            attributes={
                "tenant_id": tenant_id,
                "app_name": clean_app,
                "strategy": str(retrieval_strategy),
                "preset": preset or "custom",
            },
        ):
            return await self._search_memory_with_trace_inner(
                tenant_id=tenant_id,
                clean_app=clean_app,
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
                decay_mode=decay_mode,
                record_rehearsal=record_rehearsal,
                policy_llm_fn=policy_llm_fn,
                grpo_controller=grpo_controller,
                query_decomposer_llm_fn=query_decomposer_llm_fn,
                relevance_filter_llm_fn=relevance_filter_llm_fn,
            )

    async def _search_memory_with_trace_inner(
        self,
        *,
        tenant_id: str,
        clean_app: str,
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
    ) -> tuple[SearchMemoryResponse, list[PolicyRetrievalStep]]:
        import time as _time

        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        pol = ctx.tbox.retention_policy
        if decay_mode is None or str(decay_mode).strip().lower() == "auto":
            if pol.decay_model == "act_r" and pol.enable_recency_decay:
                eff_decay_mode = "act_r"
            elif recency_weight is not None or (
                pol.enable_recency_decay and recency_half_life_days is not None
            ):
                eff_decay_mode = "exponential"
            else:
                eff_decay_mode = "none"
        else:
            norm_dm = str(decay_mode).strip().lower()
            if norm_dm not in ("act_r", "exponential", "none"):
                raise ValueError(
                    f"Unsupported decay_mode '{decay_mode}'. Choose from: auto, exponential, act_r, none."
                )
            eff_decay_mode = norm_dm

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
                    try:
                        from .grpo_policy import GRPORetrievalController
                    except ImportError as exc:
                        raise ImportError(
                            "PyTorch is required for retrieval_strategy='grpo_policy'. "
                            "Install with: pip install 'agentic-composite-memory[rl]'"
                        ) from exc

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
            has_struct_filter_pol = bool(
                topics or entities or created_after or created_before or session_id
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
                    top_k=20 if has_struct_filter_pol else (16 if eff_decay_mode == "act_r" else 6),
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

            has_struct_filter = bool(
                topics or entities or created_after or created_before or session_id
            )
            if plan is not None and (plan.is_compound or len(plan.sub_queries) > 1 or plan.exact_phrases):
                ep_coro = HarmonicWeightedRRF.retrieve_multi_query(
                    ctx=ctx,
                    seed_store=self.episodic_store,
                    embedder=self.embedder,
                    plan=plan,
                    query_mode=q_mode,
                    limit=20 if has_struct_filter else (16 if eff_decay_mode == "act_r" else 6),
                )
            else:
                ep_coro = HarmonicWeightedRRF.retrieve_episodes(
                    ctx=ctx,
                    seed_store=self.episodic_store,
                    embedder=self.embedder,
                    query_text=query,
                    query_embedding=q_vec,
                    query_mode=q_mode,
                    limit=20 if has_struct_filter else (16 if eff_decay_mode == "act_r" else 5),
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
                if parent_ids or expander.last_resolved_hydration_budget is not None:
                    budget_suffix = ""
                    if expander.last_median_parent_tokens is not None:
                        budget_suffix = (
                            f" (auto_budget={expander.last_resolved_hydration_budget} tokens, "
                            f"median_parent={expander.last_median_parent_tokens} tokens)"
                        )
                    retrieval_trace.append(
                        PolicyRetrievalStep(
                            step=len(retrieval_trace),
                            action="HYDRATE_PARENTS",
                            query=query,
                            working_set_count=len(episodes),
                            frontier_size=0,
                            added_ids=parent_ids,
                            reason=f"Hydrated {len(parent_ids)} linked parent topical conversation segment(s){budget_suffix}",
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

        has_any_filter = bool(
            topics or entities or created_after or created_before or session_id
        )
        active_episodes: list[EpisodicRecord] = []
        for ep in episodes:
            if ep.metadata.get("reconciled_status") in ("SUPERSEDED", "ARCHIVED_ACT_R"):
                continue
            exp_ts = ep.expires_at or ep.metadata.get("expires_at")
            is_pinned = bool(
                ep.metadata.get("pinned_cognitive") or ep.metadata.get("act_r_promoted")
            )
            if not is_pinned and exp_ts and str(exp_ts) <= now_iso:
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

        if eff_decay_mode == "act_r" and active_episodes:
            raw_act_w = (
                float(recency_weight)
                if recency_weight is not None
                else float(pol.recency_boost_weight)
            )
            eff_act_w = min(1.0, max(0.0, raw_act_w)) if math.isfinite(raw_act_w) else 0.0
            scored_act: list[tuple[float, int, EpisodicRecord]] = []
            for rank_idx, ep in enumerate(active_episodes):
                ep_copy = ep.model_copy(update={"metadata": dict(ep.metadata)})
                base_sem = (
                    ep_copy.score
                    if ep_copy.score > 0.0
                    else max(0.15, 1.0 - (rank_idx * 0.08))
                )
                act_res = ActRActivationEngine.compute_activation(
                    ep_copy,
                    now_dt=now_dt,
                    decay_d=pol.act_r_decay_d,
                    threshold_tau=pol.act_r_threshold_tau,
                    noise_s=pol.act_r_noise_s,
                    importance_weight=pol.act_r_importance_weight,
                )
                ep_copy.metadata["act_r_activation"] = round(act_res.total_activation, 4)
                ep_copy.metadata["act_r_probability"] = round(act_res.retrieval_probability, 4)
                ep_copy.access_count = act_res.access_count
                ep_copy.importance_score = act_res.importance_score
                act_factor = (
                    max(0.85, act_res.retrieval_probability)
                    if ep_copy.metadata.get("pinned_cognitive")
                    else act_res.retrieval_probability
                )
                blended = (base_sem * (1.0 - eff_act_w)) + (act_factor * eff_act_w)
                ep_copy.score = round(blended, 4)
                scored_act.append((blended, -rank_idx, ep_copy))

            scored_act.sort(key=lambda item: (item[0], item[1]), reverse=True)
            expanded_working_set = bool(
                hydrate_parent_segments
                or hydrate_session_window
                or strategy in (RetrievalStrategy.ITERATIVE_POLICY, RetrievalStrategy.GRPO_POLICY)
            )
            post_limit = (
                max(20, len(scored_act))
                if (has_any_filter or expanded_working_set)
                else 6
            )
            top_act_eps = [item[2] for item in scored_act[:post_limit]]
            if chronological_order:
                top_act_eps.sort(
                    key=lambda e: (
                        (
                            e.created_at
                            if e.created_at.tzinfo is not None
                            else e.created_at.replace(tzinfo=timezone.utc)
                        ),
                        int(e.metadata.get("session_turn_index", 0) or 0),
                    )
                )
            active_episodes = top_act_eps
        elif eff_decay_mode == "exponential" and active_episodes:
            raw_rec_w = (
                float(recency_weight)
                if recency_weight is not None
                else float(pol.recency_boost_weight)
            )
            eff_recency_w = min(1.0, max(0.0, raw_rec_w)) if math.isfinite(raw_rec_w) else 0.0
            if eff_recency_w > 0.0:
                eff_hl = (
                    float(recency_half_life_days)
                    if recency_half_life_days is not None
                    else pol.decay_half_life_days
                )
                scored_eps: list[tuple[float, int, EpisodicRecord]] = []
                for rank_idx, ep in enumerate(active_episodes):
                    ep_copy = ep.model_copy(update={"metadata": dict(ep.metadata)})
                    base_sem = ep_copy.score if ep_copy.score > 0.0 else max(0.15, 1.0 - (rank_idx * 0.1))
                    if ep_copy.metadata.get("pinned_cognitive"):
                        rec_factor = 1.0
                    else:
                        ep_dt = (
                            ep_copy.created_at
                            if ep_copy.created_at.tzinfo is not None
                            else ep_copy.created_at.replace(tzinfo=timezone.utc)
                        )
                        age_days = max(0.0, (now_dt - ep_dt).total_seconds() / 86400.0)
                        rec_factor = math.exp(-math.log(2.0) * age_days / max(0.001, eff_hl))
                    blended = (base_sem * (1.0 - eff_recency_w)) + (rec_factor * eff_recency_w)
                    ep_copy.score = round(blended, 4)
                    scored_eps.append((blended, -rank_idx, ep_copy))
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

        should_rehearse = (
            bool(record_rehearsal)
            if record_rehearsal is not None
            else bool(pol.record_read_rehearsal)
        ) and (as_of_iso is None)
        if (
            should_rehearse
            and bounded_episodes
            and hasattr(self.episodic_store, "record_episode_access")
        ):
            rehearse_ids = [ep.episode_id for ep in bounded_episodes if ep.episode_id]
            if rehearse_ids:
                await getattr(self.episodic_store, "record_episode_access")(
                    ctx, rehearse_ids, accessed_at_iso=now_iso
                )
                self.observability.inc("act_r_rehearsals", len(rehearse_ids))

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
        """Records Tier 3 Procedural Reasoning Trace (`AgentRun -> ToolCall -> Entity`) with DLP scrubbing."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        scrubbed_steps = [
            s.model_copy(
                update={
                    "tool_input_summary": self._scrub_text(s.tool_input_summary),
                    "tool_output_summary": self._scrub_text(s.tool_output_summary),
                }
            )
            for s in steps
        ]
        with self.observability.observe_span(
            "record_decision_trace",
            attributes={
                "tenant_id": ctx.tenant_id,
                "app_name": ctx.app_name,
                "steps": len(scrubbed_steps),
            },
        ):
            await self.graph.record_reasoning_trace(
                ctx, run_id, session_id, scrubbed_steps
            )
        if scrubbed_steps:
            self._recorded_trace_history.append(
                {
                    "tenant_id": ctx.tenant_id,
                    "app_name": ctx.app_name,
                    "user_id": user_id,
                    "run_id": run_id,
                    "session_id": session_id,
                    "steps": [s.model_dump() for s in scrubbed_steps],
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
        clean_intent = self._scrub_text(trigger_intent)
        clean_res = self._scrub_text(resolution_summary)
        clean_steps = [self._scrub_text(st) for st in workflow_steps]
        vec = await self.embedder.embed(clean_intent)
        pb = PlaybookRecord(
            tenant_id=ctx.tenant_id,
            namespace=target_ns,
            app_name=ctx.app_name,
            trigger_intent=clean_intent,
            workflow_steps=clean_steps,
            resolution_summary=clean_res,
            embedding=vec,
        )
        saved_pb = await self.playbook_adapter.upsert_playbook(pb)
        await self.semantic_cache.bump_mutation_watermark(
            ctx.tenant_id,
            user_id=ctx.user_id,
            app_name=ctx.app_name,
            bump_tenant=bool(share_in_domain),
        )
        return saved_pb

    async def close(self) -> None:
        """
        Gracefully drains background workers, stops outbox/maintenance loops, and closes
        all underlying storage/LLM adapter connection pools (asyncpg, Neo4j, Redis, OpenSearch).
        """
        import inspect as _inspect

        await self.stop_background_workers(drain=True)
        await self.stop_outbox_worker()
        await self.stop_maintenance_worker()

        seen_ids: set[int] = set()
        for adapter in (
            self.registry,
            self.episodic_store,
            self.semantic_store,
            self.graph,
            self.playbook_adapter,
            self.session_store,
            self.embedder,
            self.extractor,
        ):
            if adapter is None or id(adapter) in seen_ids:
                continue
            seen_ids.add(id(adapter))
            close_fn = getattr(adapter, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if _inspect.isawaitable(res):
                        await res
                except Exception as exc:
                    logger.warning(
                        "Error closing adapter %s: %s", type(adapter).__name__, exc
                    )
