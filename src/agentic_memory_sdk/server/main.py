from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..adapter_registry import ADAPTER_REGISTRY
from ..adapters import (
    InMemoryUnifiedAdapter,
    Neo4jGraphAdapter,
    NeptuneOpenCypherAdapter,
    OpenSearchSeedAdapter,
    PostgresPgVectorAdapter,
    PostgresPlaybookAdapter,
    RedisPlaybookAndWorkingAdapter,
)
from ..auth import AwsIamDatabaseAuthProvider
from ..governance import PlatformOntologyRegistrar
from ..llm_extractors import (
    BedrockEmbeddingAdapter,
    BedrockOntologyExtractorAdapter,
    DeterministicHashEmbeddingAdapter,
    GeminiEmbeddingAdapter,
    GeminiOntologyExtractorAdapter,
    LocalSentenceTransformerEmbeddingAdapter,
    OllamaEmbeddingAdapter,
    OllamaOntologyExtractorAdapter,
    OpenAICompatibleEmbeddingAdapter,
    OpenAICompatibleOntologyExtractorAdapter,
    RuleBasedMockExtractorAdapter,
    build_ollama_json_llm_fn,
)
from ..models import (
    ExtractedEntity,
    ExtractedFact,
    ExtractionPayload,
)
from ..ontology_loader import DomainPackLoader
from ..ports import (
    EmbeddingAdapter,
    EpisodicStoreAdapter,
    GraphStoreAdapter,
    OntologyExtractorAdapter,
    PlaybookStoreAdapter,
    RegistryStoreAdapter,
    SemanticStoreAdapter,
    SessionStoreAdapter,
)
from ..security import AuthPolicyConfig
from ..service import CompositeMemoryService
from .api import create_memory_platform_app


def build_default_rule_extractor() -> RuleBasedMockExtractorAdapter:
    """
    Configures domain-aware extraction rules for deterministic local & Docker testing
    when `GOOGLE_API_KEY` is not set or `MEMORY_FAKE_LLM=1`.
    """
    extractor = RuleBasedMockExtractorAdapter()

    # SRE Domain Rules
    extractor.add_keyword_rule(
        "checkout-api is deployed in us-east-1",
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="checkout-api",
                    entity_class="Microservice",
                    summary="Core checkout payment microservice",
                    confidence=0.95,
                ),
                ExtractedEntity(
                    canonical_name="us-east-1",
                    entity_class="CloudRegion",
                    summary="AWS US East N. Virginia region",
                    confidence=0.95,
                ),
                ExtractedEntity(
                    canonical_name="aurora-payments-01",
                    entity_class="DatabaseCluster",
                    summary="Primary Aurora PostgreSQL cluster for checkout",
                    confidence=0.95,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="checkout-api",
                    source_class="Microservice",
                    predicate="DEPLOYED_IN_PRIMARY",
                    target_entity="us-east-1",
                    target_class="CloudRegion",
                    fact_summary="checkout-api primary region is us-east-1",
                    confidence=0.95,
                    valid_from="2026-01-15T00:00:00Z",
                ),
                ExtractedFact(
                    source_entity="checkout-api",
                    source_class="Microservice",
                    predicate="READS_FROM",
                    target_entity="aurora-payments-01",
                    target_class="DatabaseCluster",
                    fact_summary="checkout-api reads from aurora-payments-01",
                    confidence=0.95,
                    valid_from="2026-01-15T00:00:00Z",
                ),
            ],
        ),
    )

    extractor.add_keyword_rule(
        "failed checkout-api over to us-west-2",
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="checkout-api",
                    entity_class="Microservice",
                    summary="Core checkout payment microservice (failed over to us-west-2)",
                    confidence=0.96,
                ),
                ExtractedEntity(
                    canonical_name="us-west-2",
                    entity_class="CloudRegion",
                    summary="AWS US West Oregon failover region",
                    confidence=0.96,
                ),
                ExtractedEntity(
                    canonical_name="experimental-chaos-mesh",
                    entity_class="UnregisteredChaosTool",
                    summary="Emergent chaos engineering tool used during failover",
                    confidence=0.90,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="checkout-api",
                    source_class="Microservice",
                    predicate="DEPLOYED_IN_PRIMARY",
                    target_entity="us-west-2",
                    target_class="CloudRegion",
                    fact_summary="checkout-api failed over to primary region us-west-2",
                    confidence=0.96,
                    valid_from="2026-11-01T00:00:00Z",
                ),
                ExtractedFact(
                    source_entity="checkout-api",
                    source_class="Microservice",
                    predicate="TESTED_WITH_UNREGISTERED_TOOL",
                    target_entity="experimental-chaos-mesh",
                    target_class="UnregisteredChaosTool",
                    fact_summary="checkout-api was tested with experimental-chaos-mesh",
                    confidence=0.90,
                    valid_from="2026-11-01T00:00:00Z",
                ),
            ],
        ),
    )

    # CRM Domain Rules
    extractor.add_keyword_rule(
        "acme-corp upgraded to enterprise-platinum",
        ExtractionPayload(
            entities=[
                ExtractedEntity(
                    canonical_name="Acme-Corp",
                    entity_class="CustomerAccount",
                    summary="Strategic enterprise customer Acme-Corp",
                    confidence=0.95,
                ),
                ExtractedEntity(
                    canonical_name="Enterprise-Platinum",
                    entity_class="SubscriptionPlan",
                    summary="Highest-tier Enterprise Platinum subscription",
                    confidence=0.95,
                ),
            ],
            facts=[
                ExtractedFact(
                    source_entity="Acme-Corp",
                    source_class="CustomerAccount",
                    predicate="SUBSCRIBED_TO_TIER",
                    target_entity="Enterprise-Platinum",
                    target_class="SubscriptionPlan",
                    fact_summary="Acme-Corp is subscribed to Enterprise-Platinum tier",
                    confidence=0.95,
                    valid_from="2026-11-05T00:00:00Z",
                )
            ],
        ),
    )

    return extractor


def _resolve_neptune_adapter_from_env() -> NeptuneOpenCypherAdapter:
    region = os.environ.get("AWS_REGION", "us-east-1")
    endpoints_json = os.environ.get("NEPTUNE_ENDPOINTS_JSON", "").strip()
    single_ep = os.environ.get("NEPTUNE_ENDPOINT", "").strip()
    endpoints: dict[str, str] | str
    if endpoints_json:
        parsed = json.loads(endpoints_json)
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError(
                "NEPTUNE_ENDPOINTS_JSON must be a non-empty JSON object mapping tenant_id (or 'default') -> endpoint URL."
            )
        endpoints = {str(k): str(v) for k, v in parsed.items()}
    elif single_ep:
        endpoints = single_ep
    else:
        raise ValueError(
            "Amazon Neptune backend selected, but neither `NEPTUNE_ENDPOINT` nor `NEPTUNE_ENDPOINTS_JSON` is set."
        )

    use_iam = os.environ.get("NEPTUNE_AWS_IAM_AUTH", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    aws_auth = (
        AwsIamDatabaseAuthProvider(
            region=region,
            service="neptune-db",
            assume_role_arn=os.environ.get("AWS_ASSUME_ROLE_ARN") or None,
        )
        if use_iam
        else None
    )
    return NeptuneOpenCypherAdapter(
        endpoint_by_tenant=endpoints,
        region=region,
        aws_auth_provider=aws_auth,
    )


def _resolve_opensearch_adapter_from_env() -> OpenSearchSeedAdapter:
    raw_hosts = os.environ.get("OPENSEARCH_HOSTS", "").strip()
    if not raw_hosts:
        raise ValueError(
            "OpenSearch seed backend selected, but `OPENSEARCH_HOSTS` (comma-separated URLs) is not set."
        )
    hosts = [h.strip() for h in raw_hosts.split(",") if h.strip()]
    use_ssl = os.environ.get("OPENSEARCH_USE_SSL", "true").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    os_user = os.environ.get("OPENSEARCH_USER", "").strip()
    os_pass = os.environ.get("OPENSEARCH_PASSWORD", "")
    http_auth = (os_user, os_pass) if os_user else None

    region = os.environ.get("AWS_REGION", "us-east-1")
    use_iam = os.environ.get("OPENSEARCH_AWS_IAM_AUTH", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    aws_service = os.environ.get("OPENSEARCH_AWS_SERVICE", "es").strip() or "es"
    aws_auth = (
        AwsIamDatabaseAuthProvider(
            region=region,
            service=aws_service,
            assume_role_arn=os.environ.get("AWS_ASSUME_ROLE_ARN") or None,
        )
        if use_iam
        else None
    )
    return OpenSearchSeedAdapter(
        hosts=hosts,
        http_auth=http_auth,
        use_ssl=use_ssl,
        aws_auth_provider=aws_auth,
        aws_region=region,
        aws_service=aws_service,
    )


def build_platform_service_from_env() -> tuple[CompositeMemoryService, PlatformOntologyRegistrar]:
    """
    Builds `CompositeMemoryService` from environment variables.
    Supports either a high-level stack preset (`MEMORY_BACKEND`):
      - `MEMORY_BACKEND=docker`             -> Postgres Seed + Neo4j Graph + Redis Playbook
      - `MEMORY_BACKEND=postgres_neptune`   -> Postgres (pgvector + RLS) + Amazon Neptune (+ optional Redis or Postgres Playbook)
        (alias: `aws_neptune`)
      - `MEMORY_BACKEND=opensearch_neptune` -> Postgres Registry + OpenSearch Seed + Amazon Neptune Graph (+ Redis/Postgres Playbook)
        (alias: `aws_opensearch_neptune`)
      - `MEMORY_BACKEND=postgres_only`      -> Pure PostgreSQL (`PostgresUnifiedAdapter`)
      - `MEMORY_BACKEND=redis_only`         -> Pure Redis (`RedisUnifiedAdapter`)
      - `MEMORY_BACKEND=memory`             -> Zero-dependency `InMemoryUnifiedAdapter`
    OR independent per-port backend selection:
      - `ADK_REGISTRY_BACKEND=postgres|redis|memory`
      - `ADK_SEED_BACKEND=postgres|opensearch|redis|memory`
      - `ADK_GRAPH_BACKEND=neo4j|neptune|postgres|redis|memory`
      - `ADK_PLAYBOOK_BACKEND=redis|postgres|memory`
    """
    backend = os.environ.get("MEMORY_BACKEND", "docker").lower()
    use_live_gemini = os.environ.get("MEMORY_LIVE_GEMINI", "0") == "1" and bool(
        os.environ.get("GOOGLE_API_KEY")
    )
    emb_provider = os.environ.get(
        "ADK_EMBEDDING_PROVIDER",
        "gemini" if use_live_gemini else "deterministic",
    ).lower()
    llm_provider = os.environ.get(
        "ADK_LLM_PROVIDER",
        "gemini" if use_live_gemini else "rules",
    ).lower()

    emb_dim = int(os.environ.get("ADK_EMBEDDING_DIM", "1536"))
    embedder: EmbeddingAdapter
    if emb_provider == "gemini":
        embedder = GeminiEmbeddingAdapter(
            model=os.environ.get("ADK_EMBEDDING_MODEL", "text-embedding-004"),
            output_dimensionality=emb_dim,
        )
    elif emb_provider == "bedrock":
        embedder = BedrockEmbeddingAdapter(
            model_id=os.environ.get(
                "ADK_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"
            ),
            region=os.environ.get("AWS_REGION", "us-east-1"),
            target_dim=emb_dim,
        )
    elif emb_provider == "openai":
        embedder = OpenAICompatibleEmbeddingAdapter(
            model=os.environ.get("ADK_EMBEDDING_MODEL", "text-embedding-3-small"),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            dimensions=emb_dim,
        )
    elif emb_provider == "ollama":
        embedder = OllamaEmbeddingAdapter(
            model=os.environ.get("ADK_EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            target_dim=emb_dim,
        )
    elif emb_provider == "local_st":
        embedder = LocalSentenceTransformerEmbeddingAdapter(
            model_name=os.environ.get(
                "ADK_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
            ),
            target_dim=emb_dim,
        )
    elif emb_provider == "deterministic":
        embedder = DeterministicHashEmbeddingAdapter(dim=emb_dim)
    elif ADAPTER_REGISTRY.has_adapter("embedding", emb_provider):
        embedder = ADAPTER_REGISTRY.create_embedding_adapter(emb_provider, os.environ)
    else:
        embedder = DeterministicHashEmbeddingAdapter(dim=emb_dim)

    ollama_json_fn = None
    extractor: OntologyExtractorAdapter
    if llm_provider == "gemini":
        extractor = GeminiOntologyExtractorAdapter(
            model=os.environ.get("ADK_LLM_MODEL", "gemini-2.5-flash")
        )
    elif llm_provider == "bedrock":
        extractor = BedrockOntologyExtractorAdapter(
            model_id=os.environ.get(
                "ADK_LLM_MODEL", "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
            ),
            region=os.environ.get("AWS_REGION", "us-east-1"),
        )
    elif llm_provider == "openai":
        extractor = OpenAICompatibleOntologyExtractorAdapter(
            model=os.environ.get("ADK_LLM_MODEL", "gpt-4o-mini"),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    elif llm_provider == "ollama":
        ollama_model = os.environ.get("ADK_LLM_MODEL", "qwen3:8b")
        ollama_base = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        ollama_think = os.environ.get("ADK_OLLAMA_THINK", "false").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        extractor = OllamaOntologyExtractorAdapter(
            model=ollama_model,
            base_url=ollama_base,
            think=ollama_think,
        )
        ollama_json_fn = build_ollama_json_llm_fn(
            model=ollama_model,
            base_url=ollama_base,
            think=ollama_think,
        )
    elif llm_provider == "rules":
        extractor = build_default_rule_extractor()
    elif ADAPTER_REGISTRY.has_adapter("extractor", llm_provider):
        extractor = ADAPTER_REGISTRY.create_extractor_adapter(llm_provider, os.environ)
    else:
        extractor = build_default_rule_extractor()

    # Use dedicated non-superuser `platform_app_user` by default so PostgreSQL RLS is enforced!
    pg_dsn = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
    )
    neo4j_uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
    neo4j_user = os.environ.get("NEO4J_USER", "neo4j")
    neo4j_password = os.environ.get("NEO4J_PASSWORD", "platform_secret")
    redis_url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")

    has_per_port_override = any(
        k in os.environ
        for k in (
            "ADK_REGISTRY_BACKEND",
            "ADK_EPISODIC_BACKEND",
            "ADK_SEMANTIC_BACKEND",
            "ADK_SEED_BACKEND",
            "ADK_GRAPH_BACKEND",
            "ADK_PLAYBOOK_BACKEND",
            "ADK_SESSION_BACKEND",
        )
    )
    dlp_provider = os.environ.get("MEMORY_DLP_PROVIDER", "").strip()
    dlp_fn = (
        ADAPTER_REGISTRY.create_dlp_scrubber(dlp_provider, os.environ)
        if dlp_provider
        else None
    )
    pg_iam_name = os.environ.get("POSTGRES_IAM_AUTH_PROVIDER", "").strip()
    pg_iam = (
        ADAPTER_REGISTRY.create_db_iam_auth_provider(pg_iam_name, os.environ)
        if pg_iam_name
        else None
    )
    redis_iam_name = os.environ.get("REDIS_IAM_AUTH_PROVIDER", "").strip()
    redis_iam = (
        ADAPTER_REGISTRY.create_db_iam_auth_provider(redis_iam_name, os.environ)
        if redis_iam_name
        else None
    )

    if has_per_port_override:
        mem_fallback = InMemoryUnifiedAdapter()
        reg_type = os.environ.get("ADK_REGISTRY_BACKEND", "postgres").lower()
        default_seed_type = os.environ.get("ADK_SEED_BACKEND", "postgres").lower()
        episodic_type = os.environ.get(
            "ADK_EPISODIC_BACKEND", default_seed_type
        ).lower()
        semantic_type = os.environ.get(
            "ADK_SEMANTIC_BACKEND", default_seed_type
        ).lower()
        graph_type = os.environ.get("ADK_GRAPH_BACKEND", "neo4j").lower()
        pb_type = os.environ.get("ADK_PLAYBOOK_BACKEND", "postgres").lower()
        sess_type = os.environ.get("ADK_SESSION_BACKEND", "").strip().lower()

        def _resolve_port(kind: str, b_name: str, env_var_label: str, creator_fn: Any) -> Any:
            if not ADAPTER_REGISTRY.has_adapter(kind, b_name):
                avail = ", ".join(ADAPTER_REGISTRY.list_registered(kind)[kind])
                raise ValueError(
                    f"Unsupported {env_var_label}='{b_name}'. Registered {kind} adapters: {avail}"
                )
            return creator_fn(b_name, os.environ)

        registry_adapter: RegistryStoreAdapter = (
            mem_fallback
            if reg_type == "memory"
            else _resolve_port(
                "registry",
                reg_type,
                "ADK_REGISTRY_BACKEND",
                ADAPTER_REGISTRY.create_registry_adapter,
            )
        )
        ep_env_label = (
            "ADK_EPISODIC_BACKEND"
            if "ADK_EPISODIC_BACKEND" in os.environ
            else "ADK_SEED_BACKEND"
        )
        episodic_adapter: EpisodicStoreAdapter = (
            mem_fallback
            if episodic_type == "memory"
            else _resolve_port(
                "episodic",
                episodic_type,
                ep_env_label,
                ADAPTER_REGISTRY.create_episodic_adapter,
            )
        )
        sem_env_label = (
            "ADK_SEMANTIC_BACKEND"
            if "ADK_SEMANTIC_BACKEND" in os.environ
            else "ADK_SEED_BACKEND"
        )
        if (
            semantic_type == episodic_type
            and isinstance(episodic_adapter, SemanticStoreAdapter)
            and "POSTGRES_SEMANTIC_DSN" not in os.environ
            and "REDIS_SEMANTIC_URL" not in os.environ
        ):
            semantic_adapter: SemanticStoreAdapter = episodic_adapter
        elif semantic_type == "memory":
            semantic_adapter = mem_fallback
        else:
            semantic_adapter = _resolve_port(
                "semantic",
                semantic_type,
                sem_env_label,
                ADAPTER_REGISTRY.create_semantic_adapter,
            )

        graph_adapter: GraphStoreAdapter = (
            mem_fallback
            if graph_type == "memory"
            else _resolve_port(
                "graph",
                graph_type,
                "ADK_GRAPH_BACKEND",
                ADAPTER_REGISTRY.create_graph_adapter,
            )
        )
        playbook_adapter: PlaybookStoreAdapter = (
            mem_fallback
            if pb_type == "memory"
            else _resolve_port(
                "playbook",
                pb_type,
                "ADK_PLAYBOOK_BACKEND",
                ADAPTER_REGISTRY.create_playbook_adapter,
            )
        )
        session_adapter: SessionStoreAdapter | None = (
            _resolve_port(
                "session",
                sess_type,
                "ADK_SESSION_BACKEND",
                ADAPTER_REGISTRY.create_session_adapter,
            )
            if sess_type
            else None
        )

        service = CompositeMemoryService(
            registry_adapter=registry_adapter,
            episodic_adapter=episodic_adapter,
            semantic_adapter=semantic_adapter,
            graph_adapter=graph_adapter,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            playbook_adapter=playbook_adapter,
            session_adapter=session_adapter,
            sync_outbox_immediately=True,
            dlp_scrubber_fn=dlp_fn,
        )
        registrar = PlatformOntologyRegistrar(registry_adapter)
    elif backend in ("postgres_neptune", "aws_neptune"):
        neptune_adapter = _resolve_neptune_adapter_from_env()
        explicit_redis = os.environ.get("REDIS_URL")
        pg_adapter = PostgresPgVectorAdapter(
            dsn=pg_dsn, min_pool_size=2, max_pool_size=15, auth_provider=pg_iam
        )
        playbook_adapter = (
            RedisPlaybookAndWorkingAdapter(
                redis_url=explicit_redis, auth_provider=redis_iam
            )
            if explicit_redis
            else PostgresPlaybookAdapter(dsn=pg_dsn, auth_provider=pg_iam)
        )
        service = CompositeMemoryService(
            registry_adapter=pg_adapter,
            seed_store_adapter=pg_adapter,
            graph_adapter=neptune_adapter,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            playbook_adapter=playbook_adapter,
            sync_outbox_immediately=True,
        )
        registrar = PlatformOntologyRegistrar(pg_adapter)
    elif backend in ("opensearch_neptune", "aws_opensearch_neptune"):
        os_adapter = _resolve_opensearch_adapter_from_env()
        neptune_adapter = _resolve_neptune_adapter_from_env()
        explicit_redis = os.environ.get("REDIS_URL")
        pg_reg = PostgresPgVectorAdapter(
            dsn=os.environ.get("POSTGRES_REGISTRY_DSN", pg_dsn),
            min_pool_size=1,
            max_pool_size=8,
            auth_provider=pg_iam,
        )
        playbook_adapter = (
            RedisPlaybookAndWorkingAdapter(
                redis_url=explicit_redis, auth_provider=redis_iam
            )
            if explicit_redis
            else PostgresPlaybookAdapter(
                dsn=os.environ.get("POSTGRES_PLAYBOOK_DSN", pg_dsn),
                auth_provider=pg_iam,
            )
        )
        service = CompositeMemoryService(
            registry_adapter=pg_reg,
            seed_store_adapter=os_adapter,
            graph_adapter=neptune_adapter,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            playbook_adapter=playbook_adapter,
            sync_outbox_immediately=True,
        )
        registrar = PlatformOntologyRegistrar(pg_reg)
    elif backend == "postgres_only":
        service = CompositeMemoryService.from_postgres_stack(
            dsn=pg_dsn,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            auth_provider=pg_iam,
        )
        registrar = PlatformOntologyRegistrar(service.registry)
    elif backend == "redis_only":
        service = CompositeMemoryService.from_redis_stack(
            redis_url=redis_url,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            auth_provider=redis_iam,
        )
        registrar = PlatformOntologyRegistrar(service.registry)
    elif backend == "docker":
        pg_adapter = PostgresPgVectorAdapter(
            dsn=pg_dsn, min_pool_size=2, max_pool_size=15, auth_provider=pg_iam
        )
        neo4j_adapter = Neo4jGraphAdapter(
            uri=neo4j_uri, auth=(neo4j_user, neo4j_password)
        )
        playbook_adapter = RedisPlaybookAndWorkingAdapter(
            redis_url=redis_url, auth_provider=redis_iam
        )
        service = CompositeMemoryService(
            registry_adapter=pg_adapter,
            seed_store_adapter=pg_adapter,
            graph_adapter=neo4j_adapter,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            playbook_adapter=playbook_adapter,
            sync_outbox_immediately=True,
        )
        registrar = PlatformOntologyRegistrar(pg_adapter)
    elif backend == "memory":
        mem = InMemoryUnifiedAdapter()
        service = CompositeMemoryService(
            registry_adapter=mem,
            seed_store_adapter=mem,
            graph_adapter=mem,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            playbook_adapter=mem,
            sync_outbox_immediately=True,
        )
        registrar = PlatformOntologyRegistrar(mem)
    else:
        raise ValueError(
            f"Unsupported MEMORY_BACKEND='{backend}'. Choose from: docker, postgres_neptune, "
            "aws_neptune, opensearch_neptune, aws_opensearch_neptune, postgres_only, redis_only, memory."
        )

    if dlp_fn is not None:
        service.dlp_scrubber_fn = dlp_fn
    if ollama_json_fn is not None:
        service.policy_llm_fn = ollama_json_fn
        service.segmenter_llm_fn = ollama_json_fn
        service.query_decomposer_llm_fn = ollama_json_fn
        service.relevance_filter_llm_fn = ollama_json_fn
        service.fact_distiller_llm_fn = ollama_json_fn

    # Pre-load standard sample Domain Packs if present
    repo_root = Path(__file__).resolve().parents[3]
    packs_dir = repo_root / "examples" / "domain_packs"
    if packs_dir.exists():
        for json_file in packs_dir.glob("*.json"):
            pack = DomainPackLoader.from_json_file(json_file)
            registrar.register_domain_pack(pack)

    return service, registrar


service, registrar = build_platform_service_from_env()
_enable_maint = os.getenv("ENABLE_MAINTENANCE_WORKER", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)
_enable_dream_env = os.getenv("ENABLE_AUTO_DREAM")
_enable_auto_dream = (
    _enable_dream_env.strip().lower() in ("1", "true", "yes")
    if _enable_dream_env is not None
    else _enable_maint
)
_maint_interval = float(
    os.getenv("AUTO_DREAM_INTERVAL_SEC", os.getenv("MAINTENANCE_INTERVAL_SEC", "300"))
)
_dream_write_threshold = int(os.getenv("AUTO_DREAM_WRITE_THRESHOLD", "12"))
_maint_min_ep = int(os.getenv("MAINTENANCE_MIN_EPISODES_TO_COMPACT", "4"))
_maint_min_conf = float(os.getenv("MAINTENANCE_MIN_OVERFLOW_CONFIDENCE", "0.55"))
service.background_tasks.dream_config.auto_evolve_overflow = os.getenv(
    "AUTO_DREAM_EVOLVE_OVERFLOW", "false"
).strip().lower() in ("1", "true", "yes")
_auth_policy = AuthPolicyConfig.from_env()
app = create_memory_platform_app(
    service,
    registrar,
    enable_maintenance_worker=_enable_maint,
    maintenance_interval_sec=_maint_interval,
    maintenance_min_episodes_to_compact=_maint_min_ep,
    maintenance_min_overflow_confidence=_maint_min_conf,
    enable_auto_dream=_enable_auto_dream,
    auto_dream_write_threshold=_dream_write_threshold,
    auth_policy=_auth_policy,
)
