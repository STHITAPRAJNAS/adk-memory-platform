"""
Pluggable Enterprise Adapter Registry (`PlatformAdapterRegistry` / `ADAPTER_REGISTRY`).

Allows platform engineering teams to extend `agentic-composite-memory` to custom
databases (e.g. Qdrant, MongoDB, Memgraph, Spanner, AlloyDB), custom enterprise
authentication schemes (SAML, SPIFFE/SPIRE, Envoy mTLS, Google IAP), cloud IAM
database credential providers, custom LLM/Embedding gateways, and custom DLP
scrubbers (e.g. Microsoft Presidio, Google Cloud DLP) WITHOUT modifying core SDK code.

Extension Mechanisms:
  1. Programmatic registration:
       `ADAPTER_REGISTRY.register_graph_adapter("memgraph", my_memgraph_factory)`
       `ADAPTER_REGISTRY.register_auth_verifier("spiffe", my_spiffe_verifier_factory)`
       `ADAPTER_REGISTRY.register_dlp_scrubber("presidio", my_presidio_factory)`
  2. Packaging plugin auto-discovery (`pyproject.toml`):
       `[project.entry-points."agentic_composite_memory.adapters"]`
       `my_org_plugins = "my_org_memory_plugins:register_all"`
     where `register_all(registry: PlatformAdapterRegistry) -> None` registers
     custom factories automatically on startup.
"""

from __future__ import annotations

from importlib.metadata import entry_points
import json
import logging
import os
from typing import Any, Awaitable, Callable, Mapping

from .ports import (
    DlpScrubberAdapter,
    EmbeddingAdapter,
    EpisodicStoreAdapter,
    GraphStoreAdapter,
    OntologyExtractorAdapter,
    PlaybookStoreAdapter,
    RegistryStoreAdapter,
    RequestAuthenticatorAdapter,
    SemanticStoreAdapter,
    SessionStoreAdapter,
    TokenVerifierAdapter,
)

logger = logging.getLogger(__name__)

AdapterFactory = Callable[[Mapping[str, str]], Any]

ADAPTER_KINDS = (
    "registry",
    "episodic",
    "semantic",
    "graph",
    "playbook",
    "session",
    "embedding",
    "extractor",
    "auth_verifier",
    "request_authenticator",
    "db_iam_auth",
    "dlp",
)


class PlatformAdapterRegistry:
    """
    Central Hexagonal Port Registry mapping `(kind, name)` -> factory `fn(env: Mapping[str, str]) -> Adapter`.
    """

    ENTRY_POINT_GROUP = "agentic_composite_memory.adapters"

    def __init__(self) -> None:
        self._factories: dict[str, dict[str, AdapterFactory]] = {
            k: {} for k in ADAPTER_KINDS
        }
        self._plugins_loaded: bool = False

    @staticmethod
    def _norm(value: str) -> str:
        clean = value.strip().lower()
        if not clean:
            raise ValueError("Adapter name must be a non-empty string.")
        return clean

    def register(
        self,
        kind: str,
        name: str,
        factory: AdapterFactory,
        *,
        overwrite: bool = True,
    ) -> None:
        if kind not in self._factories:
            raise ValueError(
                f"Unknown adapter kind '{kind}'. Expected one of: {', '.join(ADAPTER_KINDS)}"
            )
        if not callable(factory):
            raise TypeError(f"Adapter factory for {kind}:'{name}' must be callable.")
        norm_name = self._norm(name)
        if not overwrite and norm_name in self._factories[kind]:
            raise ValueError(f"Adapter {kind}:'{norm_name}' is already registered.")
        self._factories[kind][norm_name] = factory

    def unregister(self, kind: str, name: str) -> bool:
        if kind not in self._factories:
            return False
        return self._factories[kind].pop(self._norm(name), None) is not None

    def list_registered(self, kind: str | None = None) -> dict[str, list[str]]:
        self.discover_entry_point_plugins()
        if kind is not None:
            if kind not in self._factories:
                raise ValueError(f"Unknown adapter kind '{kind}'.")
            return {kind: sorted(self._factories[kind].keys())}
        return {k: sorted(v.keys()) for k, v in self._factories.items()}

    def has_adapter(self, kind: str, name: str) -> bool:
        self.discover_entry_point_plugins()
        if kind not in self._factories:
            return False
        return self._norm(name) in self._factories[kind]

    def create(
        self,
        kind: str,
        name: str,
        env: Mapping[str, str] | None = None,
    ) -> Any:
        self.discover_entry_point_plugins()
        if kind not in self._factories:
            raise ValueError(
                f"Unknown adapter kind '{kind}'. Expected one of: {', '.join(ADAPTER_KINDS)}"
            )
        norm_name = self._norm(name)
        factory = self._factories[kind].get(norm_name)
        if factory is None:
            available = ", ".join(sorted(self._factories[kind].keys())) or "(none)"
            raise ValueError(
                f"Unsupported {kind} adapter '{name}'. Registered {kind} adapters: {available}"
            )
        eff_env = env if env is not None else os.environ
        return factory(eff_env)

    # Typed registration helpers for every Hexagonal Port
    def register_registry_adapter(
        self, name: str, factory: Callable[[Mapping[str, str]], RegistryStoreAdapter]
    ) -> None:
        self.register("registry", name, factory)

    def create_registry_adapter(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> RegistryStoreAdapter:
        inst = self.create("registry", name, env)
        if not isinstance(inst, RegistryStoreAdapter):
            raise TypeError(
                f"Factory for registry:'{name}' returned {type(inst).__name__}, "
                "which does not satisfy RegistryStoreAdapter protocol."
            )
        return inst

    def register_episodic_adapter(
        self, name: str, factory: Callable[[Mapping[str, str]], EpisodicStoreAdapter]
    ) -> None:
        self.register("episodic", name, factory)

    def create_episodic_adapter(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> EpisodicStoreAdapter:
        inst = self.create("episodic", name, env)
        if not isinstance(inst, EpisodicStoreAdapter):
            raise TypeError(
                f"Factory for episodic:'{name}' returned {type(inst).__name__}, "
                "which does not satisfy EpisodicStoreAdapter protocol."
            )
        return inst

    def register_semantic_adapter(
        self, name: str, factory: Callable[[Mapping[str, str]], SemanticStoreAdapter]
    ) -> None:
        self.register("semantic", name, factory)

    def create_semantic_adapter(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> SemanticStoreAdapter:
        inst = self.create("semantic", name, env)
        if not isinstance(inst, SemanticStoreAdapter):
            raise TypeError(
                f"Factory for semantic:'{name}' returned {type(inst).__name__}, "
                "which does not satisfy SemanticStoreAdapter protocol."
            )
        return inst

    def register_graph_adapter(
        self, name: str, factory: Callable[[Mapping[str, str]], GraphStoreAdapter]
    ) -> None:
        self.register("graph", name, factory)

    def create_graph_adapter(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> GraphStoreAdapter:
        inst = self.create("graph", name, env)
        if not isinstance(inst, GraphStoreAdapter):
            raise TypeError(
                f"Factory for graph:'{name}' returned {type(inst).__name__}, "
                "which does not satisfy GraphStoreAdapter protocol."
            )
        return inst

    def register_playbook_adapter(
        self, name: str, factory: Callable[[Mapping[str, str]], PlaybookStoreAdapter]
    ) -> None:
        self.register("playbook", name, factory)

    def create_playbook_adapter(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> PlaybookStoreAdapter:
        inst = self.create("playbook", name, env)
        if not isinstance(inst, PlaybookStoreAdapter):
            raise TypeError(
                f"Factory for playbook:'{name}' returned {type(inst).__name__}, "
                "which does not satisfy PlaybookStoreAdapter protocol."
            )
        return inst

    def register_session_adapter(
        self, name: str, factory: Callable[[Mapping[str, str]], SessionStoreAdapter]
    ) -> None:
        self.register("session", name, factory)

    def create_session_adapter(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> SessionStoreAdapter:
        inst = self.create("session", name, env)
        if not isinstance(inst, SessionStoreAdapter):
            raise TypeError(
                f"Factory for session:'{name}' returned {type(inst).__name__}, "
                "which does not satisfy SessionStoreAdapter protocol."
            )
        return inst

    def register_embedding_adapter(
        self, name: str, factory: Callable[[Mapping[str, str]], EmbeddingAdapter]
    ) -> None:
        self.register("embedding", name, factory)

    def create_embedding_adapter(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> EmbeddingAdapter:
        inst = self.create("embedding", name, env)
        if not isinstance(inst, EmbeddingAdapter):
            raise TypeError(
                f"Factory for embedding:'{name}' returned {type(inst).__name__}, "
                "which does not satisfy EmbeddingAdapter protocol."
            )
        return inst

    def register_extractor_adapter(
        self, name: str, factory: Callable[[Mapping[str, str]], OntologyExtractorAdapter]
    ) -> None:
        self.register("extractor", name, factory)

    def create_extractor_adapter(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> OntologyExtractorAdapter:
        inst = self.create("extractor", name, env)
        if not isinstance(inst, OntologyExtractorAdapter):
            raise TypeError(
                f"Factory for extractor:'{name}' returned {type(inst).__name__}, "
                "which does not satisfy OntologyExtractorAdapter protocol."
            )
        return inst

    def register_auth_verifier(
        self,
        name: str,
        factory: Callable[
            [Mapping[str, str]],
            TokenVerifierAdapter | Callable[[str], Awaitable[Any]],
        ],
    ) -> None:
        self.register("auth_verifier", name, factory)

    def create_auth_verifier(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> Callable[..., Awaitable[Any]]:
        inst = self.create("auth_verifier", name, env)
        if isinstance(inst, TokenVerifierAdapter):
            async def _verify_with_revocation(
                token: str, *, revoked_jtis: set[str] | None = None
            ) -> Any:
                return await inst.verify_token(token, revoked_jtis=revoked_jtis)

            return _verify_with_revocation
        if callable(inst):
            return inst  # type: ignore[return-value]
        raise TypeError(
            f"Factory for auth_verifier:'{name}' must return a TokenVerifierAdapter or async callable."
        )

    def register_request_authenticator(
        self,
        name: str,
        factory: Callable[
            [Mapping[str, str]],
            RequestAuthenticatorAdapter | Callable[[Mapping[str, str]], Awaitable[Any]],
        ],
    ) -> None:
        self.register("request_authenticator", name, factory)

    def create_request_authenticator(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> Callable[[Mapping[str, str]], Awaitable[Any]]:
        inst = self.create("request_authenticator", name, env)
        if isinstance(inst, RequestAuthenticatorAdapter):
            return inst.authenticate_request
        if callable(inst):
            return inst  # type: ignore[return-value]
        raise TypeError(
            f"Factory for request_authenticator:'{name}' must return a RequestAuthenticatorAdapter or async callable."
        )

    def register_db_iam_auth_provider(
        self, name: str, factory: AdapterFactory
    ) -> None:
        self.register("db_iam_auth", name, factory)

    def create_db_iam_auth_provider(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> Any:
        return self.create("db_iam_auth", name, env)

    def register_dlp_scrubber(
        self,
        name: str,
        factory: Callable[[Mapping[str, str]], DlpScrubberAdapter | Callable[[str], str]],
    ) -> None:
        self.register("dlp", name, factory)

    def create_dlp_scrubber(
        self, name: str, env: Mapping[str, str] | None = None
    ) -> Callable[[str], str]:
        inst = self.create("dlp", name, env)
        if not callable(inst):
            raise TypeError(
                f"Factory for dlp:'{name}' returned {type(inst).__name__}, which is not callable."
            )
        return inst  # type: ignore[return-value]

    def discover_entry_point_plugins(self, *, force: bool = False) -> list[str]:
        """
        Discovers and invokes third-party adapter plugins registered under the
        `agentic_composite_memory.adapters` Python packaging entry-point group.
        """
        if self._plugins_loaded and not force:
            return []
        self._plugins_loaded = True
        loaded_names: list[str] = []
        eps = entry_points(group=self.ENTRY_POINT_GROUP)
        for ep in eps:
            hook = ep.load()
            hook(self)
            loaded_names.append(ep.name)
            logger.info("Loaded external adapter plugin '%s' from entry-point.", ep.name)
        return loaded_names


def _register_builtin_adapters(reg: PlatformAdapterRegistry) -> None:
    from .adapters import (
        InMemorySessionStoreAdapter,
        InMemoryUnifiedAdapter,
        Neo4jGraphAdapter,
        NeptuneOpenCypherAdapter,
        OpenSearchSeedAdapter,
        PostgresGraphAdapter,
        PostgresPgVectorAdapter,
        PostgresPlaybookAdapter,
        PostgresSessionStoreAdapter,
        RedisEpisodicAndSeedAdapter,
        RedisGraphAdapter,
        RedisPlaybookAndWorkingAdapter,
        RedisRegistryAdapter,
        RedisSessionStoreAdapter,
    )
    from .auth import (
        AwsIamDatabaseAuthProvider,
        AzureEntraDatabaseAuthProvider,
        GcpCloudSqlIamAuthProvider,
        StaticOrEnvAuthProvider,
        VaultOrSecretManagerAuthProvider,
    )
    from .governance import PIIScrubber
    from .llm_extractors import (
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
    )
    from .security import JwksOidcTokenVerifier

    default_pg_dsn = (
        "postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform"
    )
    default_redis_url = "redis://127.0.0.1:6379/0"

    def _build_opensearch(env: Mapping[str, str]) -> OpenSearchSeedAdapter:
        raw_hosts = env.get("OPENSEARCH_HOSTS", "").strip()
        if not raw_hosts:
            raise ValueError(
                "OpenSearch backend selected, but `OPENSEARCH_HOSTS` (comma-separated URLs) is not set."
            )
        hosts = [h.strip() for h in raw_hosts.split(",") if h.strip()]
        use_ssl = env.get("OPENSEARCH_USE_SSL", "true").strip().lower() not in (
            "0",
            "false",
            "no",
        )
        os_user = env.get("OPENSEARCH_USER", "").strip()
        os_pass = env.get("OPENSEARCH_PASSWORD", "")
        http_auth = (os_user, os_pass) if os_user else None
        region = env.get("AWS_REGION", "us-east-1")
        use_iam = env.get("OPENSEARCH_AWS_IAM_AUTH", "false").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        aws_service = env.get("OPENSEARCH_AWS_SERVICE", "es").strip() or "es"
        aws_auth = (
            AwsIamDatabaseAuthProvider(
                region=region,
                service=aws_service,
                assume_role_arn=env.get("AWS_ASSUME_ROLE_ARN") or None,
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

    def _build_neptune(env: Mapping[str, str]) -> NeptuneOpenCypherAdapter:
        region = env.get("AWS_REGION", "us-east-1")
        endpoints_json = env.get("NEPTUNE_ENDPOINTS_JSON", "").strip()
        single_ep = env.get("NEPTUNE_ENDPOINT", "").strip()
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
        use_iam = env.get("NEPTUNE_AWS_IAM_AUTH", "false").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        aws_auth = (
            AwsIamDatabaseAuthProvider(
                region=region,
                service="neptune-db",
                assume_role_arn=env.get("AWS_ASSUME_ROLE_ARN") or None,
            )
            if use_iam
            else None
        )
        return NeptuneOpenCypherAdapter(
            endpoint_by_tenant=endpoints,
            region=region,
            aws_auth_provider=aws_auth,
        )

    def _resolve_pg_iam_auth(env: Mapping[str, str]) -> Any:
        prov = (env.get("POSTGRES_IAM_AUTH_PROVIDER") or "").strip()
        return reg.create_db_iam_auth_provider(prov, env) if prov else None

    def _resolve_redis_iam_auth(env: Mapping[str, str]) -> Any:
        prov = (env.get("REDIS_IAM_AUTH_PROVIDER") or "").strip()
        return reg.create_db_iam_auth_provider(prov, env) if prov else None

    # 1. Registry adapters
    reg.register_registry_adapter(
        "postgres",
        lambda env: PostgresPgVectorAdapter(
            dsn=env.get("POSTGRES_REGISTRY_DSN", env.get("POSTGRES_DSN", default_pg_dsn)),
            auth_provider=_resolve_pg_iam_auth(env),
        ),
    )
    reg.register_registry_adapter(
        "redis",
        lambda env: RedisRegistryAdapter(
            redis_url=env.get("REDIS_REGISTRY_URL", env.get("REDIS_URL", default_redis_url)),
            auth_provider=_resolve_redis_iam_auth(env),
        ),
    )
    reg.register_registry_adapter("memory", lambda _env: InMemoryUnifiedAdapter())

    # 2. Episodic adapters
    reg.register_episodic_adapter(
        "postgres",
        lambda env: PostgresPgVectorAdapter(
            dsn=env.get(
                "POSTGRES_EPISODIC_DSN",
                env.get("POSTGRES_SEED_DSN", env.get("POSTGRES_DSN", default_pg_dsn)),
            ),
            auth_provider=_resolve_pg_iam_auth(env),
        ),
    )
    reg.register_episodic_adapter("opensearch", _build_opensearch)
    reg.register_episodic_adapter(
        "redis",
        lambda env: RedisEpisodicAndSeedAdapter(
            redis_url=env.get(
                "REDIS_EPISODIC_URL",
                env.get("REDIS_SEED_URL", env.get("REDIS_URL", default_redis_url)),
            ),
            auth_provider=_resolve_redis_iam_auth(env),
        ),
    )
    reg.register_episodic_adapter("memory", lambda _env: InMemoryUnifiedAdapter())

    # 3. Semantic adapters
    reg.register_semantic_adapter(
        "postgres",
        lambda env: PostgresPgVectorAdapter(
            dsn=env.get(
                "POSTGRES_SEMANTIC_DSN",
                env.get("POSTGRES_SEED_DSN", env.get("POSTGRES_DSN", default_pg_dsn)),
            ),
            auth_provider=_resolve_pg_iam_auth(env),
        ),
    )
    reg.register_semantic_adapter("opensearch", _build_opensearch)
    reg.register_semantic_adapter(
        "redis",
        lambda env: RedisEpisodicAndSeedAdapter(
            redis_url=env.get(
                "REDIS_SEMANTIC_URL",
                env.get("REDIS_SEED_URL", env.get("REDIS_URL", default_redis_url)),
            ),
            auth_provider=_resolve_redis_iam_auth(env),
        ),
    )
    reg.register_semantic_adapter("memory", lambda _env: InMemoryUnifiedAdapter())

    # 4. Graph adapters
    reg.register_graph_adapter(
        "neo4j",
        lambda env: Neo4jGraphAdapter(
            uri=env.get("NEO4J_URI", "bolt://127.0.0.1:7687"),
            auth=(
                env.get("NEO4J_USER", "neo4j"),
                env.get("NEO4J_PASSWORD", "platform_secret"),
            ),
        ),
    )
    reg.register_graph_adapter("neptune", _build_neptune)
    reg.register_graph_adapter(
        "postgres",
        lambda env: PostgresGraphAdapter(
            dsn=env.get("POSTGRES_GRAPH_DSN", env.get("POSTGRES_DSN", default_pg_dsn)),
            auth_provider=_resolve_pg_iam_auth(env),
        ),
    )
    reg.register_graph_adapter(
        "redis",
        lambda env: RedisGraphAdapter(
            redis_url=env.get("REDIS_GRAPH_URL", env.get("REDIS_URL", default_redis_url)),
            auth_provider=_resolve_redis_iam_auth(env),
        ),
    )
    reg.register_graph_adapter("memory", lambda _env: InMemoryUnifiedAdapter())

    # 5. Playbook adapters
    reg.register_playbook_adapter(
        "postgres",
        lambda env: PostgresPlaybookAdapter(
            dsn=env.get("POSTGRES_PLAYBOOK_DSN", env.get("POSTGRES_DSN", default_pg_dsn)),
            auth_provider=_resolve_pg_iam_auth(env),
        ),
    )
    reg.register_playbook_adapter(
        "redis",
        lambda env: RedisPlaybookAndWorkingAdapter(
            redis_url=env.get("REDIS_PLAYBOOK_URL", env.get("REDIS_URL", default_redis_url)),
            auth_provider=_resolve_redis_iam_auth(env),
        ),
    )
    reg.register_playbook_adapter("memory", lambda _env: InMemoryUnifiedAdapter())

    # 6. Session adapters
    reg.register_session_adapter(
        "postgres",
        lambda env: PostgresSessionStoreAdapter(
            dsn=env.get("POSTGRES_SESSION_DSN", env.get("POSTGRES_DSN", default_pg_dsn)),
            auth_provider=_resolve_pg_iam_auth(env),
        ),
    )
    reg.register_session_adapter(
        "redis",
        lambda env: RedisSessionStoreAdapter(
            redis_url=env.get("REDIS_SESSION_URL", env.get("REDIS_URL", default_redis_url)),
            auth_provider=_resolve_redis_iam_auth(env),
        ),
    )
    reg.register_session_adapter("memory", lambda _env: InMemorySessionStoreAdapter())

    # 7. Embedding adapters
    reg.register_embedding_adapter(
        "gemini",
        lambda env: GeminiEmbeddingAdapter(
            model=env.get("ADK_EMBEDDING_MODEL", "text-embedding-004"),
            output_dimensionality=int(env.get("ADK_EMBEDDING_DIM", "1536")),
        ),
    )
    reg.register_embedding_adapter(
        "bedrock",
        lambda env: BedrockEmbeddingAdapter(
            model_id=env.get("ADK_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
            region=env.get("AWS_REGION", "us-east-1"),
            target_dim=int(env.get("ADK_EMBEDDING_DIM", "1536")),
        ),
    )
    reg.register_embedding_adapter(
        "openai",
        lambda env: OpenAICompatibleEmbeddingAdapter(
            model=env.get("ADK_EMBEDDING_MODEL", "text-embedding-3-small"),
            base_url=env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            dimensions=int(env.get("ADK_EMBEDDING_DIM", "1536")),
        ),
    )
    reg.register_embedding_adapter(
        "ollama",
        lambda env: OllamaEmbeddingAdapter(
            model=env.get("ADK_EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=env.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            target_dim=int(env.get("ADK_EMBEDDING_DIM", "1536")),
        ),
    )
    reg.register_embedding_adapter(
        "local_st",
        lambda env: LocalSentenceTransformerEmbeddingAdapter(
            model_name=env.get("ADK_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            target_dim=int(env.get("ADK_EMBEDDING_DIM", "1536")),
        ),
    )
    reg.register_embedding_adapter(
        "deterministic",
        lambda env: DeterministicHashEmbeddingAdapter(
            dim=int(env.get("ADK_EMBEDDING_DIM", "1536"))
        ),
    )

    # 8. Ontology Extractor adapters
    reg.register_extractor_adapter(
        "gemini",
        lambda env: GeminiOntologyExtractorAdapter(
            model=env.get("ADK_LLM_MODEL", "gemini-2.5-flash")
        ),
    )
    reg.register_extractor_adapter(
        "bedrock",
        lambda env: BedrockOntologyExtractorAdapter(
            model_id=env.get(
                "ADK_LLM_MODEL", "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
            ),
            region=env.get("AWS_REGION", "us-east-1"),
        ),
    )
    reg.register_extractor_adapter(
        "openai",
        lambda env: OpenAICompatibleOntologyExtractorAdapter(
            model=env.get("ADK_LLM_MODEL", "gpt-4o-mini"),
            base_url=env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        ),
    )
    reg.register_extractor_adapter(
        "ollama",
        lambda env: OllamaOntologyExtractorAdapter(
            model=env.get("ADK_LLM_MODEL", "qwen3:8b"),
            base_url=env.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            think=env.get("ADK_OLLAMA_THINK", "false").strip().lower()
            in ("1", "true", "yes"),
        ),
    )
    reg.register_extractor_adapter(
        "rules",
        lambda _env: RuleBasedMockExtractorAdapter(),
    )

    # 9. Built-in Auth Verifier, DB IAM Auth Providers & DLP Scrubber
    reg.register_auth_verifier(
        "oidc_jwks",
        lambda env: JwksOidcTokenVerifier(
            jwks_url=env.get("MEMORY_OIDC_JWKS_URL") or None,
            issuer=env.get("MEMORY_OIDC_ISSUER") or None,
            audience=env.get("MEMORY_OIDC_AUDIENCE") or env.get("MEMORY_JWT_AUDIENCE") or None,
            static_jwks=(
                json.loads(env["MEMORY_OIDC_STATIC_JWKS_JSON"])
                if env.get("MEMORY_OIDC_STATIC_JWKS_JSON")
                else None
            ),
            allow_insecure_http=env.get(
                "MEMORY_OIDC_ALLOW_INSECURE_HTTP", "false"
            ).strip().lower()
            in ("1", "true", "yes"),
            tenant_claim=env.get("MEMORY_OIDC_TENANT_CLAIM", "tenant_id"),
            roles_claim=env.get("MEMORY_OIDC_ROLES_CLAIM", "roles"),
        ),
    )
    reg.register_db_iam_auth_provider(
        "aws_iam",
        lambda env: AwsIamDatabaseAuthProvider(
            region=env.get("AWS_REGION", "us-east-1"),
            username=env.get("DB_IAM_USERNAME", "platform_app_user"),
            host=env.get("DB_IAM_HOST", ""),
            port=int(env.get("DB_IAM_PORT", "5432")),
            service=env.get("DB_IAM_SERVICE", "rds"),
            assume_role_arn=env.get("AWS_ASSUME_ROLE_ARN") or None,
        ),
    )
    reg.register_db_iam_auth_provider(
        "gcp_cloud_sql_iam",
        lambda env: GcpCloudSqlIamAuthProvider(
            username=env.get("DB_IAM_USERNAME", "platform_app_user"),
        ),
    )
    reg.register_db_iam_auth_provider(
        "azure_entra",
        lambda env: AzureEntraDatabaseAuthProvider(
            username=env.get("DB_IAM_USERNAME", "platform_app_user"),
        ),
    )
    reg.register_db_iam_auth_provider(
        "vault_secret",
        lambda env: VaultOrSecretManagerAuthProvider(
            secret_fetcher=lambda: (
                env.get("DB_IAM_USERNAME", "platform_app_user"),
                env.get("DB_SECRET_VALUE", ""),
            ),
        ),
    )
    reg.register_db_iam_auth_provider(
        "static_env",
        lambda env: StaticOrEnvAuthProvider(
            username=env.get("DB_IAM_USERNAME", "platform_app_user"),
            password=env.get("DB_SECRET_VALUE", ""),
        ),
    )
    reg.register_dlp_scrubber("default", lambda _env: PIIScrubber.scrub)


ADAPTER_REGISTRY = PlatformAdapterRegistry()
_register_builtin_adapters(ADAPTER_REGISTRY)

__all__ = [
    "ADAPTER_KINDS",
    "ADAPTER_REGISTRY",
    "AdapterFactory",
    "PlatformAdapterRegistry",
]
