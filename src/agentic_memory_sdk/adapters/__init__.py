from .in_memory import InMemoryUnifiedAdapter
from .neo4j_cypher import Neo4jGraphAdapter
from .neptune_cypher import NeptuneOpenCypherAdapter
from .opensearch_seed import OpenSearchSeedAdapter
from .postgres_pgvector import PostgresPgVectorAdapter
from .postgres_unified import (
    PostgresGraphAdapter,
    PostgresPlaybookAdapter,
    PostgresUnifiedAdapter,
)
from .redis_playbook import RedisPlaybookAndWorkingAdapter
from .redis_unified import (
    RedisEpisodicAndSeedAdapter,
    RedisGraphAdapter,
    RedisRegistryAdapter,
    RedisUnifiedAdapter,
)
from .session_stores import (
    InMemorySessionStoreAdapter,
    PostgresSessionStoreAdapter,
    RedisSessionStoreAdapter,
    StaleSessionRevisionError,
)

# Explicit Hexagonal Per-Layer Adapter Aliases (Episodic, Semantic, Graph)
PostgresEpisodicAdapter = PostgresPgVectorAdapter
PostgresSemanticAdapter = PostgresPgVectorAdapter
OpenSearchEpisodicAdapter = OpenSearchSeedAdapter
OpenSearchSemanticAdapter = OpenSearchSeedAdapter
RedisEpisodicAdapter = RedisEpisodicAndSeedAdapter
RedisSemanticAdapter = RedisEpisodicAndSeedAdapter
InMemoryEpisodicAdapter = InMemoryUnifiedAdapter
InMemorySemanticAdapter = InMemoryUnifiedAdapter
InMemoryGraphAdapter = InMemoryUnifiedAdapter

__all__ = [
    "InMemoryUnifiedAdapter",
    "InMemoryEpisodicAdapter",
    "InMemorySemanticAdapter",
    "InMemoryGraphAdapter",
    "PostgresPgVectorAdapter",
    "PostgresEpisodicAdapter",
    "PostgresSemanticAdapter",
    "PostgresGraphAdapter",
    "PostgresPlaybookAdapter",
    "PostgresUnifiedAdapter",
    "OpenSearchSeedAdapter",
    "OpenSearchEpisodicAdapter",
    "OpenSearchSemanticAdapter",
    "NeptuneOpenCypherAdapter",
    "Neo4jGraphAdapter",
    "RedisRegistryAdapter",
    "RedisEpisodicAndSeedAdapter",
    "RedisEpisodicAdapter",
    "RedisSemanticAdapter",
    "RedisGraphAdapter",
    "RedisPlaybookAndWorkingAdapter",
    "RedisUnifiedAdapter",
    "InMemorySessionStoreAdapter",
    "PostgresSessionStoreAdapter",
    "RedisSessionStoreAdapter",
    "StaleSessionRevisionError",
]
