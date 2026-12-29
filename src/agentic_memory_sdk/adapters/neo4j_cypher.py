from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..auth import CloudAuthProvider, EnterpriseTlsConfig
from .neptune_cypher import NeptuneOpenCypherAdapter

logger = logging.getLogger(__name__)


class Neo4jGraphAdapter(NeptuneOpenCypherAdapter):
    """
    Drop-in Neo4j Bolt replacement for `NeptuneOpenCypherAdapter`.
    Reuses the exact openCypher queries while rewriting Neptune's ``~id`` token to
    standard ``vertex_id`` and executing over `AsyncGraphDatabase`.
    Supports Basic Auth, Neo4j Enterprise / Aura SSO Bearer Token (`bearer_token`),
    dynamic `CloudAuthProvider`, and `EnterpriseTlsConfig`.
    """

    def __init__(
        self,
        uri: str,
        auth: tuple[str, str] | None = None,
        database: str = "neo4j",
        auth_provider: CloudAuthProvider | None = None,
        bearer_token: str | None = None,
        tls_config: EnterpriseTlsConfig | None = None,
    ):
        self.uri = uri
        self.auth = auth
        self.database = database
        self.auth_provider = auth_provider
        self.bearer_token = bearer_token
        self.tls_config = tls_config
        self._driver: Any = None
        self._driver_lock = asyncio.Lock()
        self._indexes_ensured: bool = False

    async def close(self) -> None:
        async with self._driver_lock:
            if self._driver is not None:
                await self._driver.close()
                self._driver = None
                self._indexes_ensured = False

    async def _run_cypher(
        self, tenant_id: str, query: str, params: dict[str, Any]
    ) -> list[dict[str, Any]]:
        if self._driver is None:
            async with self._driver_lock:
                if self._driver is None:
                    import neo4j
                    from neo4j import AsyncGraphDatabase

                    resolved_auth: Any = self.auth
                    if self.auth_provider is not None:
                        user, pwd = await self.auth_provider.get_credentials()
                        resolved_auth = (user, pwd)
                    elif self.bearer_token is not None:
                        resolved_auth = neo4j.bearer_auth(self.bearer_token)

                    driver_kwargs: dict[str, Any] = {"auth": resolved_auth}
                    if (
                        self.tls_config is not None
                        and self.tls_config.enabled
                        and not self.uri.startswith(
                            ("neo4j+s://", "bolt+s://", "neo4j+ssc://", "bolt+ssc://")
                        )
                    ):
                        driver_kwargs["encrypted"] = True
                    self._driver = AsyncGraphDatabase.driver(self.uri, **driver_kwargs)

        if not self._indexes_ensured:
            self._indexes_ensured = True
            try:
                async with self._driver.session(database=self.database) as idx_session:
                    await idx_session.run(
                        "CREATE INDEX entity_tenant_vid IF NOT EXISTS FOR (n:Entity) ON (n.tenant_id, n.vertex_id)"
                    )
            except Exception as exc:
                logger.debug("Neo4j composite index creation skipped: %s", exc)

        neo_query = query.replace("`~id`", "vertex_id")
        async with self._driver.session(database=self.database) as session:
            result = await session.run(neo_query, parameters=params)
            return [dict(record) async for record in result]
