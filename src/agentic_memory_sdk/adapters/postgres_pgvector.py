from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Sequence
import uuid

from ..auth import CloudAuthProvider, EnterpriseTlsConfig
from ..governance import EntityResolutionGuard
from ..models import (
    CompiledTBox,
    DomainPackSpec,
    EpisodicRecord,
    GraphVertexUpsert,
    HarmonicCueAnchorRecord,
    OntologyAuditLogEntry,
    OutboxOperation,
    PlatformTenantContext,
)
from ..ports import EpisodicAndSeedStoreAdapter, RegistryStoreAdapter

logger = logging.getLogger(__name__)


def is_pg_privilege_or_readonly_error(exc: BaseException) -> bool:
    """
    Returns True strictly when PostgreSQL rejects DDL due to insufficient role
    privileges (`SQLSTATE 42501`) or read-only transaction state (`SQLSTATE 25006`),
    never matching network, authentication, pool, or syntax failures.
    """
    sqlstate = getattr(exc, "sqlstate", None)
    if sqlstate in ("42501", "25006"):
        return True
    cls_name = type(exc).__name__
    return cls_name in ("InsufficientPrivilegeError", "ReadOnlySQLTransactionError")


class PostgresPgVectorAdapter(RegistryStoreAdapter, EpisodicAndSeedStoreAdapter):
    """
    Production PostgreSQL + pgvector adapter enforcing Row-Level Security (RLS)
    via transaction-local session variables, partitioned HNSW indexes per tenant,
    Reciprocal Rank Fusion (RRF) hybrid search, and an ACID Transactional Outbox.
    Supports Enterprise Cloud Auth (AWS RDS IAM, GCP Cloud SQL IAM, Azure Entra ID,
    Vault dynamic secrets) and mTLS (`EnterpriseTlsConfig`).
    """

    def __init__(
        self,
        dsn: str,
        min_pool_size: int = 5,
        max_pool_size: int = 30,
        auth_provider: CloudAuthProvider | None = None,
        tls_config: EnterpriseTlsConfig | None = None,
    ):
        self.dsn = dsn
        self.min_pool_size = min_pool_size
        self.max_pool_size = max_pool_size
        self.auth_provider = auth_provider
        self.tls_config = tls_config
        self._pool = None
        self._pool_lock = asyncio.Lock()
        self._ddl_lock = asyncio.Lock()
        self._provisioned_tenants: set[str] = set()
        self._cue_table_checked: bool = False
        self._revisions_table_checked: bool = False
        self._outbox_lease_cols_available: bool | None = None
        self._act_r_cols_available: bool | None = None
        self._worker_id: str = f"pod_{os.getpid()}_{uuid.uuid4().hex[:8]}"

    async def _get_pool(self):
        if self._pool is not None:
            return self._pool
        async with self._pool_lock:
            if self._pool is None:
                import asyncpg

                pool_kwargs: dict = {
                    "min_size": self.min_pool_size,
                    "max_size": self.max_pool_size,
                    "timeout": 10.0,
                    "command_timeout": 30.0,
                    "max_inactive_connection_lifetime": 300.0,
                }
                if self.auth_provider is not None:
                    pool_kwargs["user"] = await self.auth_provider.get_username()
                    # asyncpg natively invokes an async callable `password` on every new connection,
                    # enabling zero-downtime AWS IAM / GCP IAM / Azure Entra token rotation!
                    pool_kwargs["password"] = self.auth_provider.get_password
                if self.tls_config is not None:
                    pool_kwargs["ssl"] = self.tls_config.build_ssl_context()

                self._pool = await asyncpg.create_pool(self.dsn, **pool_kwargs)
        return self._pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def _rls_tx(self, ctx: PlatformTenantContext):
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", ctx.tenant_id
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
                yield conn

    async def _ensure_tenant_partitions(self, tenant_id: str) -> None:
        if tenant_id in self._provisioned_tenants:
            return
        pool = await self._get_pool()
        async with pool.acquire() as pconn:
            await pconn.execute(
                "SELECT provision_tenant_memory_partitions($1)", tenant_id
            )
        self._provisioned_tenants.add(tenant_id)

    async def register_app(
        self,
        tenant_id: str,
        app_name: str,
        read_namespaces: list[str],
        write_namespace: str,
        tbox: CompiledTBox,
    ) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                # Ensure tenant partitions exist before registering app
                await conn.execute("SELECT provision_tenant_memory_partitions($1)", tenant_id)
                self._provisioned_tenants.add(tenant_id)
                await conn.execute(
                    """
                    INSERT INTO platform_app_registry
                        (tenant_id, app_name, domain_namespace, read_namespaces, write_namespace, ontology_schema, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb, NOW())
                    ON CONFLICT (tenant_id, app_name) DO UPDATE
                    SET domain_namespace = EXCLUDED.domain_namespace,
                        read_namespaces = EXCLUDED.read_namespaces,
                        write_namespace = EXCLUDED.write_namespace,
                        ontology_schema = EXCLUDED.ontology_schema,
                        updated_at = NOW()
                    """,
                    tenant_id,
                    app_name,
                    write_namespace,
                    read_namespaces,
                    write_namespace,
                    tbox.model_dump_json(),
                )

    async def list_registered_apps(
        self, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        rls_tenant = tenant_id if tenant_id else "*"
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", rls_tenant
                )
                if tenant_id:
                    rows = await conn.fetch(
                        """
                        SELECT tenant_id, app_name, read_namespaces, write_namespace,
                               ontology_schema, max_rpm, updated_at
                        FROM platform_app_registry
                        WHERE tenant_id = $1
                        ORDER BY tenant_id ASC, app_name ASC
                        """,
                        tenant_id,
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
        apps_out: list[dict[str, Any]] = []
        for r in rows:
            raw_ont = r["ontology_schema"]
            if isinstance(raw_ont, str):
                raw_ont = json.loads(raw_ont)
            tbox_dict = raw_ont if isinstance(raw_ont, dict) else {}
            apps_out.append(
                {
                    "tenant_id": str(r["tenant_id"]),
                    "app_name": str(r["app_name"]),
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

    async def upsert_domain_pack(
        self, tenant_id: str, pack: DomainPackSpec
    ) -> None:
        eff_tenant = tenant_id if tenant_id else "*"
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", eff_tenant
                )
                await conn.execute(
                    """
                    INSERT INTO platform_domain_packs
                        (tenant_id, pack_id, domain_name, version, tbox_spec, certified, updated_at)
                    VALUES ($1, $2, $3, $4, $5::jsonb, $6, NOW())
                    ON CONFLICT (tenant_id, pack_id) DO UPDATE
                    SET domain_name = EXCLUDED.domain_name,
                        version = EXCLUDED.version,
                        tbox_spec = EXCLUDED.tbox_spec,
                        certified = EXCLUDED.certified,
                        updated_at = NOW()
                    """,
                    eff_tenant,
                    pack.pack_id,
                    pack.domain_name,
                    pack.version,
                    pack.model_dump_json(),
                    bool(pack.certified),
                )

    async def list_domain_packs(
        self, tenant_id: str = "*"
    ) -> list[DomainPackSpec]:
        eff_tenant = tenant_id if tenant_id else "*"
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", eff_tenant
                )
                if eff_tenant == "*":
                    rows = await conn.fetch(
                        """
                        SELECT tbox_spec
                        FROM platform_domain_packs
                        ORDER BY updated_at ASC
                        """
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT tbox_spec
                        FROM platform_domain_packs
                        WHERE tenant_id IN ($1, '*', 'platform')
                        ORDER BY CASE WHEN tenant_id = $1 THEN 1 ELSE 0 END ASC, updated_at ASC
                        """,
                        eff_tenant,
                    )
        out: list[DomainPackSpec] = []
        for r in rows:
            raw_spec = r["tbox_spec"]
            if isinstance(raw_spec, str):
                out.append(DomainPackSpec.model_validate_json(raw_spec))
            elif isinstance(raw_spec, dict):
                out.append(DomainPackSpec.model_validate(raw_spec))
        return out

    async def append_ontology_audit(
        self, entry: OntologyAuditLogEntry
    ) -> None:
        from ..security import MemoryRole, get_current_principal

        cp = get_current_principal()
        if cp is not None and not (
            cp.has_role(MemoryRole.PLATFORM_ADMIN) and cp.tenant_id == "*"
        ):
            eff_tenant = cp.tenant_id
        else:
            eff_tenant = (
                "*"
                if entry.tenant_id in ("*", "platform", "")
                else entry.tenant_id
            )
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", eff_tenant
                )
                await conn.execute(
                    """
                    INSERT INTO platform_ontology_audit_log
                        (entry_id, tenant_id, pack_id, action, actor, payload_json, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb, NOW())
                    ON CONFLICT (entry_id) DO NOTHING
                    """,
                    entry.audit_id,
                    eff_tenant,
                    entry.target_id,
                    entry.action,
                    entry.triggered_by,
                    entry.model_dump_json(),
                )

    async def list_ontology_audits(
        self, tenant_id: str = "*", limit: int = 200
    ) -> list[OntologyAuditLogEntry]:
        eff_tenant = tenant_id if tenant_id else "*"
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", eff_tenant
                )
                if eff_tenant == "*":
                    rows = await conn.fetch(
                        """
                        SELECT payload_json
                        FROM platform_ontology_audit_log
                        ORDER BY created_at DESC
                        LIMIT $1
                        """,
                        limit,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT payload_json
                        FROM platform_ontology_audit_log
                        WHERE tenant_id IN ($1, '*', 'platform')
                        ORDER BY created_at DESC
                        LIMIT $2
                        """,
                        eff_tenant,
                        limit,
                    )
        out: list[OntologyAuditLogEntry] = []
        for r in reversed(rows):
            raw_p = r["payload_json"]
            if isinstance(raw_p, str):
                out.append(OntologyAuditLogEntry.model_validate_json(raw_p))
            elif isinstance(raw_p, dict):
                out.append(OntologyAuditLogEntry.model_validate(raw_p))
        return out

    async def resolve_context(
        self, tenant_id: str, app_name: str, user_id: str
    ) -> PlatformTenantContext:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    """
                    SELECT read_namespaces, write_namespace, ontology_schema, max_rpm, max_active_vertices
                    FROM platform_app_registry
                    WHERE tenant_id = $1 AND app_name = $2
                    """,
                    tenant_id,
                    app_name,
                )
            app_private_ns = f"app:{tenant_id}:{app_name}"
            user_private_ns = f"user:{tenant_id}:{user_id}"
            if not row:
                # Zero-config fallback: auto-provision Tier 0 isolated context + cross-app user namespace
                return PlatformTenantContext(
                    tenant_id=tenant_id,
                    app_name=app_name,
                    user_id=user_id,
                    app_private_namespace=app_private_ns,
                    write_namespace=app_private_ns,
                    read_namespaces=[
                        app_private_ns,
                        user_private_ns,
                        f"global:{tenant_id}:core",
                    ],
                    tbox=CompiledTBox(),
                )
            merged_read_ns = list(
                dict.fromkeys([*list(row["read_namespaces"]), user_private_ns])
            )
            return PlatformTenantContext(
                tenant_id=tenant_id,
                app_name=app_name,
                user_id=user_id,
                app_private_namespace=app_private_ns,
                write_namespace=row["write_namespace"],
                read_namespaces=merged_read_ns,
                tbox=CompiledTBox.model_validate_json(row["ontology_schema"]),
                max_rpm=row["max_rpm"],
                max_active_vertices=row["max_active_vertices"],
            )

    @staticmethod
    def discover_migrations(
        migrations_dir: Any = None,
    ) -> list[tuple[str, str, str]]:
        """
        Discovers ordered `(version, filename, sql_text)` migrations from either an explicit
        filesystem `migrations_dir` or bundled `agentic_memory_sdk.sql.migrations`.
        """
        from importlib import resources as _pkg_resources
        from pathlib import Path
        import re

        entries: list[tuple[str, str, str]] = []
        if migrations_dir is not None:
            mdir = Path(migrations_dir)
            if not mdir.is_dir():
                raise FileNotFoundError(f"Migrations directory does not exist: {mdir}")
            for fp in sorted(mdir.glob("*.sql")):
                m = re.match(r"^(\d+)[_-]", fp.name)
                if m:
                    entries.append((m.group(1), fp.name, fp.read_text(encoding="utf-8")))
        else:
            try:
                mig_pkg = _pkg_resources.files("agentic_memory_sdk.sql.migrations")
                for item in sorted(mig_pkg.iterdir(), key=lambda x: x.name):
                    if item.is_file() and item.name.endswith(".sql"):
                        m = re.match(r"^(\d+)[_-]", item.name)
                        if m:
                            entries.append(
                                (m.group(1), item.name, item.read_text(encoding="utf-8"))
                            )
            except (FileNotFoundError, ModuleNotFoundError, TypeError, OSError):
                entries = []

            if not entries:
                repo_mig = Path(__file__).resolve().parents[1] / "sql" / "migrations"
                if repo_mig.is_dir():
                    for fp in sorted(repo_mig.glob("*.sql")):
                        m = re.match(r"^(\d+)[_-]", fp.name)
                        if m:
                            entries.append(
                                (m.group(1), fp.name, fp.read_text(encoding="utf-8"))
                            )

        if not entries:
            raise FileNotFoundError(
                "Could not locate numbered PostgreSQL migrations in "
                "'agentic_memory_sdk.sql.migrations'."
            )
        entries.sort(key=lambda t: (int(t[0]), t[1]))
        seen_versions: dict[str, str] = {}
        for ver, fname, _sql in entries:
            if ver in seen_versions:
                raise ValueError(
                    f"Duplicate PostgreSQL migration version '{ver}': "
                    f"'{seen_versions[ver]}' and '{fname}'."
                )
            seen_versions[ver] = fname
        return entries

    @staticmethod
    def _render_migration_sql(raw_sql: str, embedding_dim: int) -> str:
        dim = int(embedding_dim)
        if dim <= 0:
            raise ValueError(f"embedding_dim must be > 0, got {embedding_dim}")
        if dim == 1536:
            return raw_sql
        return re.sub(r"\bvector\(1536\)", f"vector({dim})", raw_sql, flags=re.IGNORECASE)

    async def run_migrations(
        self,
        *,
        embedding_dim: int = 1536,
        default_tenant: str = "t1",
        migrations_dir: Any = None,
    ) -> list[dict[str, Any]]:
        """
        Applies numbered SQL migrations with SHA-256 checksum verification tracked in
        `platform_schema_migrations`, serialized across concurrent pods via
        `pg_advisory_lock`. Fails loudly (`RuntimeError`) if any previously
        applied migration's checksum has been modified.
        """
        import hashlib

        migrations = self.discover_migrations(migrations_dir=migrations_dir)
        pool = await self._get_pool()
        report: list[dict[str, Any]] = []
        advisory_lock_id = 8492017731

        async with pool.acquire() as conn:
            await conn.execute("SELECT pg_advisory_lock($1)", advisory_lock_id)
            try:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS platform_schema_migrations (
                        version         TEXT PRIMARY KEY,
                        filename        TEXT NOT NULL,
                        checksum_sha256 TEXT NOT NULL,
                        embedding_dim   INTEGER NOT NULL DEFAULT 1536,
                        applied_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                applied_rows = await conn.fetch(
                    "SELECT version, filename, checksum_sha256 FROM platform_schema_migrations ORDER BY version"
                )
                applied_by_ver = {str(r["version"]): dict(r) for r in applied_rows}

                for version, filename, raw_sql in migrations:
                    rendered_sql = self._render_migration_sql(raw_sql, embedding_dim)
                    checksum = hashlib.sha256(rendered_sql.encode("utf-8")).hexdigest()
                    existing = applied_by_ver.get(version)
                    if existing is not None:
                        if str(existing["checksum_sha256"]) != checksum:
                            raise RuntimeError(
                                f"PostgreSQL migration checksum mismatch for version '{version}' ({filename}): "
                                f"database recorded {existing['checksum_sha256']}, disk has {checksum}."
                            )
                        report.append(
                            {
                                "version": version,
                                "filename": filename,
                                "checksum_sha256": checksum,
                                "status": "already_applied",
                            }
                        )
                        continue

                    async with conn.transaction():
                        await conn.execute("SELECT set_config('app.tenant_id', '*', true)")
                        await conn.execute("SELECT set_config('app.maintenance_sweep', 'true', true)")
                        await conn.execute(rendered_sql)
                        await conn.execute(
                            """
                            INSERT INTO platform_schema_migrations
                                (version, filename, checksum_sha256, embedding_dim, applied_at)
                            VALUES ($1, $2, $3, $4, NOW())
                            """,
                            version,
                            filename,
                            checksum,
                            int(embedding_dim),
                        )
                    report.append(
                        {
                            "version": version,
                            "filename": filename,
                            "checksum_sha256": checksum,
                            "status": "applied",
                        }
                    )

                await conn.execute(
                    """
                    DO $$
                    BEGIN
                        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'platform_app_user') THEN
                            REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON platform_schema_migrations FROM platform_app_user;
                        END IF;
                    END
                    $$;
                    """
                )

                if default_tenant != "t1":
                    await conn.execute(
                        "SELECT provision_tenant_memory_partitions($1)", default_tenant
                    )
                self._act_r_cols_available = None
                self._outbox_lease_cols_available = None
            finally:
                try:
                    await conn.execute("SELECT pg_advisory_unlock($1)", advisory_lock_id)
                except Exception:
                    pass
        return report

    async def get_migration_status(
        self,
        *,
        embedding_dim: int = 1536,
        migrations_dir: Any = None,
    ) -> list[dict[str, Any]]:
        """
        Inspects applied vs. pending numbered SQL migrations and verifies SHA-256 integrity.
        """
        import hashlib

        migrations = self.discover_migrations(migrations_dir=migrations_dir)
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            exists = await conn.fetchval(
                "SELECT to_regclass('platform_schema_migrations') IS NOT NULL"
            )
            applied_by_ver: dict[str, dict[str, Any]] = {}
            if exists:
                rows = await conn.fetch(
                    "SELECT version, filename, checksum_sha256, applied_at FROM platform_schema_migrations"
                )
                applied_by_ver = {str(r["version"]): dict(r) for r in rows}

        status_list: list[dict[str, Any]] = []
        for version, filename, raw_sql in migrations:
            rendered_sql = self._render_migration_sql(raw_sql, embedding_dim)
            checksum = hashlib.sha256(rendered_sql.encode("utf-8")).hexdigest()
            rec = applied_by_ver.get(version)
            if rec is None:
                st = "pending"
            elif str(rec["checksum_sha256"]) == checksum:
                st = "applied"
            else:
                st = "checksum_mismatch"
            status_list.append(
                {
                    "version": version,
                    "filename": filename,
                    "checksum_sha256": checksum,
                    "status": st,
                    "applied_at": str(rec["applied_at"]) if rec else None,
                }
            )
        return status_list

    async def init_schema(
        self, embedding_dim: int = 1536, default_tenant: str = "t1"
    ) -> None:
        """
        Programmatically initializes and migrates the PostgreSQL + pgvector RLS schema,
        partitions, HNSW vector indexes, and non-superuser role via tracked migrations.
        """
        await self.run_migrations(
            embedding_dim=embedding_dim, default_tenant=default_tenant
        )

    async def resolve_existing_vertex_id(
        self,
        ctx: PlatformTenantContext,
        entity_class: str,
        canonical_name: str,
        embedding: list[float],
        similarity_threshold: float = 0.91,
    ) -> str | None:
        async with self._rls_tx(ctx) as conn:
            rows = await conn.fetch(
                """
                SELECT neptune_vertex_id,
                       canonical_name,
                       1 - (embedding <=> $1::vector) AS sim
                FROM graph_seed_index
                WHERE tenant_id = $5
                  AND namespace = ANY($6::text[])
                  AND entity_class = $2
                  AND (
                      LOWER(canonical_name) = LOWER($3)
                      OR (1 - (embedding <=> $1::vector)) >= $4
                  )
                ORDER BY sim DESC
                LIMIT 5
                """,
                str(embedding),
                entity_class,
                canonical_name,
                similarity_threshold,
                ctx.tenant_id,
                ctx.read_namespaces,
            )
            for row in rows:
                if EntityResolutionGuard.can_merge(
                    row["canonical_name"],
                    canonical_name,
                    float(row["sim"]),
                    similarity_threshold,
                ):
                    return row["neptune_vertex_id"]
            return None

    async def _ensure_revisions_table(self) -> None:
        if self._revisions_table_checked:
            return
        async with self._ddl_lock:
            if self._revisions_table_checked:
                return
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                exists = await conn.fetchval(
                    "SELECT to_regclass('memory_revisions') IS NOT NULL"
                )
                if not exists:
                    try:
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
                            ALTER TABLE memory_revisions ENABLE ROW LEVEL SECURITY;
                            ALTER TABLE memory_revisions FORCE ROW LEVEL SECURITY;
                            DROP POLICY IF EXISTS memory_revisions_tenant_policy ON memory_revisions;
                            CREATE POLICY memory_revisions_tenant_policy ON memory_revisions
                                USING (tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*')
                                WITH CHECK (tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*');
                            """
                        )
                    except Exception as exc:
                        if is_pg_privilege_or_readonly_error(exc):
                            raise RuntimeError(
                                "PostgreSQL table 'memory_revisions' does not exist and the current "
                                "database role lacks DDL privileges. Run 'adk-memory migrate-db' first."
                            ) from exc
                        raise
            self._revisions_table_checked = True

    async def commit_episodes_and_outbox(
        self,
        ctx: PlatformTenantContext,
        episodes: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
    ) -> None:
        await self.commit_ingestion_batch(
            ctx,
            episodes=episodes,
            vertex_upserts=vertex_upserts,
            outbox_op=outbox_op,
        )

    async def commit_ingestion_batch(
        self,
        ctx: PlatformTenantContext,
        *,
        episodes: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
        cue_anchors: Sequence[HarmonicCueAnchorRecord] = (),
        reconciliation_patches: Sequence[dict[str, Any]] = (),
        revisions: Sequence[Any] = (),
    ) -> None:
        """
        Atomically commits reconciliation patches, cue unlinks, new episodes, seed vertices,
        cue anchors, memory revision audit records, and the graph outbox inside a single
        RLS-scoped PostgreSQL ACID transaction (`conn.transaction()`).
        """
        # Auto-provision tenant partitions & auxiliary tables before opening the ACID write tx
        await self._ensure_tenant_partitions(ctx.tenant_id)
        if cue_anchors or any(p.get("unlink_cues") for p in reconciliation_patches):
            await self._ensure_cue_table()
        if revisions:
            await self._ensure_revisions_table()

        async with self._rls_tx(ctx) as conn:
            # 1. Apply reconciliation target metadata patches & cue unlinks atomically
            unlink_ids: set[str] = set()
            for patch in reconciliation_patches:
                target_id = str(patch["episode_id"])
                meta_patch: dict[str, Any] = {"reconciled_status": str(patch["status"])}
                if patch.get("expires_at"):
                    meta_patch["expires_at"] = str(patch["expires_at"])
                await conn.execute(
                    """
                    UPDATE episodic_memories
                    SET custom_metadata = COALESCE(custom_metadata, '{}'::jsonb) || $5::jsonb
                    WHERE tenant_id = $1
                      AND app_name = $2
                      AND user_id = $3
                      AND episode_id = $4::uuid
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    target_id,
                    json.dumps(meta_patch),
                )
                if patch.get("unlink_cues"):
                    unlink_ids.add(target_id)

            if unlink_ids:
                cue_rows = await conn.fetch(
                    """
                    SELECT cue_id, linked_episode_ids
                    FROM harmonic_cue_anchors
                    WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                )
                for cr in cue_rows:
                    raw_ids = cr["linked_episode_ids"]
                    eids = json.loads(raw_ids) if isinstance(raw_ids, str) else list(raw_ids or [])
                    kept = [eid for eid in eids if eid not in unlink_ids]
                    if len(kept) == len(eids):
                        continue
                    if kept:
                        await conn.execute(
                            """
                            UPDATE harmonic_cue_anchors
                            SET linked_episode_ids = $5::jsonb, updated_at = NOW()
                            WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND cue_id = $4
                            """,
                            ctx.tenant_id,
                            ctx.app_name,
                            ctx.user_id,
                            cr["cue_id"],
                            json.dumps(kept),
                        )
                    else:
                        await conn.execute(
                            """
                            DELETE FROM harmonic_cue_anchors
                            WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND cue_id = $4
                            """,
                            ctx.tenant_id,
                            ctx.app_name,
                            ctx.user_id,
                            cr["cue_id"],
                        )

            # 2. Insert new episodic records
            has_act_r_cols = await self._has_act_r_columns(conn)
            for ep in episodes:
                persisted_meta = dict(ep.metadata or {})
                if ep.primary_abstraction:
                    persisted_meta["primary_abstraction"] = ep.primary_abstraction
                if ep.cue_anchors:
                    persisted_meta["cue_anchors"] = list(ep.cue_anchors)
                if ep.expires_at:
                    persisted_meta["expires_at"] = ep.expires_at
                persisted_meta["access_count"] = max(1, int(ep.access_count or 1))
                persisted_meta["importance_score"] = round(
                    min(1.0, max(0.0, float(ep.importance_score))), 4
                )
                if ep.last_accessed_at:
                    persisted_meta["last_accessed_at"] = ep.last_accessed_at
                ep_created_dt = (
                    ep.created_at
                    if ep.created_at.tzinfo is not None
                    else ep.created_at.replace(tzinfo=timezone.utc)
                )
                if has_act_r_cols:
                    last_acc_dt: datetime | None = None
                    if ep.last_accessed_at:
                        raw_la = ep.last_accessed_at.strip()
                        if raw_la.endswith("Z"):
                            raw_la = raw_la[:-1] + "+00:00"
                        try:
                            parsed_la = datetime.fromisoformat(raw_la)
                            last_acc_dt = (
                                parsed_la
                                if parsed_la.tzinfo is not None
                                else parsed_la.replace(tzinfo=timezone.utc)
                            )
                        except ValueError:
                            last_acc_dt = None
                    await conn.execute(
                        """
                        INSERT INTO episodic_memories
                            (episode_id, tenant_id, app_name, user_id, session_id, namespace, author,
                             content_text, embedding, created_at, custom_metadata,
                             access_count, last_accessed_at, importance_score)
                        VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, $9::vector, $10, $11::jsonb, $12, $13, $14)
                        ON CONFLICT (tenant_id, episode_id) DO NOTHING
                        """,
                        ep.episode_id,
                        ep.tenant_id,
                        ep.app_name,
                        ep.user_id,
                        ep.session_id,
                        ep.namespace,
                        ep.author,
                        ep.content_text,
                        str(ep.embedding),
                        ep_created_dt,
                        json.dumps(persisted_meta),
                        int(persisted_meta["access_count"]),
                        last_acc_dt,
                        float(persisted_meta["importance_score"]),
                    )
                else:
                    await conn.execute(
                        """
                        INSERT INTO episodic_memories
                            (episode_id, tenant_id, app_name, user_id, session_id, namespace, author,
                             content_text, embedding, created_at, custom_metadata)
                        VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, $9::vector, $10, $11::jsonb)
                        ON CONFLICT (tenant_id, episode_id) DO NOTHING
                        """,
                        ep.episode_id,
                        ep.tenant_id,
                        ep.app_name,
                        ep.user_id,
                        ep.session_id,
                        ep.namespace,
                        ep.author,
                        ep.content_text,
                        str(ep.embedding),
                        ep_created_dt,
                        json.dumps(persisted_meta),
                    )

            # 3. Upsert ontology seed index vertices
            for v in vertex_upserts:
                await conn.execute(
                    "SELECT set_config('app.write_namespace', $1, true)", v.namespace
                )
                await conn.execute(
                    """
                    INSERT INTO graph_seed_index
                        (neptune_vertex_id, tenant_id, namespace, entity_class, upper_class, canonical_name, summary_text, embedding)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector)
                    ON CONFLICT (tenant_id, neptune_vertex_id) DO UPDATE
                    SET summary_text = EXCLUDED.summary_text,
                        embedding = EXCLUDED.embedding,
                        updated_at = NOW()
                    """,
                    v.vertex_id,
                    v.tenant_id,
                    v.namespace,
                    v.entity_class,
                    v.upper_class,
                    v.canonical_name,
                    v.summary,
                    str(v.embedding),
                )

            # 4. Upsert cue anchors in the same transaction
            for cue in cue_anchors:
                row = await conn.fetchrow(
                    """
                    SELECT linked_episode_ids FROM harmonic_cue_anchors
                    WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND cue_id = $4
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    cue.cue_id,
                )
                existing_ids: list[str] = []
                if row and row["linked_episode_ids"]:
                    raw_ids = row["linked_episode_ids"]
                    existing_ids = (
                        json.loads(raw_ids) if isinstance(raw_ids, str) else list(raw_ids)
                    )
                merged_ids = list(dict.fromkeys([*existing_ids, *cue.linked_episode_ids]))
                await conn.execute(
                    """
                    INSERT INTO harmonic_cue_anchors
                        (tenant_id, app_name, user_id, cue_id, namespace, cue_text, embedding, linked_episode_ids, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7::vector, $8::jsonb, NOW())
                    ON CONFLICT (tenant_id, app_name, user_id, cue_id) DO UPDATE
                    SET embedding = EXCLUDED.embedding,
                        linked_episode_ids = EXCLUDED.linked_episode_ids,
                        updated_at = NOW()
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    cue.cue_id,
                    cue.namespace,
                    cue.cue_text,
                    str(cue.embedding),
                    json.dumps(merged_ids),
                )

            # 5. Persist immutable memory revision audit records in the same transaction
            for rev in revisions:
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

            # 6. Enqueue graph transactional outbox payload
            if outbox_op is not None:
                await conn.execute(
                    """
                    INSERT INTO graph_transactional_outbox
                        (outbox_id, tenant_id, operation_type, payload, status, attempts)
                    VALUES ($1::uuid, $2, $3, $4::jsonb, 'PENDING', 0)
                    """,
                    outbox_op.outbox_id,
                    outbox_op.tenant_id,
                    outbox_op.operation_type,
                    json.dumps(outbox_op.payload),
                )

    async def hybrid_seed_search(
        self,
        ctx: PlatformTenantContext,
        query_text: str,
        query_embedding: list[float],
        limit: int = 8,
    ) -> list[GraphVertexUpsert]:
        async with self._rls_tx(ctx) as conn:
            rows = await conn.fetch(
                """
                WITH vector_search AS (
                    SELECT neptune_vertex_id, namespace, entity_class, upper_class, canonical_name, summary_text,
                           ROW_NUMBER() OVER (ORDER BY embedding <=> $1::vector) AS v_rank
                    FROM graph_seed_index
                    WHERE tenant_id = $4 AND namespace = ANY($5::text[])
                    LIMIT 25
                ),
                fts_search AS (
                    SELECT neptune_vertex_id, namespace, entity_class, upper_class, canonical_name, summary_text,
                           ROW_NUMBER() OVER (
                               ORDER BY ts_rank_cd(summary_tsv, websearch_to_tsquery('english', $2)) DESC
                           ) AS f_rank
                    FROM graph_seed_index
                    WHERE tenant_id = $4
                      AND namespace = ANY($5::text[])
                      AND summary_tsv @@ websearch_to_tsquery('english', $2)
                    LIMIT 25
                )
                SELECT COALESCE(v.neptune_vertex_id, f.neptune_vertex_id) AS vertex_id,
                       COALESCE(v.namespace, f.namespace) AS namespace,
                       COALESCE(v.entity_class, f.entity_class) AS entity_class,
                       COALESCE(v.upper_class, f.upper_class) AS upper_class,
                       COALESCE(v.canonical_name, f.canonical_name) AS canonical_name,
                       COALESCE(v.summary_text, f.summary_text) AS summary_text,
                       COALESCE(1.0 / (60 + v.v_rank), 0.0) + COALESCE(1.0 / (60 + f.f_rank), 0.0) AS rrf_score
                FROM vector_search v
                FULL OUTER JOIN fts_search f ON v.neptune_vertex_id = f.neptune_vertex_id
                ORDER BY rrf_score DESC
                LIMIT $3
                """,
                str(query_embedding),
                query_text,
                limit,
                ctx.tenant_id,
                ctx.read_namespaces,
            )
            seeds = [
                GraphVertexUpsert(
                    vertex_id=r["vertex_id"],
                    tenant_id=ctx.tenant_id,
                    namespace=r["namespace"],
                    entity_class=r["entity_class"],
                    upper_class=r["upper_class"],
                    canonical_name=r["canonical_name"],
                    summary=r["summary_text"],
                    embedding=[],
                )
                for r in rows
            ]
            seen_ids = {s.vertex_id for s in seeds}
            user_ns = f"user:{ctx.tenant_id}:{ctx.user_id}"
            if user_ns in ctx.read_namespaces:
                user_rows = await conn.fetch(
                    """
                    SELECT neptune_vertex_id AS vertex_id, namespace, entity_class,
                           upper_class, canonical_name, summary_text
                    FROM graph_seed_index
                    WHERE tenant_id = $1 AND namespace = $2
                    LIMIT 5
                    """,
                    ctx.tenant_id,
                    user_ns,
                )
                for ur in user_rows:
                    if ur["vertex_id"] not in seen_ids:
                        seeds.append(
                            GraphVertexUpsert(
                                vertex_id=ur["vertex_id"],
                                tenant_id=ctx.tenant_id,
                                namespace=ur["namespace"],
                                entity_class=ur["entity_class"],
                                upper_class=ur["upper_class"],
                                canonical_name=ur["canonical_name"],
                                summary=ur["summary_text"],
                                embedding=[],
                            )
                        )
                        seen_ids.add(ur["vertex_id"])
            return seeds

    @staticmethod
    def _hydrate_episode_row(ctx: PlatformTenantContext, r: dict) -> EpisodicRecord:
        raw_meta = r.get("custom_metadata")
        if isinstance(raw_meta, str):
            meta = json.loads(raw_meta)
        elif isinstance(raw_meta, dict):
            meta = dict(raw_meta)
        else:
            meta = {}
        raw_acc = r.get("access_count")
        meta_acc = meta.get("access_count")
        if raw_acc is not None:
            acc_cnt = max(1, int(raw_acc))
        elif isinstance(meta_acc, (int, float)):
            acc_cnt = max(1, int(meta_acc))
        else:
            acc_cnt = 1

        raw_last = r.get("last_accessed_at")
        if isinstance(raw_last, datetime):
            last_iso: str | None = raw_last.isoformat()
        elif raw_last is not None:
            last_iso = str(raw_last)
        elif meta.get("last_accessed_at"):
            last_iso = str(meta["last_accessed_at"])
        else:
            last_iso = None

        raw_imp = r.get("importance_score")
        meta_imp = meta.get("importance_score")
        if raw_imp is not None:
            imp_val = min(1.0, max(0.0, float(raw_imp)))
        elif isinstance(meta_imp, (int, float)) and not isinstance(meta_imp, bool):
            imp_val = min(1.0, max(0.0, float(meta_imp)))
        else:
            imp_val = 0.5

        meta.setdefault("access_count", acc_cnt)
        meta.setdefault("importance_score", imp_val)
        if last_iso:
            meta.setdefault("last_accessed_at", last_iso)

        return EpisodicRecord(
            episode_id=r["episode_id"],
            tenant_id=ctx.tenant_id,
            app_name=ctx.app_name,
            user_id=ctx.user_id,
            session_id=r["session_id"],
            namespace=r["namespace"],
            author=r["author"],
            content_text=r["content_text"],
            primary_abstraction=str(meta.get("primary_abstraction", "") or ""),
            cue_anchors=list(meta.get("cue_anchors") or []),
            score=max(0.0, float(r.get("sim", 0.0) or 0.0)),
            embedding=[],
            created_at=r["created_at"],
            expires_at=meta.get("expires_at"),
            access_count=acc_cnt,
            last_accessed_at=last_iso,
            importance_score=imp_val,
            metadata=meta,
        )

    async def _ensure_cue_table(self) -> None:
        if self._cue_table_checked:
            return
        async with self._ddl_lock:
            if self._cue_table_checked:
                return
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                exists = await conn.fetchval(
                    "SELECT to_regclass('harmonic_cue_anchors') IS NOT NULL"
                )
                if not exists:
                    try:
                        await conn.execute(
                            """
                            CREATE TABLE IF NOT EXISTS harmonic_cue_anchors (
                                tenant_id          TEXT NOT NULL,
                                app_name           TEXT NOT NULL,
                                user_id            TEXT NOT NULL,
                                cue_id             TEXT NOT NULL,
                                namespace          TEXT NOT NULL,
                                cue_text           TEXT NOT NULL,
                                embedding          vector,
                                linked_episode_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                                updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                                PRIMARY KEY (tenant_id, app_name, user_id, cue_id)
                            );
                            ALTER TABLE harmonic_cue_anchors ENABLE ROW LEVEL SECURITY;
                            ALTER TABLE harmonic_cue_anchors FORCE ROW LEVEL SECURITY;
                            DROP POLICY IF EXISTS harmonic_cues_isolation_policy ON harmonic_cue_anchors;
                            CREATE POLICY harmonic_cues_isolation_policy ON harmonic_cue_anchors
                                USING (
                                    tenant_id = current_setting('app.tenant_id', true)
                                    AND user_id = current_setting('app.user_id', true)
                                    AND (
                                        app_name = current_setting('app.app_name', true)
                                        OR current_setting('app.maintenance_sweep', true) = 'true'
                                    )
                                )
                                WITH CHECK (
                                    tenant_id = current_setting('app.tenant_id', true)
                                    AND app_name = current_setting('app.app_name', true)
                                    AND user_id = current_setting('app.user_id', true)
                                );
                            """
                        )
                    except Exception as exc:
                        if is_pg_privilege_or_readonly_error(exc):
                            raise RuntimeError(
                                "PostgreSQL table 'harmonic_cue_anchors' does not exist and the current "
                                "database role lacks DDL privileges. Run 'adk-memory migrate-db' first."
                            ) from exc
                        raise
            self._cue_table_checked = True

    async def search_episodes(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 4,
    ) -> list[EpisodicRecord]:
        async with self._rls_tx(ctx) as conn:
            has_act_r = await self._has_act_r_columns(conn)
            extra_cols = ", access_count, last_accessed_at, importance_score" if has_act_r else ""
            arch_clause = (
                "AND archived_at IS NULL AND COALESCE(custom_metadata->>'reconciled_status', '') != 'ARCHIVED_ACT_R'"
                if has_act_r
                else "AND COALESCE(custom_metadata->>'reconciled_status', '') != 'ARCHIVED_ACT_R'"
            )
            rows = await conn.fetch(
                f"""
                SELECT episode_id::text, session_id, namespace, author, content_text,
                       created_at, custom_metadata{extra_cols},
                       1 - (embedding <=> $1::vector) AS sim
                FROM episodic_memories
                WHERE tenant_id = $3 AND app_name = $4 AND user_id = $5
                  {arch_clause}
                ORDER BY embedding <=> $1::vector
                LIMIT $2
                """,
                str(query_embedding),
                limit,
                ctx.tenant_id,
                ctx.app_name,
                ctx.user_id,
            )
            return [self._hydrate_episode_row(ctx, dict(r)) for r in rows]

    async def upsert_cue_anchors(
        self, ctx: PlatformTenantContext, cues: Sequence[HarmonicCueAnchorRecord]
    ) -> None:
        if not cues:
            return
        await self._ensure_cue_table()
        async with self._rls_tx(ctx) as conn:
            for cue in cues:
                row = await conn.fetchrow(
                    """
                    SELECT linked_episode_ids FROM harmonic_cue_anchors
                    WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND cue_id = $4
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    cue.cue_id,
                )
                existing_ids: list[str] = []
                if row and row["linked_episode_ids"]:
                    raw_ids = row["linked_episode_ids"]
                    existing_ids = (
                        json.loads(raw_ids) if isinstance(raw_ids, str) else list(raw_ids)
                    )
                merged_ids = list(dict.fromkeys([*existing_ids, *cue.linked_episode_ids]))
                await conn.execute(
                    """
                    INSERT INTO harmonic_cue_anchors
                        (tenant_id, app_name, user_id, cue_id, namespace, cue_text, embedding, linked_episode_ids, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7::vector, $8::jsonb, NOW())
                    ON CONFLICT (tenant_id, app_name, user_id, cue_id) DO UPDATE
                    SET embedding = EXCLUDED.embedding,
                        linked_episode_ids = EXCLUDED.linked_episode_ids,
                        updated_at = NOW()
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    cue.cue_id,
                    cue.namespace,
                    cue.cue_text,
                    str(cue.embedding),
                    json.dumps(merged_ids),
                )

    async def search_cue_anchors(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 8,
        min_similarity: float = 0.0,
    ) -> list[tuple[HarmonicCueAnchorRecord, float]]:
        await self._ensure_cue_table()
        async with self._rls_tx(ctx) as conn:
            rows = await conn.fetch(
                """
                SELECT cue_id, namespace, cue_text, linked_episode_ids, updated_at::text AS updated_at,
                       1 - (embedding <=> $1::vector) AS sim
                FROM harmonic_cue_anchors
                WHERE tenant_id = $2 AND app_name = $3 AND user_id = $4
                  AND (1 - (embedding <=> $1::vector)) >= $5
                ORDER BY embedding <=> $1::vector
                LIMIT $6
                """,
                str(query_embedding),
                ctx.tenant_id,
                ctx.app_name,
                ctx.user_id,
                min_similarity,
                limit,
            )
            out: list[tuple[HarmonicCueAnchorRecord, float]] = []
            for r in rows:
                raw_ids = r["linked_episode_ids"]
                eids = json.loads(raw_ids) if isinstance(raw_ids, str) else list(raw_ids or [])
                rec = HarmonicCueAnchorRecord(
                    cue_id=r["cue_id"],
                    tenant_id=ctx.tenant_id,
                    app_name=ctx.app_name,
                    user_id=ctx.user_id,
                    namespace=r["namespace"],
                    cue_text=r["cue_text"],
                    linked_episode_ids=eids,
                    updated_at=r["updated_at"],
                )
                out.append((rec, float(r["sim"])))
            return out

    async def get_cue_anchors_by_texts(
        self, ctx: PlatformTenantContext, cue_texts: Sequence[str]
    ) -> list[HarmonicCueAnchorRecord]:
        if not cue_texts:
            return []
        await self._ensure_cue_table()
        cids = list(
            dict.fromkeys(
                HarmonicCueAnchorRecord.deterministic_id(
                    ctx.tenant_id, ctx.app_name, ctx.user_id, ct
                )
                for ct in cue_texts
            )
        )
        async with self._rls_tx(ctx) as conn:
            rows = await conn.fetch(
                """
                SELECT cue_id, namespace, cue_text, linked_episode_ids, updated_at::text AS updated_at
                FROM harmonic_cue_anchors
                WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND cue_id = ANY($4::text[])
                """,
                ctx.tenant_id,
                ctx.app_name,
                ctx.user_id,
                cids,
            )
            return [
                HarmonicCueAnchorRecord(
                    cue_id=r["cue_id"],
                    tenant_id=ctx.tenant_id,
                    app_name=ctx.app_name,
                    user_id=ctx.user_id,
                    namespace=r["namespace"],
                    cue_text=r["cue_text"],
                    linked_episode_ids=(
                        json.loads(r["linked_episode_ids"])
                        if isinstance(r["linked_episode_ids"], str)
                        else list(r["linked_episode_ids"] or [])
                    ),
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]

    async def get_episodes_by_ids(
        self, ctx: PlatformTenantContext, episode_ids: Sequence[str]
    ) -> list[EpisodicRecord]:
        valid_uuids: list[str] = []
        for eid in episode_ids:
            if not eid:
                continue
            try:
                uuid.UUID(str(eid))
                valid_uuids.append(str(eid))
            except ValueError:
                continue
        if not valid_uuids:
            return []
        async with self._rls_tx(ctx) as conn:
            has_act_r = await self._has_act_r_columns(conn)
            extra_cols = ", access_count, last_accessed_at, importance_score" if has_act_r else ""
            rows = await conn.fetch(
                f"""
                SELECT episode_id::text, session_id, namespace, author, content_text,
                       created_at, custom_metadata{extra_cols}
                FROM episodic_memories
                WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                  AND episode_id = ANY($4::uuid[])
                """,
                ctx.tenant_id,
                ctx.app_name,
                ctx.user_id,
                valid_uuids,
            )
            by_id = {r["episode_id"]: self._hydrate_episode_row(ctx, dict(r)) for r in rows}
            return [by_id[eid] for eid in episode_ids if eid in by_id]

    async def hybrid_lexical_episodes(
        self, ctx: PlatformTenantContext, query_text: str, limit: int = 8
    ) -> list[EpisodicRecord]:
        if not query_text.strip():
            return []
        from collections import Counter
        import math
        import re
        from ..harmonic import HarmonicDistiller

        terms = [
            t
            for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]*", query_text)
            if len(t) >= 2 and t.lower() not in HarmonicDistiller._STOPWORDS
        ]
        if not terms:
            return []
        or_tsquery = " OR ".join(terms[:16])
        pool_limit = max(limit * 6, 96)
        async with self._rls_tx(ctx) as conn:
            has_act_r = await self._has_act_r_columns(conn)
            extra_cols = ", m.access_count, m.last_accessed_at, m.importance_score" if has_act_r else ""
            arch_clause = (
                "AND m.archived_at IS NULL AND COALESCE(m.custom_metadata->>'reconciled_status', '') != 'ARCHIVED_ACT_R'"
                if has_act_r
                else "AND COALESCE(m.custom_metadata->>'reconciled_status', '') != 'ARCHIVED_ACT_R'"
            )
            rows = await conn.fetch(
                f"""
                WITH corpus_stats AS (
                    SELECT COUNT(*)::int AS n_docs
                    FROM episodic_memories m
                    WHERE m.tenant_id = $2 AND m.app_name = $3 AND m.user_id = $4
                      {arch_clause}
                )
                SELECT m.episode_id::text, m.session_id, m.namespace, m.author, m.content_text,
                       m.created_at, m.custom_metadata{extra_cols},
                       ts_rank_cd(
                           to_tsvector(
                               'english',
                               COALESCE(m.author, '') || ' ' ||
                               COALESCE(m.custom_metadata->>'primary_abstraction', '') || ' ' ||
                               COALESCE(m.custom_metadata->>'cue_anchors', '') || ' ' ||
                               m.content_text
                           ),
                           websearch_to_tsquery('english', $1)
                       ) AS sim,
                       cs.n_docs
                FROM episodic_memories m
                CROSS JOIN corpus_stats cs
                WHERE m.tenant_id = $2 AND m.app_name = $3 AND m.user_id = $4
                  {arch_clause}
                  AND to_tsvector(
                          'english',
                          COALESCE(m.author, '') || ' ' ||
                          COALESCE(m.custom_metadata->>'primary_abstraction', '') || ' ' ||
                          COALESCE(m.custom_metadata->>'cue_anchors', '') || ' ' ||
                          m.content_text
                      ) @@ websearch_to_tsquery('english', $1)
                ORDER BY sim DESC
                LIMIT $5
                """,
                or_tsquery,
                ctx.tenant_id,
                ctx.app_name,
                ctx.user_id,
                pool_limit,
            )
            if not rows:
                return []
            candidates = [self._hydrate_episode_row(ctx, dict(r)) for r in rows]
            n_docs = max(int(rows[0]["n_docs"] or len(candidates)), len(candidates))

        # Re-rank SQL FTS candidate pool with Okapi BM25 IDF so rare entities/dates
        # outrank high-frequency dialogue speaker names.
        q_unique = {t.lower() for t in terms}
        corpus: list[tuple[EpisodicRecord, Counter[str], int]] = []
        df: Counter[str] = Counter()
        for e in candidates:
            hay = " ".join([e.author, e.primary_abstraction, " ".join(e.cue_anchors), e.content_text]).lower()
            toks = [
                w
                for w in re.findall(r"[a-z0-9_-]{2,}", hay)
                if w not in HarmonicDistiller._STOPWORDS
            ]
            if not toks:
                continue
            tf = Counter(toks)
            for qt in q_unique:
                if qt in tf:
                    df[qt] += 1
            corpus.append((e, tf, len(toks)))
        if not corpus:
            return candidates[:limit]
        avg_dl = sum(dl for _, _, dl in corpus) / max(1, len(corpus))
        k1, b = 1.5, 0.75
        scored: list[tuple[float, EpisodicRecord]] = []
        for e, tf, dl in corpus:
            bm25 = 0.0
            for qt in q_unique:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                n_q = df.get(qt, 0)
                idf = math.log(((n_docs - n_q + 0.5) / (n_q + 0.5)) + 1.0)
                denom = f + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                bm25 += idf * ((f * (k1 + 1.0)) / denom)
            if bm25 > 0.0:
                scored.append((bm25, e.model_copy(update={"score": bm25})))
            else:
                # Matched via PostgreSQL English stemming even when exact stem differs
                scored.append((float(e.score or 0.01) * 0.1, e))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ep for _, ep in scored[:limit]]

    async def unlink_episodes_from_cues(
        self, ctx: PlatformTenantContext, episode_ids: Sequence[str]
    ) -> None:
        rm = set(episode_ids)
        if not rm:
            return
        await self._ensure_cue_table()
        async with self._rls_tx(ctx) as conn:
            rows = await conn.fetch(
                """
                SELECT cue_id, linked_episode_ids
                FROM harmonic_cue_anchors
                WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                """,
                ctx.tenant_id,
                ctx.app_name,
                ctx.user_id,
            )
            for r in rows:
                raw_ids = r["linked_episode_ids"]
                eids = json.loads(raw_ids) if isinstance(raw_ids, str) else list(raw_ids or [])
                kept = [eid for eid in eids if eid not in rm]
                if len(kept) == len(eids):
                    continue
                if kept:
                    await conn.execute(
                        """
                        UPDATE harmonic_cue_anchors
                        SET linked_episode_ids = $5::jsonb, updated_at = NOW()
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND cue_id = $4
                        """,
                        ctx.tenant_id,
                        ctx.app_name,
                        ctx.user_id,
                        r["cue_id"],
                        json.dumps(kept),
                    )
                else:
                    await conn.execute(
                        """
                        DELETE FROM harmonic_cue_anchors
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND cue_id = $4
                        """,
                        ctx.tenant_id,
                        ctx.app_name,
                        ctx.user_id,
                        r["cue_id"],
                    )

    async def _has_outbox_lease_columns(self, conn: Any) -> bool:
        if self._outbox_lease_cols_available is not None:
            return self._outbox_lease_cols_available
        self._outbox_lease_cols_available = bool(
            await conn.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'graph_transactional_outbox'
                      AND column_name = 'locked_until'
                )
                """
            )
        )
        return self._outbox_lease_cols_available

    async def _has_act_r_columns(self, conn: Any) -> bool:
        if self._act_r_cols_available is True:
            return True
        found = bool(
            await conn.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'episodic_memories'
                      AND column_name = 'access_count'
                )
                """
            )
        )
        if found:
            self._act_r_cols_available = True
        return found

    async def fetch_pending_outbox(
        self, batch_size: int = 25, lease_sec: int = 60
    ) -> list[OutboxOperation]:
        """
        Atomically claims pending/retryable (or expired-lease) outbox rows across pods
        using `FOR UPDATE SKIP LOCKED` + `status = 'PROCESSING'` + `locked_until` + `locked_by` lease,
        preventing duplicate multi-replica execution while self-healing if a worker crashes.
        """
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', '*', true)")
                has_lease_cols = await self._has_outbox_lease_columns(conn)
                if has_lease_cols:
                    rows = await conn.fetch(
                        """
                        WITH claimed AS (
                            SELECT outbox_id
                            FROM graph_transactional_outbox
                            WHERE attempts < 5
                              AND (
                                  (status IN ('PENDING', 'RETRY') AND COALESCE(next_retry_at, created_at) <= NOW())
                                  OR (status = 'PROCESSING' AND locked_until <= NOW())
                              )
                            ORDER BY created_at ASC
                            LIMIT $1
                            FOR UPDATE SKIP LOCKED
                        )
                        UPDATE graph_transactional_outbox o
                        SET status = 'PROCESSING',
                            locked_until = NOW() + ($2::text || ' seconds')::interval,
                            locked_by = $3
                        FROM claimed c
                        WHERE o.outbox_id = c.outbox_id
                        RETURNING o.outbox_id::text, o.tenant_id, o.operation_type, o.payload, o.attempts, o.last_error
                        """,
                        batch_size,
                        str(max(5, int(lease_sec))),
                        self._worker_id,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        WITH claimed AS (
                            SELECT outbox_id
                            FROM graph_transactional_outbox
                            WHERE status IN ('PENDING', 'RETRY') AND attempts < 5
                            ORDER BY created_at ASC
                            LIMIT $1
                            FOR UPDATE SKIP LOCKED
                        )
                        UPDATE graph_transactional_outbox o
                        SET status = 'PROCESSING'
                        FROM claimed c
                        WHERE o.outbox_id = c.outbox_id
                        RETURNING o.outbox_id::text, o.tenant_id, o.operation_type, o.payload, o.attempts, o.last_error
                        """,
                        batch_size,
                    )
                return [
                    OutboxOperation(
                        outbox_id=r["outbox_id"],
                        tenant_id=r["tenant_id"],
                        operation_type=r["operation_type"],
                        payload=json.loads(r["payload"])
                        if isinstance(r["payload"], str)
                        else dict(r["payload"]),
                        status="PROCESSING",
                        attempts=int(r["attempts"]),
                        last_error=r["last_error"],
                    )
                    for r in rows
                ]

    async def peek_pending_outbox(
        self, batch_size: int = 50, tenant_id: str = "*"
    ) -> list[OutboxOperation]:
        """Read-only inspection of pending/retry/dead-letter outbox items without acquiring a lease."""
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                if tenant_id == "*":
                    rows = await conn.fetch(
                        """
                        SELECT outbox_id::text, tenant_id, operation_type, payload, status, attempts, last_error
                        FROM graph_transactional_outbox
                        WHERE status IN ('PENDING', 'RETRY', 'PROCESSING', 'DEAD_LETTER')
                        ORDER BY created_at ASC
                        LIMIT $1
                        """,
                        batch_size,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT outbox_id::text, tenant_id, operation_type, payload, status, attempts, last_error
                        FROM graph_transactional_outbox
                        WHERE tenant_id = $1
                          AND status IN ('PENDING', 'RETRY', 'PROCESSING', 'DEAD_LETTER')
                        ORDER BY created_at ASC
                        LIMIT $2
                        """,
                        tenant_id,
                        batch_size,
                    )
                return [
                    OutboxOperation(
                        outbox_id=r["outbox_id"],
                        tenant_id=r["tenant_id"],
                        operation_type=r["operation_type"],
                        payload=json.loads(r["payload"])
                        if isinstance(r["payload"], str)
                        else dict(r["payload"]),
                        status=str(r["status"]),
                        attempts=int(r["attempts"]),
                        last_error=r["last_error"],
                    )
                    for r in rows
                ]

    async def mark_outbox_processed(self, outbox_id: str) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', '*', true)")
                has_lease_cols = await self._has_outbox_lease_columns(conn)
                if has_lease_cols:
                    await conn.execute(
                        """
                        UPDATE graph_transactional_outbox
                        SET status = 'PROCESSED',
                            locked_until = NULL,
                            locked_by = NULL,
                            next_retry_at = NULL,
                            processed_at = NOW()
                        WHERE outbox_id = $1::uuid
                          AND status != 'PROCESSED'
                          AND (locked_by IS NULL OR locked_by = $2)
                        """,
                        outbox_id,
                        self._worker_id,
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE graph_transactional_outbox
                        SET status = 'PROCESSED',
                            processed_at = NOW()
                        WHERE outbox_id = $1::uuid
                          AND status != 'PROCESSED'
                        """,
                        outbox_id,
                    )

    async def mark_outbox_failed(self, outbox_id: str, error_msg: str) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', '*', true)")
                has_retry_col = await self._has_outbox_lease_columns(conn)
                if has_retry_col:
                    await conn.execute(
                        """
                        UPDATE graph_transactional_outbox
                        SET status = CASE WHEN attempts + 1 >= 5 THEN 'DEAD_LETTER' ELSE 'RETRY' END,
                            attempts = attempts + 1,
                            last_error = $2,
                            locked_until = NULL,
                            locked_by = NULL,
                            next_retry_at = CASE
                                WHEN attempts + 1 >= 5 THEN NULL
                                ELSE NOW() + (POWER(2, LEAST(attempts + 1, 6))::text || ' seconds')::interval
                            END
                        WHERE outbox_id = $1::uuid
                          AND status != 'PROCESSED'
                          AND (locked_by IS NULL OR locked_by = $3)
                        """,
                        outbox_id,
                        error_msg[:500],
                        self._worker_id,
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE graph_transactional_outbox
                        SET status = CASE WHEN attempts + 1 >= 5 THEN 'DEAD_LETTER' ELSE 'RETRY' END,
                            attempts = attempts + 1,
                            last_error = $2
                        WHERE outbox_id = $1::uuid
                          AND status != 'PROCESSED'
                        """,
                        outbox_id,
                        error_msg[:500],
                    )

    async def replay_dead_letter_outbox(
        self, tenant_id: str = "*", limit: int = 100
    ) -> int:
        """Resets DEAD_LETTER outbox rows back to PENDING (`attempts = 0`) for operator-triggered replay."""
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                has_retry_col = await self._has_outbox_lease_columns(conn)
                reset_cols = (
                    "status = 'PENDING', attempts = 0, locked_until = NULL, next_retry_at = NULL"
                    if has_retry_col
                    else "status = 'PENDING', attempts = 0"
                )
                if tenant_id == "*":
                    rows = await conn.fetch(
                        f"""
                        WITH dlq AS (
                            SELECT outbox_id FROM graph_transactional_outbox
                            WHERE status = 'DEAD_LETTER'
                            ORDER BY created_at ASC
                            LIMIT $1
                            FOR UPDATE SKIP LOCKED
                        )
                        UPDATE graph_transactional_outbox o
                        SET {reset_cols}
                        FROM dlq
                        WHERE o.outbox_id = dlq.outbox_id
                        RETURNING o.outbox_id
                        """,
                        max(1, int(limit)),
                    )
                else:
                    rows = await conn.fetch(
                        f"""
                        WITH dlq AS (
                            SELECT outbox_id FROM graph_transactional_outbox
                            WHERE tenant_id = $1 AND status = 'DEAD_LETTER'
                            ORDER BY created_at ASC
                            LIMIT $2
                            FOR UPDATE SKIP LOCKED
                        )
                        UPDATE graph_transactional_outbox o
                        SET {reset_cols}
                        FROM dlq
                        WHERE o.outbox_id = dlq.outbox_id
                        RETURNING o.outbox_id
                        """,
                        tenant_id,
                        max(1, int(limit)),
                    )
                return len(rows)

    async def purge_user_outbox(
        self,
        tenant_id: str,
        user_id: str,
        episode_ids: Sequence[str],
        *,
        app_name: str | None = None,
    ) -> int:
        """Purges pending/retry/dead-letter outbox batches belonging to a GDPR-purged user."""
        pool = await self._get_pool()
        ep_set = set(episode_ids)
        user_ns = f"user:{tenant_id}:{user_id}"
        deleted = 0
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    """
                    SELECT outbox_id::text, payload
                    FROM graph_transactional_outbox
                    WHERE tenant_id = $1 AND status <> 'PROCESSED'
                    """,
                    tenant_id,
                )
                target_ids: list[str] = []
                for r in rows:
                    pl = (
                        json.loads(r["payload"])
                        if isinstance(r["payload"], str)
                        else dict(r["payload"] or {})
                    )
                    edges = pl.get("edges") or []
                    verts = pl.get("vertices") or []
                    if app_name is not None:
                        matches_user = (
                            (pl.get("user_id") == user_id and pl.get("app_name") == app_name)
                            or any(
                                e.get("source_episode_id") in ep_set
                                or (e.get("user_id") == user_id and e.get("source_app") == app_name)
                                for e in edges
                            )
                        )
                    else:
                        matches_user = (
                            pl.get("user_id") == user_id
                            or any(
                                e.get("user_id") == user_id or e.get("source_episode_id") in ep_set
                                for e in edges
                            )
                            or any(v.get("namespace") == user_ns for v in verts)
                        )
                    if matches_user:
                        target_ids.append(str(r["outbox_id"]))
                if target_ids:
                    await conn.execute(
                        """
                        DELETE FROM graph_transactional_outbox
                        WHERE tenant_id = $1 AND outbox_id = ANY($2::uuid[])
                        """,
                        tenant_id,
                        target_ids,
                    )
                    deleted = len(target_ids)
        return deleted

    async def purge_user_data(self, ctx: PlatformTenantContext) -> list[str]:
        await self._ensure_cue_table()
        from ..security import get_current_principal

        principal = get_current_principal()
        restrict_to_app = bool(
            principal is not None and principal.allowed_apps is not None
        )
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", ctx.tenant_id)
                await conn.execute("SELECT set_config('app.app_name', $1, true)", ctx.app_name)
                await conn.execute("SELECT set_config('app.user_id', $1, true)", ctx.user_id)
                if restrict_to_app:
                    await conn.execute(
                        "DELETE FROM harmonic_cue_anchors WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3",
                        ctx.tenant_id,
                        ctx.app_name,
                        ctx.user_id,
                    )
                    rows = await conn.fetch(
                        "DELETE FROM episodic_memories WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 RETURNING episode_id::text",
                        ctx.tenant_id,
                        ctx.app_name,
                        ctx.user_id,
                    )
                else:
                    await conn.execute("SELECT set_config('app.maintenance_sweep', 'true', true)")
                    # Delete ALL harmonic_cue_anchors for (tenant_id, user_id) across every app
                    # (covers orphan cues even if episodic_memories for an app were previously deleted/compacted)
                    cue_deleted = False
                    try:
                        await conn.execute(
                            "DELETE FROM harmonic_cue_anchors WHERE tenant_id = $1 AND user_id = $2",
                            ctx.tenant_id,
                            ctx.user_id,
                        )
                        cue_deleted = True
                    except Exception:
                        cue_deleted = False
                    if not cue_deleted:
                        app_rows = await conn.fetch(
                            """
                            SELECT app_name FROM episodic_memories WHERE tenant_id = $1 AND user_id = $2
                            UNION
                            SELECT app_name FROM platform_app_registry WHERE tenant_id = $1
                            """,
                            ctx.tenant_id,
                            ctx.user_id,
                        )
                        target_apps = sorted({ctx.app_name, *(str(r["app_name"]) for r in app_rows)})
                        for a_name in target_apps:
                            await conn.execute("SELECT set_config('app.app_name', $1, true)", a_name)
                            await conn.execute(
                                "DELETE FROM harmonic_cue_anchors WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3",
                                ctx.tenant_id,
                                a_name,
                                ctx.user_id,
                            )
                    rows = await conn.fetch(
                        "DELETE FROM episodic_memories WHERE tenant_id = $1 AND user_id = $2 RETURNING episode_id::text",
                        ctx.tenant_id,
                        ctx.user_id,
                    )
                return [r["episode_id"] for r in rows]

    async def upsert_semantic_seeds(
        self,
        ctx: PlatformTenantContext,
        vertex_upserts: Sequence[GraphVertexUpsert],
    ) -> None:
        if not vertex_upserts:
            return
        await self._ensure_tenant_partitions(ctx.tenant_id)
        async with self._rls_tx(ctx) as conn:
            for v in vertex_upserts:
                await conn.execute(
                    """
                    INSERT INTO graph_seed_index
                        (tenant_id, neptune_vertex_id, namespace, entity_class, upper_class,
                         canonical_name, summary_text, embedding, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector, NOW())
                    ON CONFLICT (tenant_id, neptune_vertex_id) DO UPDATE
                    SET namespace = EXCLUDED.namespace,
                        entity_class = EXCLUDED.entity_class,
                        upper_class = EXCLUDED.upper_class,
                        summary_text = EXCLUDED.summary_text,
                        embedding = EXCLUDED.embedding,
                        updated_at = NOW()
                    """,
                    v.tenant_id,
                    v.vertex_id,
                    v.namespace,
                    v.entity_class,
                    v.upper_class,
                    v.canonical_name,
                    v.summary,
                    str(v.embedding),
                )

    async def list_namespace_seeds(
        self,
        ctx: PlatformTenantContext,
        namespace: str,
        limit: int = 200,
    ) -> list[GraphVertexUpsert]:
        async with self._rls_tx(ctx) as conn:
            rows = await conn.fetch(
                """
                SELECT neptune_vertex_id, namespace, entity_class, upper_class,
                       canonical_name, summary_text
                FROM graph_seed_index
                WHERE tenant_id = $1 AND namespace = $2
                ORDER BY updated_at DESC
                LIMIT $3
                """,
                ctx.tenant_id,
                namespace,
                limit,
            )
            return [
                GraphVertexUpsert(
                    vertex_id=str(r["neptune_vertex_id"]),
                    tenant_id=ctx.tenant_id,
                    namespace=str(r["namespace"]),
                    entity_class=str(r["entity_class"]),
                    upper_class=str(r["upper_class"]),
                    canonical_name=str(r["canonical_name"]),
                    summary=str(r["summary_text"]),
                    embedding=[],
                )
                for r in rows
            ]

    async def update_seed_dossier(
        self,
        tenant_id: str,
        vertex_id: str,
        dossier_summary: str,
        embedding: list[float] | None = None,
    ) -> bool:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                )
                await conn.execute(
                    "SELECT set_config('app.maintenance_sweep', 'true', true)"
                )
                row = await conn.fetchrow(
                    """
                    SELECT namespace FROM graph_seed_index
                    WHERE tenant_id = $1 AND neptune_vertex_id = $2
                    """,
                    tenant_id,
                    vertex_id,
                )
                if not row:
                    return False
                ns = str(row["namespace"])
                await conn.execute(
                    "SELECT set_config('app.read_namespaces', $1, true)", ns
                )
                await conn.execute(
                    "SELECT set_config('app.write_namespace', $1, true)", ns
                )
                if embedding:
                    await conn.execute(
                        """
                        UPDATE graph_seed_index
                        SET summary_text = $3, embedding = $4::vector, updated_at = NOW()
                        WHERE tenant_id = $1 AND neptune_vertex_id = $2
                        """,
                        tenant_id,
                        vertex_id,
                        dossier_summary,
                        str(embedding),
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE graph_seed_index
                        SET summary_text = $3, updated_at = NOW()
                        WHERE tenant_id = $1 AND neptune_vertex_id = $2
                        """,
                        tenant_id,
                        vertex_id,
                        dossier_summary,
                    )
                return True

    async def purge_user_semantic_seeds(self, ctx: PlatformTenantContext) -> int:
        user_ns = f"user:{ctx.tenant_id}:{ctx.user_id}"
        async with self._rls_tx(ctx) as conn:
            rows = await conn.fetch(
                """
                DELETE FROM graph_seed_index
                WHERE tenant_id = $1 AND namespace = $2
                RETURNING neptune_vertex_id
                """,
                ctx.tenant_id,
                user_ns,
            )
            return len(rows)

    async def list_user_episodes(
        self,
        ctx: PlatformTenantContext,
        limit: int = 50,
        *,
        include_archived: bool = False,
    ) -> list[EpisodicRecord]:
        async with self._rls_tx(ctx) as conn:
            has_act_r = await self._has_act_r_columns(conn)
            extra_cols = ", access_count, last_accessed_at, importance_score" if has_act_r else ""
            if include_archived:
                arch_clause = ""
            elif has_act_r:
                arch_clause = "AND archived_at IS NULL AND COALESCE(custom_metadata->>'reconciled_status', '') != 'ARCHIVED_ACT_R'"
            else:
                arch_clause = "AND COALESCE(custom_metadata->>'reconciled_status', '') != 'ARCHIVED_ACT_R'"
            rows = await conn.fetch(
                f"""
                SELECT episode_id::text, session_id, namespace, author, content_text,
                       created_at, custom_metadata{extra_cols}
                FROM episodic_memories
                WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                  {arch_clause}
                ORDER BY created_at DESC
                LIMIT $4
                """,
                ctx.tenant_id,
                ctx.app_name,
                ctx.user_id,
                limit,
            )
            return [self._hydrate_episode_row(ctx, dict(r)) for r in rows]

    async def patch_episode_metadata(
        self,
        ctx: PlatformTenantContext,
        episode_id: str,
        metadata_patch: dict,
    ) -> str | None:
        import math

        try:
            uuid.UUID(str(episode_id))
        except ValueError:
            return None

        def _parse_opt_dt(val: Any) -> datetime | None:
            if val is None:
                return None
            if isinstance(val, datetime):
                return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
            raw_s = str(val).strip()
            if not raw_s:
                return None
            if raw_s.endswith("Z"):
                raw_s = raw_s[:-1] + "+00:00"
            dt = datetime.fromisoformat(raw_s)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)

        non_null_patch = {k: v for k, v in metadata_patch.items() if v is not None}
        null_keys = [str(k) for k, v in metadata_patch.items() if v is None]

        async with self._rls_tx(ctx) as conn:
            has_act_r = await self._has_act_r_columns(conn)
            if has_act_r:
                set_parts = [
                    "(COALESCE(custom_metadata, '{}'::jsonb) || $5::jsonb) - $6::text[]"
                ]
                set_parts = [f"custom_metadata = {set_parts[0]}"]
                params: list[Any] = [
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    str(episode_id),
                    json.dumps(non_null_patch),
                    null_keys,
                ]
                if "access_count" in metadata_patch:
                    raw_ac = metadata_patch["access_count"]
                    if (
                        isinstance(raw_ac, (int, float))
                        and not isinstance(raw_ac, bool)
                        and math.isfinite(float(raw_ac))
                    ):
                        params.append(max(1, int(raw_ac)))
                        set_parts.append(f"access_count = ${len(params)}")
                if "importance_score" in metadata_patch:
                    raw_im = metadata_patch["importance_score"]
                    if (
                        isinstance(raw_im, (int, float))
                        and not isinstance(raw_im, bool)
                        and math.isfinite(float(raw_im))
                    ):
                        params.append(min(1.0, max(0.0, float(raw_im))))
                        set_parts.append(f"importance_score = ${len(params)}")
                if "last_accessed_at" in metadata_patch:
                    params.append(_parse_opt_dt(metadata_patch["last_accessed_at"]))
                    set_parts.append(f"last_accessed_at = ${len(params)}")
                if "archived_at" in metadata_patch:
                    params.append(_parse_opt_dt(metadata_patch["archived_at"]))
                    set_parts.append(f"archived_at = ${len(params)}")

                row = await conn.fetchrow(
                    f"""
                    UPDATE episodic_memories
                    SET {', '.join(set_parts)}
                    WHERE tenant_id = $1
                      AND app_name = $2
                      AND user_id = $3
                      AND episode_id = $4::uuid
                    RETURNING content_text
                    """,
                    *params,
                )
            else:
                row = await conn.fetchrow(
                    """
                    UPDATE episodic_memories
                    SET custom_metadata = (COALESCE(custom_metadata, '{}'::jsonb) || $5::jsonb) - $6::text[]
                    WHERE tenant_id = $1
                      AND app_name = $2
                      AND user_id = $3
                      AND episode_id = $4::uuid
                    RETURNING content_text
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    str(episode_id),
                    json.dumps(non_null_patch),
                    null_keys,
                )
            return str(row["content_text"]) if row else None

    async def record_episode_access(
        self,
        ctx: PlatformTenantContext,
        episode_ids: Sequence[str],
        accessed_at_iso: str | None = None,
    ) -> int:
        """
        Atomically increments ACT-R `access_count`, sets monotonic `last_accessed_at`,
        and updates the bounded 16-entry sorted `custom_metadata['access_timestamps']`
        ring buffer inside a single RLS-enforced PostgreSQL transaction (`_rls_tx`)
        with deterministic `ORDER BY episode_id ASC FOR UPDATE` row locking.
        """
        valid_uuids: list[str] = []
        seen: set[str] = set()
        for eid in episode_ids:
            if not eid:
                continue
            s_eid = str(eid)
            if s_eid in seen:
                continue
            try:
                uuid.UUID(s_eid)
                valid_uuids.append(s_eid)
                seen.add(s_eid)
            except ValueError:
                continue
        if not valid_uuids:
            return 0
        valid_uuids.sort()

        if accessed_at_iso and accessed_at_iso.strip():
            raw_ts = accessed_at_iso.strip()
            if raw_ts.endswith("Z"):
                raw_ts = raw_ts[:-1] + "+00:00"
            acc_dt = datetime.fromisoformat(raw_ts)
            if acc_dt.tzinfo is None:
                acc_dt = acc_dt.replace(tzinfo=timezone.utc)
        else:
            acc_dt = datetime.now(timezone.utc)

        acc_iso = acc_dt.isoformat()
        acc_epoch = round(acc_dt.timestamp(), 3)

        async with self._rls_tx(ctx) as conn:
            has_act_r = await self._has_act_r_columns(conn)
            if has_act_r:
                rows = await conn.fetch(
                    """
                    WITH locked AS (
                        SELECT episode_id
                        FROM episodic_memories
                        WHERE tenant_id = $1
                          AND app_name = $2
                          AND user_id = $3
                          AND episode_id = ANY($4::uuid[])
                        ORDER BY episode_id ASC
                        FOR UPDATE
                    )
                    UPDATE episodic_memories m
                    SET access_count = COALESCE(m.access_count, 1) + 1,
                        last_accessed_at = GREATEST(
                            COALESCE(m.last_accessed_at, '-infinity'::timestamptz),
                            $5::timestamptz
                        ),
                        custom_metadata = jsonb_set(
                            jsonb_set(
                                jsonb_set(
                                    COALESCE(m.custom_metadata, '{}'::jsonb),
                                    '{access_count}',
                                    to_jsonb(COALESCE(m.access_count, 1) + 1),
                                    true
                                ),
                                '{last_accessed_at}',
                                to_jsonb(
                                    CASE
                                        WHEN m.last_accessed_at IS NOT NULL AND m.last_accessed_at > $5::timestamptz
                                        THEN to_char(m.last_accessed_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')
                                        ELSE $7::text
                                    END
                                ),
                                true
                            ),
                            '{access_timestamps}',
                            (
                                SELECT COALESCE(
                                    jsonb_agg(to_jsonb(ts_num) ORDER BY ts_num ASC),
                                    to_jsonb(ARRAY[$6::double precision])
                                )
                                FROM (
                                    SELECT ts_num
                                    FROM (
                                        SELECT (elem #>> '{}')::double precision AS ts_num
                                        FROM jsonb_array_elements(
                                            CASE
                                                WHEN jsonb_typeof(COALESCE(m.custom_metadata, '{}'::jsonb)->'access_timestamps') = 'array'
                                                     AND jsonb_array_length(COALESCE(m.custom_metadata, '{}'::jsonb)->'access_timestamps') > 0
                                                THEN COALESCE(m.custom_metadata, '{}'::jsonb)->'access_timestamps'
                                                ELSE to_jsonb(ARRAY[ROUND(EXTRACT(EPOCH FROM m.created_at)::numeric, 3)::double precision])
                                            END
                                        ) AS t(elem)
                                        WHERE jsonb_typeof(elem) = 'number'
                                        UNION ALL
                                        SELECT $6::double precision AS ts_num
                                    ) all_ts
                                    ORDER BY ts_num DESC
                                    LIMIT 16
                                ) recent_16
                            ),
                            true
                        )
                    FROM locked l
                    WHERE m.tenant_id = $1
                      AND m.app_name = $2
                      AND m.user_id = $3
                      AND m.episode_id = l.episode_id
                    RETURNING m.episode_id::text
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    valid_uuids,
                    acc_dt,
                    acc_epoch,
                    acc_iso,
                )
            else:
                rows = await conn.fetch(
                    """
                    WITH locked AS (
                        SELECT episode_id
                        FROM episodic_memories
                        WHERE tenant_id = $1
                          AND app_name = $2
                          AND user_id = $3
                          AND episode_id = ANY($4::uuid[])
                        ORDER BY episode_id ASC
                        FOR UPDATE
                    )
                    UPDATE episodic_memories m
                    SET custom_metadata = jsonb_set(
                            jsonb_set(
                                jsonb_set(
                                    COALESCE(m.custom_metadata, '{}'::jsonb),
                                    '{access_count}',
                                    to_jsonb(
                                        CASE
                                            WHEN (m.custom_metadata->>'access_count') ~ '^[0-9]{1,9}$'
                                            THEN (m.custom_metadata->>'access_count')::int + 1
                                            ELSE 2
                                        END
                                    ),
                                    true
                                ),
                                '{last_accessed_at}',
                                to_jsonb(
                                    CASE
                                        WHEN COALESCE(m.custom_metadata->>'last_accessed_at', '') > $6::text
                                        THEN m.custom_metadata->>'last_accessed_at'
                                        ELSE $6::text
                                    END
                                ),
                                true
                            ),
                            '{access_timestamps}',
                            (
                                SELECT COALESCE(
                                    jsonb_agg(to_jsonb(ts_num) ORDER BY ts_num ASC),
                                    to_jsonb(ARRAY[$5::double precision])
                                )
                                FROM (
                                    SELECT ts_num
                                    FROM (
                                        SELECT (elem #>> '{}')::double precision AS ts_num
                                        FROM jsonb_array_elements(
                                            CASE
                                                WHEN jsonb_typeof(COALESCE(m.custom_metadata, '{}'::jsonb)->'access_timestamps') = 'array'
                                                     AND jsonb_array_length(COALESCE(m.custom_metadata, '{}'::jsonb)->'access_timestamps') > 0
                                                THEN COALESCE(m.custom_metadata, '{}'::jsonb)->'access_timestamps'
                                                ELSE to_jsonb(ARRAY[ROUND(EXTRACT(EPOCH FROM m.created_at)::numeric, 3)::double precision])
                                            END
                                        ) AS t(elem)
                                        WHERE jsonb_typeof(elem) = 'number'
                                        UNION ALL
                                        SELECT $5::double precision AS ts_num
                                    ) all_ts
                                    ORDER BY ts_num DESC
                                    LIMIT 16
                                ) recent_16
                            ),
                            true
                        )
                    FROM locked l
                    WHERE m.tenant_id = $1
                      AND m.app_name = $2
                      AND m.user_id = $3
                      AND m.episode_id = l.episode_id
                    RETURNING m.episode_id::text
                    """,
                    ctx.tenant_id,
                    ctx.app_name,
                    ctx.user_id,
                    valid_uuids,
                    acc_epoch,
                    acc_iso,
                )
            return len(rows)
