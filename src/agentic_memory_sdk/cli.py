from __future__ import annotations

import argparse
import asyncio
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="adk-memory",
        description="CLI for the Enterprise Multi-Tenant Composite Memory SDK & Platform Service",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. serve-api: Run centralized FastAPI Memory Platform Server
    p_api = sub.add_parser(
        "serve-api",
        help="Start the centralized FastAPI Memory Platform Server for 100s of ADK agents",
    )
    p_api.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_api.add_argument("--port", type=int, default=8095, help="Bind port (default: 8095)")
    _backend_choices = [
        "docker",
        "postgres_neptune",
        "aws_neptune",
        "opensearch_neptune",
        "aws_opensearch_neptune",
        "postgres_only",
        "redis_only",
        "memory",
    ]
    p_api.add_argument(
        "--backend",
        choices=_backend_choices,
        default=None,
        help=(
            "Override MEMORY_BACKEND ('docker', 'postgres_neptune'/'aws_neptune', "
            "'opensearch_neptune', 'postgres_only', 'redis_only', or 'memory')"
        ),
    )
    p_api.add_argument(
        "--registry-backend",
        default=None,
        help="Override ADK_REGISTRY_BACKEND (e.g. postgres, redis, memory, or custom registered plugin)",
    )
    p_api.add_argument(
        "--episodic-backend",
        default=None,
        help="Override ADK_EPISODIC_BACKEND (e.g. postgres, opensearch, redis, memory, or custom registered plugin)",
    )
    p_api.add_argument(
        "--semantic-backend",
        default=None,
        help="Override ADK_SEMANTIC_BACKEND (e.g. postgres, opensearch, redis, memory, or custom registered plugin)",
    )
    p_api.add_argument(
        "--graph-backend",
        default=None,
        help="Override ADK_GRAPH_BACKEND (e.g. neo4j, neptune, postgres, redis, memory, or custom registered plugin)",
    )
    p_api.add_argument(
        "--playbook-backend",
        default=None,
        help="Override ADK_PLAYBOOK_BACKEND (e.g. redis, postgres, memory, or custom registered plugin)",
    )
    p_api.add_argument(
        "--session-backend",
        default=None,
        help="Override ADK_SESSION_BACKEND (e.g. redis, postgres, memory, or custom registered plugin)",
    )
    p_api.add_argument(
        "--enable-maintenance-worker",
        action="store_true",
        help="Enable built-in periodic Sleep-Time / Auto-Dreaming scheduler",
    )
    p_api.add_argument(
        "--enable-auto-dream",
        action="store_true",
        help="Enable 7-stage Auto-Dreaming cognitive consolidation scheduler & write-threshold triggers",
    )
    p_api.add_argument(
        "--maintenance-interval-sec",
        type=float,
        default=None,
        help="Interval in seconds between background maintenance / Auto-Dreaming cycles (default: 300)",
    )
    p_api.add_argument(
        "--dream-write-threshold",
        type=int,
        default=None,
        help="Wake Auto-Dreaming automatically after N writes accumulate (default: 12)",
    )
    p_api.add_argument(
        "--auth-enabled",
        action="store_true",
        help="Enforce JWT / API-Key AuthN + RBAC + tenant isolation (configure secrets via MEMORY_JWT_SECRET / MEMORY_ADMIN_API_KEY env vars)",
    )
    p_api.add_argument(
        "--allow-insecure-public-bind",
        action="store_true",
        help="Allow binding to 0.0.0.0 without authentication (NOT recommended for production)",
    )

    # 2. serve-mcp: Run Model Context Protocol (MCP) Server
    p_mcp = sub.add_parser(
        "serve-mcp",
        help="Start the Model Context Protocol (MCP) Server exposing Composite Memory tools",
    )
    p_mcp.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    p_mcp.add_argument(
        "--backend",
        choices=_backend_choices,
        default=None,
        help="Override MEMORY_BACKEND preset",
    )
    p_mcp.add_argument("--registry-backend", default=None, help="Override ADK_REGISTRY_BACKEND")
    p_mcp.add_argument("--episodic-backend", default=None, help="Override ADK_EPISODIC_BACKEND")
    p_mcp.add_argument("--semantic-backend", default=None, help="Override ADK_SEMANTIC_BACKEND")
    p_mcp.add_argument("--graph-backend", default=None, help="Override ADK_GRAPH_BACKEND")
    p_mcp.add_argument("--playbook-backend", default=None, help="Override ADK_PLAYBOOK_BACKEND")
    p_mcp.add_argument("--session-backend", default=None, help="Override ADK_SESSION_BACKEND")

    # 3. init-db / migrate-db: Initialize or idempotently upgrade PostgreSQL + pgvector RLS schema
    p_init = sub.add_parser(
        "init-db",
        aliases=["migrate-db"],
        help="Initialize or idempotently migrate PostgreSQL + pgvector RLS tables, roles, and partitions",
    )
    p_init.add_argument(
        "--dsn",
        default=None,
        help=(
            "PostgreSQL connection DSN (defaults to POSTGRES_MIGRATION_ADMIN_DSN or POSTGRES_DSN "
            "from environment so credentials never need to appear on the CLI process command line)"
        ),
    )
    p_init.add_argument(
        "--embedding-dim",
        type=int,
        default=None,
        help="Vector embedding dimensionality (defaults to ADK_EMBEDDING_DIM or 1536)",
    )
    p_init.add_argument(
        "--tenant",
        default="t1",
        help="Initial tenant ID to provision partitions for (default: t1)",
    )
    p_init.add_argument(
        "--status",
        action="store_true",
        help="Inspect applied vs. pending numbered SQL migrations without mutating schema",
    )

    # 4. flush-outbox: Drain pending transactional outbox batch
    p_outbox = sub.add_parser(
        "flush-outbox",
        help="Drain pending graph mutations from the Transactional Outbox to the Graph Store",
    )
    p_outbox.add_argument("--batch-size", type=int, default=50, help="Batch size (default: 50)")

    # 5. run-dream: Execute a single 7-stage Auto-Dreaming consolidation cycle via CLI
    p_dream = sub.add_parser(
        "run-dream",
        help="Run a single multi-replica-safe 7-Stage Auto-Dreaming consolidation cycle",
    )
    p_dream.add_argument("--app-name", default=None, help="Optional tenant:app_name filter")
    p_dream.add_argument("--tenant", default=None, help="Optional tenant_id filter")

    args = parser.parse_args(argv)

    if args.command == "serve-api":
        import os

        try:
            import uvicorn
        except ImportError:
            print(
                "ERROR: 'uvicorn' and 'fastapi' are required for 'serve-api'. "
                "Install with: pip install 'agentic-composite-memory[server]'",
                file=sys.stderr,
            )
            return 2

        if args.backend:
            os.environ["MEMORY_BACKEND"] = args.backend
        if args.registry_backend:
            os.environ["ADK_REGISTRY_BACKEND"] = args.registry_backend
        if args.episodic_backend:
            os.environ["ADK_EPISODIC_BACKEND"] = args.episodic_backend
        if args.semantic_backend:
            os.environ["ADK_SEMANTIC_BACKEND"] = args.semantic_backend
        if args.graph_backend:
            os.environ["ADK_GRAPH_BACKEND"] = args.graph_backend
        if args.playbook_backend:
            os.environ["ADK_PLAYBOOK_BACKEND"] = args.playbook_backend
        if args.session_backend:
            os.environ["ADK_SESSION_BACKEND"] = args.session_backend
        if args.enable_maintenance_worker or args.enable_auto_dream:
            os.environ["ENABLE_MAINTENANCE_WORKER"] = "true"
            os.environ["ENABLE_AUTO_DREAM"] = "true"
        if args.maintenance_interval_sec is not None:
            os.environ["MAINTENANCE_INTERVAL_SEC"] = str(args.maintenance_interval_sec)
            os.environ["AUTO_DREAM_INTERVAL_SEC"] = str(args.maintenance_interval_sec)
        if args.dream_write_threshold is not None:
            os.environ["AUTO_DREAM_WRITE_THRESHOLD"] = str(args.dream_write_threshold)
        if args.auth_enabled:
            os.environ["MEMORY_AUTH_ENABLED"] = "true"
        from .security import AuthPolicyConfig

        resolved_auth = AuthPolicyConfig.from_env()
        if (
            args.host in ("0.0.0.0", "::")
            and not resolved_auth.enabled
            and not args.allow_insecure_public_bind
        ):
            print(
                "ERROR: Refusing to bind to public interface 0.0.0.0 without authentication enabled. "
                "Set MEMORY_JWT_SECRET (>=32 bytes) or MEMORY_ADMIN_API_KEY in the environment, "
                "bind to 127.0.0.1, or pass --allow-insecure-public-bind for local testing.",
                file=sys.stderr,
            )
            return 2
        uvicorn.run(
            "agentic_memory_sdk.server.main:app",
            host=args.host,
            port=args.port,
            log_level="info",
        )
        return 0

    if args.command == "serve-mcp":
        import os

        if args.backend:
            os.environ["MEMORY_BACKEND"] = args.backend
        if args.registry_backend:
            os.environ["ADK_REGISTRY_BACKEND"] = args.registry_backend
        if args.episodic_backend:
            os.environ["ADK_EPISODIC_BACKEND"] = args.episodic_backend
        if args.semantic_backend:
            os.environ["ADK_SEMANTIC_BACKEND"] = args.semantic_backend
        if args.graph_backend:
            os.environ["ADK_GRAPH_BACKEND"] = args.graph_backend
        if args.playbook_backend:
            os.environ["ADK_PLAYBOOK_BACKEND"] = args.playbook_backend
        if args.session_backend:
            os.environ["ADK_SESSION_BACKEND"] = args.session_backend

        from .server.main import build_platform_service_from_env
        from .server.mcp_server import create_mcp_server

        service, registrar = build_platform_service_from_env()
        mcp = create_mcp_server(service=service, registrar=registrar)
        mcp.run(transport=args.transport)
        return 0

    if args.command in ("init-db", "migrate-db"):
        import json as _json
        import os
        from .adapters.postgres_pgvector import PostgresPgVectorAdapter

        eff_dsn = (
            args.dsn
            or os.environ.get("POSTGRES_MIGRATION_ADMIN_DSN")
            or os.environ.get("POSTGRES_DSN")
            or "postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform"
        )
        eff_dim = (
            int(args.embedding_dim)
            if args.embedding_dim is not None
            else int(os.environ.get("ADK_EMBEDDING_DIM", "1536"))
        )

        async def _run_init() -> None:
            adapter = PostgresPgVectorAdapter(dsn=eff_dsn, min_pool_size=1, max_pool_size=2)
            try:
                if args.status:
                    st = await adapter.get_migration_status(embedding_dim=eff_dim)
                    print(_json.dumps(st, indent=2))
                    return
                rep = await adapter.run_migrations(
                    embedding_dim=eff_dim, default_tenant=args.tenant
                )
                applied_n = sum(1 for r in rep if r["status"] == "applied")
                print(
                    f"Initialized PostgreSQL + pgvector RLS schema "
                    f"(dim={eff_dim}, tenant={args.tenant}, "
                    f"migrations_applied={applied_n}/{len(rep)})."
                )
            finally:
                await adapter.close()

        asyncio.run(_run_init())
        return 0

    if args.command == "flush-outbox":
        from .server.main import build_platform_service_from_env

        async def _run_flush() -> None:
            service, _ = build_platform_service_from_env()
            count = await service.process_outbox_batch(batch_size=args.batch_size)
            print(f"Flushed {count} outbox operations.")

        asyncio.run(_run_flush())
        return 0

    if args.command == "run-dream":
        import json as _json
        from .server.main import build_platform_service_from_env

        async def _run_dream() -> None:
            service, registrar = build_platform_service_from_env()
            rep = await service.background_tasks.run_dream_with_distributed_lock(
                triggered_by="cli",
                tenant_id=args.tenant,
                app_name=args.app_name,
                registrar=registrar,
            )
            print(_json.dumps(rep.model_dump(), indent=2))

        asyncio.run(_run_dream())
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
