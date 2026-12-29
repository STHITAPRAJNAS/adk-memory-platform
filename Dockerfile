# syntax=docker/dockerfile:1.7
# ==============================================================================
# Hardened Multi-Stage Production Container Image for Agentic Composite Memory
# - Non-root execution (`uid=10001`, `gid=10001`)
# - Read-only root filesystem compatible (`TMPDIR=/tmp`)
# - Ships SQL migrations inside wheel (`agentic_memory_sdk/sql/migrations/*.sql`)
# - Exposes FastAPI REST (`/v1/...`), Governance Console (`/ui`), & MCP (`/mcp/http`, `/mcp/sse`)
# ==============================================================================

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE* NOTICE* ./
COPY src ./src
COPY examples/domain_packs ./examples/domain_packs

# Build wheel and install core + server + production database drivers into /opt/venv
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip wheel \
    && /opt/venv/bin/pip wheel --no-deps --wheel-dir /wheels . \
    && /opt/venv/bin/pip install "$(ls /wheels/*.whl)[server,postgres,neo4j,redis,opensearch,aws,gcp,azure,ontology]"


FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="agentic-composite-memory" \
      org.opencontainers.image.description="Enterprise Multi-Tenant 3-Tier Ontology-Grounded Agent Memory Platform (ADK + LangGraph + REST + MCP)" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    TMPDIR="/tmp" \
    MEMORY_LOG_FORMAT="json" \
    PORT="8095"

# Create unprivileged system user/group (UID/GID 10001)
RUN groupadd --gid 10001 memorysvc \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin memorysvc

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=10001:10001 examples/domain_packs /app/examples/domain_packs

USER 10001:10001

EXPOSE 8095

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8095'); urllib.request.urlopen(f'http://127.0.0.1:{p}/healthz', timeout=2.5).read()" || exit 1

ENTRYPOINT ["adk-memory"]
CMD ["serve-api", "--host", "0.0.0.0", "--port", "8095"]
