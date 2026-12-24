from __future__ import annotations

import asyncio
import logging
from typing import Any, Sequence

import httpx

from .models import AppMemoryManifest, DomainPackSpec, ExtractionMode, ReasoningTraceStep
from .service import BaseMemoryService, Event, MemoryEntry, SearchMemoryResponse, Session, types

logger = logging.getLogger(__name__)


class RemoteCompositeMemoryService(BaseMemoryService):
    """
    Lightweight HTTP Client implementing Google ADK's `BaseMemoryService` contract.
    Designed for platforms hosting 100s of ADK agent apps:
      - Agents do NOT need direct Postgres/OpenSearch/Neptune credentials or connection pools.
      - Plugs directly into `google.adk.runners.Runner(memory_service=RemoteCompositeMemoryService(...))`.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        api_key: str | None = None,
        timeout_sec: float = 10.0,
        client: httpx.AsyncClient | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self._external_client = client or http_client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _request(self, method: str, path: str, json_body: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._external_client is not None:
            resp = await self._external_client.request(
                method, f"{self.base_url}{path}", json=json_body, headers=self._headers()
            )
            resp.raise_for_status()
            return resp.json()

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.request(
                method, f"{self.base_url}{path}", json=json_body, headers=self._headers()
            )
            resp.raise_for_status()
            return resp.json()

    async def register_domain_pack(self, pack: DomainPackSpec) -> dict[str, Any]:
        """Registers a Layer 1 Federated Domain Pack with the remote Memory Platform Service."""
        return await self._request("POST", "/v1/domains/packs", pack.model_dump(mode="json"))

    async def register_manifest(self, manifest: AppMemoryManifest) -> dict[str, Any]:
        """Registers an ADK app's ontology manifest with the remote Memory Platform Service."""
        return await self._request("POST", "/v1/apps/register", manifest.model_dump(mode="json"))

    async def inspect_app_governance(self, tenant_id: str, app_name: str) -> dict[str, Any]:
        """Inspects an ADK app's active TBox and read/write namespaces from the remote Memory Platform."""
        return await self._request("GET", f"/v1/apps/{tenant_id}/{app_name}")

    async def get_platform_topology(self) -> dict[str, Any]:
        """Inspects active storage adapters per layer, workers, and registered domain packs (`GET /v1/platform/topology`)."""
        return await self._request("GET", "/v1/platform/topology")

    async def list_registered_apps(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Lists onboarded agent applications visible to the caller (`GET /v1/apps`)."""
        qs = f"?tenant_id={tenant_id}" if tenant_id else ""
        return await self._request("GET", f"/v1/apps{qs}")

    async def inspect_ontology_overflow(self, app_name: str) -> dict[str, Any]:
        """Inspects the human-review quarantine queue (`Bucket-2`) of novel candidate classes/predicates (`GET /v1/ontology/overflow`)."""
        from urllib.parse import urlencode

        return await self._request("GET", f"/v1/ontology/overflow?{urlencode({'app_name': app_name})}")

    async def list_graph_facts(
        self,
        *,
        app_name: str,
        user_id: str = "inspector",
        query: str = "",
        as_of_iso: str | None = None,
        max_hops: int = 2,
        limit: int = 50,
        include_historical: bool = False,
    ) -> dict[str, Any]:
        """Queries structured Tier-2 Bi-Temporal Knowledge Graph facts (`GET /v1/graph/facts`)."""
        from urllib.parse import urlencode

        params: dict[str, Any] = {
            "app_name": app_name,
            "user_id": user_id,
            "query": query,
            "max_hops": max_hops,
            "limit": limit,
            "include_historical": str(include_historical).lower(),
        }
        if as_of_iso:
            params["as_of_iso"] = as_of_iso
        return await self._request("GET", f"/v1/graph/facts?{urlencode(params)}")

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
        reason: str = "Manual steward invalidation",
    ) -> dict[str, Any]:
        """Manually closes `t_invalid` on an erroneous or revoked active graph relationship (`POST /v1/graph/facts/invalidate`)."""
        return await self._request(
            "POST",
            "/v1/graph/facts/invalidate",
            {
                "app_name": app_name,
                "user_id": user_id,
                "source_name": source_name,
                "predicate": predicate,
                "target_name": target_name,
                "invalidated_at_iso": invalidated_at_iso,
                "actor": actor,
                "reason": reason,
            },
        )

    async def list_playbooks(self, app_name: str, user_id: str = "inspector") -> dict[str, Any]:
        """Lists active Tier-3 Procedural Playbooks visible to an application (`GET /v1/playbooks`)."""
        from urllib.parse import urlencode

        return await self._request(
            "GET", f"/v1/playbooks?{urlencode({'app_name': app_name, 'user_id': user_id})}"
        )

    async def delete_playbook(
        self,
        app_name: str,
        playbook_id: str,
        *,
        user_id: str = "steward",
        actor: str = "ontology_steward",
        reason: str = "Manual playbook retirement",
    ) -> dict[str, Any]:
        """Retires/deletes a Tier-3 Procedural Playbook (`DELETE /v1/playbooks/{playbook_id}`)."""
        from urllib.parse import urlencode

        qs = urlencode(
            {"app_name": app_name, "user_id": user_id, "actor": actor, "reason": reason}
        )
        return await self._request("DELETE", f"/v1/playbooks/{playbook_id}?{qs}")

    async def get_outbox_status(self, batch_size: int = 50) -> dict[str, Any]:
        """Inspects transactional graph outbox status (`GET /v1/outbox/status`, requires global PLATFORM_ADMIN)."""
        return await self._request("GET", f"/v1/outbox/status?batch_size={batch_size}")

    async def add_session_to_memory(self, session: Session) -> None:
        await self.add_events_to_memory(
            app_name=session.app_name,
            user_id=session.user_id,
            events=session.events,
            session_id=session.id,
        )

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
        segment_topically: bool = False,
        extract_atomic_facts: bool = False,
    ) -> None:
        serialized_events = []
        for ev in events:
            if not getattr(ev, "content", None) or not getattr(ev.content, "parts", None):
                continue
            text_parts = [p.text for p in ev.content.parts if getattr(p, "text", None)]
            if text_parts:
                serialized_events.append(
                    {
                        "author": getattr(ev, "author", None) or "agent",
                        "text": "\n".join(text_parts),
                    }
                )
        if not serialized_events:
            return

        mode_str = (
            extraction_mode.value
            if isinstance(extraction_mode, ExtractionMode)
            else extraction_mode
        )
        await self._request(
            "POST",
            "/v1/memory/events",
            {
                "app_name": app_name,
                "user_id": user_id,
                "session_id": session_id or "default_session",
                "events": serialized_events,
                "custom_metadata": custom_metadata or {},
                "defer_extraction": defer_extraction,
                "extraction_mode": mode_str,
                "segment_topically": segment_topically,
                "extract_atomic_facts": extract_atomic_facts,
            },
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
    ) -> dict[str, Any]:
        """Ingests a multi-format document or SOP runbook over REST (`POST /v1/memory/documents`)."""
        import base64

        text_payload = ""
        b64_payload = content_base64
        if isinstance(content, bytes):
            b64_payload = base64.b64encode(content).decode("ascii")
        else:
            text_payload = content
        return await self._request(
            "POST",
            "/v1/memory/documents",
            {
                "app_name": app_name,
                "user_id": user_id,
                "content": text_payload,
                "content_base64": b64_payload,
                "document_title": document_title,
                "filename": filename,
                "mime_type": mime_type,
                "session_id": session_id,
                "extract_ontology": extract_ontology,
                "register_playbooks": register_playbooks,
                "share_playbooks_in_domain": share_playbooks_in_domain,
            },
        )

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

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        as_of_iso: str | None = None,
        max_hops: int = 2,
        query_mode: str = "both",
        retrieval_strategy: str = "harmonic_rrf",
        max_policy_steps: int = 3,
        decompose_query: bool = False,
        enable_relevance_filter: bool = False,
        hydrate_parent_segments: bool = False,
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
        query_mode: str = "both",
        retrieval_strategy: str = "harmonic_rrf",
        max_policy_steps: int = 3,
        decompose_query: bool = False,
        enable_relevance_filter: bool = False,
        hydrate_parent_segments: bool = False,
    ) -> tuple[SearchMemoryResponse, list[dict[str, Any]]]:
        data = await self._request(
            "POST",
            "/v1/memory/search",
            {
                "app_name": app_name,
                "user_id": user_id,
                "query": query,
                "as_of_iso": as_of_iso,
                "max_hops": max_hops,
                "query_mode": query_mode,
                "retrieval_strategy": retrieval_strategy,
                "max_policy_steps": max_policy_steps,
                "decompose_query": decompose_query,
                "enable_relevance_filter": enable_relevance_filter,
                "hydrate_parent_segments": hydrate_parent_segments,
            },
        )
        entries: list[MemoryEntry] = []
        for item in data.get("memories", []):
            entries.append(
                MemoryEntry(
                    author=item.get("author", "memory"),
                    timestamp=item.get("timestamp"),
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=item.get("text", ""))],
                    ),
                )
            )
        return SearchMemoryResponse(memories=entries), list(data.get("retrieval_trace", []))

    async def record_decision_trace(
        self,
        *,
        app_name: str,
        user_id: str,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/traces",
            {
                "app_name": app_name,
                "user_id": user_id,
                "run_id": run_id,
                "session_id": session_id,
                "steps": [s.model_dump(mode="json") for s in steps],
            },
        )

    async def register_playbook(
        self,
        *,
        app_name: str,
        user_id: str,
        trigger_intent: str,
        workflow_steps: list[str],
        resolution_summary: str,
        share_in_domain: bool = True,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/playbooks/register",
            {
                "app_name": app_name,
                "user_id": user_id,
                "trigger_intent": trigger_intent,
                "workflow_steps": workflow_steps,
                "resolution_summary": resolution_summary,
                "share_in_domain": share_in_domain,
            },
        )

    async def purge_user_lineage(self, app_name: str, user_id: str) -> dict[str, Any]:
        return await self._request(
            "POST", "/v1/lineage/purge", {"app_name": app_name, "user_id": user_id}
        )

    async def evolve_app_ontology(
        self,
        app_name: str,
        min_confidence_to_promote: float = 0.75,
        min_support_count: int = 1,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/ontology/evolve",
            {
                "app_name": app_name,
                "min_confidence_to_promote": min_confidence_to_promote,
                "min_support_count": min_support_count,
            },
        )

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
    ) -> dict[str, Any]:
        """Cold-Start Autonomous Ontology Induction over REST."""
        return await self._request(
            "POST",
            "/v1/domains/packs/induce",
            {
                "domain_name": domain_name,
                "transcripts": transcripts or [],
                "app_name": app_name,
                "version": version,
                "min_support_count": min_support_count,
                "min_confidence": min_confidence,
                "auto_register": auto_register,
            },
        )

    async def run_memory_maintenance(
        self,
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"/v1/maintenance/run?min_episodes_to_compact={min_episodes_to_compact}&min_overflow_confidence={min_overflow_confidence}",
        )

    async def check_answerable(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        as_of_iso: str | None = None,
        max_hops: int = 2,
    ) -> dict[str, Any]:
        """Pre-flight Ontology & 3-Tier Memory Answerability / Coverage Check over REST."""
        return await self._request(
            "POST",
            "/v1/memory/check-answerable",
            {
                "app_name": app_name,
                "user_id": user_id,
                "query": query,
                "as_of_iso": as_of_iso,
                "max_hops": max_hops,
            },
        )

    async def register_domain_pack_from_sql_ddl(
        self,
        pack_id: str,
        sql_ddl: str,
        review_with_steward: bool = True,
    ) -> dict[str, Any]:
        """Compiles and registers a relational SQL DDL schema (`CREATE TABLE ...`) as a Layer-1 Domain Pack."""
        return await self._request(
            "POST",
            "/v1/domains/packs/sql-ddl",
            {
                "pack_id": pack_id,
                "sql_ddl": sql_ddl,
                "review_with_steward": review_with_steward,
            },
        )

    async def register_domain_pack_from_ossie(
        self,
        pack_id: str,
        ossie_content: str | dict[str, Any],
        review_with_steward: bool = True,
    ) -> dict[str, Any]:
        """Compiles and registers an Apache Ossie / BI Semantic Model (YAML or JSON) as a Layer-1 Domain Pack."""
        return await self._request(
            "POST",
            "/v1/domains/packs/ossie",
            {
                "pack_id": pack_id,
                "ossie_content": ossie_content,
                "review_with_steward": review_with_steward,
            },
        )

    async def certify_domain_pack(
        self,
        pack_id: str,
        certified_by: str = "domain_steward",
    ) -> dict[str, Any]:
        """Marks a registered or auto-induced Domain Pack as steward-certified (`certified=True`)."""
        return await self._request(
            "POST",
            "/v1/domains/packs/certify",
            {"pack_id": pack_id, "certified_by": certified_by},
        )

    async def list_user_memories(
        self, app_name: str, user_id: str, include_expired: bool = False, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Lists stored episodic & cognitive memories for inspection via REST."""
        res = await self._request(
            "GET",
            f"/v1/memory/items?app_name={app_name}&user_id={user_id}&include_expired={str(include_expired).lower()}&limit={limit}",
        )
        return list(res.get("memories", []))

    async def edit_user_memory(
        self,
        app_name: str,
        user_id: str,
        episode_id: str,
        new_content: str,
        actor: str = "operator",
        reason: str = "Manual edit via RemoteClient",
    ) -> dict[str, Any]:
        """Manually edits a stored memory record over REST and logs an immutable revision."""
        return await self._request(
            "PUT",
            f"/v1/memory/items/{episode_id}",
            {
                "app_name": app_name,
                "user_id": user_id,
                "new_content": new_content,
                "actor": actor,
                "reason": reason,
            },
        )

    async def delete_user_memory(
        self,
        app_name: str,
        user_id: str,
        episode_id: str,
        actor: str = "operator",
        reason: str = "Manual delete via RemoteClient",
    ) -> dict[str, Any]:
        """Deletes a single memory record over REST and logs an immutable DELETE revision."""
        return await self._request(
            "DELETE",
            f"/v1/memory/items/{episode_id}?app_name={app_name}&user_id={user_id}&actor={actor}&reason={reason}",
        )

    async def get_memory_revisions(
        self, app_name: str | None = None, user_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Fetches immutable memory revision history over REST."""
        params = [f"limit={limit}"]
        if app_name:
            params.append(f"app_name={app_name}")
        if user_id:
            params.append(f"user_id={user_id}")
        res = await self._request("GET", "/v1/memory/revisions?" + "&".join(params))
        return list(res.get("revisions", []))

    async def get_working_memory_blocks(
        self, app_name: str, user_id: str
    ) -> list[dict[str, Any]]:
        """Lists Letta-style Core Working Memory Blocks for a user/app over REST."""
        res = await self._request(
            "GET", f"/v1/memory/blocks?app_name={app_name}&user_id={user_id}"
        )
        return list(res.get("blocks", []))

    async def upsert_working_memory_block(
        self,
        *,
        app_name: str,
        user_id: str,
        label: str,
        value: str,
        mode: str = "replace",
        max_chars: int = 2000,
        actor: str = "agent",
    ) -> dict[str, Any]:
        """Creates, replaces, or appends to a Letta-style Core Working Memory Block over REST."""
        return await self._request(
            "POST",
            "/v1/memory/blocks",
            {
                "app_name": app_name,
                "user_id": user_id,
                "label": label,
                "value": value,
                "mode": mode,
                "max_chars": max_chars,
                "actor": actor,
            },
        )

    async def get_metrics(self) -> dict[str, Any]:
        """Fetches OpenTelemetry-compatible platform counters and latency histograms."""
        return await self._request("GET", "/v1/metrics")


# ============================================================================
# DROP-IN GOOGLE ADK CALLBACKS & EXPLICIT AGENT TOOLS
# ============================================================================
async def non_blocking_memory_commit_callback(callback_context: Any) -> None:
    """
    Google ADK `after_agent_callback`.
    Commits the latest user + agent turn delta asynchronously off the critical user response path.
    """
    session = getattr(callback_context, "session", None)
    if not session or not getattr(session, "events", None):
        return None
    recent_events = session.events[-2:]
    if recent_events and hasattr(callback_context, "add_events_to_memory"):
        asyncio.create_task(callback_context.add_events_to_memory(events=recent_events))
    return None


def get_adk_memory_tools(
    memory_service: BaseMemoryService,
    default_app_name: str = "adk_agent",
    default_user_id: str = "default_user",
) -> list[Any]:
    """
    Returns ready-to-attach Google ADK tool functions (`recall_memory_context`,
    `commit_memory_episode`, `record_agent_decision_trace`) backed by either
    `RemoteCompositeMemoryService` (no DB credentials needed) or in-process `CompositeMemoryService`.
    Can be added alongside `PreloadMemoryTool()` in `LlmAgent(tools=[...])`.
    """

    async def recall_memory_context(
        query: str,
        as_of_timestamp: str | None = None,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Search composite memory (Bi-Temporal Knowledge Graph + Episodic Memory), optionally at a historical point in time (`as_of_timestamp`)."""
        resp = await memory_service.search_memory(  # type: ignore[attr-defined]
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_timestamp,
        )
        blocks = []
        for m in resp.memories:
            if getattr(m, "content", None) and getattr(m.content, "parts", None):
                text = "\n".join(
                    p.text for p in m.content.parts if getattr(p, "text", None)
                )
                blocks.append({"author": m.author, "timestamp": m.timestamp, "text": text})
        return {"query": query, "as_of": as_of_timestamp, "memories": blocks}

    async def commit_memory_episode(
        fact_or_observation: str,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Explicitly commit an important observation or domain fact into Episodic Memory and the Bi-Temporal Knowledge Graph."""
        ev = Event(
            author="agent",
            content=types.Content(
                role="user", parts=[types.Part.from_text(text=fact_or_observation)]
            ),
        )
        await memory_service.add_events_to_memory(  # type: ignore[attr-defined]
            app_name=app_name,
            user_id=user_id,
            events=[ev],
        )
        return {"status": "committed", "app_name": app_name}

    return [recall_memory_context, commit_memory_episode]
