from __future__ import annotations

import asyncio
import logging
from typing import Any, Mapping, Sequence
from urllib.parse import quote, urlencode

import httpx

from .adapters.session_stores import StaleSessionRevisionError
from .models import (
    ActiveSessionTurn,
    AppMemoryManifest,
    DomainPackSpec,
    ExtractionMode,
    ExtractionProfile,
    HydratedPromptResponse,
    IntentRouteDecision,
    IntentRouteSpec,
    ManagedSessionRecord,
    ReasoningTraceStep,
    SemanticCacheEntry,
)
from .service import BaseMemoryService, Event, MemoryEntry, SearchMemoryResponse, Session, types

# Graceful ADK BaseSessionService import so `CompositeAdkSessionService` is a real Google ADK `BaseSessionService`
try:
    from google.adk.sessions.base_session_service import (  # type: ignore
        BaseSessionService as _AdkSessionServiceBase,
        GetSessionConfig,
        ListSessionsResponse,
    )
    from google.adk.sessions.state import State as _AdkState  # type: ignore

    HAS_ADK_SESSIONS = True
except ImportError:
    HAS_ADK_SESSIONS = False

    class GetSessionConfig:  # type: ignore
        def __init__(
            self,
            num_recent_events: int | None = None,
            after_timestamp: float | None = None,
        ):
            self.num_recent_events = num_recent_events
            self.after_timestamp = after_timestamp

    class ListSessionsResponse:  # type: ignore
        def __init__(self, sessions: list[Any] | None = None):
            self.sessions = list(sessions or [])

    class _AdkState:  # type: ignore
        TEMP_PREFIX = "temp:"

    class _AdkSessionServiceBase:  # type: ignore
        async def append_event(self, session: Any, event: Any) -> Any:
            if getattr(event, "partial", False):
                return event
            actions = getattr(event, "actions", None)
            state_delta = getattr(actions, "state_delta", None) if actions else None
            if state_delta and actions is not None and hasattr(session, "state"):
                for k, v in list(state_delta.items()):
                    if str(k).startswith("temp:"):
                        session.state[k] = v
                trimmed = {
                    k: v for k, v in state_delta.items() if not str(k).startswith("temp:")
                }
                actions.state_delta = trimmed
                for k, v in trimmed.items():
                    session.state[k] = v
            session.events.append(event)
            return event

        async def flush(self) -> None:
            return None

# Graceful ADK BasePlugin import so `CompositeMemoryAdkPlugin` is a real Google ADK `BasePlugin`
try:
    from google.adk.plugins.base_plugin import BasePlugin as _AdkPluginBase  # type: ignore
except ImportError:

    class _AdkPluginBase:  # type: ignore
        def __init__(self, name: str = "composite_memory_plugin"):
            self.name = name

        async def close(self) -> None:
            return None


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

    async def check_readiness(self) -> dict[str, Any]:
        """Probes live backend readiness via `GET /readyz` (returns structured JSON for both HTTP 200 and 503)."""
        if self._external_client is not None:
            resp = await self._external_client.request(
                "GET", f"{self.base_url}/readyz", headers=self._headers()
            )
        else:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.request(
                    "GET", f"{self.base_url}/readyz", headers=self._headers()
                )
        if resp.status_code not in (200, 503):
            resp.raise_for_status()
        return resp.json()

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

    async def replay_dead_letter_outbox(
        self, tenant_id: str = "*", limit: int = 100
    ) -> dict[str, Any]:
        """Re-queues DEAD_LETTER outbox entries back to PENDING (`POST /v1/outbox/replay-dlq`, requires global PLATFORM_ADMIN)."""
        return await self._request(
            "POST",
            "/v1/outbox/replay-dlq",
            {"tenant_id": tenant_id, "limit": limit},
        )

    async def get_background_tasks_status(self) -> dict[str, Any]:
        """Inspects app-managed background queue workers, outbox relay, and Auto-Dreaming status (`GET /v1/tasks/status`)."""
        return await self._request("GET", "/v1/tasks/status")

    async def list_background_tasks(
        self,
        *,
        tenant_id: str | None = None,
        app_name: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Lists tenant-scoped background jobs (`GET /v1/tasks`)."""
        from urllib.parse import urlencode

        params: dict[str, Any] = {"limit": limit}
        if tenant_id:
            params["tenant_id"] = tenant_id
        if app_name:
            params["app_name"] = app_name
        if status:
            params["status"] = status
        return await self._request("GET", f"/v1/tasks?{urlencode(params)}")

    async def get_background_task(self, task_id: str) -> dict[str, Any]:
        """Fetches status and result of a specific managed background task (`GET /v1/tasks/{task_id}`)."""
        return await self._request("GET", f"/v1/tasks/{task_id}")

    async def retry_background_task(self, task_id: str) -> dict[str, Any]:
        """Re-queues a failed background task (`POST /v1/tasks/{task_id}/retry`)."""
        return await self._request("POST", f"/v1/tasks/{task_id}/retry")

    async def trigger_auto_dream(
        self,
        *,
        app_name: str | None = None,
        tenant_id: str | None = None,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Triggers or enqueues a 7-Stage Auto-Dreaming consolidation cycle (`POST /v1/tasks/dream`)."""
        return await self._request(
            "POST",
            "/v1/tasks/dream",
            {"app_name": app_name, "tenant_id": tenant_id, "wait": wait},
        )

    async def add_session_to_memory(self, session: Session) -> None:
        await self.add_events_to_memory(
            app_name=session.app_name,
            user_id=session.user_id,
            events=session.events,
            session_id=session.id,
        )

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
        extract_atomic_facts: bool = False,
        consolidate_concepts: bool = True,
        background: bool = False,
    ) -> dict[str, Any] | None:
        serialized_events = []
        for ev in events:
            ev_content = getattr(ev, "content", None)
            ev_parts = getattr(ev_content, "parts", None) if ev_content is not None else None
            if not ev_parts:
                continue
            text_parts = [str(p.text) for p in ev_parts if getattr(p, "text", None)]
            if text_parts:
                serialized_events.append(
                    {
                        "author": getattr(ev, "author", None) or "agent",
                        "text": "\n".join(text_parts),
                    }
                )
        if not serialized_events:
            return None

        mode_str = (
            extraction_mode.value
            if isinstance(extraction_mode, ExtractionMode)
            else extraction_mode
        )
        profile_str = (
            extraction_profile.value
            if isinstance(extraction_profile, ExtractionProfile)
            else extraction_profile
        )
        return await self._request(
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
                "extraction_profile": profile_str,
                "segment_topically": segment_topically,
                "extract_atomic_facts": extract_atomic_facts,
                "consolidate_concepts": consolidate_concepts,
                "background": background,
            },
        )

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
        extraction_profile: ExtractionProfile | str | None = None,
        segment_topically: bool = False,
        extract_atomic_facts: bool = False,
        consolidate_concepts: bool = True,
    ) -> dict[str, Any] | None:
        """Submits turn ingestion to the remote server's managed `BackgroundTaskManager` (`background=True`)."""
        return await self.add_events_to_memory(
            app_name=app_name,
            user_id=user_id,
            events=events,
            session_id=session_id,
            custom_metadata=custom_metadata,
            defer_extraction=defer_extraction,
            extraction_mode=extraction_mode,
            extraction_profile=extraction_profile,
            segment_topically=segment_topically,
            extract_atomic_facts=extract_atomic_facts,
            consolidate_concepts=consolidate_concepts,
            background=True,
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

    async def delete_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memory_id: str | None = None,
    ) -> None:
        """Google ADK 2.x `BaseMemoryService.delete_memory` contract over REST."""
        if memory_id:
            await self.delete_user_memory(
                app_name=app_name,
                user_id=user_id,
                episode_id=memory_id,
                actor="adk_remote_memory_service",
                reason="Deleted via ADK BaseMemoryService.delete_memory",
            )
        else:
            await self.purge_user_lineage(app_name=app_name, user_id=user_id)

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
            preset=preset,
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
        preset: str | None = None,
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
                "max_hydration_tokens": max_hydration_tokens,
                "hydrate_session_window": hydrate_session_window,
                "chronological_order": chronological_order,
                "topics": list(topics) if topics else None,
                "entities": list(entities) if entities else None,
                "created_after": created_after,
                "created_before": created_before,
                "session_id": session_id,
                "recency_weight": recency_weight,
                "recency_half_life_days": recency_half_life_days,
                "decay_mode": decay_mode,
                "record_rehearsal": record_rehearsal,
                "preset": preset,
            },
        )
        entries: list[MemoryEntry] = []
        for item in data.get("memories", []):
            entry_kwargs: dict[str, Any] = {
                "author": item.get("author", "memory"),
                "timestamp": item.get("timestamp"),
                "content": types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=item.get("text", ""))],
                ),
            }
            if item.get("id") and (
                not hasattr(MemoryEntry, "model_fields")
                or "id" in getattr(MemoryEntry, "model_fields", {})
            ):
                entry_kwargs["id"] = item.get("id")
            entries.append(MemoryEntry(**entry_kwargs))
        return SearchMemoryResponse(memories=entries), list(data.get("retrieval_trace", []))

    async def record_decision_trace(
        self,
        *,
        app_name: str,
        user_id: str,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
        background: bool = False,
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
                "background": background,
            },
        )

    async def enqueue_decision_trace(
        self,
        *,
        app_name: str,
        user_id: str,
        run_id: str,
        session_id: str,
        steps: Sequence[ReasoningTraceStep],
    ) -> dict[str, Any]:
        """Submits Tier-3 decision trace persistence to the remote server's managed background queue."""
        return await self.record_decision_trace(
            app_name=app_name,
            user_id=user_id,
            run_id=run_id,
            session_id=session_id,
            steps=steps,
            background=True,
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
        qs = urlencode(
            {
                "min_episodes_to_compact": min_episodes_to_compact,
                "min_overflow_confidence": min_overflow_confidence,
            }
        )
        return await self._request("POST", f"/v1/maintenance/run?{qs}")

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
        retrieval_strategy: str = "harmonic_rrf",
        topics: Sequence[str] | None = None,
        entities: Sequence[str] | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        recency_weight: float | None = None,
        decay_mode: str | None = None,
        record_rehearsal: bool | None = None,
    ) -> HydratedPromptResponse:
        """Single-call 5-layer token-budgeted prompt hydration over REST (`POST /v1/memory/prompt`)."""
        data = await self._request(
            "POST",
            "/v1/memory/prompt",
            {
                "app_name": app_name,
                "user_id": user_id,
                "query": query,
                "session_id": session_id,
                "max_tokens": max_tokens,
                "max_recent_turns": max_recent_turns,
                "base_system_prompt": base_system_prompt,
                "check_semantic_cache": check_semantic_cache,
                "retrieval_strategy": retrieval_strategy,
                "topics": list(topics) if topics else None,
                "entities": list(entities) if entities else None,
                "created_after": created_after,
                "created_before": created_before,
                "recency_weight": recency_weight,
                "decay_mode": decay_mode,
                "record_rehearsal": record_rehearsal,
            },
        )
        return HydratedPromptResponse.model_validate(data)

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
        data = await self._request(
            "POST",
            "/v1/router/routes",
            {
                "app_name": app_name,
                "intent_name": intent_name,
                "utterances": utterances,
                "target_handler": target_handler,
                "min_similarity": min_similarity,
                "metadata": metadata or {},
            },
        )
        return IntentRouteSpec.model_validate(data.get("route", data))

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
        data = await self._request(
            "POST",
            "/v1/router/classify",
            {
                "app_name": app_name,
                "user_id": user_id,
                "query": query,
                "check_cache": check_cache,
                "playbook_threshold": playbook_threshold,
                "cache_threshold": cache_threshold,
            },
        )
        return IntentRouteDecision.model_validate(data)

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
        data = await self._request(
            "POST",
            "/v1/cache/store",
            {
                "app_name": app_name,
                "user_id": user_id,
                "query": query,
                "response_text": response_text,
                "referenced_entities": list(referenced_entities),
                "ttl_seconds": ttl_seconds,
                "metadata": metadata or {},
            },
        )
        return SemanticCacheEntry.model_validate(data.get("entry", data))

    async def lookup_semantic_cache(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
        similarity_threshold: float | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/cache/lookup",
            {
                "app_name": app_name,
                "user_id": user_id,
                "query": query,
                "similarity_threshold": similarity_threshold,
            },
        )

    async def invalidate_semantic_cache(
        self,
        *,
        app_name: str,
        user_id: str | None = None,
        entity_names: Sequence[str] = (),
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/cache/invalidate",
            {
                "app_name": app_name,
                "user_id": user_id,
                "entity_names": list(entity_names),
            },
        )

    async def create_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: dict[str, Any] | None = None,
        session_id: str | None = None,
        ttl_seconds: int | None = None,
    ) -> ManagedSessionRecord:
        data = await self._request(
            "POST",
            "/v1/sessions",
            {
                "app_name": app_name,
                "user_id": user_id,
                "state": state or {},
                "session_id": session_id,
                "ttl_seconds": ttl_seconds,
            },
        )
        return ManagedSessionRecord.model_validate(data.get("session", data))

    async def upsert_managed_session_checkpoint(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        checkpoint_blob_b64: str,
        expected_revision: int | None = None,
        events: Sequence[ActiveSessionTurn] | None = None,
        rolling_summary: str | None = None,
        compacted_event_count: int | None = None,
        consolidated_event_count: int | None = None,
        state: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
    ) -> ManagedSessionRecord:
        """
        Atomically persists a LangGraph/agent session checkpoint over REST (`PUT /v1/sessions/{session_id}/checkpoint`)
        with optimistic Compare-And-Swap (`expected_revision`). Raises `StaleSessionRevisionError` on HTTP 409.
        """
        from urllib.parse import quote as _quote

        safe_sid = _quote(session_id, safe="")
        try:
            data = await self._request(
                "PUT",
                f"/v1/sessions/{safe_sid}/checkpoint",
                {
                    "app_name": app_name,
                    "user_id": user_id,
                    "checkpoint_blob_b64": checkpoint_blob_b64,
                    "expected_revision": expected_revision,
                    "events": (
                        [e.model_dump(mode="json") for e in events]
                        if events is not None
                        else None
                    ),
                    "rolling_summary": rolling_summary,
                    "compacted_event_count": compacted_event_count,
                    "consolidated_event_count": consolidated_event_count,
                    "state": state,
                    "ttl_seconds": ttl_seconds,
                },
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 409:
                raise StaleSessionRevisionError(
                    session_id,
                    int(expected_revision or 0),
                    None,
                ) from exc
            raise
        return ManagedSessionRecord.model_validate(data.get("session", data))

    async def upsert_session_checkpoint(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        checkpoint_blob_b64: str,
        expected_revision: int | None = None,
        events: Sequence[ActiveSessionTurn] | None = None,
        rolling_summary: str | None = None,
        compacted_event_count: int | None = None,
        consolidated_event_count: int | None = None,
        state: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
    ) -> ManagedSessionRecord:
        return await self.upsert_managed_session_checkpoint(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            checkpoint_blob_b64=checkpoint_blob_b64,
            expected_revision=expected_revision,
            events=events,
            rolling_summary=rolling_summary,
            compacted_event_count=compacted_event_count,
            consolidated_event_count=consolidated_event_count,
            state=state,
            ttl_seconds=ttl_seconds,
        )

    async def get_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> ManagedSessionRecord | None:
        from urllib.parse import quote as _quote, urlencode

        safe_sid = _quote(session_id, safe="")
        qs = urlencode({"app_name": app_name, "user_id": user_id})
        try:
            data = await self._request("GET", f"/v1/sessions/{safe_sid}?{qs}")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise
        return ManagedSessionRecord.model_validate(data.get("session", data))

    async def list_managed_sessions(
        self,
        *,
        app_name: str,
        user_id: str | None = None,
    ) -> list[ManagedSessionRecord]:
        from urllib.parse import urlencode

        params: dict[str, str] = {"app_name": app_name}
        if user_id is not None:
            params["user_id"] = user_id
        data = await self._request("GET", f"/v1/sessions?{urlencode(params)}")
        return [ManagedSessionRecord.model_validate(s) for s in data.get("sessions", [])]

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
    ) -> ManagedSessionRecord:
        from urllib.parse import quote as _quote

        safe_sid = _quote(session_id, safe="")
        data = await self._request(
            "POST",
            f"/v1/sessions/{safe_sid}/events",
            {
                "app_name": app_name,
                "user_id": user_id,
                "turn": turn.model_dump(mode="json"),
                "state_update": state_update or {},
                "max_verbatim_events": max_verbatim_events,
                "max_window_tokens": max_window_tokens,
                "auto_consolidate_every_n": auto_consolidate_every_n,
                "consolidate_in_background": consolidate_in_background,
                "ttl_seconds": ttl_seconds,
            },
        )
        return ManagedSessionRecord.model_validate(data.get("session", data))

    async def consolidate_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        background: bool = False,
    ) -> dict[str, Any]:
        from urllib.parse import quote as _quote

        safe_sid = _quote(session_id, safe="")
        return await self._request(
            "POST",
            f"/v1/sessions/{safe_sid}/consolidate",
            {"app_name": app_name, "user_id": user_id, "background": background},
        )

    async def delete_managed_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        consolidate_before_delete: bool = True,
    ) -> bool:
        from urllib.parse import quote as _quote, urlencode

        safe_sid = _quote(session_id, safe="")
        qs = urlencode(
            {
                "app_name": app_name,
                "user_id": user_id,
                "consolidate_before_delete": str(consolidate_before_delete).lower(),
            }
        )
        data = await self._request("DELETE", f"/v1/sessions/{safe_sid}?{qs}")
        return bool(data.get("deleted", True))

    async def get_managed_user_state(
        self, *, app_name: str, user_id: str
    ) -> dict[str, Any]:
        from urllib.parse import urlencode

        qs = urlencode({"app_name": app_name, "user_id": user_id})
        data = await self._request("GET", f"/v1/sessions/user-state?{qs}")
        return dict(data.get("user_state", {}))

    async def upsert_managed_user_state(
        self, *, app_name: str, user_id: str, state_patch: dict[str, Any]
    ) -> dict[str, Any]:
        data = await self._request(
            "PUT",
            "/v1/sessions/user-state",
            {"app_name": app_name, "user_id": user_id, "state_patch": state_patch},
        )
        return dict(data.get("user_state", {}))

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
        self,
        app_name: str,
        user_id: str,
        include_expired: bool = False,
        include_archived: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Lists stored episodic & cognitive memories for inspection via REST."""
        from urllib.parse import urlencode

        qs = urlencode(
            {
                "app_name": app_name,
                "user_id": user_id,
                "include_expired": str(include_expired).lower(),
                "include_archived": str(include_archived).lower(),
                "limit": limit,
            }
        )
        res = await self._request("GET", f"/v1/memory/items?{qs}")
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
        qs = urlencode(
            {
                "app_name": app_name,
                "user_id": user_id,
                "actor": actor,
                "reason": reason,
            }
        )
        return await self._request(
            "DELETE",
            f"/v1/memory/items/{quote(str(episode_id), safe='')}?{qs}",
        )

    async def get_memory_revisions(
        self, app_name: str | None = None, user_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Fetches immutable memory revision history over REST."""
        q_dict: dict[str, Any] = {"limit": limit}
        if app_name:
            q_dict["app_name"] = app_name
        if user_id:
            q_dict["user_id"] = user_id
        res = await self._request("GET", "/v1/memory/revisions?" + urlencode(q_dict))
        return list(res.get("revisions", []))

    async def get_working_memory_blocks(
        self, app_name: str, user_id: str
    ) -> list[dict[str, Any]]:
        """Lists Letta-style Core Working Memory Blocks for a user/app over REST."""
        qs = urlencode({"app_name": app_name, "user_id": user_id})
        res = await self._request("GET", f"/v1/memory/blocks?{qs}")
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
# NATIVE GOOGLE ADK `BasePlugin`, LIFECYCLE CALLBACKS & EXPLICIT AGENT TOOLS
# ============================================================================
def _extract_adk_content_text(content: Any) -> str:
    if content is None:
        return ""
    parts = getattr(content, "parts", None) or []
    texts = [str(p.text) for p in parts if getattr(p, "text", None)]
    return "\n".join(texts).strip()


class CompositeMemoryAdkPlugin(_AdkPluginBase):
    """
    Zero-Boilerplate Native Google ADK `BasePlugin` (`Runner(..., plugins=[CompositeMemoryAdkPlugin(...)])`).

    Automatically orchestrates the complete 3-Tier Composite Memory lifecycle across every ADK turn:
      1. **`before_model_callback`**: Extracts the active user query, executes 3-tier hybrid recall
         (Working Memory Blocks + Procedural Playbooks + 2-Hop Bi-Temporal Graph + Dual-Fidelity
         Episodic / Iterative Policy) once per invocation, injects grounded context via
         `llm_request.append_instructions([...])`, and writes `state["composite_memory_context"]`.
      2. **`after_tool_callback`**: Captures every ADK tool execution (`tool.name`, args, result)
         into an invocation-scoped `ReasoningTraceStep` trajectory (enabling Stage-5 Procedural
         Auto-Dreaming to synthesize reusable SOP playbooks automatically).
      3. **`after_run_callback` / `after_agent_callback`**: Slices only newly appended `session.events`
         since the last commit cursor and submits turn ingestion + captured tool traces to the
         app-managed `BackgroundTaskManager` (`background_commit=True`) or commits inline
         (`background_commit=False`).
    """

    def __init__(
        self,
        memory_service: Any,
        *,
        name: str = "composite_memory_plugin",
        default_app_name: str | None = None,
        default_user_id: str = "default_user",
        auto_recall: bool = True,
        auto_commit: bool = True,
        auto_record_tool_traces: bool = True,
        background_commit: bool = True,
        extraction_mode: ExtractionMode | str | None = None,
        segment_topically: bool = False,
        extract_atomic_facts: bool = False,
        retrieval_strategy: str = "harmonic_rrf",
        max_hops: int = 2,
        decompose_query: bool = False,
        hydrate_parent_segments: bool = False,
        max_hydration_tokens: int | str | None = "auto",
        drain_on_close: bool = True,
    ):
        super().__init__(name=name)
        self.memory_service = memory_service
        self.default_app_name = default_app_name
        self.default_user_id = default_user_id
        self.auto_recall = auto_recall
        self.auto_commit = auto_commit
        self.auto_record_tool_traces = auto_record_tool_traces
        self.background_commit = background_commit
        self.extraction_mode = extraction_mode
        self.segment_topically = segment_topically
        self.extract_atomic_facts = extract_atomic_facts
        self.retrieval_strategy = retrieval_strategy
        self.max_hops = max_hops
        self.decompose_query = decompose_query
        self.hydrate_parent_segments = hydrate_parent_segments
        self.max_hydration_tokens = max_hydration_tokens
        self.drain_on_close = drain_on_close

        self._recalled_invocations: set[str] = set()
        self._committed_invocations: set[str] = set()
        self._session_event_cursors: dict[tuple[str, str, str], int] = {}
        self._invocation_trace_steps: dict[str, list[ReasoningTraceStep]] = {}
        self.submitted_task_ids: list[str] = []

    def _resolve_ids(self, ctx_obj: Any) -> tuple[str, str, str, str]:
        session = getattr(ctx_obj, "session", None)
        raw_app = (
            self.default_app_name
            or getattr(session, "app_name", None)
            or getattr(ctx_obj, "agent_name", None)
            or "adk_agent"
        )
        user_id = str(
            getattr(ctx_obj, "user_id", None)
            or getattr(session, "user_id", None)
            or self.default_user_id
        )
        session_id = str(getattr(session, "id", None) or "adk_session")
        inv_id = str(
            getattr(ctx_obj, "invocation_id", None)
            or getattr(ctx_obj, "run_id", None)
            or f"inv_{session_id}_{len(getattr(session, 'events', []) or [])}"
        )
        return str(raw_app), user_id, session_id, inv_id

    async def before_model_callback(
        self, *, callback_context: Any, llm_request: Any
    ) -> Any:
        if not self.auto_recall:
            return None
        app_name, user_id, _session_id, inv_id = self._resolve_ids(callback_context)
        if inv_id in self._recalled_invocations:
            return None

        query = _extract_adk_content_text(getattr(callback_context, "user_content", None))
        if not query:
            for c in reversed(getattr(llm_request, "contents", None) or []):
                if getattr(c, "role", "user") == "user":
                    query = _extract_adk_content_text(c)
                    if query:
                        break
        if not query:
            return None

        self._recalled_invocations.add(inv_id)
        if len(self._recalled_invocations) > 1000:
            self._recalled_invocations.clear()
            self._recalled_invocations.add(inv_id)

        resp = await self.memory_service.search_memory(
            app_name=app_name,
            user_id=user_id,
            query=query,
            max_hops=self.max_hops,
            retrieval_strategy=self.retrieval_strategy,
            decompose_query=self.decompose_query,
            hydrate_parent_segments=self.hydrate_parent_segments,
            max_hydration_tokens=self.max_hydration_tokens if self.hydrate_parent_segments else None,
        )
        blocks: list[str] = []
        for m in resp.memories:
            txt = _extract_adk_content_text(getattr(m, "content", None))
            if txt:
                blocks.append(txt)
        combined = "\n\n".join(blocks)
        state = getattr(callback_context, "state", None)
        if state is not None and hasattr(state, "__setitem__"):
            state["composite_memory_context"] = combined

        if combined and hasattr(llm_request, "append_instructions"):
            llm_request.append_instructions(
                [
                    "Ground your response in the following 3-Tier Composite Memory context "
                    "(Working Memory + Procedural Playbooks + Bi-Temporal Knowledge Graph + Episodic Memory):\n"
                    f"{combined}"
                ]
            )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: Any,
    ) -> dict[str, Any] | None:
        if not self.auto_record_tool_traces:
            return None
        import json

        _app, _uid, _sid, inv_id = self._resolve_ids(tool_context)
        steps = self._invocation_trace_steps.setdefault(inv_id, [])
        tool_name = str(getattr(tool, "name", None) or getattr(tool, "__name__", None) or tool)
        try:
            in_sum = json.dumps(tool_args, default=str)[:300]
        except (TypeError, ValueError, OverflowError):
            in_sum = str(tool_args)[:300]
        try:
            out_sum = json.dumps(result, default=str)[:300]
        except (TypeError, ValueError, OverflowError):
            out_sum = str(result)[:300]
        steps.append(
            ReasoningTraceStep(
                step_index=len(steps) + 1,
                tool_name=tool_name,
                tool_input_summary=in_sum,
                tool_output_summary=out_sum,
                touched_vertex_ids=[],
            )
        )
        return None

    async def _commit_from_context(self, ctx_obj: Any) -> None:
        if not self.auto_commit:
            return
        app_name, user_id, session_id, inv_id = self._resolve_ids(ctx_obj)
        if inv_id in self._committed_invocations:
            return

        session = getattr(ctx_obj, "session", None)
        sess_state = getattr(session, "state", None)
        all_events = list(getattr(session, "events", None) or [])
        cursor_key = (app_name, user_id, session_id)
        durable_key = f"_adk_cursor:{session_id}"
        persisted_cursor = 0
        if sess_state is not None and hasattr(sess_state, "get"):
            try:
                persisted_cursor = int(
                    sess_state.get("_adk_memory_ingested_cursor", 0) or 0
                )
            except (TypeError, ValueError):
                persisted_cursor = 0
        if (
            persisted_cursor == 0
            and cursor_key not in self._session_event_cursors
            and hasattr(self.memory_service, "get_managed_user_state")
        ):
            try:
                u_state = await getattr(self.memory_service, "get_managed_user_state")(
                    app_name=app_name, user_id=user_id
                )
                persisted_cursor = int((u_state or {}).get(durable_key, 0) or 0)
            except Exception:
                persisted_cursor = 0
        prev_idx = max(self._session_event_cursors.get(cursor_key, 0), persisted_cursor)
        if prev_idx > len(all_events):
            prev_idx = 0
        delta_events = [
            ev
            for ev in all_events[prev_idx:]
            if _extract_adk_content_text(getattr(ev, "content", None))
        ]
        user_content = getattr(ctx_obj, "user_content", None)
        if not delta_events and user_content is not None and _extract_adk_content_text(user_content):
            delta_events = [Event(author="user", content=user_content)]

        new_cursor = len(all_events)
        self._session_event_cursors[cursor_key] = new_cursor
        if sess_state is not None and hasattr(sess_state, "__setitem__"):
            try:
                sess_state["_adk_memory_ingested_cursor"] = new_cursor
            except Exception:
                pass
        if new_cursor > 0 and hasattr(self.memory_service, "upsert_managed_user_state"):
            try:
                await getattr(self.memory_service, "upsert_managed_user_state")(
                    app_name=app_name,
                    user_id=user_id,
                    state_patch={durable_key: new_cursor},
                )
            except Exception:
                pass
        self._committed_invocations.add(inv_id)
        trace_steps = self._invocation_trace_steps.pop(inv_id, [])

        if delta_events:
            if self.background_commit and hasattr(
                self.memory_service, "enqueue_events_to_memory"
            ):
                rec = await self.memory_service.enqueue_events_to_memory(
                    app_name=app_name,
                    user_id=user_id,
                    events=delta_events,
                    session_id=session_id,
                    extraction_mode=self.extraction_mode,
                    segment_topically=self.segment_topically,
                    extract_atomic_facts=self.extract_atomic_facts,
                )
                task_id = (
                    rec.get("task_id")
                    if isinstance(rec, dict)
                    else getattr(rec, "task_id", None)
                )
                if task_id:
                    self.submitted_task_ids.append(str(task_id))
            else:
                await self.memory_service.add_events_to_memory(
                    app_name=app_name,
                    user_id=user_id,
                    events=delta_events,
                    session_id=session_id,
                    extraction_mode=self.extraction_mode,
                    segment_topically=self.segment_topically,
                    extract_atomic_facts=self.extract_atomic_facts,
                )

        if trace_steps:
            if self.background_commit and hasattr(
                self.memory_service, "enqueue_decision_trace"
            ):
                rec_tr = await self.memory_service.enqueue_decision_trace(
                    app_name=app_name,
                    user_id=user_id,
                    run_id=inv_id,
                    session_id=session_id,
                    steps=trace_steps,
                )
                task_id = (
                    rec_tr.get("task_id")
                    if isinstance(rec_tr, dict)
                    else getattr(rec_tr, "task_id", None)
                )
                if task_id:
                    self.submitted_task_ids.append(str(task_id))
            elif hasattr(self.memory_service, "record_decision_trace"):
                await self.memory_service.record_decision_trace(
                    app_name=app_name,
                    user_id=user_id,
                    run_id=inv_id,
                    session_id=session_id,
                    steps=trace_steps,
                )

    async def after_run_callback(self, *, invocation_context: Any) -> None:
        await self._commit_from_context(invocation_context)
        return None

    async def after_agent_callback(
        self, *, agent: Any = None, callback_context: Any
    ) -> Any:
        _ = agent
        await self._commit_from_context(callback_context)
        return None

    async def close(self) -> None:
        if self.drain_on_close and hasattr(
            self.memory_service, "drain_background_tasks"
        ):
            await self.memory_service.drain_background_tasks(timeout_sec=10.0)


def create_adk_memory_callbacks(
    memory_service: Any,
    *,
    default_app_name: str | None = None,
    default_user_id: str = "default_user",
    background_commit: bool = True,
    extraction_mode: ExtractionMode | str | None = None,
    segment_topically: bool = False,
    extract_atomic_facts: bool = False,
    retrieval_strategy: str = "harmonic_rrf",
) -> dict[str, Any]:
    """
    Returns ready-to-unpack `LlmAgent` callbacks (`LlmAgent(..., **create_adk_memory_callbacks(service))`)
    backed by `CompositeMemoryAdkPlugin`.
    """
    plugin = CompositeMemoryAdkPlugin(
        memory_service,
        default_app_name=default_app_name,
        default_user_id=default_user_id,
        background_commit=background_commit,
        extraction_mode=extraction_mode,
        segment_topically=segment_topically,
        extract_atomic_facts=extract_atomic_facts,
        retrieval_strategy=retrieval_strategy,
    )

    async def _before_model(callback_context: Any, llm_request: Any) -> Any:
        return await plugin.before_model_callback(
            callback_context=callback_context, llm_request=llm_request
        )

    async def _after_tool(
        tool: Any, tool_args: dict[str, Any], tool_context: Any, tool_response: Any
    ) -> Any:
        return await plugin.after_tool_callback(
            tool=tool,
            tool_args=tool_args,
            tool_context=tool_context,
            result=tool_response,
        )

    async def _after_agent(callback_context: Any) -> Any:
        return await plugin.after_agent_callback(callback_context=callback_context)

    return {
        "before_model_callback": _before_model,
        "after_tool_callback": _after_tool,
        "after_agent_callback": _after_agent,
    }


async def non_blocking_memory_commit_callback(callback_context: Any) -> None:
    """
    Google ADK `after_agent_callback`.
    Commits the latest user + agent turn delta via the managed `BackgroundTaskManager`
    when available (falling back to `callback_context.add_events_to_memory`).
    """
    session = getattr(callback_context, "session", None)
    if not session or not getattr(session, "events", None):
        return None
    recent_events = session.events[-2:]
    if not recent_events:
        return None

    inv_ctx = (
        callback_context.get_invocation_context()
        if hasattr(callback_context, "get_invocation_context")
        else getattr(callback_context, "_invocation_context", None)
    )
    mem_svc = getattr(inv_ctx, "memory_service", None) if inv_ctx is not None else None
    if mem_svc is not None and hasattr(mem_svc, "enqueue_events_to_memory"):
        await mem_svc.enqueue_events_to_memory(
            app_name=getattr(session, "app_name", "adk_agent"),
            user_id=getattr(session, "user_id", "default_user"),
            events=recent_events,
            session_id=getattr(session, "id", "default_session"),
        )
        return None

    if hasattr(callback_context, "add_events_to_memory"):
        asyncio.create_task(callback_context.add_events_to_memory(events=recent_events))
    return None


def get_adk_memory_tools(
    memory_service: BaseMemoryService,
    default_app_name: str = "adk_agent",
    default_user_id: str = "default_user",
) -> list[Any]:
    """
    Returns ready-to-attach Google ADK tool functions (`recall_memory_context`,
    `commit_memory_episode`, `check_memory_answerable`, `ingest_memory_document`,
    `edit_working_memory_block`, `record_agent_decision_trace`, `trigger_memory_dream`)
    backed by either `RemoteCompositeMemoryService` or in-process `CompositeMemoryService`.
    """
    import uuid

    async def recall_memory_context(
        query: str,
        as_of_timestamp: str | None = None,
        retrieval_strategy: str = "harmonic_rrf",
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Search 3-Tier Composite Memory (Playbooks + Bi-Temporal Knowledge Graph + Episodic Memory), optionally at a historical timestamp."""
        resp = await getattr(memory_service, "search_memory")(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_timestamp,
            retrieval_strategy=retrieval_strategy,
        )
        blocks = []
        for m in resp.memories:
            m_content = getattr(m, "content", None)
            m_parts = getattr(m_content, "parts", None) if m_content is not None else None
            if m_parts:
                text = "\n".join(
                    str(p.text) for p in m_parts if getattr(p, "text", None)
                )
                blocks.append({"author": m.author, "timestamp": m.timestamp, "text": text})
        return {"query": query, "as_of": as_of_timestamp, "memories": blocks}

    async def commit_memory_episode(
        fact_or_observation: str,
        background: bool = False,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Explicitly commit an important observation or domain fact into Episodic, Semantic, and Bi-Temporal Graph Memory."""
        ev = Event(
            author="agent",
            content=types.Content(
                role="user", parts=[types.Part.from_text(text=fact_or_observation)]
            ),
        )
        if background and hasattr(memory_service, "enqueue_events_to_memory"):
            rec = await getattr(memory_service, "enqueue_events_to_memory")(
                app_name=app_name, user_id=user_id, events=[ev]
            )
            tid = rec.get("task_id") if isinstance(rec, dict) else getattr(rec, "task_id", None)
            return {"status": "queued", "task_id": tid, "app_name": app_name}
        await memory_service.add_events_to_memory(  # type: ignore[attr-defined]
            app_name=app_name,
            user_id=user_id,
            events=[ev],
        )
        return {"status": "committed", "app_name": app_name}

    async def check_memory_answerable(
        query: str,
        as_of_timestamp: str | None = None,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Pre-flight check verifying whether governed ontology and 3-tier memory cover the concepts in `query`."""
        return await getattr(memory_service, "check_answerable")(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_timestamp,
        )

    async def ingest_memory_document(
        document_title: str,
        content: str,
        filename: str = "document.md",
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Ingest a structured document or Markdown SOP runbook into Episodic Memory, Ontology Graph, and Procedural Playbooks."""
        res = await getattr(memory_service, "ingest_document")(
            app_name=app_name,
            user_id=user_id,
            document_title=document_title,
            content=content,
            filename=filename,
        )
        return res if isinstance(res, dict) else res.model_dump()

    async def edit_working_memory_block(
        label: str,
        value: str,
        mode: str = "replace",
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Pin, replace, or append a persistent Core Working Memory scratchpad block (`label` -> `value`)."""
        if hasattr(memory_service, "async_upsert_working_memory_block"):
            blk = await getattr(memory_service, "async_upsert_working_memory_block")(
                app_name=app_name, user_id=user_id, label=label, value=value, mode=mode
            )
            return blk.model_dump()
        return await getattr(memory_service, "upsert_working_memory_block")(
            app_name=app_name, user_id=user_id, label=label, value=value, mode=mode
        )

    async def record_agent_decision_trace(
        tool_name: str,
        input_summary: str,
        output_summary: str,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Record a Tier-3 procedural tool execution trace step."""
        run_id = f"adk_trace_{uuid.uuid4().hex[:10]}"
        step = ReasoningTraceStep(
            step_index=1,
            tool_name=tool_name,
            tool_input_summary=input_summary,
            tool_output_summary=output_summary,
        )
        await getattr(memory_service, "record_decision_trace")(
            app_name=app_name,
            user_id=user_id,
            run_id=run_id,
            session_id="adk_tool_session",
            steps=[step],
        )
        return {"status": "recorded", "run_id": run_id}

    async def trigger_memory_dream(
        wait: bool = False,
        app_name: str = default_app_name,
    ) -> dict[str, Any]:
        """Trigger or enqueue an Auto-Dreaming cognitive consolidation cycle for this app."""
        if hasattr(memory_service, "trigger_auto_dream"):
            return await getattr(memory_service, "trigger_auto_dream")(
                app_name=app_name, wait=wait
            )
        if wait:
            rep = await getattr(memory_service, "run_auto_dream_cycle")(
                triggered_by="adk_tool", app_name=app_name
            )
            return rep.model_dump()
        rec = await getattr(memory_service, "enqueue_auto_dream")(
            app_name=app_name, triggered_by="adk_tool"
        )
        return rec.model_dump()

    async def hydrate_memory_prompt(
        query: str,
        session_id: str | None = None,
        max_tokens: int = 2000,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Hydrate a single-call token-budgeted 5-layer prompt (Working Blocks + Playbooks + Bi-Temporal Graph + Recency Episodes + Rolling Session)."""
        res = await getattr(memory_service, "hydrate_session_prompt")(
            app_name=app_name,
            user_id=user_id,
            query=query,
            session_id=session_id,
            max_tokens=max_tokens,
        )
        return res if isinstance(res, dict) else res.model_dump()

    return [
        recall_memory_context,
        commit_memory_episode,
        check_memory_answerable,
        ingest_memory_document,
        edit_working_memory_block,
        record_agent_decision_trace,
        trigger_memory_dream,
        hydrate_memory_prompt,
    ]


class CompositeAdkSessionService(_AdkSessionServiceBase):
    """
    Durable Multi-Pod Google ADK `BaseSessionService` (`Runner(session_service=..., memory_service=...)`)
    backed by `CompositeMemoryService` (PostgreSQL RLS / Redis TTL / InMemory) or `RemoteCompositeMemoryService`.

    Provides:
      1. Durable cross-pod session & `user:*` state persistence (`create_session`, `get_session`, `list_sessions`, `delete_session`, `get_user_state`, `append_event`).
      2. Rolling Working-Window Compaction (`max_verbatim_events`, `max_window_tokens`, `inject_rolling_summary_event`).
      3. Zero-Config Session -> 4-Tier Long-Term Memory Promotion (`auto_consolidate_every_n`, `consolidate_in_background`, `consolidate_on_delete`).
    """

    def __init__(
        self,
        memory_service: Any,
        *,
        default_tenant_id: str | None = None,
        ttl_seconds: int | None = None,
        max_verbatim_events: int = 12,
        max_window_tokens: int = 2400,
        auto_consolidate_every_n: int = 4,
        consolidate_in_background: bool = False,
        consolidate_on_delete: bool = True,
        inject_rolling_summary_event: bool = True,
        summarizer_llm_fn: Any = None,
    ) -> None:
        self.memory_service = memory_service
        self.default_tenant_id = default_tenant_id
        self.ttl_seconds = ttl_seconds
        self.max_verbatim_events = max_verbatim_events
        self.max_window_tokens = max_window_tokens
        self.auto_consolidate_every_n = auto_consolidate_every_n
        self.consolidate_in_background = consolidate_in_background
        self.consolidate_on_delete = consolidate_on_delete
        self.inject_rolling_summary_event = inject_rolling_summary_event
        self.summarizer_llm_fn = summarizer_llm_fn

    def _qualify_app_name(self, app_name: str) -> str:
        if self.default_tenant_id and ":" not in app_name:
            return f"{self.default_tenant_id}:{app_name}"
        return app_name

    @staticmethod
    def _turn_to_adk_event(turn: ActiveSessionTurn) -> Event:
        if turn.raw_event_json and hasattr(Event, "model_validate"):
            try:
                return Event.model_validate(turn.raw_event_json)
            except (ValueError, TypeError, AttributeError) as exc:
                logger.debug("Fallback ADK Event reconstruction used: %s", exc)
        return Event(
            author=turn.author,
            content=types.Content(
                role=turn.role or "user",
                parts=[types.Part.from_text(text=turn.text)],
            ),
        )

    @staticmethod
    def _adk_event_to_turn(event: Event) -> ActiveSessionTurn:
        text_parts: list[str] = []
        role = "user"
        content = getattr(event, "content", None)
        if content is not None:
            role = str(getattr(content, "role", None) or "user")
            for p in getattr(content, "parts", None) or []:
                if getattr(p, "text", None):
                    text_parts.append(str(p.text))
                elif getattr(p, "function_call", None) is not None:
                    fc = p.function_call
                    text_parts.append(f"[tool_call:{getattr(fc, 'name', 'tool')}]")
                elif getattr(p, "function_response", None) is not None:
                    fr = p.function_response
                    text_parts.append(f"[tool_result:{getattr(fr, 'name', 'tool')}]")
        actions = getattr(event, "actions", None)
        raw_delta = dict(getattr(actions, "state_delta", None) or {}) if actions else {}
        clean_delta = {
            k: v for k, v in raw_delta.items() if not str(k).startswith(_AdkState.TEMP_PREFIX)
        }
        raw_json: dict[str, Any] | None = None
        if hasattr(event, "model_dump"):
            try:
                raw_json = event.model_dump(mode="json")
            except (ValueError, TypeError, AttributeError):
                raw_json = None
        ts = float(getattr(event, "timestamp", None) or 0.0)
        if ts <= 0.0:
            import time as _t

            ts = _t.time()
        ev_id = str(getattr(event, "id", None) or "")
        kwargs: dict[str, Any] = {
            "author": str(getattr(event, "author", None) or "user"),
            "role": role,
            "text": "\n".join(text_parts),
            "timestamp": ts,
            "state_delta": clean_delta,
            "raw_event_json": raw_json,
        }
        if ev_id:
            kwargs["event_id"] = ev_id
        return ActiveSessionTurn(**kwargs)

    def _record_to_adk_session(
        self,
        rec: ManagedSessionRecord,
        requested_app_name: str,
        config: GetSessionConfig | None = None,
    ) -> Session:
        turns = list(rec.events)
        prepend_summary_ev: Event | None = None
        if (
            self.inject_rolling_summary_event
            and rec.compacted_event_count > 0
            and rec.rolling_summary.strip()
        ):
            turns = turns[rec.compacted_event_count :]
            prepend_summary_ev = Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=f"[ROLLING_SESSION_SUMMARY (turns 1..{rec.compacted_event_count})]: {rec.rolling_summary}"
                        )
                    ],
                ),
            )
        if config is not None:
            if getattr(config, "after_timestamp", None) is not None:
                after_ts = float(config.after_timestamp)  # type: ignore[arg-type]
                turns = [t for t in turns if t.timestamp >= after_ts]
                prepend_summary_ev = None
            if getattr(config, "num_recent_events", None) is not None:
                n_rec = int(config.num_recent_events)  # type: ignore[arg-type]
                if n_rec == 0:
                    turns = []
                    prepend_summary_ev = None
                elif n_rec > 0:
                    turns = turns[-n_rec:]

        hydrated_events = [self._turn_to_adk_event(t) for t in turns]
        if prepend_summary_ev is not None:
            hydrated_events.insert(0, prepend_summary_ev)

        sess_kwargs: dict[str, Any] = {
            "id": rec.session_id,
            "app_name": requested_app_name,
            "user_id": rec.user_id,
            "events": hydrated_events,
        }
        if hasattr(Session, "model_fields"):
            fields_map = getattr(Session, "model_fields", {})
            if "state" in fields_map:
                sess_kwargs["state"] = dict(rec.state)
            if "last_update_time" in fields_map:
                sess_kwargs["last_update_time"] = rec.last_update_time
        return Session(**sess_kwargs)

    async def create_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> Session:
        rec = await self.memory_service.create_managed_session(
            app_name=self._qualify_app_name(app_name),
            user_id=user_id,
            state=state,
            session_id=session_id,
            ttl_seconds=self.ttl_seconds,
        )
        return self._record_to_adk_session(rec, requested_app_name=app_name)

    async def get_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        config: GetSessionConfig | None = None,
    ) -> Session | None:
        rec = await self.memory_service.get_managed_session(
            app_name=self._qualify_app_name(app_name),
            user_id=user_id,
            session_id=session_id,
        )
        if rec is None:
            return None
        return self._record_to_adk_session(rec, requested_app_name=app_name, config=config)

    async def list_sessions(
        self, *, app_name: str, user_id: str | None = None
    ) -> ListSessionsResponse:
        recs = await self.memory_service.list_managed_sessions(
            app_name=self._qualify_app_name(app_name), user_id=user_id
        )
        lightweight_sessions: list[Session] = []
        for r in recs:
            skw: dict[str, Any] = {
                "id": r.session_id,
                "app_name": app_name,
                "user_id": r.user_id,
                "events": [],
            }
            if hasattr(Session, "model_fields") and "last_update_time" in getattr(
                Session, "model_fields", {}
            ):
                skw["last_update_time"] = r.last_update_time
            lightweight_sessions.append(Session(**skw))
        return ListSessionsResponse(sessions=lightweight_sessions)

    async def delete_session(
        self, *, app_name: str, user_id: str, session_id: str
    ) -> None:
        await self.memory_service.delete_managed_session(
            app_name=self._qualify_app_name(app_name),
            user_id=user_id,
            session_id=session_id,
            consolidate_before_delete=self.consolidate_on_delete,
        )

    async def get_user_state(
        self, *, app_name: str, user_id: str
    ) -> dict[str, Any]:
        return await self.memory_service.get_managed_user_state(
            app_name=self._qualify_app_name(app_name), user_id=user_id
        )

    async def append_event(self, session: Session, event: Event) -> Event:
        if getattr(event, "partial", False):
            return event
        committed = await super().append_event(session, event)
        turn = self._adk_event_to_turn(committed)
        persisted_state = {
            k: v
            for k, v in (getattr(session, "state", None) or {}).items()
            if not str(k).startswith(_AdkState.TEMP_PREFIX)
        }
        await self.memory_service.append_managed_session_turn(
            app_name=self._qualify_app_name(session.app_name),
            user_id=session.user_id,
            session_id=session.id,
            turn=turn,
            state_update=persisted_state,
            max_verbatim_events=self.max_verbatim_events,
            max_window_tokens=self.max_window_tokens,
            auto_consolidate_every_n=self.auto_consolidate_every_n,
            consolidate_in_background=self.consolidate_in_background,
            ttl_seconds=self.ttl_seconds,
            summarizer_llm_fn=self.summarizer_llm_fn,
        )
        return committed

    async def flush_session_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        background: bool = False,
    ) -> dict[str, Any]:
        return await self.memory_service.consolidate_managed_session(
            app_name=self._qualify_app_name(app_name),
            user_id=user_id,
            session_id=session_id,
            background=background,
        )
