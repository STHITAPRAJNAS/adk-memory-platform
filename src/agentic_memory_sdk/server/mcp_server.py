from __future__ import annotations

import inspect
import json
import os
from typing import Any

from ..governance import PlatformOntologyRegistrar
from ..models import (
    AppMemoryManifest,
    DomainPackSpec,
    GovernanceTier,
    ReasoningTraceStep,
    RelationRule,
)
from ..ontology_loader import DomainPackLoader
from ..security import AuthPolicyConfig, MemoryRole, get_current_principal
from ..service import CompositeMemoryService, Event, types


def _enforce_mcp_tool_rbac(tool_name: str) -> None:
    """Enforces per-tool RBAC and global-admin checks inside MCP tool handlers (covers /mcp/sse & /mcp/http)."""
    principal = get_current_principal()
    if principal is None:
        return
    required = AuthPolicyConfig.required_role_for_mcp_tool(tool_name)
    if not principal.has_role(required):
        raise PermissionError(
            f"Forbidden: MCP tool '{tool_name}' requires role '{required.value}'"
        )
    if AuthPolicyConfig.is_global_admin_mcp_tool(tool_name) and not (
        principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
    ):
        raise PermissionError(
            f"Forbidden: global MCP tool '{tool_name}' requires PLATFORM_ADMIN with tenant_id='*'"
        )


class MemoryMcpServerTools:
    """
    Exposes the complete Data Plane + Control Plane of the Composite Memory Platform
    as MCP-compatible tools, resources, and prompts that can be mounted into a
    `MCPServer` (mcp 2.x) / `FastMCP` (mcp 1.x) instance, served over Streamable HTTP
    (`2026-07-28` / `2025-11-25`), invoked via `/v1/mcp/call`, or passed to Google ADK's `McpToolset`.
    """

    TOOL_NAMES: list[str] = [
        "recall_context",
        "check_answerable",
        "commit_episode",
        "ingest_memory",
        "ingest_document",
        "record_decision_trace",
        "register_playbook",
        "register_domain_pack",
        "induce_domain_pack",
        "certify_domain_pack",
        "register_app_manifest",
        "evolve_app_ontology",
        "run_memory_maintenance",
        "inspect_platform_governance",
        "purge_user_lineage",
        "edit_working_memory_block",
        "list_user_memories",
        "get_memory_revisions",
        "trigger_auto_dream",
        "inspect_background_tasks",
        "inspect_graph_facts",
        "invalidate_graph_fact",
        "inspect_ontology_overflow",
        "hydrate_agent_prompt",
        "classify_intent_and_cache",
        "search_memory_tools",
        "execute_memory_tool",
    ]

    COMPACT_PROFILE_TOOLS: set[str] = {
        "hydrate_agent_prompt",
        "commit_episode",
        "search_memory_tools",
        "execute_memory_tool",
    }

    DATA_PLANE_PROFILE_TOOLS: set[str] = {
        "recall_context",
        "check_answerable",
        "commit_episode",
        "ingest_memory",
        "ingest_document",
        "record_decision_trace",
        "register_playbook",
        "edit_working_memory_block",
        "list_user_memories",
        "trigger_auto_dream",
        "hydrate_agent_prompt",
        "classify_intent_and_cache",
        "search_memory_tools",
        "execute_memory_tool",
    }

    RESOURCE_URIS: list[str] = [
        "memory://governance/health",
        "memory://domains/packs",
        "memory://audit/ontology",
        "memory://apps/{tenant_id}/{app_name}/tbox",
        "memory://tasks/status",
    ]

    PROMPT_NAMES: list[str] = [
        "memory_grounded_assistant",
        "ontology_steward_domain_designer",
    ]

    def __init__(
        self,
        service: CompositeMemoryService,
        registrar: PlatformOntologyRegistrar | None = None,
    ):
        self.service = service
        self.registrar = registrar or PlatformOntologyRegistrar(service.registry)

    async def recall_context(
        self,
        app_name: str,
        user_id: str,
        query: str,
        as_of_timestamp: str | None = None,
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
        topics: list[str] | None = None,
        entities: list[str] | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        session_id: str | None = None,
        recency_weight: float | None = None,
        recency_half_life_days: float | None = None,
        decay_mode: str | None = None,
        record_rehearsal: bool | None = None,
        preset: str | None = None,
    ) -> dict[str, Any]:
        """
        Runs 3-Tier Harmonic hybrid recall: Tier-3 Procedural Playbooks + Tier-1 Harmonic Weighted RRF
        (Primary Abstractions + Cue Anchors + Lexical Hybrid) or Iterative Frontier Policy
        (`EXPAND` / `RE_QUERY` / `STOP`), with optional multi-query decomposition, parent-segment
        hydration, structured metadata/date/entity filters, exponential recency decay, and Tier-2 bi-temporal graph expansion.
        """
        _enforce_mcp_tool_rbac("recall_context")
        resp, trace = await self.service.search_memory_with_trace(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_timestamp,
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
        blocks = []
        for m in resp.memories:
            m_content = getattr(m, "content", None)
            m_parts = getattr(m_content, "parts", None) if m_content is not None else None
            if m_parts:
                text = "\n".join(str(p.text) for p in m_parts if getattr(p, "text", None))
                blocks.append({"author": m.author, "timestamp": m.timestamp, "text": text})
        (
            eff_hops,
            eff_q_mode,
            eff_strategy,
            *_preset_rest,
        ) = self.service._apply_retrieval_preset(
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
        return {
            "query": query,
            "as_of": as_of_timestamp,
            "max_hops": eff_hops,
            "query_mode": eff_q_mode.value if hasattr(eff_q_mode, "value") else str(eff_q_mode),
            "retrieval_strategy": (
                eff_strategy.value if hasattr(eff_strategy, "value") else str(eff_strategy)
            ),
            "retrieval_trace": [s.model_dump() for s in trace],
            "memories": blocks,
        }

    async def check_answerable(
        self,
        app_name: str,
        user_id: str,
        query: str,
        as_of_timestamp: str | None = None,
        max_hops: int = 2,
    ) -> dict[str, Any]:
        """
        Pre-flight Ontology & 3-Tier Memory Answerability / Coverage Check:
        Evaluates whether the app's governed TBox (classes, predicates, synonyms) and
        3-Tier Memory (ABox Graph, Episodic Seeds, Playbooks) cover the concepts in `query`.
        """
        _enforce_mcp_tool_rbac("check_answerable")
        return await self.service.check_answerable(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_timestamp,
            max_hops=max_hops,
            registrar=self.registrar,
        )

    async def commit_episode(
        self,
        app_name: str,
        user_id: str,
        raw_payload: str,
        author: str = "agent",
        session_id: str = "mcp_session",
        extraction_mode: str | None = None,
        extraction_profile: str | None = None,
        segment_topically: bool = False,
        extract_atomic_facts: bool = False,
        background: bool = False,
    ) -> dict[str, Any]:
        """
        Triggers PII scrubbing, SHA-256 pre-dedup, episodic vector indexing, TBox-constrained extraction
        (supporting per-app `extraction_profile` and deferred Sleep-Time / background execution),
        two-bucket validation, and bi-temporal edge updates.
        """
        _enforce_mcp_tool_rbac("commit_episode")
        ev = Event(
            author=author,
            content=types.Content(role="user", parts=[types.Part.from_text(text=raw_payload)]),
        )
        if background:
            rec = await self.service.enqueue_events_to_memory(
                app_name=app_name,
                user_id=user_id,
                events=[ev],
                session_id=session_id,
                extraction_mode=extraction_mode,
                extraction_profile=extraction_profile,
                segment_topically=segment_topically,
                extract_atomic_facts=extract_atomic_facts,
            )
            return {
                "status": "queued",
                "task_id": rec.task_id,
                "app_name": app_name,
                "session_id": session_id,
                "extraction_mode": extraction_mode or "default",
                "extraction_profile": extraction_profile or "default",
            }
        await self.service.add_events_to_memory(
            app_name=app_name,
            user_id=user_id,
            events=[ev],
            session_id=session_id,
            extraction_mode=extraction_mode,
            extraction_profile=extraction_profile,
            segment_topically=segment_topically,
            extract_atomic_facts=extract_atomic_facts,
        )
        return {
            "status": "committed",
            "app_name": app_name,
            "session_id": session_id,
            "extraction_mode": extraction_mode or "default",
            "extraction_profile": extraction_profile or "default",
        }

    async def ingest_memory(
        self,
        app_name: str,
        user_id: str,
        text: str,
        author: str = "user",
        session_id: str = "mcp_session",
        extraction_mode: str | None = None,
        extraction_profile: str | None = None,
        segment_topically: bool = False,
        extract_atomic_facts: bool = False,
        background: bool = False,
    ) -> dict[str, Any]:
        """Alias for `commit_episode` with `text` parameter."""
        _enforce_mcp_tool_rbac("ingest_memory")
        return await self.commit_episode(
            app_name=app_name,
            user_id=user_id,
            raw_payload=text,
            author=author,
            session_id=session_id,
            extraction_mode=extraction_mode,
            extraction_profile=extraction_profile,
            segment_topically=segment_topically,
            extract_atomic_facts=extract_atomic_facts,
            background=background,
        )

    async def ingest_document(
        self,
        app_name: str,
        user_id: str,
        content: str = "",
        content_base64: str | None = None,
        document_title: str = "Document",
        filename: str = "",
        mime_type: str = "",
        extract_ontology: bool = True,
        register_playbooks: bool = True,
        share_playbooks_in_domain: bool = True,
    ) -> dict[str, Any]:
        """
        Ingests a structured document or operational runbook (Markdown, Text, HTML, CSV,
        JSON, YAML, `.docx`, `.pptx`, `.xlsx`, `.pdf`) into hierarchical Harmonic Memories,
        Tier-2 Ontology Graph facts, and Tier-3 Procedural Playbooks.
        """
        _enforce_mcp_tool_rbac("ingest_document")
        report = await self.service.ingest_document(
            app_name=app_name,
            user_id=user_id,
            content=content,
            content_base64=content_base64,
            document_title=document_title,
            filename=filename,
            mime_type=mime_type,
            extract_ontology=extract_ontology,
            register_playbooks=register_playbooks,
            share_playbooks_in_domain=share_playbooks_in_domain,
        )
        return {"status": "ingested", **report.model_dump()}

    async def record_decision_trace(
        self,
        app_name: str,
        user_id: str,
        run_id: str,
        session_id: str,
        steps: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Writes an agent's tool-execution trace to the Tier 3 Procedural Reasoning subgraph."""
        _enforce_mcp_tool_rbac("record_decision_trace")
        parsed_steps = [ReasoningTraceStep.model_validate(s) for s in steps]
        await self.service.record_decision_trace(
            app_name=app_name,
            user_id=user_id,
            run_id=run_id,
            session_id=session_id,
            steps=parsed_steps,
        )
        return {"status": "recorded", "run_id": run_id, "step_count": len(parsed_steps)}

    async def register_playbook(
        self,
        app_name: str,
        user_id: str,
        trigger_intent: str,
        workflow_steps: list[str],
        resolution_summary: str,
        share_in_domain: bool = True,
    ) -> dict[str, Any]:
        """Registers or reinforces a reusable Tier-3 Procedural Playbook via MCP."""
        _enforce_mcp_tool_rbac("register_playbook")
        pb = await self.service.register_playbook(
            app_name=app_name,
            user_id=user_id,
            trigger_intent=trigger_intent,
            workflow_steps=workflow_steps,
            resolution_summary=resolution_summary,
            share_in_domain=share_in_domain,
        )
        return {
            "status": "registered",
            "playbook_id": pb.playbook_id,
            "success_count": pb.success_count,
            "namespace": pb.namespace,
        }

    async def register_domain_pack(
        self,
        pack_id: str,
        classes: dict[str, str] | None = None,
        relations: list[dict[str, Any]] | None = None,
        version: str = "1.0.0",
        review_with_steward: bool = True,
        sql_ddl: str | None = None,
        ossie_yaml: str | None = None,
    ) -> dict[str, Any]:
        """
        Registers a Layer-1 Federated Domain Pack in the platform catalog via MCP
        from explicit `classes`/`relations`, relational `sql_ddl`, or Apache `ossie_yaml`.
        """
        _enforce_mcp_tool_rbac("register_domain_pack")
        cp = get_current_principal()
        eff_t = cp.tenant_id if cp is not None else "*"
        if sql_ddl:
            spec = DomainPackLoader.from_sql_ddl(pack_id, sql_ddl)
        elif ossie_yaml:
            spec = DomainPackLoader.from_ossie_yaml(pack_id, ossie_yaml)
        else:
            rel_map = {}
            for r in relations or []:
                rule = RelationRule.model_validate(r)
                rel_map[rule.predicate] = rule
            spec = DomainPackSpec(
                pack_id=pack_id,
                domain_name=pack_id.split("@")[0],
                version=version,
                classes=classes or {},
                relations=rel_map,
            )
        if review_with_steward:
            refined, audit = await self.registrar.async_review_and_refine_domain_pack(
                spec, tenant_id=eff_t, auto_register=True
            )
            return {
                "status": "reviewed_and_registered",
                "pack_id": refined.pack_id,
                "classes": refined.classes,
                "relations": {k: v.model_dump() for k, v in refined.relations.items()},
                "synonyms": refined.synonyms,
                "certified": refined.certified,
                "audit_modifications": audit.modifications_summary,
            }
        await self.registrar.async_register_domain_pack(spec, tenant_id=eff_t)
        return {
            "status": "registered",
            "pack_id": spec.pack_id,
            "classes": spec.classes,
            "relations": {k: v.model_dump() for k, v in spec.relations.items()},
            "synonyms": spec.synonyms,
            "certified": spec.certified,
        }

    async def certify_domain_pack(
        self,
        pack_id: str,
        certified_by: str = "domain_steward",
    ) -> dict[str, Any]:
        """Marks a registered or auto-induced Domain Pack as steward-certified (`certified=True`)."""
        _enforce_mcp_tool_rbac("certify_domain_pack")
        cp = get_current_principal()
        eff_t = cp.tenant_id if cp is not None else "*"
        pack, audit = await self.registrar.async_certify_domain_pack(
            pack_id=pack_id, certified_by=certified_by, tenant_id=eff_t
        )
        return {
            "status": "certified",
            "pack_id": pack.pack_id,
            "certified": pack.certified,
            "certified_by": pack.certified_by,
            "audit_entry": audit.model_dump(),
        }

    async def register_app_manifest(
        self,
        tenant_id: str,
        app_name: str,
        governance_tier: str = "DOMAIN_SHARED",
        subscribed_domain_packs: list[str] | None = None,
    ) -> dict[str, Any]:
        """Registers an ADK agent app's Governance Tier and Domain Pack subscriptions via MCP."""
        _enforce_mcp_tool_rbac("register_app_manifest")
        cp = get_current_principal()
        if cp is not None:
            AuthPolicyConfig(enabled=True).authorize_tenant_and_scope(
                cp, target_tenant_id=tenant_id, target_app_name=app_name
            )
        manifest = AppMemoryManifest(
            tenant_id=tenant_id,
            app_name=app_name,
            governance_tier=GovernanceTier(governance_tier),
            subscribed_domain_packs=subscribed_domain_packs or [],
        )
        tbox = await self.registrar.register_adk_app(manifest)
        return {
            "status": "registered",
            "tenant_id": tenant_id,
            "app_name": app_name,
            "governance_tier": governance_tier,
            "compiled_classes": list(tbox.classes.keys()),
            "compiled_predicates": list(tbox.relations.keys()),
        }

    async def evolve_app_ontology(
        self,
        app_name: str,
        min_confidence_to_promote: float = 0.75,
        min_support_count: int = 1,
    ) -> dict[str, Any]:
        """Promotes high-confidence quarantined overflow classes & predicates into the governed TBox."""
        _enforce_mcp_tool_rbac("evolve_app_ontology")
        audit = await self.service.evolve_app_ontology_from_overflow(
            app_name=app_name,
            min_confidence_to_promote=min_confidence_to_promote,
            min_support_count=min_support_count,
            registrar=self.registrar,
        )
        return {"status": "evolved", **audit.model_dump()}

    async def induce_domain_pack(
        self,
        domain_name: str,
        transcripts: list[str] | None = None,
        app_name: str | None = None,
        version: str = "1.0.0",
        min_support_count: int = 1,
        min_confidence: float = 0.70,
        auto_register: bool = True,
    ) -> dict[str, Any]:
        """
        Cold-Start Autonomous Ontology Induction: synthesizes a Layer-1 `DomainPackSpec`
        from sample conversation transcripts or stored app episodes.
        """
        _enforce_mcp_tool_rbac("induce_domain_pack")
        pack, audit, stats = await self.service.induce_domain_pack(
            domain_name=domain_name,
            transcripts=transcripts,
            app_name=app_name,
            version=version,
            min_support_count=min_support_count,
            min_confidence=min_confidence,
            auto_register=auto_register,
            registrar=self.registrar,
        )
        return {
            "status": "induced_and_registered" if auto_register else "induced",
            "pack": pack.model_dump(),
            "audit_entry": audit.model_dump(),
            "stats": stats,
        }

    async def run_memory_maintenance(
        self,
        min_episodes_to_compact: int = 4,
        min_overflow_confidence: float = 0.55,
    ) -> dict[str, Any]:
        """Runs sleep-time batch extraction, session compaction, overflow edge pruning, and entity dossier synthesis."""
        _enforce_mcp_tool_rbac("run_memory_maintenance")
        stats = await self.service.run_memory_maintenance(
            min_episodes_to_compact=min_episodes_to_compact,
            min_overflow_confidence=min_overflow_confidence,
        )
        return {"status": "completed", **stats}

    async def inspect_platform_governance(
        self,
        app_name: str | None = None,
    ) -> dict[str, Any]:
        """Inspects registered Domain Packs, circuit-breaker health, audit log count, and optional app TBox."""
        _enforce_mcp_tool_rbac("inspect_platform_governance")
        cp = get_current_principal()
        eff_t = cp.tenant_id if cp is not None else "*"
        packs_map = await self.registrar.async_list_domain_packs(tenant_id=eff_t)
        audits = await self.registrar.async_get_audit_log(tenant_id=eff_t)
        out: dict[str, Any] = {
            "circuit_breaker_state": self.service.circuit_breaker.state,
            "registered_domain_packs": sorted(packs_map.keys()),
            "audit_log_count": len(audits),
        }
        if app_name:
            t_id, a_name = self.service._split_tenant_app(app_name)
            ctx = await self.service.registry.resolve_context(t_id, a_name, "inspector")
            out["app_governance"] = {
                "tenant_id": ctx.tenant_id,
                "app_name": ctx.app_name,
                "read_namespaces": ctx.read_namespaces,
                "write_namespace": ctx.write_namespace,
                "tbox_version": ctx.tbox.version,
                "classes": ctx.tbox.classes,
                "predicates": list(ctx.tbox.relations.keys()),
            }
        return out

    async def purge_user_lineage(
        self,
        app_name: str,
        user_id: str,
    ) -> dict[str, Any]:
        """Executes a cascading GDPR Right-to-be-Forgotten purge across Episodic and Graph tiers."""
        _enforce_mcp_tool_rbac("purge_user_lineage")
        purged_ids = await self.service.purge_user_lineage(
            app_name=app_name, user_id=user_id
        )
        return {
            "status": "purged",
            "app_name": app_name,
            "user_id": user_id,
            "purged_episode_ids": purged_ids,
        }

    async def edit_working_memory_block(
        self,
        app_name: str,
        user_id: str,
        label: str,
        value: str,
        mode: str = "replace",
        max_chars: int = 2000,
    ) -> dict[str, Any]:
        """Letta/MemGPT-style self-editable Core Working Memory Block (`replace` or `append`)."""
        _enforce_mcp_tool_rbac("edit_working_memory_block")
        blk = await self.service.async_upsert_working_memory_block(
            app_name=app_name,
            user_id=user_id,
            label=label,
            value=value,
            mode=mode,
            max_chars=max_chars,
            actor="mcp_agent",
        )
        return {"status": "saved", "block": blk.model_dump()}

    async def list_user_memories(
        self,
        app_name: str,
        user_id: str,
        include_expired: bool = False,
        include_archived: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Lists stored episodic & cognitive memories (with live ACT-R activation telemetry and optional `include_archived`) for a user/app."""
        _enforce_mcp_tool_rbac("list_user_memories")
        items = await self.service.list_user_memories(
            app_name=app_name,
            user_id=user_id,
            include_expired=include_expired,
            include_archived=include_archived,
            limit=limit,
        )
        return {"count": len(items), "memories": items}

    async def get_memory_revisions(
        self,
        app_name: str | None = None,
        user_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Returns immutable memory revision audit records (ADD/UPDATE/RESOLVE/EXPIRE/DELETE/MANUAL_EDIT)."""
        _enforce_mcp_tool_rbac("get_memory_revisions")
        revs = await self.service.async_get_memory_revisions(
            app_name=app_name, user_id=user_id, limit=limit
        )
        return {"count": len(revs), "revisions": [r.model_dump() for r in revs]}

    async def trigger_auto_dream(
        self,
        app_name: str | None = None,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Triggers or enqueues a 7-Stage Auto-Dreaming cognitive consolidation cycle via MCP."""
        _enforce_mcp_tool_rbac("trigger_auto_dream")
        if not wait:
            rec = await self.service.enqueue_auto_dream(
                app_name=app_name, triggered_by="mcp_async", registrar=self.registrar
            )
            return {"status": "queued", "task_id": rec.task_id, "task_type": rec.task_type}
        rep = await self.service.background_tasks.run_dream_with_distributed_lock(
            triggered_by="mcp_sync", app_name=app_name, registrar=self.registrar
        )
        return {"status": "completed", **rep.model_dump()}

    async def inspect_background_tasks(
        self,
        app_name: str | None = None,
        status: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Inspects managed background task workers, queue depth, Auto-Dreaming telemetry, and recent jobs."""
        _enforce_mcp_tool_rbac("inspect_background_tasks")
        tasks = await self.service.background_tasks.list_tasks(
            app_name=app_name, status=status, limit=limit
        )
        return {
            "status_snapshot": self.service.background_tasks.status_snapshot(),
            "tasks_count": len(tasks),
            "tasks": [t.model_dump() for t in tasks],
        }

    async def inspect_graph_facts(
        self,
        app_name: str,
        user_id: str = "inspector",
        query: str = "",
        as_of_timestamp: str | None = None,
        include_historical: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Lists active or point-in-time (`as_of_timestamp`) structured Tier-2 Bi-Temporal Knowledge Graph facts."""
        _enforce_mcp_tool_rbac("inspect_graph_facts")
        facts = await self.service.query_graph_facts(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_timestamp,
            include_historical=include_historical,
            limit=limit,
        )
        return {"count": len(facts), "facts": [f.model_dump() for f in facts]}

    async def invalidate_graph_fact(
        self,
        app_name: str,
        source_name: str,
        predicate: str,
        target_name: str,
        user_id: str = "steward",
        reason: str = "Manual steward invalidation via MCP",
    ) -> dict[str, Any]:
        """Manually closes `t_invalid` on an erroneous active graph edge (requires ONTOLOGY_STEWARD)."""
        _enforce_mcp_tool_rbac("invalidate_graph_fact")
        return await self.service.invalidate_graph_fact(
            app_name=app_name,
            source_name=source_name,
            predicate=predicate,
            target_name=target_name,
            user_id=user_id,
            actor="mcp_steward",
            reason=reason,
        )

    async def inspect_ontology_overflow(
        self,
        app_name: str,
    ) -> dict[str, Any]:
        """Inspects quarantined Bucket-2 candidate classes and predicates awaiting steward promotion."""
        _enforce_mcp_tool_rbac("inspect_ontology_overflow")
        return await self.service.inspect_app_ontology_overflow(app_name=app_name)

    async def hydrate_agent_prompt(
        self,
        app_name: str,
        user_id: str,
        query: str,
        session_id: str | None = None,
        max_tokens: int = 2000,
        max_recent_turns: int = 8,
        check_semantic_cache: bool = True,
        retrieval_strategy: str = "harmonic_rrf",
        topics: list[str] | None = None,
        entities: list[str] | None = None,
        recency_weight: float | None = None,
        decay_mode: str | None = None,
        record_rehearsal: bool | None = None,
    ) -> dict[str, Any]:
        """
        Single-call 5-layer token-budgeted prompt hydration merging Working Blocks, Playbooks,
        Bi-Temporal Knowledge Graph, Recency-Weighted Episodes, and Compacted Session Window.
        """
        _enforce_mcp_tool_rbac("hydrate_agent_prompt")
        res = await self.service.hydrate_session_prompt(
            app_name=app_name,
            user_id=user_id,
            query=query,
            session_id=session_id,
            max_tokens=max_tokens,
            max_recent_turns=max_recent_turns,
            check_semantic_cache=check_semantic_cache,
            retrieval_strategy=retrieval_strategy,
            topics=topics,
            entities=entities,
            recency_weight=recency_weight,
            decay_mode=decay_mode,
            record_rehearsal=record_rehearsal,
        )
        return res.model_dump()

    async def classify_intent_and_cache(
        self,
        app_name: str,
        user_id: str,
        query: str,
        check_cache: bool = True,
        playbook_threshold: float = 0.65,
    ) -> dict[str, Any]:
        """Classifies query across registered Intent Routes, Tier-3 Playbooks, and Fact-Aware Semantic Cache."""
        _enforce_mcp_tool_rbac("classify_intent_and_cache")
        dec = await self.service.classify_intent_and_cache(
            app_name=app_name,
            user_id=user_id,
            query=query,
            check_cache=check_cache,
            playbook_threshold=playbook_threshold,
        )
        return dec.model_dump()

    async def search_memory_tools(
        self,
        query: str = "",
        category: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """
        Context-Saving MCP Tool Discovery ('Search Mode'):
        Searches all 28 platform MCP tools by keyword or category (`data_plane`, `steward`, `admin`)
        and returns parameter schemas and required RBAC roles so agents in `compact` mode can
        discover and invoke specialized tools on demand via `execute_memory_tool`.
        """
        _enforce_mcp_tool_rbac("search_memory_tools")
        q_tokens = [t for t in query.lower().strip().split() if t]
        principal = get_current_principal()
        matches: list[tuple[int, dict[str, Any]]] = []

        for tname in self.TOOL_NAMES:
            if tname in ("search_memory_tools", "execute_memory_tool"):
                continue
            fn = getattr(self, tname, None)
            if fn is None:
                continue
            req_role = AuthPolicyConfig.required_role_for_mcp_tool(tname)
            if principal is not None and not principal.has_role(req_role):
                continue
            t_cat = (
                "data_plane"
                if tname in self.DATA_PLANE_PROFILE_TOOLS
                else (
                    "steward"
                    if req_role == MemoryRole.ONTOLOGY_STEWARD
                    else "admin"
                )
            )
            if category and category.strip().lower() != t_cat:
                continue
            doc = " ".join((fn.__doc__ or "").split())
            hay = f"{tname} {t_cat} {doc}".lower()
            if q_tokens:
                score = sum(3 if qt in tname.lower() else (1 if qt in hay else 0) for qt in q_tokens)
                if score == 0:
                    continue
            else:
                score = 1
            sig = inspect.signature(fn)
            params: dict[str, Any] = {}
            for pname, p in sig.parameters.items():
                if pname == "self":
                    continue
                params[pname] = {
                    "required": p.default is inspect.Parameter.empty,
                    "default": None if p.default is inspect.Parameter.empty else p.default,
                    "type": str(p.annotation),
                }
            matches.append(
                (
                    score,
                    {
                        "tool_name": tname,
                        "category": t_cat,
                        "required_role": req_role.value,
                        "description": doc[:280],
                        "parameters": params,
                    },
                )
            )
        matches.sort(key=lambda item: (-item[0], item[1]["tool_name"]))
        selected = [m[1] for m in matches[: max(1, limit)]]
        return {
            "query": query,
            "total_catalog_tools": len(self.TOOL_NAMES),
            "matched_count": len(selected),
            "tools": selected,
        }

    async def execute_memory_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Invokes any discovered MCP memory tool dynamically while enforcing full RBAC role checks
        and tenant/app/user scope isolation on `tool_name` and `arguments`.
        """
        _enforce_mcp_tool_rbac("execute_memory_tool")
        clean_name = tool_name.strip()
        if (
            clean_name not in self.TOOL_NAMES
            or clean_name == "execute_memory_tool"
            or clean_name.startswith("_")
        ):
            raise ValueError(f"Unknown or disallowed target MCP tool: '{tool_name}'")
        _enforce_mcp_tool_rbac(clean_name)
        args = dict(arguments or {})
        principal = get_current_principal()
        if principal is not None:
            AuthPolicyConfig(enabled=True).authorize_tenant_and_scope(
                principal,
                target_tenant_id=str(args["tenant_id"]) if args.get("tenant_id") is not None else None,
                target_app_name=str(args["app_name"]) if args.get("app_name") is not None else None,
                target_user_id=str(args["user_id"]) if args.get("user_id") is not None else None,
            )
        fn = getattr(self, clean_name)
        result = await fn(**args)
        return {"executed_tool": clean_name, "result": result}


def create_mcp_server(
    service: CompositeMemoryService,
    registrar: PlatformOntologyRegistrar | None = None,
    name: str = "adk-composite-memory",
    *,
    tool_profile: str | None = None,
) -> Any:
    """
    Creates a Model Context Protocol (MCP) Server following the latest MCP specification
    (`2026-07-28` / `2025-11-25`) via `MCPServer` (mcp 2.x) or `FastMCP` (mcp 1.x), exposing:
      - 11 annotated tools with `ToolAnnotations` (`readOnlyHint`, `destructiveHint`,
        `idempotentHint`, `openWorldHint`) and `structuredContent` / `outputSchema`
      - 4 MCP Resources (`memory://governance/health`, `memory://domains/packs`,
        `memory://audit/ontology`, and template `memory://apps/{tenant_id}/{app_name}/tbox`)
      - 2 MCP Prompts (`memory_grounded_assistant`, `ontology_steward_domain_designer`)
    """
    _MCPServerClass: Any
    try:
        from mcp.server.mcpserver import MCPServer as _MCPServerClass
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _MCPServerClass  # type: ignore[attr-defined,no-redef]

    _ToolAnnotations: Any
    try:
        from mcp.types import ToolAnnotations as _ToolAnnotations
    except ImportError:  # pragma: no cover
        _ToolAnnotations = None

    def _ann(
        title: str,
        *,
        read_only: bool = False,
        destructive: bool = False,
        idempotent: bool = False,
        open_world: bool = False,
    ) -> Any:
        if _ToolAnnotations is None:
            return None
        return _ToolAnnotations(
            title=title,
            read_only_hint=read_only,
            destructive_hint=destructive,
            idempotent_hint=idempotent,
            open_world_hint=open_world,
        )

    try:
        from importlib.metadata import PackageNotFoundError, version as _pkg_version

        _mcp_ver = _pkg_version("agentic-composite-memory")
    except PackageNotFoundError:
        _mcp_ver = "1.0.0"

    try:
        mcp = _MCPServerClass(
            name,
            title="Agentic Composite Memory Platform MCP Server",
            version=_mcp_ver,
            instructions=(
                "Enterprise multi-tenant 3-Tier Composite Memory & Stratified Ontology MCP Server. "
                "Use `recall_context` before answering user queries, `commit_episode` to store turns, "
                "`register_playbook` to codify reusable SOPs, and `memory://...` resources to inspect schemas."
            ),
            website_url="https://github.com/STHITAPRAJNAS/adk-memory-platform",
        )
    except TypeError:  # Fallback for older FastMCP 1.x signatures
        mcp = _MCPServerClass(name)

    tools = MemoryMcpServerTools(service=service, registrar=registrar)
    eff_profile = (tool_profile or os.getenv("ADK_MCP_TOOL_PROFILE", "full")).strip().lower()
    if eff_profile == "compact":
        allowed_tools = MemoryMcpServerTools.COMPACT_PROFILE_TOOLS
    elif eff_profile == "data_plane":
        allowed_tools = MemoryMcpServerTools.DATA_PLANE_PROFILE_TOOLS
    else:
        allowed_tools = set(MemoryMcpServerTools.TOOL_NAMES)

    _orig_mcp_tool = mcp.tool

    def _filtered_tool(*t_args: Any, **t_kwargs: Any) -> Any:
        tname = t_kwargs.get("name")
        if tname and tname not in allowed_tools:
            return lambda fn: fn
        return _orig_mcp_tool(*t_args, **t_kwargs)

    mcp.tool = _filtered_tool  # type: ignore[method-assign]

    # -------------------------------------------------------------------------
    # 1. MCP TOOLS (18 Annotated Data-Plane + Control-Plane Tools)
    # -------------------------------------------------------------------------
    mcp.tool(
        name="recall_context",
        title="3-Tier Hybrid Memory Recall",
        description=(
            "3-Tier hybrid recall: Procedural Playbooks + RRF seed search + multi-hop bi-temporal "
            "ontology graph traversal + episodic memory with ACT-R cognitive activation (`decay_mode='act_r'`), "
            "read-rehearsal tracking (`record_rehearsal`), and point-in-time (`as_of_timestamp`) support."
        ),
        annotations=_ann(
            "3-Tier Hybrid Memory Recall",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.recall_context)

    mcp.tool(
        name="check_answerable",
        title="Pre-Flight Ontology & Memory Coverage Check",
        description=(
            "Evaluate whether the governed ontology (TBox classes, predicates, synonyms) and "
            "3-Tier Memory (Graph ABox, Episodic Seeds, Playbooks) cover the concepts in `query` "
            "before attempting an answer."
        ),
        annotations=_ann(
            "Pre-Flight Ontology & Memory Coverage Check",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.check_answerable)

    mcp.tool(
        name="commit_episode",
        title="Commit Interaction Episode",
        description=(
            "Ingest an agent/user interaction into Episodic Memory and extract TBox-validated "
            "entities and bi-temporal facts (supports `extraction_mode='hot'|'sleep_time'`)."
        ),
        annotations=_ann(
            "Commit Interaction Episode",
            read_only=False,
            destructive=False,
            idempotent=False,
            open_world=False,
        ),
        structured_output=True,
    )(tools.commit_episode)

    mcp.tool(
        name="ingest_memory",
        title="Ingest Memory Turn",
        description="Alias for `commit_episode` using `text` parameter.",
        annotations=_ann(
            "Ingest Memory Turn",
            read_only=False,
            destructive=False,
            idempotent=False,
            open_world=False,
        ),
        structured_output=True,
    )(tools.ingest_memory)

    mcp.tool(
        name="ingest_document",
        title="Ingest Hierarchical Document & Procedural Runbook",
        description=(
            "Ingest Markdown, Text, HTML, CSV, JSON, YAML, Word (.docx), PowerPoint (.pptx), "
            "Excel (.xlsx), or PDF (.pdf) documents into hierarchical Harmonic Memories, "
            "Tier-2 Ontology Graph facts, and Tier-3 Procedural Playbooks."
        ),
        annotations=_ann(
            "Ingest Hierarchical Document & Procedural Runbook",
            read_only=False,
            destructive=False,
            idempotent=False,
            open_world=False,
        ),
        structured_output=True,
    )(tools.ingest_document)

    mcp.tool(
        name="record_decision_trace",
        title="Record Procedural Reasoning Trace",
        description=(
            "Record Tier 3 Procedural Reasoning Traces (`AgentRun -> ToolCall -> Entity`) "
            "for explainability and auditability."
        ),
        annotations=_ann(
            "Record Procedural Reasoning Trace",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.record_decision_trace)

    mcp.tool(
        name="register_playbook",
        title="Register or Reinforce Procedural Playbook",
        description="Register or reinforce a reusable Tier-3 Procedural Playbook (`trigger_intent -> workflow_steps`).",
        annotations=_ann(
            "Register or Reinforce Procedural Playbook",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.register_playbook)

    mcp.tool(
        name="register_domain_pack",
        title="Register Layer-1 Federated Domain Pack",
        description="Register a Layer-1 Federated Domain Pack (`classes` & `relations`) in the platform catalog.",
        annotations=_ann(
            "Register Layer-1 Federated Domain Pack",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.register_domain_pack)

    mcp.tool(
        name="induce_domain_pack",
        title="Cold-Start Autonomous Domain Pack Induction",
        description=(
            "Automatically induce and register a Layer-1 Federated Domain Pack (classes anchored "
            "under Layer 0 Upper Ontology, domain/range relations, and empirical functional/transitive "
            "flags) from raw sample transcripts or stored app episodes."
        ),
        annotations=_ann(
            "Cold-Start Autonomous Domain Pack Induction",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.induce_domain_pack)

    mcp.tool(
        name="certify_domain_pack",
        title="Certify Layer-1 Domain Pack",
        description="Mark a registered or auto-induced Domain Pack as steward-certified (`certified=True`).",
        annotations=_ann(
            "Certify Layer-1 Domain Pack",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.certify_domain_pack)

    mcp.tool(
        name="register_app_manifest",
        title="Register Agent App Governance Manifest",
        description=(
            "Register an agent app's Governance Tier (`APP_PRIVATE`, `DOMAIN_SHARED`, `GLOBAL_CORE`) "
            "and subscribed Domain Packs."
        ),
        annotations=_ann(
            "Register Agent App Governance Manifest",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.register_app_manifest)

    mcp.tool(
        name="evolve_app_ontology",
        title="Evolve App Ontology from Overflow",
        description="Promote high-confidence quarantined overflow classes & predicates into the governed TBox.",
        annotations=_ann(
            "Evolve App Ontology from Overflow",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.evolve_app_ontology)

    mcp.tool(
        name="run_memory_maintenance",
        title="Run Sleep-Time Memory Maintenance",
        description="Run sleep-time batch extraction, session compaction, overflow pruning, and entity dossier synthesis.",
        annotations=_ann(
            "Run Sleep-Time Memory Maintenance",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.run_memory_maintenance)

    mcp.tool(
        name="inspect_platform_governance",
        title="Inspect Platform & App Governance",
        description="Inspect registered Domain Packs, circuit-breaker health, audit log count, and optional app TBox.",
        annotations=_ann(
            "Inspect Platform & App Governance",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.inspect_platform_governance)

    mcp.tool(
        name="purge_user_lineage",
        title="GDPR Right-to-be-Forgotten Lineage Purge",
        description=(
            "Execute a cascading GDPR Right-to-be-Forgotten lineage deletion across "
            "Episodic and Bi-Temporal Graph stores."
        ),
        annotations=_ann(
            "GDPR Right-to-be-Forgotten Lineage Purge",
            read_only=False,
            destructive=True,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.purge_user_lineage)

    mcp.tool(
        name="edit_working_memory_block",
        title="Edit Core Working Memory Block (Letta-style)",
        description=(
            "Create, replace, or append to a pinned Core Working Memory Block "
            "that is automatically injected at the top of future recall_context calls."
        ),
        annotations=_ann(
            "Edit Core Working Memory Block",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.edit_working_memory_block)

    mcp.tool(
        name="list_user_memories",
        title="List User Episodic & Cognitive Memories",
        description="Inspect stored episodic memories, cognitive markers, live ACT-R activation telemetry, optional `include_archived`, and TTL metadata for a user.",
        annotations=_ann(
            "List User Memories",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.list_user_memories)

    mcp.tool(
        name="get_memory_revisions",
        title="Get Immutable Memory Revisions Audit Trail",
        description="Retrieve immutable ADD/UPDATE/RESOLVE/EXPIRE/DELETE/MANUAL_EDIT/PROMOTE_ACT_R/ARCHIVE_ACT_R revision history.",
        annotations=_ann(
            "Get Memory Revisions",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.get_memory_revisions)

    mcp.tool(
        name="trigger_auto_dream",
        title="Trigger 7-Stage Auto-Dreaming Consolidation Cycle",
        description=(
            "Runs or enqueues a 7-stage Auto-Dreaming consolidation cycle (Sleep-Time extraction, "
            "outbox flush, TTL sweep, session compaction, implicit playbook synthesis from traces, "
            "overflow consensus scan, and Layer-3 entity dossiers)."
        ),
        annotations=_ann(
            "Trigger Auto-Dreaming Consolidation",
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.trigger_auto_dream)

    mcp.tool(
        name="inspect_background_tasks",
        title="Inspect Managed Background Tasks & Auto-Dreaming Status",
        description="Inspect worker pool health, queue depth, last Auto-Dreaming report, and recent jobs.",
        annotations=_ann(
            "Inspect Background Tasks",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.inspect_background_tasks)

    mcp.tool(
        name="inspect_graph_facts",
        title="Inspect Bi-Temporal Knowledge Graph Facts",
        description="Query active or historical (`as_of_timestamp`) structured ontology graph facts.",
        annotations=_ann(
            "Inspect Graph Facts",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.inspect_graph_facts)

    mcp.tool(
        name="invalidate_graph_fact",
        title="Invalidate Erroneous Active Graph Fact",
        description="Closes `t_invalid` on an erroneous active graph edge and logs an immutable revision.",
        annotations=_ann(
            "Invalidate Graph Fact",
            read_only=False,
            destructive=True,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.invalidate_graph_fact)

    mcp.tool(
        name="inspect_ontology_overflow",
        title="Inspect Bucket-2 Ontology Overflow Quarantine",
        description="List novel candidate entity classes and relationships quarantined in `app:{tenant}:{app}`.",
        annotations=_ann(
            "Inspect Ontology Overflow",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.inspect_ontology_overflow)

    mcp.tool(
        name="hydrate_agent_prompt",
        title="Single-Call 5-Layer Token-Budgeted Prompt Hydration",
        description=(
            "Hydrates a ready-to-send `system_instruction` and `messages` list combining "
            "Working Blocks, Playbooks, Bi-Temporal Graph, Recency Episodes, and Rolling Session under `max_tokens`."
        ),
        annotations=_ann(
            "Single-Call Prompt Hydration",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.hydrate_agent_prompt)

    mcp.tool(
        name="classify_intent_and_cache",
        title="Classify Intent Route, Playbook & Fact-Aware Semantic Cache",
        description="Sub-10ms classification across Intent Routes, Tier-3 Playbooks, and Fact-Aware Semantic Cache.",
        annotations=_ann(
            "Classify Intent & Cache",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.classify_intent_and_cache)

    mcp.tool(
        name="search_memory_tools",
        title="Discover MCP Memory Tools (Context-Saving Search Mode)",
        description=(
            "Search the 27-tool platform catalog by keyword or category (`data_plane`, `steward`, `admin`) "
            "to discover parameter schemas on demand without loading all schemas upfront."
        ),
        annotations=_ann(
            "Discover MCP Memory Tools",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=False,
        ),
        structured_output=True,
    )(tools.search_memory_tools)

    mcp.tool(
        name="execute_memory_tool",
        title="Execute Discovered MCP Memory Tool",
        description="Dynamically invoke any authorized MCP tool discovered via `search_memory_tools`.",
        annotations=_ann(
            "Execute Discovered MCP Memory Tool",
            read_only=False,
            destructive=False,
            idempotent=False,
            open_world=False,
        ),
        structured_output=True,
    )(tools.execute_memory_tool)

    mcp.tool = _orig_mcp_tool  # type: ignore[method-assign]

    # -------------------------------------------------------------------------
    # 2. MCP RESOURCES (`resources/list`, `resources/templates/list`, `resources/read`)
    # -------------------------------------------------------------------------
    if hasattr(mcp, "resource"):

        @mcp.resource(
            "memory://governance/health",
            name="platform_governance_health",
            title="Platform Governance & Circuit Breaker Health",
            description="Live health status, circuit-breaker state, and registered Domain Pack IDs.",
            mime_type="application/json",
        )
        async def resource_governance_health() -> str:
            data = await tools.inspect_platform_governance()
            return json.dumps(data, indent=2)

        @mcp.resource(
            "memory://domains/packs",
            name="domain_packs_catalog",
            title="Layer-1 Federated Domain Packs Catalog",
            description="Complete catalog of all registered Layer-1 Federated Domain Packs (classes and relations).",
            mime_type="application/json",
        )
        async def resource_domain_packs() -> str:
            principal = get_current_principal()
            eff_t = principal.tenant_id if principal is not None else "*"
            packs_map = await tools.registrar.async_list_domain_packs(tenant_id=eff_t)
            packs = {pid: p.model_dump() for pid, p in packs_map.items()}
            return json.dumps({"count": len(packs), "packs": packs}, indent=2)

        @mcp.resource(
            "memory://audit/ontology",
            name="ontology_audit_log",
            title="Immutable Ontology Provenance Audit Log",
            description="Immutable audit trail of all top-down steward reviews and bottom-up overflow promotions.",
            mime_type="application/json",
        )
        async def resource_ontology_audit_log() -> str:
            principal = get_current_principal()
            eff_t = principal.tenant_id if principal is not None else "*"
            audits = await tools.registrar.async_get_audit_log(tenant_id=eff_t)
            entries = [e.model_dump() for e in audits]
            return json.dumps({"audit_count": len(entries), "entries": entries}, indent=2)

        @mcp.resource(
            "memory://apps/{tenant_id}/{app_name}/tbox",
            name="app_compiled_tbox",
            title="App Compiled TBox & Namespaces",
            description="Inspects a specific tenant/app's compiled ontology TBox and active read/write namespaces.",
            mime_type="application/json",
        )
        async def resource_app_tbox(tenant_id: str, app_name: str) -> str:
            principal = get_current_principal()
            if principal is not None and not (
                principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
            ):
                if tenant_id != principal.tenant_id:
                    raise PermissionError(
                        f"Tenant isolation violation: principal tenant '{principal.tenant_id}' "
                        f"cannot read resource for tenant '{tenant_id}'"
                    )
                if (
                    principal.allowed_apps is not None
                    and app_name not in principal.allowed_apps
                    and f"{tenant_id}:{app_name}" not in principal.allowed_apps
                ):
                    raise PermissionError(
                        f"App scope violation: principal '{principal.subject}' not allowed on app '{app_name}'"
                    )
            data = await tools.inspect_platform_governance(
                app_name=f"{tenant_id}:{app_name}"
            )
            return json.dumps(data.get("app_governance", data), indent=2)

        @mcp.resource(
            "memory://tasks/status",
            name="background_tasks_and_dream_status",
            title="Managed Background Tasks & Auto-Dreaming Status",
            description="Live worker health, queue depth, Auto-Dreaming configuration, and last consolidation report.",
            mime_type="application/json",
        )
        def resource_tasks_status() -> str:
            return json.dumps(tools.service.background_tasks.status_snapshot(), indent=2)

    # -------------------------------------------------------------------------
    # 3. MCP PROMPTS (`prompts/list`, `prompts/get`)
    # -------------------------------------------------------------------------
    if hasattr(mcp, "prompt"):

        @mcp.prompt(
            name="memory_grounded_assistant",
            title="3-Tier Memory-Grounded Assistant Prompt",
            description=(
                "Executes 3-Tier hybrid recall (`recall_context`) and builds a grounded system/user "
                "prompt hydrated with matched Procedural Playbooks, Bi-Temporal Knowledge Graph facts, "
                "and Episodic conversation history."
            ),
        )
        async def prompt_memory_grounded_assistant(
            app_name: str,
            user_id: str,
            query: str,
        ) -> str:
            recalled = await tools.recall_context(
                app_name=app_name, user_id=user_id, query=query
            )
            blocks = "\n\n".join(
                m["text"] for m in recalled.get("memories", []) if m.get("text")
            )
            return (
                "You are an enterprise agent grounded in the Agentic Composite Memory Platform.\n"
                "Follow any `[MATCHED_PROCEDURAL_PLAYBOOKS]` SOPs strictly and prioritize current "
                "`[COMPOSITE_MEMORY_CONTEXT]` graph assertions over older episodes.\n\n"
                f"=== RECALLED MEMORY CONTEXT ({app_name} / {user_id}) ===\n"
                f"{blocks or '(No prior memories found.)'}\n\n"
                f"=== CURRENT USER REQUEST ===\n{query}"
            )

        @mcp.prompt(
            name="ontology_steward_domain_designer",
            title="Ontology Steward Domain Pack Designer Prompt",
            description=(
                "Guides an LLM Ontology Steward to synthesize a W3C/Layer-1 `DomainPackSpec` "
                "(classes anchored under Layer 0 Upper Ontology and typed relations) from domain transcripts."
            ),
        )
        def prompt_ontology_steward_domain_designer(
            domain_name: str,
            sample_transcript: str,
        ) -> str:
            return (
                f"Design a Layer-1 Federated Domain Pack for domain `{domain_name}`.\n"
                "1. Anchor every class under a Layer-0 Upper Ontology parent "
                "(`Agent`, `PhysicalObject`, `ConceptualEntity`, `Event`, `TemporalEntity`, `Location`).\n"
                "2. Normalize all predicates to `UPPER_SNAKE_CASE` and specify `domain`, `range`, "
                "`is_functional`, and `is_transitive`.\n"
                "3. Call the `register_domain_pack` MCP tool with `review_with_steward=True`.\n\n"
                f"=== SAMPLE DOMAIN TRANSCRIPT ===\n{sample_transcript}"
            )

    return mcp
