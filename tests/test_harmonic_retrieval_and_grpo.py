from __future__ import annotations


import pytest

from agentic_memory_sdk import (
    AppMemoryManifest,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    ExtractedEntity,
    ExtractionPayload,
    InMemoryUnifiedAdapter,
    PlatformOntologyRegistrar,
    RuleBasedMockExtractorAdapter,
    create_memory_platform_app,
)
from agentic_memory_sdk.service import Event, types


def _make_event(text: str, author: str = "user") -> Event:
    return Event(
        author=author,
        content=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
    )



@pytest.mark.asyncio
async def test_harmonic_representation_cue_anchors_weighted_rrf_and_iterative_policy_retriever():
    """
    Validates Dual-Fidelity Cue-Anchored Memory Representation & Iterative Policy Retrieval:
      1. 3-part decoupling: `primary_abstraction` (6-10 word embedded index when explicitly extracted),
         `cue_anchors` (2-5 word `[Main Entity] + [Key Aspect]` many-to-many hooks),
         and lossless `content_text` (Memory Value).
      2. Multi-channel Weighted RRF (`PRIMARY_ONLY`, `CUE_ONLY`, `BOTH`) and cue-to-episode dereferencing.
      3. IterativePolicyRetriever (`INIT_RETRIEVE` -> `EXPAND` | `RE_QUERY` | `STOP`):
         - Relative/pointer resolution (`"Mike went to the same university as Sarah"` -> `RE_QUERY` `"Sarah university"` -> finds `"Stanford University"`).
         - Cue-anchor frontier `EXPAND` across multi-session memories sharing a cue anchor.
         - Pluggable custom `policy_llm_fn` JSON controller.
      4. Adversarial multi-tenant cue isolation, bidirectional cue unlinking on delete, and GDPR purge.
      5. FastAPI `/v1/memory/search`, `RemoteCompositeMemoryService.search_memory_with_trace`, MCP `recall_context`, and Console UI badge rendering.
    """

    import httpx
    from agentic_memory_sdk import (
        HarmonicQueryMode,
        RemoteCompositeMemoryService,
        RetrievalStrategy,
    )

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="t_harmonic", app_name="research_agent"))
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="t_other", app_name="research_agent"))

    # 1. Ingest multi-clause memory with explicit LLM-style Harmonic abstraction + cues
    extractor.add_keyword_rule(
        "jane updated the project nexus timeline",
        ExtractionPayload(
            primary_abstraction="Jane updated Project Nexus sprint timeline",
            cue_anchors=[
                "Project Nexus resource constraints",
                "Project Nexus client feedback",
            ],
            entities=[
                ExtractedEntity(canonical_name="Project-Nexus", entity_class="p:Concept", summary="Core platform project"),
            ],
            facts=[],
        ),
    )
    extractor.add_keyword_rule(
        "gpu quota exhaustion caused the database bottleneck",
        ExtractionPayload(
            primary_abstraction="GPU quota exhaustion caused Nexus sprint bottleneck",
            cue_anchors=[
                "Project Nexus resource constraints",
                "Nexus GPU quota exhaustion",
            ],
            entities=[
                ExtractedEntity(canonical_name="Project-Nexus", entity_class="p:Concept", summary="Core platform project"),
            ],
            facts=[],
        ),
    )

    long_value_1 = (
        "Jane updated the Project Nexus timeline after client feedback and flagged "
        "resource constraints for the next sprint; budget buffer remains $42,500."
    )
    long_value_2 = (
        "GPU quota exhaustion caused the database bottleneck on Project Nexus, "
        "requiring 8 additional H100 nodes in us-west-2."
    )
    await service.add_events_to_memory(
        app_name="t_harmonic:research_agent",
        user_id="alice",
        events=[_make_event(long_value_1)],
    )
    await service.add_events_to_memory(
        app_name="t_harmonic:research_agent",
        user_id="alice",
        events=[_make_event(long_value_2)],
    )

    # Adversarial cross-tenant memory with IDENTICAL cue anchor text
    await service.add_events_to_memory(
        app_name="t_other:research_agent",
        user_id="alice",
        events=[_make_event("Jane updated the Project Nexus timeline with TOP-SECRET-OTHER-TENANT-999.")],
    )

    # Verify Harmonic decoupling: embedding matches primary_abstraction (NOT raw verbose content_text!)
    alice_eps = [e for e in store.episodes if e.tenant_id == "t_harmonic" and e.user_id == "alice"]
    assert len(alice_eps) == 2
    assert alice_eps[0].primary_abstraction == "Jane updated Project Nexus sprint timeline"
    assert "Project Nexus resource constraints" in alice_eps[0].cue_anchors
    assert "$42,500" in alice_eps[0].content_text  # Lossless Memory Value preserved!
    expected_abs_vec = await embedder.embed("Jane updated Project Nexus sprint timeline")
    assert alice_eps[0].embedding == expected_abs_vec

    # Verify CUE_ONLY mode dereferences shared cue -> BOTH linked primary episodes (zero cross-tenant leak!)
    cue_only_resp = await service.search_memory(
        app_name="t_harmonic:research_agent",
        user_id="alice",
        query="Project Nexus resource constraints",
        query_mode=HarmonicQueryMode.CUE_ONLY,
    )
    cue_only_blob = "\n".join(m.content.parts[0].text for m in cue_only_resp.memories)
    assert "$42,500" in cue_only_blob
    assert "8 additional H100 nodes" in cue_only_blob
    assert "TOP-SECRET-OTHER-TENANT-999" not in cue_only_blob

    # 2. IterativePolicyRetriever: Cue-Frontier EXPAND
    # Query matches Memory 1 ("Jane updated Project Nexus sprint timeline") and asks about H100 nodes
    # which lives in Memory 2 (reachable in Frontier F via shared cue "Project Nexus resource constraints"!)
    exp_resp, exp_trace = await service.search_memory_with_trace(
        app_name="t_harmonic:research_agent",
        user_id="alice",
        query="Jane Project Nexus timeline H100 nodes",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        max_policy_steps=3,
    )
    exp_blob = "\n".join(m.content.parts[0].text for m in exp_resp.memories)
    assert "$42,500" in exp_blob and "8 additional H100 nodes" in exp_blob
    assert exp_trace[0].action == "INIT_RETRIEVE"
    assert any(s.action in ("EXPAND", "STOP") for s in exp_trace[1:])

    # 3. IterativePolicyRetriever: Relative / Pointer Resolution (`RE_QUERY`)
    # Ingest 6 filler episodes so initial top-5 for "Mike university" retrieves Mike's pointer
    # without accidentally pulling Sarah's unrelated Stanford episode in Step 0!
    await service.add_events_to_memory(
        app_name="t_harmonic:research_agent",
        user_id="bob",
        events=[_make_event("Sarah earned her degree at Stanford with honors in robotics.")],
    )
    for idx in range(6):
        await service.add_events_to_memory(
            app_name="t_harmonic:research_agent",
            user_id="bob",
            events=[_make_event(f"Mike completed university recruiting sprint {idx} review notes.")],
        )
    await service.add_events_to_memory(
        app_name="t_harmonic:research_agent",
        user_id="bob",
        events=[_make_event("Mike went to the same university as Sarah.")],
    )

    ptr_resp, ptr_trace = await service.search_memory_with_trace(
        app_name="t_harmonic:research_agent",
        user_id="bob",
        query="Which university did Mike attend?",
        query_mode=HarmonicQueryMode.PRIMARY_ONLY,
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        max_policy_steps=3,
    )
    ptr_blob = "\n".join(m.content.parts[0].text for m in ptr_resp.memories)
    trace_actions = [s.action for s in ptr_trace]
    assert "RE_QUERY" in trace_actions
    assert "Stanford" in ptr_blob
    assert "TOP-SECRET-OTHER-TENANT-999" not in ptr_blob

    # 4. Pluggable custom LLM Policy Controller (`policy_llm_fn`)
    llm_calls = 0

    async def mock_policy_llm(prompt: str) -> str:
        nonlocal llm_calls
        llm_calls += 1
        assert "iterative memory retrieval controller" in prompt
        if llm_calls == 1:
            return '{"action": "RE_QUERY", "reason": "Follow pointer to Sarah", "confidence": 0.92, "new_query": "Sarah Stanford degree"}'
        return '{"action": "STOP", "reason": "Found Stanford", "confidence": 0.99}'

    custom_resp, custom_trace = await service.search_memory_with_trace(
        app_name="t_harmonic:research_agent",
        user_id="bob",
        query="Mike university",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        policy_llm_fn=mock_policy_llm,
    )
    assert [s.action for s in custom_trace] == ["INIT_RETRIEVE", "RE_QUERY", "STOP"]
    assert "Stanford" in "\n".join(m.content.parts[0].text for m in custom_resp.memories)

    # 5. FastAPI REST + RemoteCompositeMemoryService + MCP `recall_context` + Console UI + Cue Cleanup
    app = create_memory_platform_app(service=service, registrar=registrar, enable_outbox_worker=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://harmonic.local"
    ) as http_client:
        remote = RemoteCompositeMemoryService(base_url="http://harmonic.local", http_client=http_client)
        r_resp, r_trace = await remote.search_memory_with_trace(
            app_name="t_harmonic:research_agent",
            user_id="bob",
            query="Which university did Mike attend?",
            query_mode="primary_only",
            retrieval_strategy="iterative_policy",
        )
        assert any(s["action"] == "RE_QUERY" for s in r_trace)
        assert "Stanford" in "\n".join(m.content.parts[0].text for m in r_resp.memories)

        mcp_call = await http_client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "recall_context",
                "arguments": {
                    "app_name": "t_harmonic:research_agent",
                    "user_id": "bob",
                    "query": "Which university did Mike attend?",
                    "query_mode": "primary_only",
                    "retrieval_strategy": "iterative_policy",
                },
            },
        )
        assert mcp_call.status_code == 200
        assert any(s["action"] == "RE_QUERY" for s in mcp_call.json()["result"]["retrieval_trace"])

        ui_html = (await http_client.get("/ui")).text
        assert "Primary Abstraction:" in ui_html and "Cue Anchors:" in ui_html

    # Bidirectional cue cleanup on delete & GDPR purge
    ep_to_del = alice_eps[1].episode_id
    await service.delete_user_memory("t_harmonic:research_agent", "alice", ep_to_del)
    # "Nexus GPU quota exhaustion" cue was only linked to ep_to_del -> must be pruned completely!
    remaining_alice_cues = [
        c.cue_text
        for (tid, _app, uid, _cid), c in store.cue_anchors.items()
        if tid == "t_harmonic" and uid == "alice"
    ]
    assert "Nexus GPU quota exhaustion" not in remaining_alice_cues
    assert "Project Nexus resource constraints" in remaining_alice_cues

    await service.purge_user_lineage("t_harmonic:research_agent", "alice")
    post_purge_cues = [
        c for (tid, _app, uid, _cid), c in store.cue_anchors.items() if tid == "t_harmonic" and uid == "alice"
    ]
    assert len(post_purge_cues) == 0


@pytest.mark.asyncio
async def test_topical_segmentation_multi_query_relevance_filter_doc_builder_and_office_formats():
    """
    Validates advanced conversational & document retrieval upgrades:
      1. Topical Conversation Segmentation (`TopicalConversationSegmenter`, `segment_topically=True`)
         + atomic-to-parent segment hydration (`hydrate_parent_segments=True`) + LLM index auto-repair.
      2. Pre-Retrieval Multi-Query & Exact-Phrase Decomposition (`HarmonicQueryDecomposer`, `decompose_query=True`).
      3. Post-Retrieval 1-3 Relevance Filter (`HarmonicRelevanceFilter`, `enable_relevance_filter=True`)
         with `p:PolicyGuardrail` safety pinning and fuzzy LLM partial-score tolerance.
      4. Hierarchical Multi-Format Document & Runbook Ingestion (`HarmonicDocumentProcessor`,
         `service.ingest_document`, `POST /v1/memory/documents`, 18th MCP tool `ingest_document`)
         across Markdown, HTML, CSV, JSON, `.docx`, `.pptx`, `.xlsx`, and `.pdf` (auto-registering
         Tier-3 `PlaybookRecord` SOPs).
      5. `OpenSearchSeedAdapter` Harmonic Cue-Anchor parity (CRUD, search, unlink, GDPR purge).
    """
    import io
    import zipfile
    import zlib

    import httpx
    from agentic_memory_sdk import (
        HarmonicCueAnchorRecord,
        HarmonicDocumentProcessor,
        HarmonicQueryDecomposer,
        HarmonicRelevanceFilter,
        OpenSearchSeedAdapter,
        PlatformTenantContext,
        CompiledTBox,
        RemoteCompositeMemoryService,
        TopicalConversationSegmenter,
    )

    # 1. Topical Conversation Segmentation + LLM Index Repair Guarantee
    async def imperfect_llm_segmenter(_prompt: str) -> str:
        # Deliberately omits index 3 and duplicates index 1 — `_repair_indices`
        # repairs partial/duplicate indices to 100% turn coverage!
        return '{"episodes": [{"topic": "Kubernetes cluster upgrade", "indices": [1, 1, 2]}, {"topic": "Q4 budget freeze", "indices": [4]}]}'

    repaired_segs = await TopicalConversationSegmenter.segment_turns(
        [
            {"author": "user", "text": "We are upgrading EKS cluster prod-east-1 to 1.31."},
            {"author": "agent", "text": "Confirmed, draining worker node group alpha first."},
            {"author": "user", "text": "Worker node group alpha drain succeeded in 4 minutes."},
            {"author": "user", "text": "By the way, Finance announced a Q4 travel budget freeze."},
        ],
        segmenter_llm_fn=imperfect_llm_segmenter,
    )
    covered = sorted(idx for seg in repaired_segs for idx in seg.turn_indices)
    assert covered == [0, 1, 2, 3]
    assert len(repaired_segs) == 2

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=128)
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        playbook_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
        sync_outbox_immediately=True,
    )

    # Ingest a 4-turn multi-topic conversation with `segment_topically=True` (deterministic hybrid segmenter)
    await service.add_events_to_memory(
        app_name="t_plus:ops_assistant",
        user_id="dana",
        session_id="sess_multi_topic",
        segment_topically=True,
        events=[
            _make_event("Database cluster aurora-billing-01 failed over to replica-az2 at 03:14 UTC."),
            _make_event("Replica-az2 replication lag stabilized at 12 milliseconds after promotion."),
            _make_event("By the way, switching gears: Dana's corporate travel seat preference is window seat row 5."),
            _make_event("Also book Dana into Marriott Bonvoy hotels near SJC airport."),
        ],
    )
    stored_items = await service.list_user_memories("t_plus:ops_assistant", "dana", limit=20)
    parent_segs = [m for m in stored_items if m["metadata"].get("is_parent_segment")]
    linked_children = [m for m in stored_items if m["metadata"].get("parent_segment_id")]
    assert len(parent_segs) == 2
    assert len(linked_children) == 4

    # Add an explicit PolicyGuardrail + completely unrelated noise turn
    await service.add_events_to_memory(
        app_name="t_plus:ops_assistant",
        user_id="dana",
        events=[
            _make_event("Policy guardrail: never drop production billing tables without VP approval."),
            _make_event("Office cafeteria Tuesday lunch menu features pumpkin soup and garlic bread."),
        ],
    )
    # Mark guardrail metadata explicitly to verify guardrail pinning under strict LLM relevance filter
    for ep in store.episodes:
        if ep.tenant_id == "t_plus" and "never drop production billing tables" in ep.content_text:
            ep.metadata["cognitive_classes"] = ["p:PolicyGuardrail"]

    # 2 & 3. Multi-Query Decomposition + Parent-Segment Hydration + 1-3 Relevance Filter
    plan = await HarmonicQueryDecomposer.decompose(
        "What happened to aurora-billing-01, and what is her travel seat preference?"
    )
    assert plan.is_compound is True
    assert len(plan.sub_queries) == 2
    # Pronoun "her" in second clause automatically resolved to lead subject or preserved cleanly
    assert "aurora-billing-01" in plan.exact_phrases

    resp_multi, trace_multi = await service.search_memory_with_trace(
        app_name="t_plus:ops_assistant",
        user_id="dana",
        query="What happened to aurora-billing-01, and what is Dana's travel seat preference?",
        decompose_query=True,
        hydrate_parent_segments=True,
        enable_relevance_filter=True,
    )
    multi_blob = "\n".join(m.content.parts[0].text for m in resp_multi.memories)
    step_actions = [s.action for s in trace_multi]
    assert "DECOMPOSE_QUERY" in step_actions
    assert "RELEVANCE_FILTER" in step_actions
    assert "replica-az2" in multi_blob
    assert "window seat" in multi_blob
    assert "pumpkin soup" not in multi_blob  # score=1 unrelated noise dropped!

    # Verify partial LLM relevance response never aborts filtering AND preserves PolicyGuardrail
    cand_eps = [ep for ep in store.episodes if ep.tenant_id == "t_plus" and ep.user_id == "dana"]

    async def partial_filter_llm(_prompt: str) -> str:
        # Only scores 1 item (cafeteria noise = 1) and tries to score guardrail = 1; omits others!
        noise_ep = next(e for e in cand_eps if "pumpkin soup" in e.content_text)
        guard_ep = next(e for e in cand_eps if "never drop production" in e.content_text)
        return (
            f'{{"scores": [{{"id": "{noise_ep.episode_id}", "score": 1}}, '
            f'{{"id": "{guard_ep.episode_id}", "score": 1}}]}}'
        )

    kept_eps, dropped_cnt = await HarmonicRelevanceFilter.filter_and_rerank(
        query="aurora-billing-01 failover",
        episodes=cand_eps,
        llm_fn=partial_filter_llm,
    )
    assert dropped_cnt >= 1
    assert all("pumpkin soup" not in e.content_text for e in kept_eps)
    assert any("never drop production billing tables" in e.content_text for e in kept_eps)

    # 4. Hierarchical Multi-Format Document & Runbook Ingestion (REST + RemoteClient + 18th MCP Tool + Office/PDF)
    app = create_memory_platform_app(
        service=service,
        registrar=PlatformOntologyRegistrar(store),
        enable_outbox_worker=False,
    )
    runbook_md = """# Payment Gateway Operations Manual

## Architecture & Quotas
The primary clearing gateway `pay-gw-eu-01` connects to `sepa-settlement-core` with a 2500 TPS hard ceiling.

## Emergency Region Failover Runbook
Trigger this SOP whenever `pay-gw-eu-01` error rate exceeds 3% for 5 consecutive minutes.
1. Drain active ingress weights from `pay-gw-eu-01` via Envoy control plane.
2. Promote warm standby `pay-gw-eu-02` in Frankfurt to primary clearing writer.
3. Verify synthetic SEPA settlement probe returns HTTP 200 under 80ms.
"""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test-harmonic-plus"
    ) as http_client:
        remote = RemoteCompositeMemoryService(
            base_url="http://test-harmonic-plus", http_client=http_client
        )
        doc_res = await remote.ingest_document(
            app_name="t_plus:ops_assistant",
            user_id="dana",
            content=runbook_md,
            document_title="Payment Gateway Operations Manual",
            filename="payment_runbook.md",
        )
        assert doc_res["status"] == "ingested"
        assert doc_res["sections_processed"] == 2
        assert doc_res["factual_memories_ingested"] == 1
        assert doc_res["procedural_playbooks_registered"] == 1

        # Recall SOP + hierarchical factual memory via RemoteClient
        sop_recall, sop_trace = await remote.search_memory_with_trace(
            app_name="t_plus:ops_assistant",
            user_id="dana",
            query="Emergency Region Failover Runbook for pay-gw-eu-01",
            decompose_query=True,
            enable_relevance_filter=True,
        )
        sop_blob = "\n".join(m.content.parts[0].text for m in sop_recall.memories)
        assert "[MATCHED_PROCEDURAL_PLAYBOOKS]" in sop_blob
        assert "pay-gw-eu-02" in sop_blob
        assert any(s["action"] == "RELEVANCE_FILTER" for s in sop_trace)

        # Test 18th MCP tool `ingest_document` with HTML hierarchy
        html_doc = (
            "<h1>Warehouse Safety Manual</h1><h2>Cold Chain Storage</h2>"
            "<p>Biologics pallets in Zone-C4 must remain between -70C and -60C.</p>"
        )
        mcp_doc = await http_client.post(
            "/v1/mcp/call",
            json={
                "tool_name": "ingest_document",
                "arguments": {
                    "app_name": "t_plus:ops_assistant",
                    "user_id": "dana",
                    "content": html_doc,
                    "document_title": "Warehouse Safety Manual",
                    "filename": "safety.html",
                },
            },
        )
        assert mcp_doc.status_code == 200
        assert mcp_doc.json()["result"]["sections_processed"] == 1

        # Verify Console UI includes Documents & Runbooks tab
        ui_text = (await http_client.get("/ui")).text
        assert "Documents &amp; Runbooks" in ui_text

    # Verify stdlib binary parsers for `.docx`, `.pptx`, `.xlsx`, `.pdf`, and `.csv`
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Treasury Escalation Policy</w:t></w:r></w:p>
                <w:p><w:r><w:t>1. Freeze outbound wire batch WIRE-900.</w:t></w:r></w:p>
                <w:p><w:r><w:t>2. Notify Chief Risk Officer within 15 minutes.</w:t></w:r></w:p>
              </w:body>
            </w:document>""",
        )
    fmt_docx, entries_docx = HarmonicDocumentProcessor.build_section_entries(
        docx_buf.getvalue(), document_title="Treasury Doc", filename="policy.docx"
    )
    assert fmt_docx == "docx"
    assert entries_docx[0].memory_type == "procedural"
    assert "Treasury Doc > Treasury Escalation Policy" in entries_docx[0].hierarchy_path

    pptx_buf = io.BytesIO()
    with zipfile.ZipFile(pptx_buf, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                   xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
              <a:p><a:r><a:t>Q4 Reliability Targets</a:t></a:r></a:p>
              <a:p><a:r><a:t>Checkout availability SLA is 99.995% across all regions.</a:t></a:r></a:p>
            </p:sld>""",
        )
    fmt_pptx, entries_pptx = HarmonicDocumentProcessor.build_section_entries(
        pptx_buf.getvalue(), document_title="Exec Deck", filename="q4.pptx"
    )
    assert fmt_pptx == "pptx" and "99.995%" in entries_pptx[0].content_text

    xlsx_buf = io.BytesIO()
    with zipfile.ZipFile(xlsx_buf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <si><t>Service</t></si><si><t>Owner</t></si><si><t>ledger-core</t></si><si><t>Team-FinInfra</t></si>
            </sst>""",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <sheetData>
                <row><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>
                <row><c t="s"><v>2</v></c><c t="s"><v>3</v></c></row>
              </sheetData>
            </worksheet>""",
        )
    fmt_xlsx, entries_xlsx = HarmonicDocumentProcessor.build_section_entries(
        xlsx_buf.getvalue(), document_title="Service Inventory", filename="owners.xlsx"
    )
    assert fmt_xlsx == "xlsx" and "Team-FinInfra" in entries_xlsx[0].content_text

    flate_stream = zlib.compress(b"BT /F1 12 Tf (Vault rotation interval is 24 hours.) Tj ET")
    fake_pdf = b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(flate_stream)).encode() + b" >>\nstream\n" + flate_stream + b"\nendstream\nendobj\n%%EOF"
    fmt_pdf, entries_pdf = HarmonicDocumentProcessor.build_section_entries(
        fake_pdf, document_title="Security Standard", filename="vault.pdf"
    )
    assert fmt_pdf == "pdf" and "24 hours" in entries_pdf[0].content_text

    # 5. OpenSearchSeedAdapter Harmonic Cue-Anchor Parity Verification
    class _MockOpenSearchIndices:
        def __init__(self):
            self.created: dict[str, dict] = {}

        async def exists(self, index: str) -> bool:
            return index in self.created

        async def create(self, index: str, body: dict):
            self.created[index] = body
            return {"acknowledged": True}

    class _MockOpenSearchClient:
        def __init__(self):
            self.docs: dict[tuple[str, str], dict] = {}
            self.indices = _MockOpenSearchIndices()

        async def exists(self, index: str, id: str) -> bool:
            return (index, id) in self.docs

        async def get(self, index: str, id: str):
            if (index, id) not in self.docs:
                raise KeyError(id)
            return {"_id": id, "_source": self.docs[(index, id)]}

        async def bulk(self, body: list[dict], refresh: str = "wait_for"):
            for i in range(0, len(body), 2):
                meta = body[i]["index"]
                self.docs[(meta["_index"], meta["_id"])] = body[i + 1]
            return {"errors": False}

        async def search(self, index: str, body: dict):
            tid = None
            for flt in body.get("query", {}).get("bool", {}).get("filter", []):
                if "term" in flt and "tenant_id" in flt["term"]:
                    tid = flt["term"]["tenant_id"]
            hits = [
                {"_id": doc_id, "_score": 0.91, "_source": src}
                for (idx, doc_id), src in self.docs.items()
                if idx == index and (tid is None or src.get("tenant_id") == tid)
            ]
            return {"hits": {"hits": hits}}

        async def update(self, index: str, id: str, body: dict, refresh: str = "wait_for"):
            self.docs[(index, id)].update(body.get("doc", {}))

        async def delete(self, index: str, id: str, refresh: str = "wait_for"):
            self.docs.pop((index, id), None)

        async def delete_by_query(self, index: str, body: dict, refresh: bool = True):
            to_del = [k for k in self.docs if k[0] == index]
            for k in to_del:
                del self.docs[k]

    os_adapter = OpenSearchSeedAdapter(hosts=["https://localhost:9200"])
    os_adapter._client = _MockOpenSearchClient()
    os_ctx = PlatformTenantContext(
        tenant_id="t_os",
        app_name="app1",
        user_id="u1",
        app_private_namespace="app:t_os:app1",
        write_namespace="app:t_os:app1",
        read_namespaces=["app:t_os:app1"],
        tbox=CompiledTBox(),
    )
    cue_rec = HarmonicCueAnchorRecord(
        cue_id=HarmonicCueAnchorRecord.deterministic_id("t_os", "app1", "u1", "Vault rotation interval"),
        tenant_id="t_os",
        app_name="app1",
        user_id="u1",
        namespace="app:t_os:app1",
        cue_text="Vault rotation interval",
        embedding=[0.1, 0.2, 0.3],
        linked_episode_ids=["ep-1", "ep-2"],
    )
    await os_adapter.upsert_cue_anchors(os_ctx, [cue_rec])
    os_hits = await os_adapter.search_cue_anchors(os_ctx, [0.1, 0.2, 0.3], limit=5)
    assert len(os_hits) == 1 and os_hits[0][0].linked_episode_ids == ["ep-1", "ep-2"]
    await os_adapter.unlink_episodes_from_cues(os_ctx, ["ep-1"])
    os_fetched = await os_adapter.get_cue_anchors_by_texts(os_ctx, ["Vault rotation interval"])
    assert os_fetched[0].linked_episode_ids == ["ep-2"]


@pytest.mark.asyncio
async def test_atomic_write_consistency_rollback_and_single_fetch_batch_reconciliation():
    """
    Adversarial verification of:
      1. Single-fetch batch reconciliation (`reconciliation_db_fetches == 1` for a multi-turn batch)
         with intra-batch preference superseding (`vegetarian -> pescatarian -> vegan`) and measured
         `reconciliation_ms` + `atomic_commit_ms` latency metrics.
      2. All-or-nothing atomic rollback when cue-anchor indexing or commit fails mid-transaction:
         zero orphaned `MemoryRevisionRecord`s, zero partial episodes, zero unlinked prior cues,
         and zero premature `SUPERSEDED` status mutations on existing episodes.
    """
    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter()
    extractor = RuleBasedMockExtractorAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    app_id = "t_atomic:travel_concierge"
    user_id = "maya"

    def _ev(txt: str) -> Event:
        return Event(
            author="user",
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    # Seed pre-existing preference
    await service.add_events_to_memory(
        app_name=app_id,
        user_id=user_id,
        events=[_ev("I prefer vegetarian meals on long-haul flights.")],
    )
    assert len(store.episodes) == 1
    initial_ep_id = store.episodes[0].episode_id

    # Spy on `_fetch_user_episodes_for_reconciliation` during a 12-turn batch
    fetch_call_count = 0
    orig_fetch = service._fetch_user_episodes_for_reconciliation

    async def _counted_fetch(ctx, limit: int = 50):
        nonlocal fetch_call_count
        fetch_call_count += 1
        return await orig_fetch(ctx, limit=limit)

    service._fetch_user_episodes_for_reconciliation = _counted_fetch  # type: ignore[method-assign]
    before_db_fetches = service.observability.counters["reconciliation_db_fetches"]

    batch_events = [
        _ev("Actually, I no longer eat vegetarian meals; I prefer pescatarian meals on long-haul flights."),
        _ev("Update: I switched from pescatarian meals and now prefer vegan meals on long-haul flights."),
        _ev("Update: I switched from pescatarian meals and now prefer vegan meals on long-haul flights."),  # NOOP duplicate
        *[
            _ev(f"Flight itinerary segment {idx} departs gate B{10 + idx} with seat {idx}A confirmed.")
            for idx in range(1, 10)
        ],
    ]
    await service.add_events_to_memory(
        app_name=app_id,
        user_id=user_id,
        session_id="sess_batch_1",
        events=batch_events,
    )

    # Must fetch existing episodes ONCE for the entire 12-turn batch (not 12 times)
    assert fetch_call_count == 1
    assert service.observability.counters["reconciliation_db_fetches"] - before_db_fetches == 1
    assert len(service.observability.latencies_ms["reconciliation_ms"]) >= 2
    assert len(service.observability.latencies_ms["atomic_commit_ms"]) >= 2
    assert service.observability.counters["reconcile_noop"] == 1

    # Both the pre-existing vegetarian turn AND the intra-batch pescatarian turn must be SUPERSEDED,
    # leaving only the final vegan turn active among meal preferences!
    by_text = {ep.content_text: ep for ep in store.episodes}
    assert store.episodes[0].episode_id == initial_ep_id
    assert store.episodes[0].metadata.get("reconciled_status") == "SUPERSEDED"
    pesc_ep = by_text[
        "Actually, I no longer eat vegetarian meals; I prefer pescatarian meals on long-haul flights."
    ]
    vegan_ep = by_text[
        "Update: I switched from pescatarian meals and now prefer vegan meals on long-haul flights."
    ]
    assert pesc_ep.metadata.get("reconciled_status") == "SUPERSEDED"
    assert vegan_ep.metadata.get("reconciled_status") is None
    # Intra-batch superseded episode must not remain linked in cue anchors
    all_linked_cue_ep_ids = {
        eid for cue in store.cue_anchors.values() for eid in cue.linked_episode_ids
    }
    assert initial_ep_id not in all_linked_cue_ep_ids
    assert pesc_ep.episode_id not in all_linked_cue_ep_ids

    # Part B: Simulate failure inside cue-anchor persistence during a batch that updates `vegan_ep`
    pre_ep_count = len(store.episodes)
    pre_rev_count = len(service.memory_revisions)
    pre_cue_snapshot = {k: list(v.linked_episode_ids) for k, v in store.cue_anchors.items()}
    orig_upsert_cues = store.upsert_cue_anchors

    async def _failing_upsert_cues(ctx, cues):
        raise RuntimeError("simulated cue index failure mid-transaction")

    store.upsert_cue_anchors = _failing_upsert_cues  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="simulated cue index failure mid-transaction"):
            await service.add_events_to_memory(
                app_name=app_id,
                user_id=user_id,
                session_id="sess_failed_tx",
                events=[
                    _ev("Actually, I no longer eat vegan meals; I prefer gluten-free meals on long-haul flights."),
                    _ev("Carry-on baggage allowance confirmed at 10 kilograms."),
                ],
            )
    finally:
        store.upsert_cue_anchors = orig_upsert_cues  # type: ignore[method-assign]

    # Strict atomic rollback assertions: zero orphaned revisions, zero new episodes, zero mutated targets
    assert len(store.episodes) == pre_ep_count
    assert len(service.memory_revisions) == pre_rev_count
    current_vegan = [
        ep
        for ep in store.episodes
        if "now prefer vegan meals" in ep.content_text
    ][0]
    assert current_vegan.metadata.get("reconciled_status") is None
    post_cue_snapshot = {k: list(v.linked_episode_ids) for k, v in store.cue_anchors.items()}
    assert post_cue_snapshot == pre_cue_snapshot


def test_minimal_base_dependency_import_without_optional_extras():
    """
    Verifies that the core SDK (`agentic_composite_memory` / `agentic_memory_sdk`) imports and runs
    dual-fidelity ingestion + iterative policy retrieval when ALL optional integration packages
    (`fastapi`, `uvicorn`, `asyncpg`, `neo4j`, `redis`, `mcp`, `google`, `a2a`, `rdflib`, etc.)
    are absent, and that `create_memory_platform_app` raises a clear `[server]` extra ImportError.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    probe_code = """
import asyncio
import importlib.abc
import os
import sys

BLOCKED_PREFIXES = (
    "fastapi",
    "uvicorn",
    "asyncpg",
    "neo4j",
    "redis",
    "mcp",
    "google",
    "a2a",
    "boto3",
    "opensearchpy",
    "rdflib",
    "pyshacl",
    "langgraph",
    "langchain_core",
    "sentence_transformers",
    "torch",
)

class BlockOptionalExtrasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in BLOCKED_PREFIXES:
            raise ModuleNotFoundError(f"Blocked optional package in minimal test: {fullname}", name=top)
        return None

sys.meta_path.insert(0, BlockOptionalExtrasFinder())

import agentic_composite_memory as acm
from agentic_composite_memory import (
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    Event,
    InMemoryUnifiedAdapter,
    RetrievalStrategy,
    RuleBasedMockExtractorAdapter,
    create_memory_platform_app,
    types,
)

async def _run():
    store = InMemoryUnifiedAdapter()
    svc = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    ev = Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=" Alice migrated cluster alpha to Tokio runtime. ")]))
    await svc.add_events_to_memory(app_name="t_min:core_app", user_id="u1", events=[ev])
    resp, trace = await svc.search_memory_with_trace(
        app_name="t_min:core_app",
        user_id="u1",
        query="Which runtime did Alice migrate cluster alpha to?",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
    )
    assert any("Tokio" in m.content.parts[0].text for m in resp.memories)
    assert len(trace) >= 1

    try:
        create_memory_platform_app(svc)
    except ImportError as exc:
        assert "agentic-composite-memory[server]" in str(exc)
    else:
        raise AssertionError("Expected ImportError when FastAPI is not installed")

    for grpo_call in (
        lambda: acm.GRPORetrievalController(),
        lambda: acm.GRPORetrievalController.load_checkpoint("missing.pt"),
    ):
        try:
            grpo_call()
        except ImportError as exc:
            assert "agentic-composite-memory[rl]" in str(exc)
        else:
            raise AssertionError("Expected ImportError when PyTorch is not installed")

    try:
        await svc.search_memory(
            app_name="t_min:core_app",
            user_id="u1",
            query="runtime",
            retrieval_strategy=RetrievalStrategy.GRPO_POLICY,
        )
    except ImportError as exc:
        assert "agentic-composite-memory[rl]" in str(exc)
    else:
        raise AssertionError("Expected ImportError for GRPO_POLICY without PyTorch")

asyncio.run(_run())
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir)
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Minimal dependency probe failed:\\nSTDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}"


@pytest.mark.asyncio
async def test_dual_layer_atomic_fact_distiller_parent_segment_clustering_and_api_parity():
    """
    Verifies Dual-Layer Segment + Decontextualized Atomic-Fact Ingestion & Clustered Retrieval:
      1. `HarmonicAtomicFactDistiller` resolves pronouns + relative timestamps via pluggable `llm_fn`
         (including `<think>` + markdown fence stripping) and deterministic zero-LLM fallback.
      2. `add_events_to_memory(..., segment_topically=True, extract_atomic_facts=True)` links atomic
         facts (`is_atomic_fact=True`) to parent topical segments (`parent_segment_id`, `source_episode_ids`)
         and commits turns + parent segments + atomic facts + cues + revisions in one atomic batch.
      3. `IterativePolicyRetriever.retrieve(..., hydrate_parent_segments=True, collapse_covered_children=True)`
         hydrates corroborated parent segments, collapses duplicate child turns while retaining atomic facts,
         and sorts `[Parent Segment -> Atomic Facts]` chronologically.
    """
    import json
    from agentic_memory_sdk import (
        HarmonicAtomicFactDistiller,
        HarmonicQueryMode,
        IterativePolicyRetriever,
    )

    async def _mock_fact_llm(prompt: str) -> str:
        assert "16 June 2023" in prompt
        return (
            "<think>Resolving 'last year' from 16 June 2023 -> 2022 and 'she' -> Elena.</think>\n"
            "```json\n"
            + json.dumps(
                {
                    "facts": [
                        {
                            "index": "Elena Kyoto pottery apprenticeship in 2022",
                            "fact_text": "Elena completed a 3-month stoneware pottery apprenticeship in Kyoto in 2022.",
                            "cues": ["Elena Kyoto pottery", "stoneware apprenticeship 2022"],
                        }
                    ]
                }
            )
            + "\n```"
        )

    parsed_facts = await HarmonicAtomicFactDistiller.distill_segment(
        "Marco: When did you study ceramics in Japan?\nElena: I finished my 3-month stoneware apprenticeship in Kyoto last year!",
        reference_timestamp="16 June 2023",
        llm_fn=_mock_fact_llm,
    )
    assert len(parsed_facts) == 1
    assert "2022" in parsed_facts[0].fact_text
    assert parsed_facts[0].index == "Elena Kyoto pottery apprenticeship in 2022"

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
        fact_distiller_llm_fn=_mock_fact_llm,
    )

    def _ev(author: str, txt: str) -> Event:
        return Event(
            author=author,
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    await service.add_events_to_memory(
        app_name="t_dual:concierge",
        user_id="pair_1",
        session_id="s1",
        custom_metadata={"session_date": "16 June 2023", "session_idx": 1},
        segment_topically=True,
        extract_atomic_facts=True,
        events=[
            _ev("Marco", "When did you study ceramics in Japan?"),
            _ev("Elena", "I finished my 3-month stoneware apprenticeship in Kyoto last year!"),
            _ev("Marco", "That sounds incredible, do you still use a kick wheel?"),
        ],
    )

    assert service.observability.counters["topical_segments_created"] >= 1
    assert service.observability.counters["atomic_facts_distilled"] >= 1
    atomic_eps = [e for e in store.episodes if e.metadata.get("is_atomic_fact")]
    parent_eps = [e for e in store.episodes if e.metadata.get("is_parent_segment")]
    assert len(atomic_eps) == 1 and len(parent_eps) >= 1
    assert atomic_eps[0].primary_abstraction == "Elena Kyoto pottery apprenticeship in 2022"
    assert atomic_eps[0].metadata.get("parent_segment_id") == parent_eps[0].episode_id
    assert set(parent_eps[0].metadata.get("child_episode_ids") or []).issubset(
        set(atomic_eps[0].metadata.get("source_episode_ids") or [])
    )

    ctx = await store.resolve_context("t_dual", "concierge", "pair_1")
    policy = IterativePolicyRetriever(seed_store=store, embedder=embedder, max_steps=2)
    eps, trace = await policy.retrieve(
        ctx=ctx,
        query="What year did Elena study stoneware pottery in Kyoto?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=4,
        hydrate_parent_segments=True,
        collapse_covered_children=True,
        chronological_order=True,
    )
    # Parent segment must appear before its distilled atomic fact, and its covered raw child turns must be collapsed
    covered_ids = set(parent_eps[0].metadata.get("child_episode_ids") or [])
    retrieved_ids = {e.episode_id for e in eps}
    assert parent_eps[0].episode_id in retrieved_ids
    assert atomic_eps[0].episode_id in retrieved_ids
    assert not (covered_ids & retrieved_ids)
    kinds = [
        "parent"
        if e.metadata.get("is_parent_segment")
        else ("fact" if e.metadata.get("is_atomic_fact") else "turn")
        for e in eps
    ]
    assert kinds.index("parent") < kinds.index("fact")


@pytest.mark.asyncio
async def test_extraction_profiles_sha256_prededup_structured_filters_recency_and_prompt_hydration():
    """
    Verifies:
      1. SHA-256 content-hash pre-deduplication skips `embedder.embed` completely on duplicate turns.
      2. Per-app `ExtractionProfile.DISCRETE_FACTS` skips ABox graph extraction while indexing episodes.
      3. Structured `topics`, `entities`, and `created_after`/`created_before` filters + exponential recency-decay
         (while keeping `pinned_cognitive=True` PolicyGuardrails undecayed).
      4. Single-call `/v1/memory/prompt` (`hydrate_session_prompt`) merges 5 layers and propagates `truncated=True`.
    """
    from datetime import datetime, timedelta, timezone
    from typing import Any

    from agentic_memory_sdk import (
        ActiveSessionTurn,
        AppMemoryManifest,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        ExtractionProfile,
        GovernanceTier,
        InMemoryUnifiedAdapter,
        PlatformOntologyRegistrar,
        RuleBasedMockExtractorAdapter,
    )

    class _CountingEmbedder(DeterministicHashEmbeddingAdapter):
        def __init__(self) -> None:
            super().__init__(dim=64)
            self.calls = 0

        async def embed(self, text: str) -> list[float]:
            self.calls += 1
            return await super().embed(text)

    class _CountingExtractor(RuleBasedMockExtractorAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def extract(self, transcript: str, tbox: Any) -> Any:
            self.calls += 1
            return await super().extract(transcript, tbox)

    store = InMemoryUnifiedAdapter()
    embedder = _CountingEmbedder()
    extractor = _CountingExtractor()
    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(
        AppMemoryManifest(
            tenant_id="t1",
            app_name="fast_etl_app",
            governance_tier=GovernanceTier.TIER0_AUTO,
            extraction_profile=ExtractionProfile.DISCRETE_FACTS,
            enable_content_hash_dedup=True,
        )
    )

    dup_ev = Event(
        author="user",
        content=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Preferred warehouse for SKU-404 is Austin-Hub.")],
        ),
    )
    await service.add_events_to_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        events=[dup_ev],
        custom_metadata={"topics": ["inventory", "routing"], "entities": ["SKU-404", "Austin-Hub"]},
    )
    # DISCRETE_FACTS profile must skip LLM graph extractor completely!
    assert extractor.calls == 0
    calls_after_first = embedder.calls

    # Re-ingesting the exact same turn short-circuits via SHA-256 pre-dedup with ZERO embedder calls!
    await service.add_events_to_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        events=[dup_ev],
    )
    assert embedder.calls == calls_after_first
    assert service.observability.counters["content_hash_dedup_hits"] == 1

    # Add an older memory (120 days ago) and a pinned guardrail (120 days ago) + fresh memory (now)
    await service.add_events_to_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Legacy warehouse for SKU-404 was Denver-Depot.")],
                ),
            ),
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Guardrail: must never ship SKU-404 via unrefrigerated carrier."
                        )
                    ],
                ),
            ),
        ],
        custom_metadata={"topics": ["compliance"], "entities": ["SKU-404"]},
    )
    old_dt = datetime.now(timezone.utc) - timedelta(days=120)
    for ep in store.episodes:
        if "Denver-Depot" in ep.content_text or "Guardrail:" in ep.content_text:
            ep.created_at = old_dt

    # Structured filter: topics=['inventory'] + created_after (last 7 days) excludes 120-day-old Denver-Depot!
    recent_cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
    filtered_resp = await service.search_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        query="warehouse for SKU-404",
        topics=["inventory"],
        entities=["SKU-404"],
        created_after=recent_cutoff,
    )
    texts = [m.content.parts[0].text for m in filtered_resp.memories]
    assert any("Austin-Hub" in t for t in texts)
    assert not any("Denver-Depot" in t for t in texts)

    # Recency boost (`recency_weight=0.85`, `recency_half_life_days=7.0`) ranks fresh Austin-Hub & pinned guardrail above old Denver-Depot
    recency_resp = await service.search_memory(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        query="warehouse for SKU-404",
        recency_weight=0.85,
        recency_half_life_days=7.0,
    )
    ep_memories = [
        m.content.parts[0].text
        for m in recency_resp.memories
        if m.author not in ("working_memory_blocks", "platform_playbook_cache", "platform_knowledge_graph")
    ]
    austin_idx = next(i for i, t in enumerate(ep_memories) if "Austin-Hub" in t)
    denver_idx = next(i for i, t in enumerate(ep_memories) if "Denver-Depot" in t)
    assert austin_idx < denver_idx

    # Hydrate 5-layer prompt with working block + playbook + active session under tight budget (`truncated=True`)
    await service.async_upsert_working_memory_block(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        label="operator_role",
        value="Cold-chain inventory director",
    )
    await service.register_playbook(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        trigger_intent="warehouse routing for SKU-404",
        workflow_steps=["verify_reefer_truck", "dispatch_austin_hub"],
        resolution_summary="Cold-chain dispatch SOP",
    )
    await service.append_managed_session_turn(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        session_id="prompt_sess_1",
        turn=ActiveSessionTurn(
            author="user", text="Prepare cold-chain shipment batch 12 for SKU-404."
        ),
        auto_consolidate_every_n=10,
    )
    hydrated_full = await service.hydrate_session_prompt(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        query="warehouse routing for SKU-404?",
        session_id="prompt_sess_1",
        max_tokens=2000,
    )
    assert "working_memory_blocks" in hydrated_full.layers_included
    assert "procedural_playbooks" in hydrated_full.layers_included
    assert "episodic_memories" in hydrated_full.layers_included
    assert "active_session_window" in hydrated_full.layers_included
    assert hydrated_full.truncated is False

    hydrated_tight = await service.hydrate_session_prompt(
        app_name="t1:fast_etl_app",
        user_id="ops_dana",
        query="How should we route SKU-404?",
        session_id="prompt_sess_1",
        max_tokens=80,
    )
    assert hydrated_tight.truncated is True


@pytest.mark.asyncio
async def test_concept_consolidation_selective_hydration_and_pytorch_grpo_policy(tmp_path):
    """
    Verifies:
      1. `ConceptAbstractionConsolidator`:
         - Merges intra-batch and cross-session evolving `atomic_fact` records sharing the same
           lead subject and primary abstraction concept while strictly refusing to merge sibling
           alphanumeric identifiers (`ORD-99201` vs. `ORD-99202`).
         - Records immutable `CONSOLIDATE_CONCEPT` revisions and carries forward `parent_segment_ids`.
      2. Token-Budgeted Marginal-Utility Selective Parent-Segment Hydration (`max_hydration_tokens`):
         - Hydrates high-corroboration parent segments within budget, cutting hydrated parent tokens
           by >50% compared to unbounded `max_parents=10` while keeping the target evidence segment.
      3. Real PyTorch `GRPOTrainer` + `GRPORetrievalController` (`RetrievalStrategy.GRPO_POLICY`):
         - Verifies group-relative advantage normalization (`mean=0, std=1`), clipped surrogate +
           exact categorical KL loss backpropagation, reward lift after GRPO training on multi-hop
           relative-pointer queries, `.pt` checkpoint persistence, and end-to-end execution through
           `CompositeMemoryService.search_memory_with_trace(retrieval_strategy='grpo_policy')`.
    """
    import math
    from agentic_memory_sdk import (
        AppMemoryManifest,
        CompositeMemoryService,
        ConceptAbstractionConsolidator,
        DeterministicHashEmbeddingAdapter,
        Event,
        GRPOPolicyNetwork,
        GRPORetrievalController,
        GRPORewardConfig,
        GRPOTrainer,
        GRPOTrainingExample,
        InMemoryUnifiedAdapter,
        PlatformOntologyRegistrar,
        RetrievalStrategy,
        RuleBasedMockExtractorAdapter,
        types,
    )

    # 1. Sibling-ID safety & cross-session concept consolidation
    sig_99201 = ConceptAbstractionConsolidator.concept_signature(
        "Order ORD-99201 fulfillment routing", ["ORD-99201 hub"], "Order ORD-99201 ships from Denver."
    )
    sig_99202 = ConceptAbstractionConsolidator.concept_signature(
        "Order ORD-99202 fulfillment routing", ["ORD-99202 hub"], "Order ORD-99202 ships from Dallas."
    )
    assert ConceptAbstractionConsolidator.concepts_compatible(sig_99201, sig_99202) is False

    store = InMemoryUnifiedAdapter()
    embedder = DeterministicHashEmbeddingAdapter(dim=128)
    registrar = PlatformOntologyRegistrar(store)
    await registrar.register_adk_app(AppMemoryManifest(tenant_id="t_grpo", app_name="mem_agent"))

    async def _mock_fact_llm(prompt: str) -> dict:
        if "signed up for the Austin charity marathon" in prompt:
            return {
                "facts": [
                    {
                        "index": "Elena Austin charity marathon participation",
                        "fact_text": "Elena signed up for the Austin charity marathon on May 5, 2026.",
                        "cues": ["Elena charity marathon", "Austin marathon registration"],
                    }
                ]
            }
        if "finished the Austin charity marathon" in prompt:
            return {
                "facts": [
                    {
                        "index": "Elena Austin charity marathon participation",
                        "fact_text": "Elena finished the Austin charity marathon in 3 hours 42 minutes on May 20, 2026.",
                        "cues": ["Elena marathon finish time", "Austin charity marathon"],
                    }
                ]
            }
        return {"facts": []}

    service = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
        fact_distiller_llm_fn=_mock_fact_llm,
        max_context_tokens=4000,
    )

    def _ev(author: str, txt: str) -> Event:
        return Event(
            author=author,
            content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]),
        )

    await service.add_events_to_memory(
        app_name="t_grpo:mem_agent",
        user_id="elena",
        session_id="s_may_05",
        segment_topically=True,
        extract_atomic_facts=True,
        consolidate_concepts=True,
        events=[
            _ev("Elena", "I just signed up for the Austin charity marathon this morning!"),
            _ev("Coach", "Awesome, let's build your 5-week pace plan for the Austin race."),
        ],
    )
    await service.add_events_to_memory(
        app_name="t_grpo:mem_agent",
        user_id="elena",
        session_id="s_may_20",
        segment_topically=True,
        extract_atomic_facts=True,
        consolidate_concepts=True,
        events=[
            _ev("Elena", "I finished the Austin charity marathon in 3 hours 42 minutes today!"),
            _ev("Coach", "Incredible finish time on that hilly Austin course!"),
        ],
    )

    active_atomic_facts = [
        ep
        for ep in store.episodes
        if ep.tenant_id == "t_grpo"
        and ep.metadata.get("is_atomic_fact")
        and ep.metadata.get("reconciled_status") != "SUPERSEDED"
    ]
    assert len(active_atomic_facts) == 1
    consolidated_ep = active_atomic_facts[0]
    assert "May 5, 2026" in consolidated_ep.content_text
    assert "3 hours 42 minutes" in consolidated_ep.content_text
    assert len(consolidated_ep.metadata.get("parent_segment_ids") or []) == 2
    assert any(r.action == "CONSOLIDATE_CONCEPT" for r in service.memory_revisions)

    # 2. Token-Budgeted Selective Parent-Segment Hydration (`max_hydration_tokens`)
    for noise_i in range(3):
        filler_body = " ".join([f"Distractor split table {noise_i} word_{w}" for w in range(110)])
        await service.add_events_to_memory(
            app_name="t_grpo:mem_agent",
            user_id="elena",
            session_id=f"s_noise_{noise_i}",
            segment_topically=True,
            events=[
                _ev("Elena", f"Elena finish time Austin charity marathon gear note {noise_i}."),
                _ev("Coach", f"Long background log {noise_i}: {filler_body}"),
            ],
        )

    unbounded_resp, _ = await service.search_memory_with_trace(
        app_name="t_grpo:mem_agent",
        user_id="elena",
        query="What was Elena's finish time in the Austin charity marathon?",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        hydrate_parent_segments=True,
    )
    budgeted_resp, _ = await service.search_memory_with_trace(
        app_name="t_grpo:mem_agent",
        user_id="elena",
        query="What was Elena's finish time in the Austin charity marathon?",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        hydrate_parent_segments=True,
        max_hydration_tokens=180,
    )
    unbounded_chars = sum(len(m.content.parts[0].text) for m in unbounded_resp.memories)
    budgeted_chars = sum(len(m.content.parts[0].text) for m in budgeted_resp.memories)
    assert budgeted_chars < int(unbounded_chars * 0.55)
    budgeted_blob = "\n".join(m.content.parts[0].text for m in budgeted_resp.memories)
    assert "3 hours 42 minutes" in budgeted_blob

    # 3. Real PyTorch GRPO Policy Training, Advantage Math, KL Regularization & Checkpoint Inference
    advs = GRPOTrainer.compute_group_advantages([1.0, 2.0, 3.0, 4.0])
    assert abs(sum(advs)) < 1e-5
    variance = sum(a * a for a in advs) / len(advs)
    assert math.isclose(variance, 1.0, rel_tol=1e-3)

    # Multi-hop pointer environment for GRPO training:
    # Query asks for Project-Helios's vault region; initial hit says "Project-Helios uses the same vault region as Project-Atlas",
    # and RE_QUERY("Project-Atlas vault region") retrieves "Project-Atlas stores keys in eu-zurich-vault-02".
    rl_store = InMemoryUnifiedAdapter()
    rl_reg = PlatformOntologyRegistrar(rl_store)
    await rl_reg.register_adk_app(AppMemoryManifest(tenant_id="t_rl", app_name="rl_app"))
    rl_svc = CompositeMemoryService(
        registry_adapter=rl_store,
        seed_store_adapter=rl_store,
        graph_adapter=rl_store,
        embedding_adapter=embedder,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    await rl_svc.add_events_to_memory(
        app_name="t_rl:rl_app",
        user_id="u_rl",
        session_id="s_atlas",
        defer_extraction=True,
        events=[
            _ev("user", "Project-Atlas is hosted in datacenter eu-zurich-vault-02."),
        ],
    )
    await rl_svc.add_events_to_memory(
        app_name="t_rl:rl_app",
        user_id="u_rl",
        session_id="s_distractors",
        defer_extraction=True,
        events=[
            _ev("user", "Project-Helios uses the same datacenter as Project-Atlas for encryption keys."),
            *[
                _ev("user", f"Encryption keys audit log {k} for unrelated service-west-{k} datacenter check.")
                for k in range(8)
            ],
        ],
    )
    rl_ctx = await rl_store.resolve_context("t_rl", "rl_app", "u_rl")
    atlas_ep = next(ep for ep in rl_store.episodes if "eu-zurich-vault-02" in ep.content_text)
    helios_ep = next(ep for ep in rl_store.episodes if "Project-Helios" in ep.content_text)

    train_ex = GRPOTrainingExample(
        query="Which datacenter does Project-Helios use for encryption keys?",
        ctx=rl_ctx,
        seed_store=rl_store,
        gold_evidence_ids=[atlas_ep.episode_id, helios_ep.episode_id],
        gold_answer="eu-zurich-vault-02",
        top_k=6,
    )

    net = GRPOPolicyNetwork(hidden_dim=64, num_heads=4)
    controller = GRPORetrievalController(network=net, target_token_budget=600)
    trainer = GRPOTrainer(
        controller,
        embedder=embedder,
        reward_config=GRPORewardConfig(),
        group_size=6,
        max_steps=2,
        lr=3e-3,
        kl_beta=0.02,
        inner_epochs=4,
        seed=7,
    )

    await trainer.warmstart_from_heuristic([train_ex], epochs=3)
    m_ep1 = await trainer.train_epoch([train_ex], batch_size=1)
    m_ep2 = await trainer.train_epoch([train_ex], batch_size=1)
    assert math.isfinite(m_ep1["loss"]) and math.isfinite(m_ep2["loss"])
    assert m_ep2["kl_div"] >= 0.0
    assert m_ep2["mean_evidence_recall"] >= 0.80

    ckpt_file = controller.save_checkpoint(
        tmp_path / "grpo_test_policy.pt",
        extra_metadata={"trained_on": "synthetic_pointer_unit_test", "epochs": 2},
    )
    assert ckpt_file.exists()

    loaded_ctrl = GRPORetrievalController.load_checkpoint(ckpt_file)
    rl_svc.grpo_controller = loaded_ctrl
    # Multi-hop pointer query: `atlas_ep` is outside top-6 initial hits, so GRPO MUST issue RE_QUERY
    grpo_resp, grpo_trace = await rl_svc.search_memory_with_trace(
        app_name="t_rl:rl_app",
        user_id="u_rl",
        query="Which datacenter does Project-Helios use for encryption keys?",
        retrieval_strategy=RetrievalStrategy.GRPO_POLICY,
        max_policy_steps=2,
    )
    grpo_blob = "\n".join(m.content.parts[0].text for m in grpo_resp.memories)
    assert "eu-zurich-vault-02" in grpo_blob
    assert any(s.action in ("RE_QUERY", "EXPAND") for s in grpo_trace)

    # Direct single-hop query: `atlas_ep` is ALREADY in Step-0 Working Set, so GRPO stops immediately at Step 1
    _direct_resp, direct_trace = await rl_svc.search_memory_with_trace(
        app_name="t_rl:rl_app",
        user_id="u_rl",
        query="Which datacenter is Project-Atlas hosted in?",
        retrieval_strategy=RetrievalStrategy.GRPO_POLICY,
        max_policy_steps=2,
    )
    assert any(s.action == "STOP" for s in direct_trace)


@pytest.mark.asyncio
async def test_multihop_bridge_requery_windowed_parent_hydration_and_max_segment_chars():
    """
    Adversarial verification of:
      1. `TopicalConversationSegmenter.segment_turns(..., max_segment_chars=...)` splitting long
         essay-style turns cleanly at character budget boundaries without dropping turns.
      2. `HarmonicFrontierExpander.hydrate_parent_segments` extracting the highest query-overlap
         contiguous passage window (`is_windowed_parent=True`) instead of starving to 0 parents
         when an individual parent segment exceeds `max_hydration_tokens`, while keeping retrieved
         child episodes un-collapsed.
      3. `IterativePolicyRetriever._extract_bridge_requery` resolving 2- and 3-hop compositional
         entity chains (`A -> B -> C`) with 0 LLM calls, strictly following the LATEST chronological
         hop value when an earlier hop fact was superseded.
    """
    from agentic_memory_sdk import (
        AppMemoryManifest,
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        HarmonicQueryMode,
        InMemoryUnifiedAdapter,
        IterativePolicyRetriever,
        PlatformOntologyRegistrar,
        RuleBasedMockExtractorAdapter,
        TopicalConversationSegmenter,
    )
    from agentic_memory_sdk.service import Event, types

    # 1. max_segment_chars splits long essay turns cleanly
    essay_turns = [
        {"author": "User", "text": "Topic A question " + ("alpha " * 250)},
        {"author": "Assistant", "text": "Topic A detailed essay " + ("alpha " * 260)},
        {"author": "User", "text": "Topic B follow-up " + ("alpha " * 250)},
        {"author": "Assistant", "text": "Topic B detailed essay with target token NostalgiaStore " + ("alpha " * 260)},
    ]
    segs = await TopicalConversationSegmenter.segment_turns(
        essay_turns, max_segment_chars=3200
    )
    assert len(segs) >= 2
    covered = [i for s in segs for i in s.turn_indices]
    assert covered == [0, 1, 2, 3]

    # 2. Windowed parent hydration never starves to 0 tokens on an oversized parent
    store = InMemoryUnifiedAdapter()
    emb = DeterministicHashEmbeddingAdapter(dim=64)
    svc = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=emb,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    reg = PlatformOntologyRegistrar(store)
    await reg.register_adk_app(AppMemoryManifest(tenant_id="t_win", app_name="app"))

    await svc.add_events_to_memory(
        app_name="t_win:app",
        user_id="u1",
        events=[
            Event(
                author=t["author"],
                content=types.Content(role="user", parts=[types.Part.from_text(text=t["text"])]),
            )
            for t in essay_turns
        ],
        defer_extraction=True,
        segment_topically=True,
    )
    ctx = await store.resolve_context("t_win", "app", "u1")
    pol = IterativePolicyRetriever(seed_store=store, embedder=emb, max_steps=2)
    win_eps, _ = await pol.retrieve(
        ctx=ctx,
        query="Which store was recommended: NostalgiaStore?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=4,
        hydrate_parent_segments=True,
        max_hydration_tokens=300,  # smaller than full 3200-char parent -> triggers windowed slice!
        collapse_covered_children=True,
    )
    assert any(ep.metadata.get("is_parent_segment") for ep in win_eps)
    assert any("NostalgiaStore" in ep.content_text for ep in win_eps)

    # 3. Multi-hop bridge RE_QUERY follows LATEST chronological hop (`basketball -> Soviet Union -> Russellville`)
    await reg.register_adk_app(AppMemoryManifest(tenant_id="t_mh", app_name="app"))
    hop_sessions = [
        (
            "2025-01-01",
            1,
            [
                "Tunisia national team is associated with the sport of association football.",
                "association football was created in the country of England.",
                "The capital of England is London.",
            ],
        ),
        (
            "2025-01-10",
            2,
            [
                "The capital of Soviet Union is Russellville.",
                "basketball was created in the country of Soviet Union.",
            ],
        ),
        (
            "2025-01-18",
            3,
            [
                "Tunisia national team is associated with the sport of basketball.",
            ],
        ),
    ]
    for s_idx, (s_date, s_num, lines) in enumerate(hop_sessions):
        # Add filler distractors so hop-2/3 facts aren't trivially in top-3 of Step 0
        batch_lines = [*lines, *[f"Unrelated filler record {s_idx}_{k} about botany." for k in range(8)]]
        await svc.add_events_to_memory(
            app_name="t_mh:app",
            user_id="u_mh",
            session_id=f"s_{s_num}",
            custom_metadata={"session_date": s_date, "session_idx": s_num},
            defer_extraction=True,
            events=[
                Event(
                    author="FactUpdate",
                    content=types.Content(role="user", parts=[types.Part.from_text(text=ln)]),
                )
                for ln in batch_lines
            ],
        )

    mh_ctx = await store.resolve_context("t_mh", "app", "u_mh")
    mh_pol = IterativePolicyRetriever(seed_store=store, embedder=emb, max_steps=3)
    mh_eps, mh_trace = await mh_pol.retrieve(
        ctx=mh_ctx,
        query="Which city is the capital of the country of origin for the sport of the Tunisia national team?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=5,
    )
    requeries = [s.query for s in mh_trace if s.action == "RE_QUERY"]
    assert any("basketball" in rq.lower() for rq in requeries), f"Expected bridge RE_QUERY on latest hop 'basketball', got {requeries}"
    combined_mh = "\n".join(ep.content_text for ep in mh_eps)
    assert "Russellville" in combined_mh


@pytest.mark.asyncio
async def test_auto_adaptive_parent_hydration_and_grpo_chain_depth_guard():
    """
    Adversarial `v0.8.0` regression test verifying:
      1. `HarmonicFrontierExpander.resolve_adaptive_hydration_tokens` & `max_hydration_tokens="auto"`
         scaling automatically from ~900 tokens on short casual dialogue segments (median ~150 tokens)
         up to ~2,800 tokens on long multi-paragraph essay segments (median ~820 tokens).
      2. End-to-end `max_hydration_tokens="auto"` parity across SDK `search_memory_with_trace`,
         FastAPI REST `POST /v1/memory/search`, `RemoteCompositeMemoryService`, and MCP `recall_context`.
      3. `IterativePolicyRetriever._decide_step` respecting a `GRPORetrievalController` `STOP`
         decision on 1-clause questions (`chain_ops < 2`) while overriding `STOP` on genuine
         >=2-clause compositional chains (`A -> B -> C`).
    """
    from httpx import ASGITransport, AsyncClient

    from agentic_memory_sdk import (
        CompositeMemoryService,
        DeterministicHashEmbeddingAdapter,
        EpisodicRecord,
        HarmonicFrontierExpander,
        HarmonicQueryMode,
        InMemoryUnifiedAdapter,
        IterativePolicyRetriever,
        PolicyRetrievalDecision,
        RemoteCompositeMemoryService,
        RetrievalStrategy,
        RuleBasedMockExtractorAdapter,
        create_memory_platform_app,
    )
    from agentic_memory_sdk.service import Event, types

    # 1. Verify mathematical scaling across short chat vs. long essay parent geometries
    short_parents = [
        EpisodicRecord(
            tenant_id="t_auto",
            app_name="chat_app",
            user_id="u1",
            session_id="s1",
            namespace="app:t_auto:chat_app",
            author="TopicalEpisode",
            content_text="Alice: Let's meet Tuesday at 4pm. " * 18,  # ~153 tokens
            metadata={"is_parent_segment": True},
        )
        for _ in range(5)
    ]
    short_budget, short_med = HarmonicFrontierExpander.resolve_adaptive_hydration_tokens(
        short_parents
    )
    assert 130 <= short_med <= 180
    assert short_budget == 900

    long_parents = [
        EpisodicRecord(
            tenant_id="t_auto",
            app_name="essay_app",
            user_id="u1",
            session_id="s2",
            namespace="app:t_auto:essay_app",
            author="TopicalEpisode",
            content_text="Architecture deep-dive paragraph covering distributed consensus. "
            * 50,  # ~812 tokens
            metadata={"is_parent_segment": True},
        )
        for _ in range(5)
    ]
    long_budget, long_med = HarmonicFrontierExpander.resolve_adaptive_hydration_tokens(
        long_parents
    )
    assert 750 <= long_med <= 860
    assert long_budget == 2800

    # 2. Verify end-to-end `"auto"` hydration over SDK, REST `/v1/memory/search`, Remote client, and MCP
    store = InMemoryUnifiedAdapter()
    emb = DeterministicHashEmbeddingAdapter(dim=96)
    svc = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=emb,
        extractor_adapter=RuleBasedMockExtractorAdapter(),
    )
    await svc.add_events_to_memory(
        app_name="t_auto:chat_app",
        user_id="u1",
        session_id="chat_s1",
        segment_topically=True,
        defer_extraction=True,
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Order ORD-44100 ships via cold-chain carrier PolarFreight-01."
                        )
                    ],
                ),
            ),
            Event(
                author="agent",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text="Confirmed: PolarFreight-01 departs Bay 7 at 06:00 UTC."
                        )
                    ],
                ),
            ),
        ],
    )

    _resp, trace = await svc.search_memory_with_trace(
        app_name="t_auto:chat_app",
        user_id="u1",
        query="Which carrier ships Order ORD-44100?",
        retrieval_strategy=RetrievalStrategy.ITERATIVE_POLICY,
        hydrate_parent_segments=True,
        max_hydration_tokens="auto",
    )
    hyd_steps = [s for s in trace if s.action == "HYDRATE_PARENTS"]
    assert hyd_steps and "auto_budget=900 tokens" in hyd_steps[0].reason

    app = create_memory_platform_app(svc, enable_outbox_worker=False)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        remote = RemoteCompositeMemoryService(base_url="http://test", http_client=http)
        rem_resp, rem_trace = await remote.search_memory_with_trace(
            app_name="t_auto:chat_app",
            user_id="u1",
            query="Which carrier ships Order ORD-44100?",
            retrieval_strategy="iterative_policy",
            hydrate_parent_segments=True,
            max_hydration_tokens="auto",
        )
        assert rem_resp.memories
        assert any("auto_budget=900 tokens" in str(st.get("reason", "")) for st in rem_trace)

        mcp_res = await http.post(
            "/v1/mcp/call",
            json={
                "tool_name": "recall_context",
                "arguments": {
                    "app_name": "t_auto:chat_app",
                    "user_id": "u1",
                    "query": "Which carrier ships Order ORD-44100?",
                    "retrieval_strategy": "iterative_policy",
                    "hydrate_parent_segments": True,
                    "max_hydration_tokens": "auto",
                },
            },
        )
        assert mcp_res.status_code == 200

    # 3. Verify GRPO early-STOP chain-depth guard: 1-clause STOP respected vs. >=2-clause bridge override
    class _AlwaysStopGrpoStub:
        async def decide(self, **_kwargs):
            return PolicyRetrievalDecision(
                action="STOP", confidence=0.94, reason="Learned GRPO early STOP"
            )

    await svc.add_events_to_memory(
        app_name="t_auto:bridge_app",
        user_id="u_br",
        session_id="br_s1",
        custom_metadata={"session_date": "2026-03-01", "session_idx": 1},
        defer_extraction=True,
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Melanie signed up for the pottery workshop in Portland."
                        )
                    ],
                ),
            ),
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="The author of Our Mutual Friend is Pius XII."
                        )
                    ],
                ),
            ),
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="The spouse of Pius XII is Sovereign Citizen."
                        )
                    ],
                ),
            ),
        ],
    )
    br_ctx = await store.resolve_context("t_auto", "bridge_app", "u_br")
    grpo_pol = IterativePolicyRetriever(
        seed_store=store,
        embedder=emb,
        max_steps=3,
        grpo_controller=_AlwaysStopGrpoStub(),
    )

    # 1-clause casual question ("for the"): GRPO STOP must NOT be overridden
    _eps_1hop, tr_1hop = await grpo_pol.retrieve(
        ctx=br_ctx,
        query="When did Melanie sign up for the pottery workshop?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=3,
    )
    assert [s.action for s in tr_1hop] == ["INIT_RETRIEVE", "STOP"]

    # >=2-clause compositional chain ("of ... of ..."): GRPO STOP is overridden by bridge RE_QUERY
    _eps_mhop, tr_mhop = await grpo_pol.retrieve(
        ctx=br_ctx,
        query="Who is the spouse of the author of Our Mutual Friend?",
        query_mode=HarmonicQueryMode.BOTH,
        top_k=2,
    )
    assert any(s.action == "RE_QUERY" and "Pius XII" in s.query for s in tr_mhop)
