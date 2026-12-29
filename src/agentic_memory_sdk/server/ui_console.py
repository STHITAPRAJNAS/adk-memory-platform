"""
Self-contained Visual Memory & Ontology Governance Console UI (`GET /ui`).

Provides Vertex AI Memory Bank Console & Letta ADE parity out of the box with zero
external frontend build steps and strict XSS hardening (zero inline event-handler
attributes; all user/entity strings strictly HTML-escaped and bound via `data-*`
event delegation):
  - Tab 1: User Memory Inspector & Inline Editor (Edit / Delete / Cognitive Badges / TTL)
  - Tab 2: Tier-2 Bi-Temporal Graph & Tier-3 Procedural Playbooks
  - Tab 3: Letta-Style Working Memory Blocks Editor (Replace / Append)
  - Tab 4: Immutable Memory Revisions Audit Trail (ADD / UPDATE / RESOLVE / DELETE / EXPIRE / MANUAL_EDIT)
  - Tab 5: Ontology Governance & Steward Console (Domain Packs, Certify, Auto-Evolve, Audit Log)
  - Tab 6: Multi-Format Documents & Operational Runbooks Ingestor
  - Tab 7: 7-Stage Auto-Dreaming & Background Task Supervisor
  - Tab 8: Live Observability, Topology & Telemetry (`/v1/metrics` + `/v1/platform/topology`)
"""

from __future__ import annotations

CONSOLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Agentic Composite Memory — Governance &amp; Inspector Console</title>
  <style>
    :root {
      --bg: #0b1020; --panel: #131a2e; --border: #253052;
      --text: #e6ecff; --muted: #93a3c7; --accent: #5b8cff;
      --green: #3ddc97; --amber: #ffb84d; --red: #ff6b6b; --purple: #b48eff;
    }
    * { box-sizing: border-box; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); }
    header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
      padding: 14px 24px; background: var(--panel); border-bottom: 1px solid var(--border); }
    header h1 { margin: 0; font-size: 17px; font-weight: 600; letter-spacing: 0.2px; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .b-blue { background: rgba(91,140,255,0.2); color: #8fb2ff; }
    .b-green { background: rgba(61,220,151,0.18); color: var(--green); }
    .b-amber { background: rgba(255,184,77,0.18); color: var(--amber); }
    .b-red { background: rgba(255,107,107,0.18); color: var(--red); }
    .b-purple { background: rgba(180,142,255,0.2); color: var(--purple); }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    input, select, textarea { background: #0c1224; border: 1px solid var(--border); color: var(--text);
      padding: 7px 10px; border-radius: 6px; font-size: 13px; }
    button { background: var(--accent); color: #fff; border: none; padding: 7px 13px; border-radius: 6px;
      font-size: 13px; font-weight: 500; cursor: pointer; }
    button:hover { opacity: 0.9; }
    button.sec { background: #233052; }
    button.danger { background: #8f2d38; }
    nav { display: flex; gap: 6px; padding: 12px 24px 0; border-bottom: 1px solid var(--border); }
    nav button { background: transparent; color: var(--muted); border-radius: 6px 6px 0 0; padding: 9px 14px; }
    nav button.active { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-bottom: none; }
    main { padding: 20px 24px; max-width: 1280px; margin: 0 auto; }
    .tab { display: none; }
    .tab.active { display: block; }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 14px; }
    .row { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
    .muted { color: var(--muted); font-size: 12px; }
    pre { background: #090e1c; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; border: 1px solid #1c2642; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
    .kpi { font-size: 26px; font-weight: 700; margin-top: 4px; color: var(--green); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Agentic Composite Memory Console <span class="badge b-blue">v{{VERSION}}</span></h1>
      <div class="muted">3-Tier Ontology-Grounded Memory Inspector · Bi-Temporal Graph · Overflow Queue · Playbooks · <a href="/docs" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">OpenAPI /docs</a></div>
    </div>
    <div class="controls">
      <input id="appName" placeholder="tenant:app_name" value="t1:default_app" />
      <input id="userId" placeholder="user_id" value="user_1" />
      <input id="apiKey" type="password" placeholder="Optional API Key / JWT" />
      <button type="button" data-action="refresh-all">Refresh</button>
    </div>
  </header>

  <nav>
    <button type="button" class="active" data-action="show-tab" data-tab="memories">Memory Inspector</button>
    <button type="button" data-action="show-tab" data-tab="graph">Graph &amp; Playbooks</button>
    <button type="button" data-action="show-tab" data-tab="blocks">Working Blocks</button>
    <button type="button" data-action="show-tab" data-tab="revisions">Memory Revisions</button>
    <button type="button" data-action="show-tab" data-tab="ontology">Ontology Steward</button>
    <button type="button" data-action="show-tab" data-tab="documents">Documents &amp; Runbooks</button>
    <button type="button" data-action="show-tab" data-tab="dream">Auto-Dream &amp; Tasks</button>
    <button type="button" data-action="show-tab" data-tab="metrics">Metrics &amp; Topology</button>
  </nav>

  <main>
    <section id="tab-memories" class="tab active">
      <div class="card">
        <div class="row">
          <div>
            <strong>User Episodic &amp; Cognitive Memories</strong>
            <div class="muted">Inspect, manually edit (re-embeds + logs revision), or delete individual memories.</div>
          </div>
          <button type="button" data-action="load-memories">Reload Memories</button>
        </div>
      </div>
      <div id="memoriesList"></div>
    </section>

    <section id="tab-blocks" class="tab">
      <div class="card">
        <strong>Letta-Style Core Working Memory Blocks</strong>
        <div class="muted" style="margin-bottom:10px;">Self-editable blocks always injected at the top of agent recall context.</div>
        <div class="controls">
          <input id="blkLabel" placeholder="label (e.g. human_profile)" />
          <select id="blkMode"><option value="replace">replace</option><option value="append">append</option></select>
          <input id="blkValue" placeholder="block contents..." style="min-width:340px;" />
          <button type="button" data-action="save-block">Save Block</button>
        </div>
      </div>
      <div id="blocksList"></div>
    </section>

    <section id="tab-revisions" class="tab">
      <div class="card row">
        <div>
          <strong>Immutable Memory Revisions Audit Trail</strong>
          <div class="muted">Every ADD, UPDATE, RESOLVE, EXPIRE, DELETE, GDPR_PURGE, and MANUAL_EDIT event.</div>
        </div>
        <button type="button" data-action="load-revisions">Reload Revisions</button>
      </div>
      <div id="revisionsList"></div>
    </section>

    <section id="tab-graph" class="tab">
      <div class="card row">
        <div>
          <strong>Tier-2 Bi-Temporal Knowledge Graph Facts</strong>
          <div class="muted">Inspect active or historical ontology graph edges and manually invalidate erroneous facts.</div>
        </div>
        <div class="controls">
          <input id="graphQuery" placeholder="Optional entity/fact filter..." />
          <button type="button" data-action="load-graph">Reload Graph &amp; Playbooks</button>
        </div>
      </div>
      <div id="graphFactsList"></div>
      <div class="card row" style="margin-top:16px;">
        <div>
          <strong>Tier-3 Procedural Playbooks &amp; Registered Apps</strong>
          <div class="muted">Inspect or retire active SOP playbooks and view onboarded tenant applications.</div>
        </div>
      </div>
      <div id="playbooksList"></div>
      <div class="card"><strong>Registered Tenant Applications (/v1/apps)</strong><pre id="appsList">[]</pre></div>
    </section>

    <section id="tab-ontology" class="tab">
      <div class="card row">
        <div>
          <strong>Layer-1 Federated Domain Packs &amp; Overflow Quarantine Queue</strong>
          <div class="muted">Review quarantined Bucket-2 candidate classes/relations, certify Domain Packs, or promote overflow schemas.</div>
        </div>
        <div class="controls">
          <button type="button" class="sec" data-action="evolve-ontology">Promote Overflow (/v1/ontology/evolve)</button>
          <button type="button" data-action="load-ontology">Reload Packs, Overflow &amp; Audit</button>
        </div>
      </div>
      <div class="card"><strong>Quarantined Overflow Queue (/v1/ontology/overflow)</strong><pre id="overflowQueue">{}</pre></div>
      <div id="packsList"></div>
      <div class="card"><strong>Ontology Audit Log (/v1/audit/ontology)</strong><pre id="auditLog">[]</pre></div>
    </section>

    <section id="tab-documents" class="tab">
      <div class="card">
        <strong>Hierarchical Document &amp; Procedural Runbook Ingestor</strong>
        <div class="muted" style="margin-bottom:10px;">Splits Markdown/Text/CSV/JSON/YAML/HTML into hierarchical Harmonic Memories and auto-registers numbered SOPs into Tier-3 Procedural Playbooks.</div>
        <div class="controls" style="margin-bottom:8px;">
          <input id="docTitle" placeholder="Document Title (e.g. Regional Failover Runbook)" style="min-width:280px;" />
          <input id="docFilename" placeholder="filename (e.g. runbook.md)" />
          <button type="button" data-action="ingest-doc">Ingest Document</button>
        </div>
        <textarea id="docContent" rows="8" placeholder="# Service Router Runbook&#10;## Region Failover Procedure&#10;1. Drain us-east-1 traffic.&#10;2. Promote eu-central-1 replica." style="width:100%;"></textarea>
        <pre id="docReport" style="margin-top:8px;">Awaiting ingestion...</pre>
      </div>
    </section>

    <section id="tab-dream" class="tab">
      <div class="card row">
        <div>
          <strong>7-Stage Auto-Dreaming &amp; Managed Background Task Supervisor</strong>
          <div class="muted">Inspect worker queue health, Sleep-Time extraction, implicit playbook synthesis from traces, and recent background tasks.</div>
        </div>
        <div class="controls">
          <button type="button" data-action="trigger-dream" data-wait="true">Run Auto-Dream Now</button>
          <button type="button" class="sec" data-action="trigger-dream" data-wait="false">Queue Async Auto-Dream</button>
          <button type="button" class="sec" data-action="load-tasks">Reload Tasks</button>
        </div>
      </div>
      <div class="card"><strong>Worker &amp; Auto-Dream Supervisor Status (/v1/tasks/status)</strong><pre id="tasksStatusRaw">{}</pre></div>
      <div class="card"><strong>Recent Managed Background Tasks (/v1/tasks)</strong><pre id="tasksListRaw">[]</pre></div>
    </section>

    <section id="tab-metrics" class="tab">
      <div class="grid" id="metricsCards"></div>
      <div class="card" style="margin-top:14px;"><strong>Platform Storage Topology (/v1/platform/topology)</strong><pre id="topologyRaw">{}</pre></div>
      <div class="card" style="margin-top:14px;"><strong>Raw Telemetry (/v1/metrics)</strong><pre id="metricsRaw">{}</pre></div>
    </section>
  </main>

  <script>
    const memoryById = new Map();
    const factByIdx = new Map();

    function escapeHtml(val) {
      return String(val ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }
    function headers() {
      const h = { "Content-Type": "application/json" };
      const key = document.getElementById("apiKey").value.trim();
      if (key) { h["Authorization"] = "Bearer " + key; }
      return h;
    }
    function ctx() {
      return {
        app: encodeURIComponent(document.getElementById("appName").value.trim()),
        user: encodeURIComponent(document.getElementById("userId").value.trim()),
        rawApp: document.getElementById("appName").value.trim(),
        rawUser: document.getElementById("userId").value.trim(),
      };
    }
    function showTab(name, btn) {
      document.querySelectorAll(".tab").forEach(el => el.classList.remove("active"));
      document.querySelectorAll("nav button").forEach(el => el.classList.remove("active"));
      const target = document.getElementById("tab-" + name);
      if (target) { target.classList.add("active"); }
      if (btn) { btn.classList.add("active"); }
      refreshAll();
    }
    async function loadMemories() {
      const c = ctx();
      const res = await fetch(`/v1/memory/items?app_name=${c.app}&user_id=${c.user}`, { headers: headers() });
      const data = await res.json();
      const el = document.getElementById("memoriesList");
      const items = data.memories || [];
      memoryById.clear();
      if (!items.length) { el.innerHTML = '<div class="card muted">No memories found for this app/user.</div>'; return; }
      el.innerHTML = items.map(m => {
        const epId = String(m.episode_id || "");
        memoryById.set(epId, String(m.content_text || ""));
        const markers = (m.metadata?.cognitive_types || []).map(t => `<span class="badge b-purple">${escapeHtml(t)}</span>`).join(" ");
        const pinned = m.metadata?.pinned_cognitive ? '<span class="badge b-green">PINNED</span>' : "";
        const status = m.metadata?.reconciled_status ? `<span class="badge b-amber">${escapeHtml(m.metadata.reconciled_status)}</span>` : "";
        const exp = m.expires_at ? `<span class="badge b-red">TTL: ${escapeHtml(String(m.expires_at).slice(0, 10))}</span>` : "";
        const absText = m.primary_abstraction || m.metadata?.primary_abstraction || "";
        const absHtml = absText ? `<div style="margin-top:6px;font-size:12px;"><strong>Primary Abstraction:</strong> <span class="badge b-blue">${escapeHtml(absText)}</span></div>` : "";
        const cues = (m.cue_anchors || m.metadata?.cue_anchors || []).map(cu => `<span class="badge b-green">${escapeHtml(cu)}</span>`).join(" ");
        const cuesHtml = cues ? `<div style="margin-top:4px;font-size:12px;"><strong>Cue Anchors:</strong> ${cues}</div>` : "";
        return `<div class="card">
          <div class="row">
            <div style="flex:1;">
              <div>${pinned} ${markers} ${status} ${exp} <span class="muted">${escapeHtml(m.author)} · ${escapeHtml(m.created_at)}</span></div>
              ${absHtml}
              ${cuesHtml}
              <p style="margin:8px 0;">${escapeHtml(m.content_text)}</p>
              <div class="muted">ID: ${escapeHtml(epId)}</div>
            </div>
            <div class="controls">
              <button type="button" class="sec" data-action="edit-memory" data-id="${escapeHtml(epId)}">Edit</button>
              <button type="button" class="danger" data-action="delete-memory" data-id="${escapeHtml(epId)}">Delete</button>
            </div>
          </div>
        </div>`;
      }).join("");
    }
    async function editMemory(id) {
      const prev = memoryById.get(id) ?? "";
      const updated = prompt("Edit memory content:", prev);
      if (!updated || updated === prev) return;
      const c = ctx();
      await fetch(`/v1/memory/items/${encodeURIComponent(id)}`, {
        method: "PUT", headers: headers(),
        body: JSON.stringify({ app_name: c.rawApp, user_id: c.rawUser, new_content: updated, actor: "console_ui" })
      });
      loadMemories(); loadRevisions();
    }
    async function deleteMemory(id) {
      if (!confirm("Delete this memory record?")) return;
      const c = ctx();
      await fetch(`/v1/memory/items/${encodeURIComponent(id)}?app_name=${c.app}&user_id=${c.user}`, { method: "DELETE", headers: headers() });
      loadMemories(); loadRevisions();
    }
    async function loadBlocks() {
      const c = ctx();
      const res = await fetch(`/v1/memory/blocks?app_name=${c.app}&user_id=${c.user}`, { headers: headers() });
      const data = await res.json();
      const blocks = data.blocks || [];
      document.getElementById("blocksList").innerHTML = blocks.length
        ? blocks.map(b => `<div class="card"><div><span class="badge b-blue">${escapeHtml(b.label)}</span> <span class="muted">updated ${escapeHtml(b.updated_at)} by ${escapeHtml(b.updated_by)}</span></div><pre>${escapeHtml(b.value)}</pre></div>`).join("")
        : '<div class="card muted">No working memory blocks defined yet.</div>';
    }
    async function saveBlock() {
      const c = ctx();
      await fetch("/v1/memory/blocks", {
        method: "POST", headers: headers(),
        body: JSON.stringify({
          app_name: c.rawApp, user_id: c.rawUser,
          label: document.getElementById("blkLabel").value.trim(),
          value: document.getElementById("blkValue").value,
          mode: document.getElementById("blkMode").value,
          actor: "console_ui"
        })
      });
      loadBlocks(); loadRevisions();
    }
    async function loadRevisions() {
      const c = ctx();
      const res = await fetch(`/v1/memory/revisions?app_name=${c.app}&user_id=${c.user}`, { headers: headers() });
      const data = await res.json();
      const revs = data.revisions || [];
      document.getElementById("revisionsList").innerHTML = revs.length
        ? revs.map(r => `<div class="card"><div><span class="badge b-amber">${escapeHtml(r.action)}</span> <strong>${escapeHtml(r.memory_id)}</strong> <span class="muted">by ${escapeHtml(r.actor)} · ${escapeHtml(r.timestamp)}</span></div><div class="muted">${escapeHtml(r.reason || "")}</div>${r.previous_content ? `<div class="muted">Before: ${escapeHtml(r.previous_content)}</div>` : ""}${r.new_content ? `<div>After: ${escapeHtml(r.new_content)}</div>` : ""}</div>`).join("")
        : '<div class="card muted">No memory revisions recorded yet.</div>';
    }
    async function loadOntology() {
      const c = ctx();
      const [pRes, oRes, aRes] = await Promise.all([
        fetch("/v1/domains/packs", { headers: headers() }),
        fetch(`/v1/ontology/overflow?app_name=${c.app}`, { headers: headers() }),
        fetch("/v1/audit/ontology", { headers: headers() }),
      ]);
      const pData = await pRes.json();
      const oData = await oRes.json();
      const aData = await aRes.json();
      const packs = Object.values(pData.packs || {});
      document.getElementById("overflowQueue").textContent = JSON.stringify(oData, null, 2);
      document.getElementById("packsList").innerHTML = packs.length
        ? packs.map(p => `<div class="card row"><div><strong>${escapeHtml(p.pack_id)}</strong> ${p.certified ? '<span class="badge b-green">CERTIFIED</span>' : '<span class="badge b-amber">DRAFT</span>'}<div class="muted">Classes: ${Object.keys(p.classes||{}).length} · Relations: ${Object.keys(p.relations||{}).length}</div></div>${!p.certified ? `<button type="button" data-action="certify-pack" data-pack-id="${escapeHtml(p.pack_id)}">Certify Pack</button>` : ""}</div>`).join("")
        : '<div class="card muted">No Domain Packs registered.</div>';
      document.getElementById("auditLog").textContent = JSON.stringify(aData.entries || [], null, 2);
    }
    async function loadGraphAndPlaybooks() {
      const c = ctx();
      const q = encodeURIComponent((document.getElementById("graphQuery")?.value || "").trim());
      const [gRes, pbRes, appRes] = await Promise.all([
        fetch(`/v1/graph/facts?app_name=${c.app}&user_id=${c.user}&query=${q}`, { headers: headers() }),
        fetch(`/v1/playbooks?app_name=${c.app}&user_id=${c.user}`, { headers: headers() }),
        fetch("/v1/apps", { headers: headers() }),
      ]);
      const gData = await gRes.json();
      const pbData = await pbRes.json();
      const appData = await appRes.json();
      const facts = gData.facts || [];
      factByIdx.clear();
      document.getElementById("graphFactsList").innerHTML = facts.length
        ? facts.map((f, idx) => {
            const key = String(idx);
            factByIdx.set(key, { src: String(f.source_name || ""), pred: String(f.predicate || ""), tgt: String(f.target_name || "") });
            return `<div class="card row"><div><span class="badge b-blue">${escapeHtml(f.source_class)}</span> <strong>${escapeHtml(f.source_name)}</strong> &rarr; <span class="badge b-purple">${escapeHtml(f.predicate)}</span> &rarr; <strong>${escapeHtml(f.target_name)}</strong> <span class="badge b-green">${escapeHtml(f.t_invalid)}</span><div class="muted">${escapeHtml(f.fact_summary)} · valid_from=${escapeHtml(f.t_valid)} · ns=${escapeHtml(f.namespace)}</div></div>${f.t_invalid === "ACTIVE" ? `<button type="button" class="danger" data-action="invalidate-fact" data-fact-idx="${escapeHtml(key)}">Invalidate Fact</button>` : ""}</div>`;
          }).join("")
        : '<div class="card muted">No active graph facts found for this app.</div>';
      const pbs = pbData.playbooks || [];
      document.getElementById("playbooksList").innerHTML = pbs.length
        ? pbs.map(pb => `<div class="card row"><div><strong>${escapeHtml(pb.trigger_intent)}</strong> <span class="badge b-green">uses: ${escapeHtml(pb.success_count)}</span><div class="muted">${escapeHtml(pb.resolution_summary)} · ns=${escapeHtml(pb.namespace)}</div></div><button type="button" class="danger" data-action="retire-playbook" data-pb-id="${escapeHtml(pb.playbook_id)}">Retire SOP</button></div>`).join("")
        : '<div class="card muted">No procedural playbooks registered for this app.</div>';
      document.getElementById("appsList").textContent = JSON.stringify(appData.apps || [], null, 2);
    }
    async function invalidateFact(factIdx) {
      const entry = factByIdx.get(factIdx);
      if (!entry) return;
      const reason = prompt(`Invalidate active graph fact (${entry.src})-[:${entry.pred}]->(${entry.tgt})? Reason:`, "Manual human steward correction");
      if (!reason) return;
      const c = ctx();
      await fetch("/v1/graph/facts/invalidate", {
        method: "POST", headers: headers(),
        body: JSON.stringify({ app_name: c.rawApp, user_id: c.rawUser, source_name: entry.src, predicate: entry.pred, target_name: entry.tgt, actor: "console_steward", reason })
      });
      loadGraphAndPlaybooks(); loadRevisions();
    }
    async function retirePlaybook(pbId) {
      if (!confirm("Retire/delete this procedural playbook?")) return;
      const c = ctx();
      await fetch(`/v1/playbooks/${encodeURIComponent(pbId)}?app_name=${c.app}&user_id=${c.user}&actor=console_steward`, { method: "DELETE", headers: headers() });
      loadGraphAndPlaybooks(); loadRevisions();
    }
    async function certifyPack(packId) {
      await fetch("/v1/domains/packs/certify", {
        method: "POST", headers: headers(),
        body: JSON.stringify({ pack_id: packId, certified_by: "console_steward" })
      });
      loadOntology();
    }
    async function evolveOntology() {
      const c = ctx();
      await fetch("/v1/ontology/evolve", {
        method: "POST", headers: headers(),
        body: JSON.stringify({ app_name: c.rawApp, min_support_count: 2 })
      });
      loadOntology();
    }
    async function loadMetrics() {
      const [mRes, tRes] = await Promise.all([
        fetch("/v1/metrics", { headers: headers() }),
        fetch("/v1/platform/topology", { headers: headers() }),
      ]);
      const data = await mRes.json();
      const topo = await tRes.json();
      const counters = data.counters || {};
      document.getElementById("metricsCards").innerHTML = Object.entries(counters).map(([k, v]) =>
        `<div class="card"><div class="muted">${escapeHtml(k)}</div><div class="kpi">${escapeHtml(v)}</div></div>`
      ).join("") || '<div class="card muted">No metrics recorded yet.</div>';
      document.getElementById("topologyRaw").textContent = JSON.stringify(topo, null, 2);
      document.getElementById("metricsRaw").textContent = JSON.stringify(data, null, 2);
    }
    async function ingestDoc() {
      const c = ctx();
      const res = await fetch("/v1/memory/documents", {
        method: "POST", headers: headers(),
        body: JSON.stringify({
          app_name: c.rawApp,
          user_id: c.rawUser,
          document_title: document.getElementById("docTitle").value.trim() || "Document",
          filename: document.getElementById("docFilename").value.trim() || "document.md",
          content: document.getElementById("docContent").value,
        })
      });
      const data = await res.json();
      document.getElementById("docReport").textContent = JSON.stringify(data, null, 2);
      loadMemories();
    }
    async function loadTasks() {
      const [sRes, lRes] = await Promise.all([
        fetch("/v1/tasks/status", { headers: headers() }),
        fetch("/v1/tasks?limit=25", { headers: headers() }),
      ]);
      const sData = await sRes.json();
      const lData = await lRes.json();
      document.getElementById("tasksStatusRaw").textContent = JSON.stringify(sData, null, 2);
      document.getElementById("tasksListRaw").textContent = JSON.stringify(lData.tasks || [], null, 2);
    }
    async function triggerDream(waitFlag) {
      const c = ctx();
      const res = await fetch("/v1/tasks/dream", {
        method: "POST", headers: headers(),
        body: JSON.stringify({ app_name: c.rawApp || null, wait: waitFlag })
      });
      await res.json();
      loadTasks(); loadGraphAndPlaybooks(); loadMemories();
    }
    function refreshAll() { loadMemories(); loadGraphAndPlaybooks(); loadBlocks(); loadRevisions(); loadOntology(); loadTasks(); loadMetrics(); }

    document.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-action]");
      if (!btn) return;
      const act = btn.getAttribute("data-action");
      if (act === "refresh-all") refreshAll();
      else if (act === "show-tab") showTab(btn.getAttribute("data-tab") || "memories", btn);
      else if (act === "load-memories") loadMemories();
      else if (act === "edit-memory") editMemory(btn.getAttribute("data-id") || "");
      else if (act === "delete-memory") deleteMemory(btn.getAttribute("data-id") || "");
      else if (act === "save-block") saveBlock();
      else if (act === "load-revisions") loadRevisions();
      else if (act === "load-graph") loadGraphAndPlaybooks();
      else if (act === "invalidate-fact") invalidateFact(btn.getAttribute("data-fact-idx") || "");
      else if (act === "retire-playbook") retirePlaybook(btn.getAttribute("data-pb-id") || "");
      else if (act === "load-ontology") loadOntology();
      else if (act === "evolve-ontology") evolveOntology();
      else if (act === "certify-pack") certifyPack(btn.getAttribute("data-pack-id") || "");
      else if (act === "ingest-doc") ingestDoc();
      else if (act === "load-tasks") loadTasks();
      else if (act === "trigger-dream") triggerDream(btn.getAttribute("data-wait") === "true");
    });

    refreshAll();
  </script>
</body>
</html>
"""
