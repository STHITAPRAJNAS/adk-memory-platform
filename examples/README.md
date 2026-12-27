# Examples & Progressive Learning Path (`examples/`)

Every script in this folder is self-contained and runnable from the repository root. Start with **Level 1** (`<1 second`, zero external databases or API keys required) and progress to multi-agent domain packs and full 4-container Docker enterprise benchmarks.

---

## Learning Path Overview

| Level | Script | Lines | External Infra Needed? | What You Will Learn |
| :---: | :--- | ---: | :---: | :--- |
| **1** | [`01_minimal_quickstart.py`](./01_minimal_quickstart.py) | ~110 | **None** *(optional `ADK_LLM_PROVIDER=ollama`)* | Dual-fidelity ingestion, PII redaction, preference superseding, multi-hop `iterative_policy` recall with `retrieval_trace`, single-call `hydrate_session_prompt`, and `FactAwareSemanticCache` auto-invalidation (`0%` stale hits). |
| **2** | [`02_adk_and_langgraph_v07.py`](./02_adk_and_langgraph_v07.py) | ~140 | **None** *(optional `[adk,langgraph]`)* | Zero-boilerplate `v0.7+` adapters: `CompositeAdkSessionService`, `CompositeMemoryAdkPlugin`, `CompositeLangGraphCheckpointer`, `LangGraphCompositeMemoryStore`, `create_langgraph_model_hooks`, cross-framework recall, and 7-stage `run_auto_dream_cycle`. |
| **2** | [`three_consumption_patterns_demo.py`](./three_consumption_patterns_demo.py) | 229 | **None** *(in-process ASGI)* | Side-by-side comparison of **Pattern 1** (Direct In-Process SDK), **Pattern 2** (FastAPI REST + `RemoteCompositeMemoryService`), and **Pattern 3** (MCP `2026-07-28` tools & `/v1/mcp/call`). |
| **3** | [`multi_domain_platform_demo.py`](./multi_domain_platform_demo.py) | 226 | **None** | Hosting 5 agents across **Tier-0 Auto**, **Tier-1 Pydantic App-Typed**, and **Tier-2 Shared Domain Packs** (`sre_infra@v1.2`, `customer_crm@v2.0`) on one multi-tenant instance. |
| **3** | [`retail_omnichannel_suite.py`](./retail_omnichannel_suite.py) | 455 | **None** | 4 collaborating retail agents (*Personal Stylist*, *Order Logistics*, *Returns & Fraud*, *Merchandising Steward*) using [`domain_packs/retail_omnichannel.json`](./domain_packs/retail_omnichannel.json) & W3C OWL [`.ttl`](./domain_packs/retail_omnichannel_tbox.ttl), bi-temporal functional updates, `as_of_iso` time travel, and Tier-3 Playbooks. |
| **3** | [`locomo_longmemeval_harness.py`](./locomo_longmemeval_harness.py) | 344 | **None** *(or `--mode ollama\|gemini\|openai`)* | 6-scenario synthetic regression check covering single-hop, multi-hop, temporal updates, contradiction reconciliation, unanswerable abstention, and TTL expiration *(for full unmodified public datasets, see [`benchmarks/`](../benchmarks/))*. |
| **4** | [`realistic_enterprise_stress_test.py`](./realistic_enterprise_stress_test.py) | 700 | **Docker Compose** *(optional `ADK_LLM_PROVIDER=ollama`)* | 5-agent SRE / FinOps / SecOps / Hostile-Tenant stress & security simulation against live **PostgreSQL 16 (`NOBYPASSRLS`) + Neo4j 5 + Redis 7**. |
| **4** | [`enterprise_agent_lift_benchmark.py`](./enterprise_agent_lift_benchmark.py) | 1,179 | **Docker Compose** *(optional `ADK_LLM_PROVIDER=ollama`)* | 12-scenario A/B mechanism verification comparing Baseline Flat Vector RAG vs. `agentic-composite-memory` across **Google ADK, LangGraph, FastAPI, and MCP `2026-07-28`**. |

---

## Quick Run Commands

```bash
# Level 1 & 2 — Zero-infrastructure quickstarts (<2 seconds)
uv run python examples/01_minimal_quickstart.py
uv run python examples/02_adk_and_langgraph_v07.py
uv run python examples/three_consumption_patterns_demo.py

# Level 3 — Domain packs & multi-agent suites
uv run python examples/multi_domain_platform_demo.py
uv run python examples/retail_omnichannel_suite.py

# Level 4 — Full Docker stack + optional local GPU Ollama (`qwen3:8b` + `nomic-embed-text`)
docker compose up -d --wait
ADK_LLM_PROVIDER=ollama ADK_LLM_MODEL=qwen3:8b uv run python examples/realistic_enterprise_stress_test.py
ADK_LLM_PROVIDER=ollama ADK_LLM_MODEL=qwen3:8b uv run python examples/enterprise_agent_lift_benchmark.py
```

---

## Bundled Reference Domain Packs (`examples/domain_packs/`)

- [`retail_omnichannel.json`](./domain_packs/retail_omnichannel.json) & [`retail_omnichannel_tbox.ttl`](./domain_packs/retail_omnichannel_tbox.ttl) — Omnichannel Retail, Orders, Fulfillment Hubs & Returns (JSON + W3C OWL 2 Turtle)
- [`sre_incident_ops.json`](./domain_packs/sre_incident_ops.json) — Cloud Microservices, Databases, Incidents & Blast-Radius Topology
- [`customer_crm.json`](./domain_packs/customer_crm.json) — Enterprise Accounts, Subscriptions & Support Escalations
- [`healthcare_clinical.json`](./domain_packs/healthcare_clinical.json) — Clinical Encounters, Care Plans & Medication Guardrails
- [`payments_tbox.ttl`](./domain_packs/payments_tbox.ttl) & [`payments_shapes.shacl.ttl`](./domain_packs/payments_shapes.shacl.ttl) — W3C OWL 2 TBox + SHACL Validation Shapes
