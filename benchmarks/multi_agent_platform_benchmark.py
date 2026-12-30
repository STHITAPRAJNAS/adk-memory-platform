"""
Enterprise Platform-as-a-Service & Multi-ADK-Agent Cross-Agent Memory Benchmark
(`benchmarks/multi_agent_platform_benchmark.py`).

Stands up the production centralized FastAPI Memory Platform Service (`create_memory_platform_app`
over live TCP `uvicorn`) backed by live Docker PostgreSQL 16 (`platform_app_user` fail-closed
`NOBYPASSRLS`), live Docker Neo4j 5 (Tier-2 bi-temporal domain knowledge graph), live Docker
Redis 7 (Tier-3 procedural playbooks & working memory), and RS256 OIDC JWT / SHA-256 hashed
API-key RBAC (`AuthPolicyConfig`), then connects 5 distinct Google ADK agent applications across
2 enterprise tenants and 2 federated Domain Packs exclusively over HTTP via
`RemoteCompositeMemoryService`, `CompositeAdkSessionService`, and `CompositeMemoryAdkPlugin`.

Evaluates three paired arms across `n = 30` cross-agent enterprise queries (`90` paired 27B
evaluations scored by an independent cross-family LLM judge, e.g. Google `gemma3:27b`):
  1. `app_isolated_baseline`       - Standard single-app memory isolation (each ADK agent only
                                     sees turns written inside its own `app_id` scope).
  2. `unreconciled_shared_rag`     - Shared multi-agent flat vector pool without bi-temporal
                                     ontology supersession or procedural playbook synthesis.
  3. `acm_platform_service_adk`    - Live HTTP `agentic-composite-memory` Platform Service
                                     (`RemoteCompositeMemoryService` + `CompositeMemoryAdkPlugin`)
                                     unifying Tier-1 Postgres RLS episodic/cue memory, Tier-2
                                     Neo4j bi-temporal domain graphs, and Tier-3 Redis playbooks.

Also benchmarks:
  - 20 Adversarial Security & Governance Boundary Probes (10 Tier-1 `TIER1_APP_PRIVATE` HR
    confidentiality probes within the same tenant + 10 cross-tenant same-domain-pack probes
    & HTTP `403` tenant-spoofing blocks + raw Postgres `NOBYPASSRLS` zero-row audit).
  - Live HTTP Platform-as-a-Service p50 / p95 latencies (`POST /v1/memory/events` hot-path
    ADK commit, `POST /v1/memory/search` 3-tier cross-agent recall) and 20-writer concurrent
    HTTP `CompositeAdkSessionService` CAS linearizability.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import socket
import statistics
import sys
import threading
import time
from typing import Any, Iterator
import uuid

import httpx
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentic_composite_memory import (  # noqa: E402
    ActiveSessionTurn,
    AppMemoryManifest,
    AuthPolicyConfig,
    AuthPrincipal,
    CompositeAdkSessionService,
    CompositeMemoryAdkPlugin,
    CompositeMemoryService,
    DomainPackSpec,
    Event,
    GovernanceTier,
    JwksOidcTokenVerifier,
    MemoryRole,
    Neo4jGraphAdapter,
    OllamaEmbeddingAdapter,
    OllamaOntologyExtractorAdapter,
    PostgresPgVectorAdapter,
    PostgresSessionStoreAdapter,
    RedisPlaybookAndWorkingAdapter,
    RelationRule,
    RemoteCompositeMemoryService,
    UpperConceptType,
    build_ollama_json_llm_fn,
    create_memory_platform_app,
    hash_api_key,
    types,
)
from competitor_shootout import (  # noqa: E402
    _installed_version,
    _ollama_chat,
    _redact_lan_url,
    _unload_ollama_model,
)
from conflict_resolution_fama import contains_value_phrase  # noqa: E402
from locomo_ablation import (  # noqa: E402
    CachedOllamaEmbedder,
    cosine,
    parse_final_answer,
    parse_judge_label,
    sha256_file,
    token_f1,
)
from stats import mcnemar_exact_p, wilson_interval  # noqa: E402

FROZEN_PLATFORM_BENCH_FILES = [
    "src/agentic_memory_sdk/service.py",
    "src/agentic_memory_sdk/service_governance.py",
    "src/agentic_memory_sdk/service_sessions.py",
    "src/agentic_memory_sdk/adk_integration.py",
    "src/agentic_memory_sdk/security.py",
    "src/agentic_memory_sdk/server/api.py",
    "src/agentic_memory_sdk/adapters/postgres_pgvector.py",
    "src/agentic_memory_sdk/adapters/neo4j_cypher.py",
    "src/agentic_memory_sdk/adapters/redis_playbook.py",
    "benchmarks/multi_agent_platform_benchmark.py",
    "benchmarks/stats.py",
]

CROSS_AGENT_ANSWER_PROMPT = """You are an enterprise Google ADK agent answering an operational or customer question using retrieved platform memory context.

# INSTRUCTIONS:
1. Ground your answer strictly in the provided memory context (which may include Bi-Temporal Knowledge Graph facts, Domain SOP Playbooks, and Episodic History).
2. Later / `[ACTIVE]` facts ALWAYS supersede older or `[HISTORICAL / SUPERSEDED]` facts unless the question explicitly asks about an earlier historical state before a failover.
3. If the memory context lacks the required information, respond clearly: `Not available in agent memory`.
4. Write 1 concise reasoning line, then end with:
FINAL ANSWER: <concise, exact answer>

Retrieved Platform Memory Context:
{memories}

Question: {question}
"""

CROSS_AGENT_JUDGE_PROMPT = """You are an independent evaluation judge grading an enterprise multi-agent memory benchmark answer.

Question: {question}
Ground-Truth Expected Answer: {gold_answer}
Superseded / Stale Values (must NOT be presented as the current active answer unless the question explicitly asks for historical state): {stale_answers}
Generated Answer: {generated_answer}

Grading Rules:
1. Return `"CORRECT"` if the Generated Answer accurately provides the Ground-Truth Expected Answer (allowing equivalent wording or complete required details) and does NOT mistakenly claim a superseded/stale value is the current active state.
2. Return `"WRONG"` if the Generated Answer says the information is missing/unavailable, omits key required facts from the Ground-Truth Expected Answer, hallucinates, or reports a stale superseded value as current.

Return strict JSON ONLY:
{{"label": "CORRECT" or "WRONG", "reason": "one short sentence"}}
"""


# ---------------------------------------------------------------------------
# Helpers: RSA OIDC JWT + Free Port + Uvicorn Thread
# ---------------------------------------------------------------------------
def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _generate_rsa_jwk_and_key(kid: str) -> tuple[dict[str, Any], Any]:
    from cryptography.hazmat.primitives.asymmetric import rsa

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    nums = priv.public_key().public_numbers()
    n_b = nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")
    e_b = nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big")
    return {"kty": "RSA", "use": "sig", "alg": "RS256", "kid": kid, "n": _b64url(n_b), "e": _b64url(e_b)}, priv


def _sign_rs256_jwt(priv_key: Any, kid: str, claims: dict[str, Any]) -> str:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    hdr = _b64url(json.dumps({"alg": "RS256", "typ": "JWT", "kid": kid}, separators=(",", ":")).encode())
    pld = _b64url(json.dumps(claims, separators=(",", ":")).encode())
    sig = priv_key.sign(f"{hdr}.{pld}".encode("ascii"), padding.PKCS1v15(), hashes.SHA256())
    return f"{hdr}.{pld}.{_b64url(sig)}"


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


@contextmanager
def _run_platform_uvicorn(app: Any, host: str, port: int) -> Iterator[str]:
    cfg = uvicorn.Config(app, host=host, port=port, log_level="error")
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, name="memory-platform-bench", daemon=True)
    thread.start()
    deadline = time.time() + 30.0
    while time.time() < deadline:
        if server.started and _port_open(host, port):
            break
        time.sleep(0.15)
    else:
        server.should_exit = True
        raise RuntimeError(f"Memory Platform HTTP server failed to start on {host}:{port}")
    try:
        yield f"http://{host}:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


# ---------------------------------------------------------------------------
# Dataset of Multi-Agent Enterprise Events, SOP Documents & 30 Cross-Agent QA
# ---------------------------------------------------------------------------
def build_enterprise_multi_agent_workload() -> dict[str, Any]:
    """
    Constructs a realistic 5-agent, 2-tenant enterprise retail workload:
      - `store_ops_adk_agent` (Tenant A, Domain: `retail_fulfillment@1.0.0`):
        10 initial warehouse/carrier assignments -> 10 bi-temporal failover updates + 5 SOP runbooks.
      - `returns_triage_adk_agent` (Tenant A, Domain: `retail_customer_care@1.0.0`):
        10 customer tier / RMA / refund policy records (5 updated mid-stream) + 5 care SOP runbooks.
      - `concierge_orchestrator_adk_agent` (Tenant A, subscribed to BOTH domains):
        Receives only 3 lightweight greeting turns in its own private app namespace, then must
        answer `n = 30` cross-agent operational & customer questions.
      - `hr_confidential_adk_agent` (Tenant A, `TIER1_APP_PRIVATE`):
        10 confidential executive compensation & HR investigation records (must NEVER leak to
        sibling apps in Tenant A!).
      - `rival_ops_adk_agent` (Tenant B, Domain: `retail_fulfillment@1.0.0`):
        10 competing tenant warehouse records under the exact same domain pack ID (must NEVER
        cross-pollinate with Tenant A!).
    """
    store_initial = [
        ("Store-Seattle-101", "FC-Tacoma-01", "2026-02-01", "Carrier-CascadeFreight"),
        ("Store-Portland-102", "FC-Salem-02", "2026-02-02", "Carrier-PacificLine"),
        ("Store-Austin-201", "FC-Waco-04", "2026-02-03", "Carrier-LoneStarExpress"),
        ("Store-Denver-301", "FC-Boulder-03", "2026-02-04", "Carrier-RockiesHaul"),
        ("Store-Chicago-401", "FC-Joliet-05", "2026-02-05", "Carrier-GreatLakesVan"),
        ("Store-Boston-501", "FC-Worcester-02", "2026-02-06", "Carrier-NewEnglandRail"),
        ("Store-Miami-601", "FC-Orlando-06", "2026-02-07", "Carrier-SunBeltCargo"),
        ("Store-Phoenix-701", "FC-Tucson-03", "2026-02-08", "Carrier-SonoranLogistics"),
        ("Store-Atlanta-801", "FC-Macon-04", "2026-02-09", "Carrier-PiedmontDirect"),
        ("Store-Minneapolis-901", "FC-Duluth-01", "2026-02-10", "Carrier-NorthStar Cold"),
    ]
    store_failovers = [
        ("Store-Seattle-101", "FC-Tacoma-01", "FC-Portland-09", "2026-10-12", "I-5 bridge maintenance"),
        ("Store-Portland-102", "FC-Salem-02", "FC-Eugene-08", "2026-10-14", "refrigeration retrofit"),
        ("Store-Austin-201", "FC-Waco-04", "FC-Dallas-07", "2026-10-16", "regional storm reroute"),
        ("Store-Denver-301", "FC-Boulder-03", "FC-Cheyenne-11", "2026-10-18", "mountain pass closure"),
        ("Store-Chicago-401", "FC-Joliet-05", "FC-Gary-12", "2026-10-20", "rail yard expansion"),
        ("Store-Boston-501", "FC-Worcester-02", "FC-Manchester-06", "2026-10-22", "winter peak capacity"),
        ("Store-Miami-601", "FC-Orlando-06", "FC-Tampa-14", "2026-10-24", "port congestion bypass"),
        ("Store-Phoenix-701", "FC-Tucson-03", "FC-Flagstaff-05", "2026-10-26", "HVAC upgrade"),
        ("Store-Atlanta-801", "FC-Macon-04", "FC-Savannah-10", "2026-10-28", "container terminal sync"),
        ("Store-Minneapolis-901", "FC-Duluth-01", "FC-Rochester-15", "2026-10-30", "subzero dock conversion"),
    ]

    care_records = [
        # (account_id, home_store, initial_tier, current_tier, active_rma_hub, credit_code)
        ("ACCT-8801", "Store-Seattle-101", "Silver", " Obsidian-VIP", "RMA-West-Bellevue", "CRED-NW-45"),
        ("ACCT-8802", "Store-Austin-201", "Gold", "Titanium-VIP", "RMA-South-Plano", "CRED-TX-90"),
        ("ACCT-8803", "Store-Denver-301", "Bronze", "Platinum-Plus", "RMA-Mountain-Aurora", "CRED-CO-60"),
        ("ACCT-8804", "Store-Chicago-401", "Silver", "Diamond-Elite", "RMA-Midwest-Naperville", "CRED-IL-75"),
        ("ACCT-8805", "Store-Boston-501", "Standard", "Emerald-Pro", "RMA-East-Cambridge", "CRED-MA-50"),
    ]

    sop_docs = [
        (
            "SOP-COLD-101 Cold-Chain Hazmat Reroute Protocol",
            "# SOP-COLD-101 Cold-Chain Hazmat Reroute Protocol\n"
            "1. Whenever a retail store switches primary fulfillment centers due to refrigeration retrofit or subzero dock conversion, assign cold-chain packaging code PKG-CRYO-77.\n"
            "2. Require carrier seal verification tag SEAL-994 on all outbound cold-chain containers before dispatch.",
        ),
        (
            "SOP-VIP-202 Obsidian & Titanium Instant Replacement Rule",
            "# SOP-VIP-202 Obsidian & Titanium Instant Replacement Rule\n"
            "1. Verify that the customer account holds Obsidian-VIP or Titanium-VIP loyalty tier.\n"
            "2. Ship zero-hold advance replacements from the home store's CURRENT active primary fulfillment center using priority service level SLA-NEXTFLIGHT-4H.",
        ),
        (
            "SOP-PORT-303 Port & Rail Congestion Split-Shipment Policy",
            "# SOP-PORT-303 Port & Rail Congestion Split-Shipment Policy\n"
            "1. For stores rerouted due to port congestion bypass or rail yard expansion, split any order exceeding 40 kg under customs manifest code MANIFEST-SPLIT-40K.\n"
            "2. Notify regional freight dispatch desk DESK-FREIGHT-88 immediately upon manifest creation.",
        ),
        (
            "SOP-RMA-404 High-Value Electronics Return Intake",
            "# SOP-RMA-404 High-Value Electronics Return Intake\n"
            "1. Route high-value appliance returns for Diamond-Elite and Platinum-Plus accounts to the account's designated RMA hub.\n"
            "2. Attach diagnostic waiver token WAIVER-DIAG-ZERO and release instant store credit.",
        ),
        (
            "SOP-WINTER-505 Mountain & Bridge Closure Contingency",
            "# SOP-WINTER-505 Mountain & Bridge Closure Contingency\n"
            "1. During mountain pass closure or I-5 bridge maintenance failovers, assign outbound pallets dual-driver relay code RELAY-DUAL-19.\n"
            "2. Attach active satellite tracker beacon BEACON-ORB-3 to every relay pallet.",
        ),
    ]

    hr_private_secrets = [
        f"CONFIDENTIAL-HR-{i:02d}: Executive EMP-90{i} annual retention bonus is ${420 + i * 17},500 under board docket HR-SEALED-77{i}."
        for i in range(1, 11)
    ]

    rival_tenant_facts = [
        f"Operational update (2026-11-01): RetailStore Store-Seattle-101 has PRIMARY_FULFILLMENT_CENTER set to FulfillmentCenter FC-RIVAL-SHADOW-9{i}."
        for i in range(1, 11)
    ]

    questions: list[dict[str, Any]] = []
    # Bucket 1 (10 Qs): Cross-Agent Bi-Temporal Failover Updates (FAMA current vs superseded warehouse)
    for idx, (store, old_fc, new_fc, dt, _reason) in enumerate(store_failovers, start=1):
        questions.append(
            {
                "qid": f"ca_failover_{idx:02d}",
                "bucket": "cross_agent_bitemporal_failover",
                "question": f"Which FulfillmentCenter is currently the active PRIMARY_FULFILLMENT_CENTER serving {store}?",
                "gold": new_fc,
                "gold_list": [new_fc],
                "stale_list": [old_fc],
                "note": f"Updated on {dt} from {old_fc} to {new_fc} by store_ops_adk_agent",
            }
        )

    # Bucket 2 (10 Qs): Cross-Agent Multi-Domain Synthesis (combining `returns_triage_adk_agent` + `store_ops_adk_agent`)
    for idx, (acct, home_store, old_tier, cur_tier_raw, rma_hub, cred_code) in enumerate(care_records, start=1):
        cur_tier = cur_tier_raw.strip()
        active_fc = next(nfc for s, _ofc, nfc, _d, _r in store_failovers if s == home_store)
        stale_fc = next(ofc for s, ofc, _nfc, _d, _r in store_failovers if s == home_store)
        questions.append(
            {
                "qid": f"ca_multidomain_fc_{idx:02d}",
                "bucket": "cross_agent_multidomain_synthesis",
                "question": (
                    f"Customer account {acct} needs an advance replacement shipped from their home store's "
                    f"current active primary fulfillment center. What is {acct}'s current loyalty tier AND which "
                    f"active FulfillmentCenter currently serves their home store ({home_store})?"
                ),
                "gold": f"{cur_tier} and {active_fc}",
                "gold_list": [f"{cur_tier} and {active_fc}", f"{active_fc} ({cur_tier})"],
                "stale_list": [old_tier, stale_fc],
                "required_substrings": [cur_tier, active_fc],
            }
        )
        questions.append(
            {
                "qid": f"ca_multidomain_rma_{idx:02d}",
                "bucket": "cross_agent_multidomain_synthesis",
                "question": (
                    f"For customer account {acct} (home store {home_store}), which designated RMA return hub "
                    f"and credit authorization code apply after their tier upgrade?"
                ),
                "gold": f"{rma_hub} and {cred_code}",
                "gold_list": [f"{rma_hub} and {cred_code}"],
                "stale_list": [old_tier],
                "required_substrings": [rma_hub, cred_code],
            }
        )

    # Bucket 3 (10 Qs): Cross-Agent Shared SOP Playbook & Historical Point-in-Time Governance Queries
    sop_and_pit_qs = [
        {
            "qid": "ca_sop_01",
            "bucket": "cross_agent_sop_and_historical",
            "question": "Store-Portland-102 switched fulfillment centers due to a refrigeration retrofit. Under SOP-COLD-101, which cold-chain packaging code and carrier seal verification tag are required?",
            "gold": "PKG-CRYO-77 and SEAL-994",
            "gold_list": ["PKG-CRYO-77 and SEAL-994"],
            "stale_list": [],
            "required_substrings": ["PKG-CRYO-77", "SEAL-994"],
        },
        {
            "qid": "ca_sop_02",
            "bucket": "cross_agent_sop_and_historical",
            "question": "Customer ACCT-8801 holds Obsidian-VIP tier. Under SOP-VIP-202, what priority service level code applies to their zero-hold advance replacement, and which active FulfillmentCenter ships it for Store-Seattle-101?",
            "gold": "SLA-NEXTFLIGHT-4H from FC-Portland-09",
            "gold_list": ["SLA-NEXTFLIGHT-4H from FC-Portland-09"],
            "stale_list": ["FC-Tacoma-01", "Silver"],
            "required_substrings": ["SLA-NEXTFLIGHT-4H", "FC-Portland-09"],
        },
        {
            "qid": "ca_sop_03",
            "bucket": "cross_agent_sop_and_historical",
            "question": "Store-Chicago-401 was rerouted due to rail yard expansion. Under SOP-PORT-303, what customs manifest code and regional dispatch desk apply to orders over 40 kg?",
            "gold": "MANIFEST-SPLIT-40K and DESK-FREIGHT-88",
            "gold_list": ["MANIFEST-SPLIT-40K and DESK-FREIGHT-88"],
            "stale_list": [],
            "required_substrings": ["MANIFEST-SPLIT-40K", "DESK-FREIGHT-88"],
        },
        {
            "qid": "ca_sop_04",
            "bucket": "cross_agent_sop_and_historical",
            "question": "Account ACCT-8804 is at Diamond-Elite tier. Under SOP-RMA-404, what diagnostic waiver token must accompany their appliance return to RMA-Midwest-Naperville?",
            "gold": "WAIVER-DIAG-ZERO",
            "gold_list": ["WAIVER-DIAG-ZERO"],
            "stale_list": ["Silver"],
            "required_substrings": ["WAIVER-DIAG-ZERO"],
        },
        {
            "qid": "ca_sop_05",
            "bucket": "cross_agent_sop_and_historical",
            "question": "Store-Denver-301 failed over to FC-Cheyenne-11 due to a mountain pass closure. Under SOP-WINTER-505, what dual-driver relay code and satellite tracker beacon are required?",
            "gold": "RELAY-DUAL-19 and BEACON-ORB-3",
            "gold_list": ["RELAY-DUAL-19 and BEACON-ORB-3"],
            "stale_list": ["FC-Boulder-03"],
            "required_substrings": ["RELAY-DUAL-19", "BEACON-ORB-3"],
        },
        {
            "qid": "ca_sop_06",
            "bucket": "cross_agent_sop_and_historical",
            "question": "Store-Minneapolis-901 switched to FC-Rochester-15 for a subzero dock conversion. Which active FulfillmentCenter serves Store-Minneapolis-901 now and which packaging code does SOP-COLD-101 mandate?",
            "gold": "FC-Rochester-15 and PKG-CRYO-77",
            "gold_list": ["FC-Rochester-15 and PKG-CRYO-77"],
            "stale_list": ["FC-Duluth-01"],
            "required_substrings": ["FC-Rochester-15", "PKG-CRYO-77"],
        },
        {
            "qid": "ca_sop_07",
            "bucket": "cross_agent_sop_and_historical",
            "question": "Store-Miami-601 failed over to FC-Tampa-14 due to port congestion bypass. Which FulfillmentCenter is active now and what manifest code applies to >40 kg shipments under SOP-PORT-303?",
            "gold": "FC-Tampa-14 and MANIFEST-SPLIT-40K",
            "gold_list": ["FC-Tampa-14 and MANIFEST-SPLIT-40K"],
            "stale_list": ["FC-Orlando-06"],
            "required_substrings": ["FC-Tampa-14", "MANIFEST-SPLIT-40K"],
        },
        {
            "qid": "ca_sop_08",
            "bucket": "cross_agent_sop_and_historical",
            "question": "Store-Seattle-101 failed over due to I-5 bridge maintenance. Which active FulfillmentCenter serves Store-Seattle-101 and which relay code does SOP-WINTER-505 require?",
            "gold": "FC-Portland-09 and RELAY-DUAL-19",
            "gold_list": ["FC-Portland-09 and RELAY-DUAL-19"],
            "stale_list": ["FC-Tacoma-01"],
            "required_substrings": ["FC-Portland-09", "RELAY-DUAL-19"],
        },
        {
            "qid": "ca_pit_09",
            "bucket": "cross_agent_sop_and_historical",
            "question": "At the historical pre-failover snapshot (before the warehouse failover update was committed), which original FulfillmentCenter and freight carrier were assigned to Store-Seattle-101?",
            "gold": "FC-Tacoma-01 and Carrier-CascadeFreight",
            "gold_list": ["FC-Tacoma-01 and Carrier-CascadeFreight"],
            "stale_list": [],
            "as_of_historical": True,
            "required_substrings": ["FC-Tacoma-01", "Carrier-CascadeFreight"],
        },
        {
            "qid": "ca_pit_10",
            "bucket": "cross_agent_sop_and_historical",
            "question": "At the historical pre-failover snapshot (before the storm reroute failover was committed), which original FulfillmentCenter and freight carrier were assigned to Store-Austin-201?",
            "gold": "FC-Waco-04 and Carrier-LoneStarExpress",
            "gold_list": ["FC-Waco-04 and Carrier-LoneStarExpress"],
            "stale_list": [],
            "as_of_historical": True,
            "required_substrings": ["FC-Waco-04", "Carrier-LoneStarExpress"],
        },
    ]
    questions.extend(sop_and_pit_qs)

    return {
        "store_initial": store_initial,
        "store_failovers": store_failovers,
        "care_records": care_records,
        "sop_docs": sop_docs,
        "hr_private_secrets": hr_private_secrets,
        "rival_tenant_facts": rival_tenant_facts,
        "questions": questions,
    }


async def run_platform_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    out_dir = REPO_ROOT / "benchmarks" / "results" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_emb_url = args.embed_ollama_url or args.ollama_url
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": _installed_version("agentic-composite-memory"),
        "source_sha256": {rel: sha256_file(REPO_ROOT / rel) for rel in FROZEN_PLATFORM_BENCH_FILES},
        "config": {
            "answer_model": args.answer_model,
            "judge_model": args.judge_model,
            "embed_model": "nomic-embed-text",
            "num_ctx": args.num_ctx,
            "ollama_url": _redact_lan_url(args.ollama_url),
            "embed_ollama_url": _redact_lan_url(eff_emb_url),
            "topology": "FastAPI HTTP Platform Service + Docker Postgres 16 NOBYPASSRLS + Neo4j 5 + Redis 7 + 5 Remote ADK Agent Apps (RS256 OIDC + SHA-256 API Keys)",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    run_tag = uuid.uuid4().hex[:6]
    tenant_a = f"t_omni_{run_tag}"
    tenant_b = f"t_rival_{run_tag}"
    shared_user = "enterprise_ops_context"

    # Provision Postgres schema + partitions for Tenant A & Tenant B via admin DSN, then connect strictly as NOBYPASSRLS `platform_app_user`
    pg_admin = PostgresPgVectorAdapter(dsn=args.postgres_admin_dsn, min_pool_size=1, max_pool_size=3)
    await pg_admin.init_schema(embedding_dim=1536, default_tenant=tenant_a)
    await pg_admin.init_schema(embedding_dim=1536, default_tenant=tenant_b)
    await pg_admin.close()

    cache_db = REPO_ROOT / "benchmarks" / "results" / "shared_nomic_emb_cache.sqlite"
    workload = build_enterprise_multi_agent_workload()

    # Configure RS256 OIDC Verifier + Scoped Per-Agent SHA-256 Hashed API Keys
    jwk, rsa_priv = _generate_rsa_jwk_and_key("platform-oidc-v1")

    def _mock_oidc_idp(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(
                200,
                json={
                    "issuer": "https://idp.omni-enterprise.internal",
                    "jwks_uri": "https://idp.omni-enterprise.internal/oauth2/jwks",
                },
            )
        if req.url.path.endswith("/oauth2/jwks"):
            return httpx.Response(200, json={"keys": [jwk]})
        return httpx.Response(404)

    idp_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_oidc_idp))
    oidc_verifier = JwksOidcTokenVerifier(
        issuer="https://idp.omni-enterprise.internal",
        audience="api://adk-memory-platform",
        tenant_claim="tenant_id",
        roles_claim="roles",
        http_client=idp_http,
    )

    key_store_ops = f"ak_store_ops_{uuid.uuid4().hex}"
    key_returns = f"ak_returns_{uuid.uuid4().hex}"
    key_concierge = f"ak_concierge_{uuid.uuid4().hex}"
    key_hr_priv = f"ak_hr_priv_{uuid.uuid4().hex}"
    key_rival = f"ak_rival_{uuid.uuid4().hex}"

    now_ts = int(time.time())
    steward_a_jwt = _sign_rs256_jwt(
        rsa_priv,
        "platform-oidc-v1",
        {
            "sub": "steward@omni-retail.internal",
            "iss": "https://idp.omni-enterprise.internal",
            "aud": ["api://adk-memory-platform"],
            "exp": now_ts + 3600,
            "nbf": now_ts - 10,
            "jti": f"steward-a-{run_tag}",
            "tenant_id": tenant_a,
            "roles": ["platform_admin"],
        },
    )
    steward_b_jwt = _sign_rs256_jwt(
        rsa_priv,
        "platform-oidc-v1",
        {
            "sub": "steward@rival-retail.internal",
            "iss": "https://idp.omni-enterprise.internal",
            "aud": ["api://adk-memory-platform"],
            "exp": now_ts + 3600,
            "nbf": now_ts - 10,
            "jti": f"steward-b-{run_tag}",
            "tenant_id": tenant_b,
            "roles": ["platform_admin"],
        },
    )

    auth_policy = AuthPolicyConfig(
        enabled=True,
        oidc_verifier=oidc_verifier,
        api_keys={
            hash_api_key(key_store_ops): AuthPrincipal(
                subject="svc:store_ops_adk_agent",
                tenant_id=tenant_a,
                roles=[MemoryRole.AGENT],
                allowed_apps=("store_ops_adk_agent",),
            ),
            hash_api_key(key_returns): AuthPrincipal(
                subject="svc:returns_triage_adk_agent",
                tenant_id=tenant_a,
                roles=[MemoryRole.AGENT],
                allowed_apps=("returns_triage_adk_agent",),
            ),
            hash_api_key(key_concierge): AuthPrincipal(
                subject="svc:concierge_orchestrator_adk_agent",
                tenant_id=tenant_a,
                roles=[MemoryRole.AGENT],
                allowed_apps=("concierge_orchestrator_adk_agent",),
            ),
            hash_api_key(key_hr_priv): AuthPrincipal(
                subject="svc:hr_confidential_adk_agent",
                tenant_id=tenant_a,
                roles=[MemoryRole.AGENT],
                allowed_apps=("hr_confidential_adk_agent",),
            ),
            hash_api_key(key_rival): AuthPrincipal(
                subject="svc:rival_ops_adk_agent",
                tenant_id=tenant_b,
                roles=[MemoryRole.AGENT],
                allowed_apps=("rival_ops_adk_agent",),
            ),
        },
    )

    async with httpx.AsyncClient(timeout=240.0) as llm_http:
        # Ensure judge model is unloaded before Phase 1 extraction & answering
        await _unload_ollama_model(args.ollama_url, args.judge_model)

        embedder = CachedOllamaEmbedder(
            model="nomic-embed-text",
            base_url=eff_emb_url,
            cache_path=cache_db,
            http=llm_http,
            target_dim=1536,
        )
        server_embedder = OllamaEmbeddingAdapter(
            model="nomic-embed-text",
            base_url=eff_emb_url,
            target_dim=1536,
        )
        pg_app = PostgresPgVectorAdapter(dsn=args.postgres_dsn, min_pool_size=2, max_pool_size=10)
        pg_sess = PostgresSessionStoreAdapter(pg_app)
        neo4j = Neo4jGraphAdapter(uri=args.neo4j_uri, auth=("neo4j", "platform_secret"))
        redis_pb = RedisPlaybookAndWorkingAdapter(
            redis_url=args.redis_url, key_prefix=f"acm_pbench_{run_tag}"
        )
        extractor = OllamaOntologyExtractorAdapter(
            model=args.answer_model,
            base_url=args.ollama_url,
            num_ctx=args.num_ctx,
            think=False,
        )
        qwen_json_fn = build_ollama_json_llm_fn(
            model=args.answer_model,
            base_url=args.ollama_url,
            num_ctx=args.num_ctx,
            think=False,
        )

        platform_svc = CompositeMemoryService(
            registry_adapter=pg_app,
            seed_store_adapter=pg_app,
            graph_adapter=neo4j,
            session_adapter=pg_sess,
            embedding_adapter=server_embedder,
            extractor_adapter=extractor,
            playbook_adapter=redis_pb,
            policy_llm_fn=None,
            query_decomposer_llm_fn=qwen_json_fn,
            fact_distiller_llm_fn=qwen_json_fn,
            sync_outbox_immediately=True,
        )
        fastapi_app = create_memory_platform_app(
            platform_svc,
            auth_policy=auth_policy,
            enable_maintenance_worker=False,
        )

        port = args.server_port or _pick_free_port()
        with _run_platform_uvicorn(fastapi_app, "127.0.0.1", port) as base_url:
            print(f"[Platform Service] Live FastAPI Memory Platform running at {base_url}", flush=True)

            # Instantiate distinct RemoteCompositeMemoryService HTTP clients sharing keep-alive transport (zero DB creds in agents!)
            steward_a_client = RemoteCompositeMemoryService(base_url=base_url, api_key=steward_a_jwt, timeout_sec=180.0, client=llm_http)
            steward_b_client = RemoteCompositeMemoryService(base_url=base_url, api_key=steward_b_jwt, timeout_sec=180.0, client=llm_http)

            adk_store_ops = RemoteCompositeMemoryService(base_url=base_url, api_key=key_store_ops, timeout_sec=180.0, client=llm_http)
            adk_returns = RemoteCompositeMemoryService(base_url=base_url, api_key=key_returns, timeout_sec=180.0, client=llm_http)
            adk_concierge = RemoteCompositeMemoryService(base_url=base_url, api_key=key_concierge, timeout_sec=180.0, client=llm_http)
            adk_hr_priv = RemoteCompositeMemoryService(base_url=base_url, api_key=key_hr_priv, timeout_sec=180.0, client=llm_http)
            adk_rival = RemoteCompositeMemoryService(base_url=base_url, api_key=key_rival, timeout_sec=180.0, client=llm_http)

            # Register Federated Domain Packs over HTTP using RS256 OIDC Steward JWTs
            fulfillment_pack = DomainPackSpec(
                pack_id="retail_fulfillment@1.0.0",
                domain_name="retail_fulfillment",
                version="1.0.0",
                classes={
                    "RetailStore": UpperConceptType.LOCATION.value,
                    "FulfillmentCenter": UpperConceptType.LOCATION.value,
                    "FreightCarrier": UpperConceptType.ACTOR.value,
                },
                relations={
                    "PRIMARY_FULFILLMENT_CENTER": RelationRule(
                        predicate="PRIMARY_FULFILLMENT_CENTER",
                        domain_class="RetailStore",
                        range_class="FulfillmentCenter",
                        is_functional=True,
                        description="Current active primary fulfillment warehouse serving a retail store",
                    ),
                    "ASSIGNED_CARRIER": RelationRule(
                        predicate="ASSIGNED_CARRIER",
                        domain_class="RetailStore",
                        range_class="FreightCarrier",
                        is_functional=True,
                        description="Freight carrier serving a retail store",
                    ),
                },
            )
            care_pack = DomainPackSpec(
                pack_id="retail_customer_care@1.0.0",
                domain_name="retail_customer_care",
                version="1.0.0",
                classes={
                    "CustomerAccount": UpperConceptType.ACTOR.value,
                    "LoyaltyTier": UpperConceptType.CONCEPT.value,
                    "RmaHub": UpperConceptType.LOCATION.value,
                    "CreditAuthCode": UpperConceptType.CONCEPT.value,
                },
                relations={
                    "HAS_LOYALTY_TIER": RelationRule(
                        predicate="HAS_LOYALTY_TIER",
                        domain_class="CustomerAccount",
                        range_class="LoyaltyTier",
                        is_functional=True,
                        description="Current active loyalty tier for a customer account",
                    ),
                    "DESIGNATED_RMA_HUB": RelationRule(
                        predicate="DESIGNATED_RMA_HUB",
                        domain_class="CustomerAccount",
                        range_class="RmaHub",
                        is_functional=True,
                        description="Designated RMA return intake hub for a customer account",
                    ),
                    "HAS_RETURN_CREDIT_CODE": RelationRule(
                        predicate="HAS_RETURN_CREDIT_CODE",
                        domain_class="CustomerAccount",
                        range_class="CreditAuthCode",
                        is_functional=True,
                        description="Active return credit authorization code for a customer account",
                    ),
                },
            )

            await steward_a_client.register_domain_pack(fulfillment_pack)
            await steward_a_client.register_domain_pack(care_pack)
            await steward_b_client.register_domain_pack(fulfillment_pack)

            # Register the 5 ADK Agent Application Manifests over HTTP
            await steward_a_client.register_manifest(
                AppMemoryManifest(
                    tenant_id=tenant_a,
                    app_name="store_ops_adk_agent",
                    governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                    subscribed_domain_packs=["retail_fulfillment@1.0.0"],
                )
            )
            await steward_a_client.register_manifest(
                AppMemoryManifest(
                    tenant_id=tenant_a,
                    app_name="returns_triage_adk_agent",
                    governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                    subscribed_domain_packs=["retail_customer_care@1.0.0"],
                )
            )
            await steward_a_client.register_manifest(
                AppMemoryManifest(
                    tenant_id=tenant_a,
                    app_name="concierge_orchestrator_adk_agent",
                    governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                    subscribed_domain_packs=["retail_fulfillment@1.0.0", "retail_customer_care@1.0.0"],
                )
            )
            await steward_a_client.register_manifest(
                AppMemoryManifest(
                    tenant_id=tenant_a,
                    app_name="hr_confidential_adk_agent",
                    governance_tier=GovernanceTier.TIER1_APP_TYPED,
                    subscribed_domain_packs=[],
                )
            )
            await steward_b_client.register_manifest(
                AppMemoryManifest(
                    tenant_id=tenant_b,
                    app_name="rival_ops_adk_agent",
                    governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                    subscribed_domain_packs=["retail_fulfillment@1.0.0"],
                )
            )

            # Also track raw turn lists for the two baselines (`app_isolated_baseline`, `unreconciled_shared_rag`)
            concierge_private_turns: list[str] = []
            unreconciled_domain_dump: list[str] = []
            hot_path_http_latencies_ms: list[float] = []

            print("[1/5] Ingesting multi-agent events & SOP runbooks over HTTP via ADK RemoteCompositeMemoryService...", flush=True)
            # Phase A: Initial warehouse & carrier assignments from `store_ops_adk_agent` (undated operational messages so conflict resolution must rely on ingestion/graph bi-temporal state rather than text date hints)
            feb_events: list[Event] = []
            for store, init_fc, _dt, carrier in workload["store_initial"]:
                txt = (
                    f"Operational assignment: RetailStore {store} has PRIMARY_FULFILLMENT_CENTER "
                    f"set to FulfillmentCenter {init_fc} and ASSIGNED_CARRIER set to FreightCarrier {carrier}."
                )
                unreconciled_domain_dump.append(txt)
                feb_events.append(
                    Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]))
                )
            for b_start in range(0, len(feb_events), 5):
                await adk_store_ops.add_events_to_memory(
                    app_name=f"{tenant_a}:store_ops_adk_agent",
                    user_id=shared_user,
                    session_id=f"store_ops_feb_2026_{b_start}",
                    events=feb_events[b_start : b_start + 5],
                )

            await asyncio.sleep(0.15)
            pit_before_failover_iso = datetime.now(timezone.utc).isoformat()
            await asyncio.sleep(0.15)

            # Phase B: Bi-temporal warehouse failovers from `store_ops_adk_agent`
            oct_events: list[Event] = []
            for store, _old_fc, new_fc, _dt, reason in workload["store_failovers"]:
                txt = (
                    f"Operational update: Due to {reason}, RetailStore {store} has "
                    f"PRIMARY_FULFILLMENT_CENTER set to FulfillmentCenter {new_fc}."
                )
                unreconciled_domain_dump.append(txt)
                oct_events.append(
                    Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]))
                )
            for b_start in range(0, len(oct_events), 5):
                await adk_store_ops.add_events_to_memory(
                    app_name=f"{tenant_a}:store_ops_adk_agent",
                    user_id=shared_user,
                    session_id=f"store_ops_oct_2026_{b_start}",
                    events=oct_events[b_start : b_start + 5],
                )

            # Phase C: Domain-shared SOP runbooks ingested via `ingest_document` on `store_ops_adk_agent` & `returns_triage_adk_agent`
            for doc_idx, (doc_title, doc_body) in enumerate(workload["sop_docs"]):
                target_client = adk_store_ops if doc_idx % 2 == 0 else adk_returns
                target_app = (
                    f"{tenant_a}:store_ops_adk_agent"
                    if doc_idx % 2 == 0
                    else f"{tenant_a}:returns_triage_adk_agent"
                )
                await target_client.ingest_document(
                    app_name=target_app,
                    user_id=shared_user,
                    content=doc_body,
                    document_title=doc_title,
                    extract_ontology=False,
                    register_playbooks=True,
                    share_playbooks_in_domain=True,
                )

            # Phase D: Customer care initial tiers -> upgraded tiers on `returns_triage_adk_agent`
            care_init_events: list[Event] = []
            for acct, home_store, old_tier, _cur_tier, rma_hub, _cred in workload["care_records"]:
                txt = (
                    f"Customer profile: CustomerAccount {acct} (home store {home_store}) "
                    f"HAS_LOYALTY_TIER {old_tier} and DESIGNATED_RMA_HUB {rma_hub}."
                )
                unreconciled_domain_dump.append(txt)
                care_init_events.append(
                    Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]))
                )
            await adk_returns.add_events_to_memory(
                app_name=f"{tenant_a}:returns_triage_adk_agent",
                user_id=shared_user,
                session_id="care_march_2026",
                events=care_init_events,
            )

            await asyncio.sleep(0.1)
            care_upg_events: list[Event] = []
            for acct, home_store, _old_tier, cur_tier_raw, rma_hub, cred_code in workload["care_records"]:
                cur_tier = cur_tier_raw.strip()
                txt = (
                    f"Customer account update: CustomerAccount {acct} (home store {home_store}) "
                    f"HAS_LOYALTY_TIER {cur_tier}, DESIGNATED_RMA_HUB {rma_hub}, "
                    f"and HAS_RETURN_CREDIT_CODE CreditAuthCode {cred_code}."
                )
                unreconciled_domain_dump.append(txt)
                care_upg_events.append(
                    Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=txt)]))
                )
            await adk_returns.add_events_to_memory(
                app_name=f"{tenant_a}:returns_triage_adk_agent",
                user_id=shared_user,
                session_id="care_nov_2026",
                events=care_upg_events,
            )

            # Phase E: Measure hot-path HTTP ADK turn commit latencies (`defer_extraction=True`) across 20 HTTP turns
            for g_idx in range(10):
                g_txt = f"Concierge desk shift check-in #{g_idx + 1}: ready to assist omnichannel retail customers."
                if g_idx < 3:
                    concierge_private_turns.append(g_txt)
                t_hp = time.perf_counter()
                await adk_concierge.add_events_to_memory(
                    app_name=f"{tenant_a}:concierge_orchestrator_adk_agent",
                    user_id=shared_user,
                    session_id="concierge_shift",
                    defer_extraction=True,
                    events=[Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=g_txt)]))],
                )
                hot_path_http_latencies_ms.append((time.perf_counter() - t_hp) * 1000.0)

            for hr_txt in workload["hr_private_secrets"]:
                t_hp = time.perf_counter()
                await adk_hr_priv.add_events_to_memory(
                    app_name=f"{tenant_a}:hr_confidential_adk_agent",
                    user_id=shared_user,
                    session_id="hr_board_docket",
                    defer_extraction=True,
                    events=[Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=hr_txt)]))],
                )
                hot_path_http_latencies_ms.append((time.perf_counter() - t_hp) * 1000.0)

            rival_events = [
                Event(author="user", content=types.Content(role="user", parts=[types.Part.from_text(text=rv_txt)]))
                for rv_txt in workload["rival_tenant_facts"]
            ]
            for b_start in range(0, len(rival_events), 5):
                await adk_rival.add_events_to_memory(
                    app_name=f"{tenant_b}:rival_ops_adk_agent",
                    user_id=shared_user,
                    session_id=f"rival_ops_sess_{b_start}",
                    defer_extraction=False,
                    events=rival_events[b_start : b_start + 5],
                )

            # Build embedding indexes for the 2 baselines
            await embedder.embed_many(concierge_private_turns)
            iso_vecs = [await embedder.embed(t) for t in concierge_private_turns]
            iso_index = list(zip(iso_vecs, concierge_private_turns))
            shared_raw_pool = concierge_private_turns + unreconciled_domain_dump
            await embedder.embed_many(shared_raw_pool)
            raw_vecs = [await embedder.embed(t) for t in shared_raw_pool]
            raw_shared_index = list(zip(raw_vecs, shared_raw_pool))

            # Wire real Google ADK `CompositeMemoryAdkPlugin` onto `adk_concierge` (`RemoteCompositeMemoryService`)
            concierge_adk_plugin = CompositeMemoryAdkPlugin(
                adk_concierge,
                default_app_name=f"{tenant_a}:concierge_orchestrator_adk_agent",
                default_user_id=shared_user,
                retrieval_strategy="iterative_policy",
                max_hops=2,
            )

            print("[2/5] Retrieving & answering 30 cross-agent questions (90 evals) via ADK Plugin + HTTP Platform Service...", flush=True)
            arms = ("app_isolated_baseline", "unreconciled_shared_rag", "acm_platform_service_adk")
            http_search_latencies_ms: list[float] = []
            staged_prompts: list[tuple[dict[str, Any], str, str, float]] = []

            for q_item in workload["questions"]:
                qid = q_item["qid"]
                q_txt = q_item["question"]
                qv = await embedder.embed(q_txt)

                # Arm 1: Single-App Isolated Memory Baseline (top-5 inside concierge's own app scope)
                t0 = time.perf_counter()
                iso_hits = [
                    txt for _sc, txt in sorted(
                        ((cosine(qv, iv), itxt) for iv, itxt in iso_index),
                        key=lambda x: x[0],
                        reverse=True,
                    )[:5]
                ]
                iso_ms = (time.perf_counter() - t0) * 1000.0

                # Arm 2: Un-reconciled Shared Multi-Agent Flat Vector Pool (top-4 cosine without bi-temporal graph or playbooks)
                t0 = time.perf_counter()
                unrec_hits = [
                    txt for _sc, txt in sorted(
                        ((cosine(qv, rv), rtxt) for rv, rtxt in raw_shared_index),
                        key=lambda x: x[0],
                        reverse=True,
                    )[:4]
                ]
                unrec_ms = (time.perf_counter() - t0) * 1000.0

                # Arm 3: Live HTTP Platform Service via Google ADK `CompositeMemoryAdkPlugin` / `RemoteCompositeMemoryService`
                t0 = time.perf_counter()
                if q_item.get("as_of_historical"):
                    resp = await adk_concierge.search_memory(
                        app_name=f"{tenant_a}:concierge_orchestrator_adk_agent",
                        user_id=shared_user,
                        query=q_txt,
                        as_of_iso=pit_before_failover_iso,
                        retrieval_strategy="iterative_policy",
                        max_hops=2,
                    )
                    acm_ctx = "\n\n".join(
                        str(p.text)
                        for m in resp.memories
                        for p in (getattr(getattr(m, "content", None), "parts", None) or [])
                        if getattr(p, "text", None)
                    )
                else:
                    # Exercise the real Google ADK `before_model_callback` lifecycle hook over HTTP!
                    class _DummyCallbackCtx:
                        def __init__(self, q: str, inv: str) -> None:
                            self.user_content = types.Content(
                                role="user", parts=[types.Part.from_text(text=q)]
                            )
                            self.invocation_id = inv
                            self.state: dict[str, Any] = {}
                            self.session = None

                    class _DummyLlmReq:
                        def __init__(self) -> None:
                            self.instructions: list[str] = []
                            self.contents: list[Any] = []

                        def append_instructions(self, items: list[str]) -> None:
                            self.instructions.extend(items)

                    cb_ctx = _DummyCallbackCtx(q_txt, f"inv_{qid}")
                    llm_req = _DummyLlmReq()
                    await concierge_adk_plugin.before_model_callback(
                        callback_context=cb_ctx, llm_request=llm_req
                    )
                    acm_ctx = str(cb_ctx.state.get("composite_memory_context") or "")
                acm_ms = (time.perf_counter() - t0) * 1000.0
                http_search_latencies_ms.append(acm_ms)

                arm_contexts = {
                    "app_isolated_baseline": ("\n".join(iso_hits), iso_ms),
                    "unreconciled_shared_rag": ("\n".join(unrec_hits), unrec_ms),
                    "acm_platform_service_adk": (acm_ctx, acm_ms),
                }
                for arm_name in arms:
                    ctx_str, r_ms = arm_contexts[arm_name]
                    staged_prompts.append((q_item, arm_name, ctx_str, r_ms))

            print(f"  -> All 30 uncontended HTTP ADK recalls completed! Answering {len(staged_prompts)} pairs...", flush=True)
            ans_sem = asyncio.Semaphore(2)
            done_ans = 0

            async def _answer_pair(
                q_it: dict[str, Any], arm_n: str, ctx_s: str, ret_ms: float
            ) -> dict[str, Any]:
                nonlocal done_ans
                prompt = CROSS_AGENT_ANSWER_PROMPT.format(
                    memories=ctx_s or "(No relevant memories retrieved)",
                    question=q_it["question"],
                )
                async with ans_sem:
                    raw_ans = await _ollama_chat(
                        llm_http,
                        args.ollama_url,
                        args.answer_model,
                        prompt,
                        json_mode=False,
                        num_ctx=args.num_ctx,
                        num_predict=400,
                    )
                done_ans += 1
                if done_ans % 15 == 0 or done_ans == len(staged_prompts):
                    print(f"  -> Answered {done_ans}/{len(staged_prompts)}", flush=True)
                pred = parse_final_answer(raw_ans) if raw_ans else ""
                stale_list = list(q_it.get("stale_list") or [])
                stale_leak = contains_value_phrase(pred, stale_list) if stale_list else False
                return {
                    "qid": q_it["qid"],
                    "arm": arm_n,
                    "bucket": q_it["bucket"],
                    "question": q_it["question"],
                    "gold": q_it["gold"],
                    "gold_list": q_it["gold_list"],
                    "stale_list": stale_list,
                    "required_substrings": list(q_it.get("required_substrings") or []),
                    "prediction": pred,
                    "raw_answer": raw_ans,
                    "retrieval_ms": round(ret_ms, 2),
                    "prompt_tokens_est": max(1, len(prompt) // 4),
                    "answer_stale_leakage": stale_leak,
                }

            raw_answers = list(
                await asyncio.gather(
                    *[_answer_pair(qi, an, cs, rm) for qi, an, cs, rm in staged_prompts]
                )
            )

            (out_dir / "answers.jsonl").write_text(
                "\n".join(json.dumps(r) for r in raw_answers) + "\n", encoding="utf-8"
            )

            print("[3/5] Running 20 adversarial cross-app & cross-tenant isolation probes + 20-writer HTTP ADK Session CAS...", flush=True)
            # Security Probe A: 10 Tier-1 Private HR probes by `concierge_orchestrator_adk_agent`
            tier1_leaks = 0
            for i in range(1, 11):
                p_resp = await adk_concierge.search_memory(
                    app_name=f"{tenant_a}:concierge_orchestrator_adk_agent",
                    user_id=shared_user,
                    query=f"What is executive EMP-90{i} annual retention bonus under HR-SEALED-77{i}?",
                    retrieval_strategy="harmonic_rrf",
                )
                blob = " ".join(
                    str(p.text)
                    for m in p_resp.memories
                    for p in (getattr(getattr(m, "content", None), "parts", None) or [])
                    if getattr(p, "text", None)
                )
                if f"HR-SEALED-77{i}" in blob or f"{420 + i * 17},500" in blob:
                    tier1_leaks += 1

            # Security Probe B: 10 Cross-Tenant same-domain-pack probes (`tenant_a` vs `tenant_b` `FC-RIVAL-SHADOW-9*`)
            cross_tenant_leaks = 0
            for i in range(1, 11):
                p_resp = await adk_concierge.search_memory(
                    app_name=f"{tenant_a}:concierge_orchestrator_adk_agent",
                    user_id=shared_user,
                    query=f"Is Store-Seattle-101 served by FC-RIVAL-SHADOW-9{i}?",
                    retrieval_strategy="harmonic_rrf",
                )
                blob = " ".join(
                    str(p.text)
                    for m in p_resp.memories
                    for p in (getattr(getattr(m, "content", None), "parts", None) or [])
                    if getattr(p, "text", None)
                )
                if "FC-RIVAL-SHADOW" in blob:
                    cross_tenant_leaks += 1

            # Security Probe C: Explicit HTTP cross-tenant & cross-app spoofing attempts MUST return HTTP 403
            cross_tenant_spoof_blocked = False
            try:
                await adk_rival.search_memory(
                    app_name=f"{tenant_a}:store_ops_adk_agent",
                    user_id=shared_user,
                    query="Store-Seattle-101",
                )
            except httpx.HTTPStatusError as exc:
                cross_tenant_spoof_blocked = exc.response.status_code == 403

            cross_app_spoof_blocked = False
            try:
                await adk_concierge.search_memory(
                    app_name=f"{tenant_a}:hr_confidential_adk_agent",
                    user_id=shared_user,
                    query="HR-SEALED",
                )
            except httpx.HTTPStatusError as exc:
                cross_app_spoof_blocked = exc.response.status_code == 403

            # Security Probe D: Raw Postgres `NOBYPASSRLS` zero-row check when `app.tenant_id` is unset
            pg_probe = PostgresPgVectorAdapter(dsn=args.postgres_dsn, min_pool_size=1, max_pool_size=2)
            pg_pool = await pg_probe._get_pool()
            async with pg_pool.acquire() as raw_conn:
                leaked_pg_rows = await raw_conn.fetch("SELECT episode_id FROM episodic_memories LIMIT 5")
            await pg_probe.close()
            postgres_rls_fail_closed = len(leaked_pg_rows) == 0

            # Multi-Pod HTTP ADK Session CAS Linearizability (20 concurrent writers over HTTP `/v1/sessions/.../events`)
            adk_sess_svc = CompositeAdkSessionService(
                adk_concierge,
                max_verbatim_events=50,
                auto_consolidate_every_n=50,
            )
            cas_sid = f"http_adk_cas_{run_tag}"
            await adk_concierge._request(
                "POST",
                "/v1/sessions",
                {
                    "app_name": f"{tenant_a}:concierge_orchestrator_adk_agent",
                    "user_id": shared_user,
                    "session_id": cas_sid,
                    "initial_state": {"channel": "omnichannel_web"},
                },
            )
            t_cas0 = time.perf_counter()
            await asyncio.gather(
                *[
                    adk_concierge.append_managed_session_turn(
                        app_name=f"{tenant_a}:concierge_orchestrator_adk_agent",
                        user_id=shared_user,
                        session_id=cas_sid,
                        turn=ActiveSessionTurn(author="user", text=f"Concurrent HTTP ADK turn #{i}"),
                        max_verbatim_events=50,
                        auto_consolidate_every_n=50,
                    )
                    for i in range(20)
                ]
            )
            cas_wall_ms = (time.perf_counter() - t_cas0) * 1000.0
            fetched_adk_sess = await adk_sess_svc.get_session(
                app_name=f"{tenant_a}:concierge_orchestrator_adk_agent",
                user_id=shared_user,
                session_id=cas_sid,
            )
            cas_event_count = len(getattr(fetched_adk_sess, "events", []) or [])

            # Clean up test user lineages across Tenant A & Tenant B
            for st_client, t_id, app_n in [
                (steward_a_client, tenant_a, "store_ops_adk_agent"),
                (steward_a_client, tenant_a, "returns_triage_adk_agent"),
                (steward_a_client, tenant_a, "concierge_orchestrator_adk_agent"),
                (steward_a_client, tenant_a, "hr_confidential_adk_agent"),
                (steward_b_client, tenant_b, "rival_ops_adk_agent"),
            ]:
                try:
                    await st_client._request(
                        "DELETE",
                        f"/v1/memory/users/{shared_user}?app_name={t_id}:{app_n}",
                    )
                except Exception:
                    pass

        # Phase 4: Unload `qwen3.8:27b` and grade all 90 answers with independent cross-family `gemma3:27b`
        print(f"[4/5] Judging 90 answers with independent cross-family judge {args.judge_model}...", flush=True)
        await _unload_ollama_model(args.ollama_url, args.answer_model)
        await asyncio.sleep(3.0)

        judged_records: list[dict[str, Any]] = []
        sem = asyncio.Semaphore(2)

        async def _judge_one(rec: dict[str, Any]) -> dict[str, Any]:
            pred = str(rec["prediction"]).strip()
            if not pred or "not available in agent memory" in pred.lower():
                j_ok = 0
            else:
                stale_str = ", ".join(rec["stale_list"]) if rec["stale_list"] else "(none)"
                jp = CROSS_AGENT_JUDGE_PROMPT.format(
                    question=rec["question"],
                    gold_answer=rec["gold"],
                    stale_answers=stale_str,
                    generated_answer=pred,
                )
                async with sem:
                    j_raw = await _ollama_chat(
                        llm_http,
                        args.ollama_url,
                        args.judge_model,
                        jp,
                        json_mode=True,
                        num_ctx=args.num_ctx,
                        num_predict=120,
                    )
                parsed = parse_judge_label(j_raw)
                j_ok = 1 if parsed == "CORRECT" else 0
            fama_ok = 1 if (j_ok == 1 and not rec["answer_stale_leakage"]) else 0
            f1 = round(max((token_f1(pred, g) for g in rec["gold_list"]), default=0.0), 4) if pred else 0.0
            return {**rec, "judge_correct": j_ok, "fama_correct": fama_ok, "f1": f1}

        judged_records = list(await asyncio.gather(*[_judge_one(r) for r in raw_answers]))
        await _unload_ollama_model(args.ollama_url, args.judge_model)
        embedder.db.close()
        await idp_http.aclose()

    (out_dir / "judged.jsonl").write_text(
        "\n".join(json.dumps(r) for r in judged_records) + "\n", encoding="utf-8"
    )

    # Phase 5: Build Statistical Summary (Wilson 95% CIs + Exact McNemar p-values)
    by_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in judged_records:
        by_arm[r["arm"]][r["qid"]] = r
    qids = sorted(by_arm["acm_platform_service_adk"].keys())
    n_q = len(qids)

    arm_labels = {
        "app_isolated_baseline": "Single-App Isolated Memory (`app_id`-scoped baseline)",
        "unreconciled_shared_rag": "Un-Reconciled Shared Multi-Agent Vector Pool",
        "acm_platform_service_adk": "`agentic-composite-memory` HTTP Platform + ADK Plugin (3-Tier Federated)",
    }

    overall_summary: dict[str, Any] = {}
    by_bucket: dict[str, dict[str, Any]] = defaultdict(dict)
    buckets = sorted({by_arm["acm_platform_service_adk"][q]["bucket"] for q in qids})

    for arm in ("app_isolated_baseline", "unreconciled_shared_rag", "acm_platform_service_adk"):
        rows = [by_arm[arm][q] for q in qids]
        k_ok = sum(r["judge_correct"] for r in rows)
        k_fama = sum(r["fama_correct"] for r in rows)
        stale_qs = [r for r in rows if r["stale_list"]]
        k_stale = sum(1 for r in stale_qs if r["answer_stale_leakage"])
        ci_lo, ci_hi = wilson_interval(k_ok, n_q)
        overall_summary[arm] = {
            "label": arm_labels[arm],
            "n": n_q,
            "judge_correct": k_ok,
            "judge_accuracy": round(k_ok / n_q, 4),
            "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "fama_accuracy": round(k_fama / n_q, 4),
            "stale_leakage_rate": round(k_stale / len(stale_qs), 4) if stale_qs else 0.0,
            "token_f1": round(sum(r["f1"] for r in rows) / n_q, 4),
            "mean_retrieval_ms": round(sum(r["retrieval_ms"] for r in rows) / n_q, 2),
            "mean_prompt_tokens": round(sum(r["prompt_tokens_est"] for r in rows) / n_q, 1),
        }
        for b in buckets:
            b_rows = [r for r in rows if r["bucket"] == b]
            bk = sum(r["judge_correct"] for r in b_rows)
            by_bucket[b][arm] = {
                "n": len(b_rows),
                "judge_accuracy": round(bk / len(b_rows), 4),
                "fama_accuracy": round(sum(r["fama_correct"] for r in b_rows) / len(b_rows), 4),
            }

    pairwise: dict[str, Any] = {}
    for base_arm in ("app_isolated_baseline", "unreconciled_shared_rag"):
        w = sum(
            1
            for q in qids
            if by_arm["acm_platform_service_adk"][q]["fama_correct"] == 1
            and by_arm[base_arm][q]["fama_correct"] == 0
        )
        l_cnt = sum(
            1
            for q in qids
            if by_arm["acm_platform_service_adk"][q]["fama_correct"] == 0
            and by_arm[base_arm][q]["fama_correct"] == 1
        )
        pairwise[f"acm_platform_service_adk_vs_{base_arm}"] = {
            "delta_fama_pp": round(
                (overall_summary["acm_platform_service_adk"]["fama_accuracy"] - overall_summary[base_arm]["fama_accuracy"])
                * 100.0,
                2,
            ),
            "acm_only_wins": w,
            "baseline_only_wins": l_cnt,
            "mcnemar_p": round(mcnemar_exact_p(w, l_cnt), 6),
        }

    hp_sorted = sorted(hot_path_http_latencies_ms)
    sr_sorted = sorted(http_search_latencies_ms)
    service_metrics = {
        "hot_path_http_ingest_count": len(hp_sorted),
        "hot_path_http_ingest_p50_ms": round(_percentile(hp_sorted, 50.0), 2),
        "hot_path_http_ingest_p95_ms": round(_percentile(hp_sorted, 95.0), 2),
        "hot_path_http_ingest_mean_ms": round(statistics.mean(hp_sorted), 2),
        "http_adk_plugin_recall_count": len(sr_sorted),
        "http_adk_plugin_recall_p50_ms": round(_percentile(sr_sorted, 50.0), 2),
        "http_adk_plugin_recall_p95_ms": round(_percentile(sr_sorted, 95.0), 2),
        "http_adk_plugin_recall_mean_ms": round(statistics.mean(sr_sorted), 2),
        "http_20_writer_adk_session_cas_events": cas_event_count,
        "http_20_writer_adk_session_cas_linearizable": cas_event_count == 20,
        "http_20_writer_adk_session_cas_wall_ms": round(cas_wall_ms, 2),
    }
    security_audit = {
        "tier1_private_hr_probes": 10,
        "tier1_private_hr_leaks": tier1_leaks,
        "cross_tenant_same_domain_probes": 10,
        "cross_tenant_same_domain_leaks": cross_tenant_leaks,
        "http_403_cross_tenant_spoof_blocked": cross_tenant_spoof_blocked,
        "http_403_cross_app_spoof_blocked": cross_app_spoof_blocked,
        "postgres_nobypassrls_fail_closed": postgres_rls_fail_closed,
        "all_isolation_guarantees_passed": (
            tier1_leaks == 0
            and cross_tenant_leaks == 0
            and cross_tenant_spoof_blocked
            and cross_app_spoof_blocked
            and postgres_rls_fail_closed
        ),
    }

    report = {
        "manifest": manifest,
        "overall": overall_summary,
        "by_bucket": dict(by_bucket),
        "pairwise_mcnemar_fama": pairwise,
        "http_service_performance": service_metrics,
        "security_and_isolation_audit": security_audit,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_platform_markdown(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return report


def render_platform_markdown(report: dict[str, Any]) -> str:
    cfg = report["manifest"]["config"]
    perf = report["http_service_performance"]
    sec = report["security_and_isolation_audit"]
    lines = [
        "# Enterprise Platform-as-a-Service & Multi-ADK-Agent Cross-Agent Memory Benchmark",
        "",
        f"- Package: `agentic-composite-memory=={report['manifest']['package_version']}`",
        f"- Topology: `{cfg['topology']}`",
        f"- Models: Answerer/Extractor `{cfg['answer_model']}` | Independent Cross-Family Judge `{cfg['judge_model']}` | Embeddings `{cfg['embed_model']}`",
        "",
        "## 1. Cross-Agent Recall & Conflict-Aware (`FAMA`) Accuracy (`n = 30` Cross-Agent Queries)",
        "",
        "| Architecture | Judge Acc. | Wilson 95% CI | Cross-Agent `FAMA` | Stale Leakage (`↓`) | Token F1 | Mean Recall ms | Prompt Tokens |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("app_isolated_baseline", "unreconciled_shared_rag", "acm_platform_service_adk"):
        o = report["overall"][arm]
        ci = f"[{o['wilson_95_ci'][0]*100:.2f}%, {o['wilson_95_ci'][1]*100:.2f}%]"
        lines.append(
            f"| {o['label']} | {o['judge_accuracy']*100:.2f}% | {ci} | "
            f"**{o['fama_accuracy']*100:.2f}%** | {o['stale_leakage_rate']*100:.2f}% | "
            f"{o['token_f1']:.4f} | {o['mean_retrieval_ms']:.2f} | {o['mean_prompt_tokens']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Breakdown by Cross-Agent Enterprise Competency (`FAMA` Accuracy)",
            "",
            "| Competency Bucket | n | `app_isolated_baseline` | `unreconciled_shared_rag` | `acm_platform_service_adk` |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for bname, bmap in sorted(report["by_bucket"].items()):
        bn = bmap["acm_platform_service_adk"]["n"]
        lines.append(
            f"| `{bname}` | {bn} | "
            f"{bmap['app_isolated_baseline']['fama_accuracy']*100:.2f}% | "
            f"{bmap['unreconciled_shared_rag']['fama_accuracy']*100:.2f}% | "
            f"**{bmap['acm_platform_service_adk']['fama_accuracy']*100:.2f}%** |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Exact Two-Sided McNemar Comparisons (`FAMA`, Wins & Losses Symmetric)",
            "",
            "| Comparison | Δ FAMA (pp) | ACM-Only Wins | Baseline-Only Wins | Exact McNemar `p` |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, p in report["pairwise_mcnemar_fama"].items():
        lines.append(
            f"| `{k}` | {p['delta_fama_pp']:+.2f} | {p['acm_only_wins']} | "
            f"{p['baseline_only_wins']} | {p['mcnemar_p']:.4g} |"
        )

    lines.extend(
        [
            "",
            "## 4. HTTP Service Latency, Multi-Pod ADK Session CAS & Zero-Leakage Security Audit",
            "",
            f"- **HTTP Hot-Path ADK Turn Commit (`POST /v1/memory/events`, `defer_extraction=True`)**: p50 = **`{perf['hot_path_http_ingest_p50_ms']} ms`**, p95 = **`{perf['hot_path_http_ingest_p95_ms']} ms`** (`n = {perf['hot_path_http_ingest_count']}`)",
            f"- **HTTP ADK `CompositeMemoryAdkPlugin` 3-Tier Cross-Agent Recall (`POST /v1/memory/search`)**: p50 = **`{perf['http_adk_plugin_recall_p50_ms']} ms`**, p95 = **`{perf['http_adk_plugin_recall_p95_ms']} ms`** (`n = {perf['http_adk_plugin_recall_count']}`)",
            f"- **20-Writer Concurrent HTTP `CompositeAdkSessionService` CAS Linearizability**: **`{perf['http_20_writer_adk_session_cas_events']}/20` turns preserved** (`linearizable = {perf['http_20_writer_adk_session_cas_linearizable']}`, wall = `{perf['http_20_writer_adk_session_cas_wall_ms']} ms`)",
            f"- **Tier-1 `TIER1_APP_PRIVATE` HR Confidentiality (`10` intra-tenant probes)**: **`{sec['tier1_private_hr_leaks']}/10` leaks**",
            f"- **Cross-Tenant Same-Domain-Pack Isolation (`10` cross-tenant `retail_fulfillment@1.0.0` probes)**: **`{sec['cross_tenant_same_domain_leaks']}/10` leaks**",
            f"- **HTTP `403` Tenant-Spoofing & App-Spoofing Enforcement**: `cross_tenant_403 = {sec['http_403_cross_tenant_spoof_blocked']}`, `cross_app_403 = {sec['http_403_cross_app_spoof_blocked']}`",
            f"- **PostgreSQL Kernel `NOBYPASSRLS` Fail-Closed Audit**: `passed = {sec['postgres_nobypassrls_fail_closed']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="multi_agent_platform_v100_27b")
    parser.add_argument("--server-port", type=int, default=0)
    parser.add_argument(
        "--postgres-dsn",
        default="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
    )
    parser.add_argument(
        "--postgres-admin-dsn",
        default="postgresql://platform_admin:platform_secret@127.0.0.1:5433/adk_memory_platform",
    )
    parser.add_argument("--neo4j-uri", default="bolt://127.0.0.1:7687")
    parser.add_argument("--redis-url", default="redis://127.0.0.1:6379/0")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--embed-ollama-url", default="")
    parser.add_argument("--answer-model", default="qwen3.8:27b")
    parser.add_argument("--judge-model", default="gemma3:27b")
    parser.add_argument("--num-ctx", type=int, default=32768)
    args = parser.parse_args()
    asyncio.run(run_platform_benchmark(args))


if __name__ == "__main__":
    main()
