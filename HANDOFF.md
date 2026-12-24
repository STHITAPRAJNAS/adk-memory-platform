# Session Handoff — `adk-memory-platform`

1. **Last Updated**: 2026-12-24 13:55 EST (`Windows`)
2. **Current Goal & Status**:
   - **`v0.6.0` Live on PyPI + Post-`v0.6.0` Enterprise Platform Hardening (OpenSearch/Neptune Core Stacks + Human-in-the-Loop Graph Governance OpenAPI 3.1 + Step-by-Step Multi-Domain Adoption Guide + Live Docker 6-Agent 3-Domain E2E) on `main` (`34/34` pytest [`28` unit/stat + `6` live Docker E2E] + `ruff` 0 errors)**:
     0. **OpenSearch & Neptune Core Stacks + Complete Human-Governance OpenAPI 3.1 & Multi-Domain Adoption Guide (`service.py`, `server/api.py`, `server/ui_console.py`, `server/main.py`, `security.py`, `cli.py`, `adk_integration.py`, `opensearch_seed.py`, `neptune_cypher.py`, `docs/enterprise_adoption_and_rollout_guide.md`)**:
        - Added `CompositeMemoryService.from_postgres_neptune_stack` (`from_aws_neptune_stack`) and `from_opensearch_neptune_stack` (`from_aws_opensearch_neptune_stack`), `MEMORY_BACKEND=postgres_neptune|opensearch_neptune`, `ADK_SEED_BACKEND=opensearch`, `ADK_GRAPH_BACKEND=neptune`, CLI `--backend` presets, full OpenSearch reconciliation/inspector/edit/delete lifecycle (`commit_ingestion_batch`, `list_user_episodes`, `ensure_indices`, AWS SigV4, bulk error checks), and `_pg_lifecycle_store` registry fallback.
        - Added 8 new RBAC/RLS-enforced human governance & platform ops endpoints (`GET /v1/platform/topology`, `GET /v1/apps`, `GET /v1/ontology/overflow`, `GET /v1/graph/facts`, `POST /v1/graph/facts/invalidate`, `GET /v1/playbooks`, `DELETE /v1/playbooks/{playbook_id}`, `GET /v1/outbox/status`), OpenAPI 3.1 `BearerAuth` + `ApiKeyAuth` `securitySchemes` & 9 tag groups, Console UI `/ui` Graph/Playbooks/Overflow/Topology controls, `docs/enterprise_adoption_and_rollout_guide.md`, and live Docker E2E Test #6 (`6` agents across Retail + SQL-DDL SRE + Zero-Ontology Cold-Start HR/Compliance + Hostile Rival Tenant).
     1. **Dual-Layer Decontextualized Atomic-Fact Distiller & Clustered Parent-Segment Hydration (`harmonic.py`, `service.py`, `governance.py`, `server/api.py`, `adk_integration.py`)**:
        - Added `HarmonicAtomicFactDistiller` (`DistilledAtomicFact`, `ATOMIC_FACT_DISTILL_PROMPT_TEMPLATE`, deterministic stdlib weekday/ISO timestamp enrichment `_enrich_reference_timestamp`), `extract_atomic_facts=True`, and `collapse_covered_children=True` on `hydrate_parent_segments`.
     2. **Two-Tier Held-Out Production PostgreSQL RLS LoCoMo Benchmarks + Independent `qwen2.5:14b` Judge + 50-Item Human Audits (`benchmarks/locomo_ablation.py`, `docs/benchmarks_locomo.md`)**:
        - **Tier B — LLM-Distilled Dual-Layer Mode (`conversations 2..5`, `n = 652` unseen paired questions, live PostgreSQL RLS `platform_app_user`, `qwen3:8b` distiller, fair CoT across all arms, `top-K = 15`, independent `qwen2.5:14b` judge)**:
          - `flat_rag`: `66.56%` · Token F1 `0.4371` · Verbatim Evidence Recall@15 `0.7106` · `1,043` tokens · `73.6 ms`
          - `harmonic_rrf`: `70.40%` (`+3.83 pp`, 95W/70L, $p = 0.0614$) · **Token F1 `0.4488`** · **`1,010` tokens (`-3.2%`)** · `241.9 ms`
          - `iterative_policy`: **`72.55%` (`+5.98 pp`**, 100W/61L, exact McNemar **$p = 0.002635$**; Multi-Hop **`+10.85 pp`** [$p = 0.0243$], Open-Domain **`+10.00 pp`**, Temporal **`+6.84 pp`**, Single-Hop **`+3.55 pp`**) · **Verbatim Evidence Recall@K `0.8436` (`+13.30 pp`**, 94W/22L, $p < 10^{-11}$; `91.94%` Single-Hop, `91.24%` Temporal) · `3,759` tokens · `749.1 ms`
          - 50-question human audit ([`audit_sample.md`](benchmarks/results/locomo_heldout_c2_c5_pg_llm_dual/audit_sample.md)): **`141 / 150` (`94.0%`)** exact agreement with `qwen2.5:14b`, zero directional bias.
        - **Tier A — Zero-LLM Fast-Path Mode (`conversations 2..9`, `n = 1,307` unseen paired questions, `0` LLM calls at ingest/retrieval)**: `iterative_policy` `63.96%` vs. `58.68%` `flat_rag` (`+5.28 pp`, 146W/77L, $p = 4 \times 10^{-6}$, Token F1 `0.4582`, Evidence Recall `0.7224`, 50-item audit `139 / 150` [`92.7%`]).
     3. **Atomic Write Consistency, Single-Fetch Batch Reconciliation & Slim Base Install**:
        - `commit_ingestion_batch` single-tx ACID writes, `21.8×` fewer reconciliation SQL reads (`1.26 ms`/turn), >28-char PostgreSQL `NAMEDATALEN` partition fix, and `pydantic`+`httpx`-only base install with modular extras.
3. **Recent Changes**:
   - `adk-memory-platform/src/agentic_memory_sdk/{harmonic.py,service.py,governance.py,cli.py,adk_integration.py,__init__.py,server/api.py,server/main.py,server/mcp_server.py,adapters/in_memory.py,adapters/postgres_pgvector.py,sql/001_postgres_rls_and_partitions.sql}`
   - `adk-memory-platform/docs/sql/001_postgres_rls_and_partitions.sql`
   - `adk-memory-platform/pyproject.toml` & `adk-memory-platform/.github/workflows/{ci.yml,release.yml}`
   - `adk-memory-platform/tests/{test_composite_memory_platform.py,test_a2a_docker_e2e.py}`
   - `adk-memory-platform/benchmarks/locomo_ablation.py` & `adk-memory-platform/benchmarks/results/{locomo_heldout_c2_c5_pg_llm_dual,locomo_heldout_c2_c9_pg_indep_judge,locomo_heldout_c2_c9_mem_ret,locomo_heldout_c2_c9_pg_ret}/`
   - `adk-memory-platform/{README.md,CHANGELOG.md,docs/README.md,docs/benchmarks_locomo.md,docs/api_and_mcp_reference.md,docs/architecture_and_ontology_guide.md,docs/local_setup_and_testing.md}`
4. **Next Steps / Blockers**:
   - Optional future evaluation: unmodified LongMemEval (500 long multi-session histories).
