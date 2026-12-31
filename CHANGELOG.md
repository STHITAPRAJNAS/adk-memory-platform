# Changelog

All notable changes to `agentic-composite-memory` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-31

### Added
- **Petrov (2006) Bounded-$O(1)$ Hybrid ACT-R Base-Level Activation, Read/Write Rehearsal & Auto-Dreaming Core Memory Promotion (`act_r.py`, `sql/migrations/005_act_r_activation_and_promotion.sql`)**:
  - Added `ActRActivationEngine` and `ActRActivationResult` implementing John Anderson's ACT-R Base-Level Learning equation paired with Petrov's (2006) constant-space 16-timestamp hybrid power-law integral ($S_{\text{recent}} + S_{\text{older}}$), deterministic Layer-0 intrinsic cognitive importance weighting ($\beta \cdot (I_i - 0.5)$), and Boltzmann logistic retrieval probability $P_{\text{recall}}(B_i)$.
  - Added atomic read-recall and duplicate-write (`NOOP` / SHA-256 pre-dedup) rehearsal tracking (`record_episode_access`) across `PostgresPgVectorAdapter` (deterministic `ORDER BY episode_id ASC FOR UPDATE` row locking + 16-entry sorted ring buffer + monotonic `GREATEST(last_accessed_at)` under `platform_app_user` `NOBYPASSRLS`), `RedisEpisodicAndSeedAdapter` (`WATCH` + `MULTI/EXEC` OCC preserving empty JSON lists), `OpenSearchSeedAdapter` (`if_seq_no` / `if_primary_term` OCC), and `InMemoryUnifiedAdapter`, plus numbered PostgreSQL Migration `005` (`access_count`, `last_accessed_at`, `importance_score`, `archived_at`, and partitioned partial index `idx_episodic_act_r_lifecycle`).
  - Added `decay_mode` (`"auto"`, `"act_r"`, `"exponential"`, `"none"`) and `record_rehearsal` across `CompositeMemoryService.search_memory` / `search_memory_with_trace` / `hydrate_session_prompt`, FastAPI `POST /v1/memory/search` & `POST /v1/memory/prompt`, MCP `recall_context` & `hydrate_agent_prompt`, `RemoteCompositeMemoryService`, and `LangGraphCompositeMemoryStore`, plus live ACT-R telemetry on `list_user_memories` / `GET /v1/memory/items`.
  - Upgraded `run_auto_dream_cycle` (`AutoDreamConfig`, `AutoDreamReport`) with pre-compaction **ACT-R Core Memory Auto-Promotion** (`PROMOTE_ACT_R` — pinning repeatedly recalled high-activation memories, clearing `expires_at` so promoted core facts survive TTL sweeps, appending distilled facts into PostgreSQL `FOR UPDATE`-locked Tier-3 `WorkingMemoryBlock(label="promoted_core_memories")`, and promoting concepts into strictly user-isolated `user:{tenant_id}:{user_id}` Tier-2 `SemanticStoreAdapter` namespaces) and opt-in **ACT-R Cold Archival** (`ARCHIVE_ACT_R` — soft-archiving aged low-activation unpinned memories while guaranteeing immunity for `p:PolicyGuardrail`, `p:EpisodicLesson`, `p:UserPreference`, pending Sleep-Time episodes, and pinned episodes).
- **PostgreSQL Maintenance-Sweep RLS Migration `006` (`sql/migrations/006_graph_seed_maintenance_rls.sql`)**:
  - Extends `graph_seed_read_policy` and `graph_seed_update_policy` on `graph_seed_index` to allow `app.maintenance_sweep = 'true'` strictly within `app.tenant_id` so Auto-Dreaming Layer-3 entity dossier synthesis (`update_seed_dossier`) executes cleanly under non-superuser `platform_app_user` (`NOBYPASSRLS`).
- **REST, MCP, ADK & LangGraph Parity Enhancements**:
  - Exposed `hydrate_session_window` and `chronological_order` across `SearchMemoryRequest`, `POST /v1/memory/search`, MCP `recall_context`, and `RemoteCompositeMemoryService`, plus `consolidate_concepts` and `extraction_profile` on `RemoteCompositeMemoryService.add_events_to_memory` / `enqueue_events_to_memory` and proper URL query-parameter encoding (`urlencode` / `quote`).
  - Wired `LangGraphCompositeMemoryStore.aput` overwrites and `adelete` / `PutOp(value=None)` to mutate/delete the backing episode in `CompositeMemoryService`.

### Fixed
- **State-Drift Sync on Manual Memory Edits & Multi-Adapter CRUD Parity (`service_sessions.py`, `service.py`, `redis_unified.py`, `opensearch_seed.py`)**:
  - Fixed `edit_user_memory` leaving stale `metadata["content_sha256"]`, `primary_abstraction`, `cue_anchors`, and `harmonic_cue_anchors` links after manual edits (which previously caused re-stating the pre-edit sentence to hit `content_hash_dedup_hits` and falsely increment ACT-R `access_count` on the edited episode). Edits now run through `self._scrub_text`, recompute `content_sha256` via a shared ingest/edit normalization helper, re-distill abstractions/cues/cognitive markers/importance, unlink old cues and re-index new cues, and enforce strict `(tenant_id, app_name, user_id)` ownership across `InMemory`, `PostgreSQL`, `Redis` (new `update_user_episode` / `delete_user_episode` with `WATCH` + `MULTI/EXEC` OCC), and `OpenSearch` (`if_seq_no` OCC).
  - Updated SHA-256 pre-dedup and `MemoryReconciliationEngine.reconcile_episode` to ignore TTL-expired and archived episodes and to evict intra-batch superseded episode hashes from `hash_to_episode_id`.
- **PostgreSQL Unified Graph Non-Functional Edge Persistence, Non-Superuser RLS Governance & Scoped Revisions (`postgres_unified.py`, `service_governance.py`, `service_sessions.py`)**:
  - Fixed an indentation defect in `PostgresGraphAdapter.upsert_vertices_and_bitemporal_edges` that previously skipped non-functional (`is_functional=False`) edges, and scoped `PostgresPlaybookAdapter.upsert_playbook` `trigger_intent` deduplication by `namespace`.
  - Added transaction-local `set_config('app.tenant_id', ...)` across PostgreSQL `list_registered_apps`, `inspect_app_ontology_overflow`, `query_graph_facts`, `invalidate_graph_fact`, and `list_playbooks` under `FORCE ROW LEVEL SECURITY`, added `RedisGraphAdapter` & `PostgresGraphAdapter` parity for overflow evolution/pruning/dossier synthesis/invalidation, and enforced `principal.allowed_users` + `principal.allowed_apps` in `async_get_memory_revisions` / `get_memory_revisions`.
  - Added `ctx.user_private_namespace` (`user:{tenant}:{user}`) to `OpenSearchSeedAdapter.commit_episodes_and_outbox` `allowed_write_ns` and aligned `restrict_to_app` (`principal.allowed_apps`) + `user:` vertex/outbox cleanup across `purge_user_lineage` on all 4 storage adapters.
- **Deterministic Semantic Cache Watermarks, Guardrail Relevance Pinning, Maintenance Cleanup & LangGraph Isolation**:
  - Fixed `_extract_guard_identifiers` in `semantic_cache.py` unpacking `(num_tokens, env_tokens)` deterministically instead of stringifying Python `set` objects, added tenant/app-level watermarks so `user_id="*"` and multi-pod L1 entries invalidate on `ingest_document`, playbook, ontology, and maintenance mutations, and fixed `HarmonicRelevanceFilter` preserving `p:PolicyGuardrail` (`cognitive_types`) compliance memories.
  - Updated `ConceptAbstractionConsolidator.find_cross_session_concept_match` to exclude `ARCHIVED_ACT_R` / expired facts and break ties by newest `created_at` regardless of store `ASC`/`DESC` ordering, updated `run_memory_maintenance` to enforce tenant/app scope, exclude expired/superseded/parent/atomic episodes from compaction, and unlink `harmonic_cue_anchors` on deletion, and added `user_id` isolation to `create_langgraph_model_hooks`, write-delta preservation on `CompositeLangGraphCheckpointer` CAS retries, and `_qualify_app_name` on `CompositeAdkSessionService.flush_session_to_memory`.

## [1.0.0] - 2026-12-29

### Added
- **Pluggable Enterprise `PlatformAdapterRegistry` (`ADAPTER_REGISTRY`, `adapter_registry.py`, `ports.py`)**:
  - Formalized `@runtime_checkable` Hexagonal `Protocol` contracts across **10 adapter kinds** (`registry`, `episodic`, `semantic`, `graph`, `playbook`, `session`, `embedding`, `extractor`, `auth_verifier`, `request_authenticator`, `db_iam_auth`, and `dlp`) with runtime protocol validation and zero-code `importlib.metadata.entry_points(group="agentic_composite_memory.adapters")` third-party plugin auto-discovery.
  - Added `DomainCatalogStoreAdapter` (durable multi-pod `DomainPackSpec` & `OntologyAuditLogEntry` persistence), `MaintenanceCapableEpisodicAdapter` (Sleep-Time & TTL sweeps on Redis/OpenSearch/custom backends), `TokenVerifierAdapter`, `RequestAuthenticatorAdapter`, and `DlpScrubberAdapter`.
- **Enterprise OIDC / JWKS Asymmetric Federation (`RS256`/`RS384`/`RS512`/`ES256`), `jti` Revocation & Pre-Hashed API Keys (`security.py`)**:
  - Added `JwksOidcTokenVerifier` supporting OpenID Connect discovery (`/.well-known/openid-configuration`), cached JWKS keysets, zero-downtime `kid`-miss rotation with a 30-second anti-DoS refresh cooldown, `https://` issuer enforcement, configurable `tenant_id` & `roles` claim mapping, and local + Redis-shared `jti` token revocation (`revoke_jti` / `async_revoke_jti`).
  - Added `hash_api_key(...)` (`sha256:<hex>` constant-time `hmac.compare_digest` verification) for `MEMORY_API_KEYS_JSON` so raw API keys never need to sit in plaintext config.
- **PostgreSQL 12-Table Fail-Closed RLS, Durable Multi-Pod Ontology Catalog & Fenced Outbox Lease Migration `004` (`sql/migrations/004_control_plane_outbox_unified_rls_and_domain_packs.sql`)**:
  - Enforced `ENABLE` + `FORCE ROW LEVEL SECURITY` across all **12** data-plane, control-plane, outbox, and unified tables (`platform_app_registry`, `platform_domain_packs`, `platform_ontology_audit_log`, `graph_transactional_outbox`, `platform_playbooks`, `platform_graph_vertices`, `platform_graph_edges`, `platform_reasoning_traces`, `episodic_memories`, `graph_seed_index`, `memory_revisions`, `working_memory_blocks`), splitting `FOR SELECT` shared-catalog policies from strict `FOR INSERT`/`FOR UPDATE`/`FOR DELETE` policies and revoking `UPDATE, DELETE, TRUNCATE` on immutable `platform_ontology_audit_log` from `platform_app_user`.
  - Upgraded `graph_transactional_outbox` (and `OpenSearchSeedAdapter` outbox) with multi-pod `PROCESSING` leases (`locked_until`, `locked_by` worker-ID fencing), exponential retry backoff (`next_retry_at`), read-only `GET /v1/outbox/status` previews, and Dead-Letter Queue replay (`POST /v1/outbox/replay-dlq`).
  - Added partition-count DoS guardrails (`app.max_tenant_partitions`, clamped `<= 10,000`) to `provision_tenant_memory_partitions(TEXT)`.
- **Remote HTTP Optimistic Session CAS (`409 Conflict` -> `StaleSessionRevisionError`), Durable Multi-Pod ADK Cursor & Additive Retrieval Presets**:
  - Added `expected_revision` Compare-And-Swap enforcement across `PUT /v1/sessions/{session_id:path}/checkpoint`, `RemoteCompositeMemoryService.upsert_session_checkpoint`, and `CompositeLangGraphCheckpointer`, plus URL-safe encoding for slash/query-bearing `session_id` / `thread_id` values and durable cross-pod `CompositeMemoryAdkPlugin` ingestion cursors.
  - Added additive `preset` modes (`fast`, `balanced`, `deep_multihop`) across `search_memory`, `POST /v1/memory/search`, and MCP `recall_context` while preserving 100% of explicit retrieval knobs.
- **Enterprise DLP Scrubbing, Cascading GDPR Tombstones, OpenTelemetry Spans & Production Container/Kubernetes Artifacts**:
  - Expanded `PIIScrubber` (`scrub_value` across `custom_metadata`, reasoning traces, working blocks, session state, and `JsonStructuredLogFormatter` logs) with Luhn-validated payment card redaction (preserving non-Luhn 16-digit order/SKU IDs), PEM private keys, AWS/GitHub/Slack/Bearer tokens, and custom `MEMORY_DLP_PROVIDER` plugins.
  - Completed cascading GDPR `purge_user_lineage` across episodes, orphan cue anchors, outbox mutations, sessions, background tasks, working blocks, semantic cache, and PII-bearing revisions (replacing purged user revisions with a single HMAC-SHA256 salted PII-free `GDPR_PURGE` compliance tombstone), plus OpenSearch `search_after` pagination beyond 10,000 documents.
  - Added OpenTelemetry spans (`MemoryObservability.observe_span`), cumulative Prometheus `_histogram_bucket` metrics, W3C `traceparent` / `X-Request-ID` correlation, Starlette LIFO-ordered CORS + `413` payload-size + security-header middleware, zero-inline-JS XSS-hardened `/ui` (`Content-Security-Policy: script-src-attr 'none'`), multi-stage non-root `Dockerfile` (`UID 10001`, `--read-only` compatible), and Kubernetes manifests (`deploy/kubernetes/*`).

### Fixed
- **Live Cloud IAM/STS Token Rotation, Redis TLS 1.3 Enum Handling & PgBouncer-Safe Auto-Dream Locking**:
  - Added live `CloudAuthProvider` credential rotation with graceful 5-second background connection draining across `OpenSearchSeedAdapter`, `Neo4jGraphAdapter`, `RedisPlaybookAndWorkingAdapter`, and `RedisSessionStoreAdapter`, fixed `EnterpriseTlsConfig(min_tls_version=ssl.TLSVersion.TLSv1_3)` enum handling on Redis TLS connections, and preferred atomic Redis Lua `SET NX PX` + lease-renewal + compare-and-delete locking for Auto-Dreaming so runtime pods are 100% compatible with transaction-mode PgBouncer.
- **Direct In-Handler RBAC Across All 27 MCP Tools & `ADK_MCP_TOOL_PROFILE` `/v1/mcp/tools` Discovery Parity**:
  - Added `_enforce_mcp_tool_rbac(...)` inside all 27 `MemoryMcpServerTools` methods (protecting `/mcp/sse`, `/mcp/http`, `/v1/mcp/call`, and in-process callers alike) and aligned `GET /v1/mcp/tools` with `ADK_MCP_TOOL_PROFILE` (`full`, `data_plane`, `compact`).

## [0.9.0] - 2026-12-27

### Added
- **Deep Kubernetes Readiness Probe (`GET /readyz`, `CompositeMemoryService.check_readiness`, `RemoteCompositeMemoryService.check_readiness`)**:
  - Actively probes live connectivity concurrently across every configured storage adapter (`PostgreSQL SELECT 1`, `Neo4j RETURN 1`, `Amazon Neptune openCypher`, `OpenSearch ping`, `Redis PING`) with bounded per-adapter timeouts, sanitized public error states (`backend_unavailable` / `timeout`), and latency (`ms`) reporting, returning HTTP `200` when ready and HTTP `503 Service Unavailable` when any backing store is degraded.
- **Configurable MCP Streamable HTTP & SSE DNS-Rebinding & Host/Origin Protection (`server/api.py`)**:
  - Added `mcp_enable_dns_rebinding_protection`, `mcp_allowed_hosts`, and `mcp_allowed_origins` on `create_memory_platform_app` (driven by `MCP_ENABLE_DNS_REBINDING_PROTECTION`, `MCP_ALLOWED_HOSTS`, and `MCP_ALLOWED_ORIGINS`) wired consistently across both `/mcp/http` and `/mcp/sse`.
- **Expanded Prometheus Latency Percentiles (`_count`, `_avg_ms`, `_p50_ms`, `_p95_ms`, `_max_ms`) & Atomic Lua Rate-Limiter Telemetry (`security.py`)**:
  - Upgraded `MemoryObservability.to_prometheus_text()` with strict metric-name sanitization and `count`/`avg`/`p50`/`p95`/`max` gauges per operation, and upgraded `ApiRateLimiter` to atomic Redis Lua `EVAL` (`INCR` + `EXPIRE`), collision-free principal keys, `rate_limiter_redis_fallback` telemetry, `MEMORY_RATE_LIMIT_FAIL_CLOSED`, and validated `MEMORY_API_RATE_LIMIT_RPM`.
- **PostgreSQL Security Hardening Migration `003` (`sql/migrations/003_security_hardening_and_rls_fixes.sql`)**:
  - Hardens `provision_tenant_memory_partitions(TEXT)` (`SECURITY DEFINER SET search_path = public, pg_temp` + case-sensitive tenant partition suffixes), enforces `user_id` isolation in `episodic_isolation_policy` `WITH CHECK`, serializes `run_migrations` via `pg_advisory_lock`, fixes case-insensitive `VECTOR(1536)` dimension substitution, and revokes `platform_app_user` write privileges on `platform_schema_migrations`.
- **Canonical Benchmark Results Index (`benchmarks/results/README.md`)**:
  - Added an explicit directory index distinguishing canonical published frozen-hash benchmark runs from historical exploratory ablation directories.

### Changed
- **Single-Source-of-Truth SQL Migrations (`src/agentic_memory_sdk/sql/migrations/`)**:
  - Consolidated all duplicate `.sql` schema copies into `src/agentic_memory_sdk/sql/migrations/` (mounted directly by `docker-compose.yml` and enforced by a repository invariant test) and added [`docs/sql/README.md`](https://github.com/sthitaprajnas/adk-memory-platform/blob/main/docs/sql/README.md).
- **Clear Optional `[rl]` Dependency `ImportError` Proxies (`__init__.py`, `service.py`)**:
  - Replaced `GRPO* = None` fallbacks when `torch` is absent with metaclass-backed `ImportError` stubs (covering instantiation, classmethods, and `retrieval_strategy="grpo_policy"`) instructing callers to install `agentic-composite-memory[rl]`.

### Fixed
- **Eliminated Non-Privilege Exception Masking in PostgreSQL Table Checks (`postgres_pgvector.py`, `background_tasks.py`, `service_sessions.py`)**:
  - Replaced broad `except Exception: pass` around DDL checks with zero-DDL `SELECT to_regclass(...) IS NOT NULL` checks (0 failed DDL queries on migrated `platform_app_user` pods) and strict `SQLSTATE 42501/25006` (`is_pg_privilege_or_readonly_error`) detection that raises a clear `RuntimeError` pointing to `adk-memory migrate-db` when unmigrated while letting real connection, auth, and SQL errors propagate immediately.
- **Lazy Redis Resolution in `ApiRateLimiter` & Observable Graph Degradation in `check_answerable` (`server/api.py`, `service_governance.py`)**:
  - Fixed `create_memory_platform_app` reading lazy `_redis = None` at startup by wiring `redis_client_getter` (`await _get_redis()`) into `ApiRateLimiter`, and updated `check_answerable` to log warnings, record `circuit_breaker.record_failure()`, increment `graph_degraded_fallback`, and return `"graph_degraded": True` when graph traversal fails.

## [0.8.1] - 2026-12-27

### Added
- **Versioned, SHA-256 Checksum-Verified PostgreSQL Schema Migrations (`sql/migrations/`, `PostgresPgVectorAdapter.run_migrations`, `adk-memory migrate-db --status`)**:
  - Replaced single-file DDL replay with numbered, per-version transactional SQL migrations (`001_baseline_rls_and_partitions.sql`, `002_sessions_and_background_tasks_rls.sql`) tracked in `platform_schema_migrations` (`version`, `filename`, `checksum_sha256`, `applied_at`).
  - Fails loudly with `RuntimeError` if a previously applied migration file is modified on disk (checksum mismatch), skips verified already-applied versions in $O(1)$ without re-executing DDL, and adds `adk-memory migrate-db --status` (`get_migration_status`) for CI/CD pre-deploy inspection.
- **PEP 561 Static Typing (`py.typed`) & Enforced `mypy` Gate Across SDK, CI & Release**:
  - Added PEP 561 `py.typed` markers to both `agentic_memory_sdk` and `agentic_composite_memory`, `_ServiceMixinHost` `TYPE_CHECKING` structural contract for service mixins, `[tool.mypy]` configuration in `pyproject.toml`, and `mypy src/agentic_memory_sdk src/agentic_composite_memory` gates in `.github/workflows/ci.yml` and `.github/workflows/release.yml`.
- **Multi-Tenant `default_tenant_id` on `CompositeAdkSessionService` for ADK 2.x `google.adk.apps.App` Compatibility (`adk_integration.py`)**:
  - Added `default_tenant_id: str | None = None` (`_qualify_app_name`) so ADK 2.x `App(name="...", root_agent=..., plugins=[...])` (which forbids `:` in `App.name`) maps cleanly to tenant-scoped `"tenant:app"` session keys with `0` deprecation warnings.

### Changed
- **Decomposed `harmonic.py` (`3,543 -> 1,614` lines) & Split 6,957-Line Test Monolith into Focused Domain Suites**:
  - Extracted `harmonic_distiller.py` (`AtomicFactCueDistiller`, `ConceptAbstractionConsolidator`), `harmonic_pipeline.py` (`QueryDecompositionPlanner`, `TopicalConversationSegmenter`, `CognitiveConflictReconciler`, `IterativePolicyRetriever`, `CandidateRelevanceFilter`), and `harmonic_documents.py` (`HierarchicalDocumentIngestor`) with 100% backwards-compatible re-exports from `harmonic.py`.
  - Split `tests/test_composite_memory_platform.py` into 4 domain test modules (`test_ontology_graph_and_governance.py`, `test_server_mcp_and_security.py`, `test_harmonic_retrieval_and_grpo.py`, `test_sessions_adapters_and_dreaming.py`).
- **Product Positioning & Benchmark Power Disclosures (`README.md`, `docs/benchmarks_competitors.md`)**:
  - Added a "Core Center of Gravity" overview to `README.md` and explicit sample-size / statistical-power / local-model scope disclosures to `docs/benchmarks_competitors.md`.

### Fixed
- **Missing `PostgresPgVectorAdapter._ensure_tenant_partitions` & `AwsIamDatabaseAuthProvider` Default Arguments (`postgres_pgvector.py`, `auth.py`)**:
  - Added `_ensure_tenant_partitions` on `PostgresPgVectorAdapter` (invoked by `PostgresSemanticAdapter.upsert_seed_vertices`) and sensible defaults for `host`, `port`, and `username` on `AwsIamDatabaseAuthProvider` when instantiated for OpenSearch/Neptune SigV4 signing in `server/main.py`, plus narrowed overly broad `except Exception:` blocks across adapters and server routes.

## [0.8.0] - 2026-12-27

### Added
- **Corpus-Adaptive Parent-Segment Hydration (`max_hydration_tokens="auto"`, `HarmonicFrontierExpander.resolve_adaptive_hydration_tokens`)**:
  - Automatically computes the parent-hydration token budget from the empirical median token length of candidate parent segments (`clamp(round(3.5 * median_parent_tokens), 900, 2800)`), scaling down to `~900` tokens on short conversational chat segments (suppressing distractor dates and false-premise noise) and scaling up to `~2,800` tokens on multi-paragraph essays, documents, and runbooks (preventing oversized-parent starvation)—with zero manual per-workload tuning.
  - Threaded `max_hydration_tokens="auto"` across `CompositeMemoryService.search_memory` / `search_memory_with_trace`, `IterativePolicyRetriever.retrieve`, FastAPI `POST /v1/memory/search` (`SearchMemoryRequest`), `RemoteCompositeMemoryService`, `CompositeMemoryAdkPlugin`, and MCP `recall_context`, with resolved `(auto_budget=..., median_parent=...)` telemetry recorded in `HYDRATE_PARENTS` trace steps.
- **Compositional Chain-Depth Guard on Neural GRPO `STOP` Override (`IterativePolicyRetriever._CHAIN_OPERATOR_RE`)**:
  - Preserves `GRPORetrievalController` learned early `STOP` decisions on 1-clause dialogue/temporal/abstention queries (`chain_ops < 2`), while overriding `STOP` with zero-LLM chronological bridge `RE_QUERY` on genuine $\ge 2$-clause compositional chains (`A -> B -> C`).
- **Protocol-Realistic Local Amazon Neptune `/opencypher` + Cryptographic AWS SigV4 Wire Test & Starter Quickstarts (`tests/test_composite_memory_platform.py`, `examples/`)**:
  - Added an in-process localhost HTTP server speaking Amazon Neptune's `POST /opencypher` JSON wire protocol and cryptographically verifying `AWS4-HMAC-SHA256` request signatures (`403 AccessDeniedException` on bad credentials), testing real `boto3` `neptunedata` -> `NeptuneOpenCypherAdapter` + `AwsIamDatabaseAuthProvider` across bi-temporal functional invalidation, `as_of_iso` time travel, 2-hop expansion, reasoning traces, and GDPR purge (**`48/48` total tests**: `39` standalone unit/wire/stat + `9` live 4-container Docker + GPU Ollama E2E).
  - Added 60-second zero-infra starter examples (`examples/01_minimal_quickstart.py`, `examples/02_adk_and_langgraph_v07.py`, `examples/README.md`).
- **Unified Zero-Tuning `--max-hydration-tokens auto` 4-Suite Frozen-Hash Benchmarks (`benchmarks/results/competitor_shootout_v080_auto/`, `benchmarks/results/fama_auto_v080/`)**:
  - Under a single unified `--max-hydration-tokens auto` configuration (`top-K = 15`, `max_chars = 12,800`), `acm_grpo_dual` simultaneously achieves **`87.00%` (`#1`, `70.00%` `#1` Multi-Hop, `92.73%` `#1` FAMA, $p = 0.0352$ vs. `microsoft/Memora` at `16.9×` faster retrieval `447.2 ms` vs. `7,546.8 ms`)** on `MemoryAgentBench` `Conflict_Resolution`, **`85.71%` (`#1`, `192.2 ms` = `5.16×` faster than `microsoft/Memora`, `0` losses)** on `LongMemEval`, **`72.02%` (`#1` Single-Hop `86.05%`, `-38.4%` fewer prompt tokens `1,711.9` vs. fixed `2,800`, `18.3×` faster than `microsoft/Memora`)** on `LoCoMo` Cat 1–5, and **`6/6`** on the Enterprise Production Scorecard.

### Changed
- **Modular Internal Domain Decomposition (`service*.py`, `server/schemas.py`)**:
  - Decomposed the 6,546-line `service.py` monolith into focused domain modules (`_adk_types.py`, `service.py` [2,357 lines], `service_maintenance.py`, `service_governance.py`, `service_sessions.py`) and extracted 55+ FastAPI Pydantic schemas + `OPENAPI_TAGS` from `server/api.py` into `server/schemas.py` with **100% backwards-compatible public and internal imports**.

## [0.7.1] - 2026-12-26

### Added
- **Zero-LLM Chronological 2–3 Hop Bridge Entity Resolver (`IterativePolicyRetriever._extract_bridge_requery`, `harmonic.py`)**:
  - Added deterministic multi-hop bridge `RE_QUERY` resolution across 2- and 3-hop relational chains (`A -> B -> C`) where intermediate bridge entities are unnamed in the user query and may be overwritten over time. Inspects the latest chronologically dated anchor episode (`session_date`, `session_idx`, `session_turn_index`), computes uncovered query predicates (`q_tokens - anchor_ep_tokens`), and executes secondary `RE_QUERY` hops anchored on the discovered entity with `0` query-time LLM calls.
- **Bounded Essay Segmentation & Starvation-Safe Parent-Segment Hydration (`TopicalConversationSegmenter`, `HarmonicFrontierExpander`, `harmonic.py`)**:
  - Added `max_segment_chars: int = 3200` to `TopicalConversationSegmenter.segment_turns` (enforced once `min_turns_per_segment` is satisfied) so long multi-paragraph essay turns split cleanly into ~700-token segments.
  - Added `_window_oversized_parent_text` empty-parent starvation protection to `HarmonicFrontierExpander.hydrate_parent_segments` so queries whose top parent segment exceeds `max_hydration_tokens` hydrate a query-focused passage window instead of returning `0` parents while keeping covered child turns un-collapsed.
- **4-Suite 7-System Frozen-Hash Open-Source Competitor & Forgetting-Aware (`FAMA`) Benchmarks (`benchmarks/competitor_shootout.py`, `benchmarks/conflict_resolution_fama.py`, `docs/benchmarks_competitors.md`)**:
  - Benchmarked `agentic-composite-memory` head-to-head against `microsoft/Memora@dec3f8f2444e` (`PromptedPolicyRetriever` + ChromaDB + BM25 RRF), `graphiti-core==1.0.1` (Zep Neo4j 5), `mem0ai==2.2.1` (PostgreSQL `pgvector`), `langmem==0.0.30` (LangGraph `BaseStore` + `trustcall`), and `flat_rag` under identical Docker DBs, `nomic-embed-text`, `qwen3:8b` (`think=false`), and independent `qwen2.5:14b` judge:
    1. **Held-Out `LoCoMo` Categories 1–5 (`n = 193`, incl. Adversarial Abstention)**: `acm_grpo_dual` ranks **`#1` at `74.09%`** (`900`-token conversational budget: `+4.14 pp` over `microsoft/Memora` `69.95%` with `0` vs. `2.18` query LLM calls and `7.05×` fewer ingest LLM calls; `+10.88 pp` over Zep Graphiti `63.21%` [$p = 0.0139$]; `+8.29 pp` over `flat_rag` `65.80%` [$p = 0.0402$]; `+25.90 pp` over Mem0; `+49.22 pp` over LangMem), while `acm_zero_llm` reaches **`72.54%` (`#1` Token F1 `0.5275`, `#1` Single-Hop `84.88%`)** in `7.5 s` (`0` LLM calls) at generous `top-K = 15`.
    2. **Unmodified `MemoryAgentBench` `Conflict_Resolution` & `FAMA` (`n = 100`, `455` counterfactual updates across `19` sessions)**: `acm_grpo_dual` ranks **`#1` at `87.00%` Judge Acc. / `87.00%` Official Substring EM / `0.8683` Token F1 / `92.73%` `#1` Overwritten `FAMA` (`5.45%` `#1` lowest stale leakage) / `70.00%` `#1` Multi-Hop Conflict / `100%` Retention Control**—statistically significantly ($p < 0.05$) beating every competitor and `flat_rag` (`+9.00 pp` over `microsoft/Memora` `78.00%` [$p = 0.0490$], `+9.00 pp` over `flat_rag` [$p = 0.0225$], `+11.00 pp` over Mem0 `76.00%` [$p = 0.0074$], `+15.00 pp` over Graphiti `72.00%` [$p = 0.0015$], `+86.00 pp` over LangMem [$p < 10^{-16}$]) at `0` query LLM calls, `9.01×` faster retrieval, and `2.41×` fewer prompt tokens; `acm_zero_llm` ranks **`#2` overall (`81.00%` / `82.00%` EM)** in `4.4 s` (`0` LLM calls).
    3. **Unmodified `LongMemEval` All 7 Official Capabilities (`n = 21`)**: `acm_grpo_dual` ranks **`#1` at `85.71%` (`#1` Token F1 `0.3612`, `100%` on 5 of 7 buckets, `0` losses to Memora/Graphiti/Mem0/LangMem)**—beating `microsoft/Memora` (`76.19%`, `+9.52 pp`, `4.75×` fewer write LLM calls), `flat_rag` (`80.95%`), Graphiti (`47.62%`, $p = 0.0078$), Mem0 (`47.62%`, $p = 0.0078$), and LangMem (`33.33%`, $p = 0.0010$).
    4. **6-Axis Enterprise Production & Security Scorecard**: `agentic-composite-memory` passes **`6/6`** vs. `3/6` Graphiti and `2/6` each for `microsoft/Memora`, Mem0, and LangMem.

### Fixed
- **Bounded Ollama JSON Output Generation & Single-GPU Context Stability (`llm_extractors.py`, `service.py`)**:
  - Added `num_predict: int = 1024`, `num_ctx: int = 8192`, `seed: int = 42`, and model-family `think` guard to `build_ollama_json_llm_fn`, raised `_fetch_user_episodes_for_reconciliation` candidate window from `50` to `250`, and made `ADK_FACT_DISTILL_CONCURRENCY` configurable—eliminating unbounded JSON generation timeouts on long essay batches.

## [0.7.0] - 2026-12-25

### Added
- **PyTorch GRPO (`Group Relative Policy Optimization`) Neural Retrieval Policy & Trainer (`src/agentic_memory_sdk/grpo_policy.py`, `benchmarks/train_grpo_policy.py`, `[rl]` extra)**:
  - Implemented `GRPOPolicyNetwork(torch.nn.Module)` (Residual MLP + Multi-Head Candidate Self-Attention over `{STOP, RE_QUERY, EXPAND(f_1..f_M)}`), `GRPORetrievalController`, and `GRPOTrainer` (group-relative normalized advantages $\hat{A}_i = (R_i - \mu_G)/(\sigma_G + \epsilon)$, PPO-clipped importance ratios, and exact categorical $\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$).
  - Wired `RetrievalStrategy.GRPO_POLICY = "grpo_policy"` and `ADK_GRPO_CHECKPOINT_PATH` across `CompositeMemoryService`, `IterativePolicyRetriever`, `POST /v1/memory/search`, MCP `recall_context`, and `pip install "agentic-composite-memory[rl]"`.
- **Concept-Level Primary Abstraction Consolidation & Submodular Token-Budgeted Parent Hydration (`ConceptAbstractionConsolidator`, `consolidate_concepts=True`, `max_hydration_tokens`)**:
  - Added `ConceptAbstractionConsolidator` (`harmonic.py`, `"CONSOLIDATE_CONCEPT"` revision action) merging evolving intra-batch and cross-session `atomic_fact` episodes sharing the same lead entity and primary concept abstraction while preventing numbered sibling-ID collisions (`ORD-99201` vs. `ORD-99202`).
  - Upgraded `HarmonicFrontierExpander.hydrate_parent_segments` with submodular marginal-utility-per-token selection (`max_hydration_tokens`) across both newly dereferenced and already-retrieved `is_parent_segment` episodes.
- **Durable Multi-Pod Active Session Stores, 50-Pod Optimistic-CAS Concurrency & Native ADK/LangGraph Session Adapters (`SessionStoreAdapter`, `CompositeAdkSessionService`, `CompositeLangGraphCheckpointer`, `StaleSessionRevisionError`)**:
  - Added `PostgresSessionStoreAdapter` (`FORCE ROW LEVEL SECURITY` on `platform_agent_sessions` & `platform_user_session_state`, `SELECT ... FOR UPDATE`, and race-safe `ON CONFLICT DO UPDATE RETURNING revision`), `RedisSessionStoreAdapter` (native TTL + atomic byte-0 Lua `EVAL` CAS), and `InMemorySessionStoreAdapter`.
  - Built drop-in Google ADK `CompositeAdkSessionService(BaseSessionService)` (plus ADK 2.x `BaseMemoryService.delete_memory` & `MemoryEntry.id`) and JSON+base64 (zero-pickle) LangGraph `CompositeLangGraphCheckpointer(BaseCheckpointSaver)` with per-thread superstep serialization, rolling working-window compaction, cross-session `user:*` state, and CAS-claimed zero-duplicate session-to-4-tier consolidation — verified under **50-pod parallel writers** (`50/50` turns, `revision == 51`, exact `10` consolidations, `0` duplicates) across InMemory, live Docker Postgres RLS, and live Docker Redis.
- **Fact-Aware Semantic Cache, Sub-10ms Intent Router, Per-App `ExtractionProfile`, Single-Call 5-Layer Prompt Hydration & Compact MCP Search Mode (`semantic_cache.py`, `service.py`, `server/api.py`, `server/mcp_server.py`)**:
  - Added `FactAwareSemanticCache` & `SemanticIntentRouter` (`/v1/router/*`, `/v1/cache/*`) with bi-temporal entity & user-revision mutation watermarks (`116.0x` speedup on live Ollama `qwen3:8b`, `0` stale answers after fact invalidation, `0` sibling-ID false hits).
  - Added per-app `ExtractionProfile` (`full_ontology`, `discrete_facts`, `preferences_only`, `rolling_summary`, `custom_schema`), SHA-256 content-hash pre-dedup before embedder/LLM calls, structured `topics`/`entities`/`created_after`/`created_before` filters, tunable exponential recency decay, single-call `POST /v1/memory/prompt` (`hydrate_session_prompt` with explicit `truncated` flag), and `ADK_MCP_TOOL_PROFILE=compact` MCP Search Mode (`27 -> 4` tools, **`83.24%` MCP tool-schema token reduction** with inner-tool RBAC and tenant/app/user scope guards).
- **Held-Out LoCoMo Categories 1–5 (Including Adversarial Abstention) & Unmodified `LongMemEval-S` (~122K-Token Haystacks) Public Benchmarks (`benchmarks/longmemeval_ablation.py`, `docs/benchmarks_locomo.md`, `docs/benchmarks_longmemeval.md`)**:
  - Trained `benchmarks/models/grpo_locomo_c0_c1.pt` strictly on LoCoMo Conversations 0 & 1 (`233` queries). On unseen held-out LoCoMo Conversation 2 across Categories 1–5 (`n = 193`, live PostgreSQL RLS + `qwen3:8b` + independent `qwen2.5:14b` judge), `grpo_policy` reached **`72.54%`** (`+6.74 pp` over `flat_rag` `65.80%`, `+2.07 pp` over `iterative_policy` `70.47%`), **`#1` Evidence Recall@10 `0.7396`**, **`80.49%` Category 5 Adversarial Abstention (`+7.32 pp`)**, and **`-58.1%` prompt tokens** (`1,573.4` vs. `3,758.6`, `66.3%` learned early `STOP`).
  - Evaluated unmodified `LongMemEval-S` (`n = 63` stratified ~121,838-token / ~50-session histories across all 7 capability buckets on live PostgreSQL RLS with zero-shot `grpo_policy` transfer), documenting `96.5%–98.3%` context compression, `94.8%–96.5%` Session Recall@10, `+22.22 pp` `harmonic_rrf` temporal lift, `+14.29 pp` ($p = 0.0490$) tight-window `grpo_policy` lift over `iterative_policy`, and symmetric reporting of single-session ShareGPT essay raw-turn tradeoffs.
- **First-Class OpenSearch & Amazon Neptune Core Wiring & Readymade Stack Presets (`service.py`, `server/main.py`, `cli.py`, `opensearch_seed.py`, `neptune_cypher.py`)**:
  - Added readymade stack factories `CompositeMemoryService.from_postgres_neptune_stack(...)` (alias `from_aws_neptune_stack`) and `CompositeMemoryService.from_opensearch_neptune_stack(...)` (alias `from_aws_opensearch_neptune_stack`), defaulting to `PostgresPlaybookAdapter` when `redis_url` is omitted and switching to `RedisPlaybookAndWorkingAdapter` when `redis_url` is provided.
  - Wired `MEMORY_BACKEND=postgres_neptune|aws_neptune|opensearch_neptune|aws_opensearch_neptune`, CLI `--backend` choices on `serve-api` / `serve-mcp`, and per-port `ADK_SEED_BACKEND=opensearch` (`OPENSEARCH_HOSTS`, `OPENSEARCH_AWS_IAM_AUTH`, `OPENSEARCH_AWS_SERVICE`) + `ADK_GRAPH_BACKEND=neptune` (`NEPTUNE_ENDPOINT`, `NEPTUNE_ENDPOINTS_JSON`, `NEPTUNE_AWS_IAM_AUTH`) with fail-loud validation when required endpoints are missing.
  - Hardened `OpenSearchSeedAdapter` with `ensure_indices`, AWS SigV4 `AWSV4SignerAsyncAuth` integration, `commit_ingestion_batch`, `list_user_episodes` (enabling single-fetch batch cognitive reconciliation and Memory Inspector), `patch_episode_metadata`, `update_user_episode`, `delete_user_episode`, bulk-error propagation, and `_pg_lifecycle_store` delegation so mixed `Postgres Registry + OpenSearch Seed + Neptune Graph` deployments retain durable PostgreSQL `memory_revisions`, `working_memory_blocks`, and advisory locks.
  - Added string-or-dict endpoint normalization and orphaned user-vertex GDPR cleanup on `NeptuneOpenCypherAdapter`, backed by end-to-end adversarial unit test #28 (`34/34` total tests).
- **Enterprise Human-in-the-Loop Graph Governance API Surface, Clean OpenAPI 3.1 Spec & Multi-Domain Rollout Guide (`server/api.py`, `service.py`, `security.py`, `server/ui_console.py`, `adk_integration.py`, `docs/enterprise_adoption_and_rollout_guide.md`)**:
  - Added 8 new RBAC- and RLS-enforced management endpoints across InMemory, PostgreSQL, Neo4j, Amazon Neptune, OpenSearch, and Redis: `GET /v1/platform/topology`, `GET /v1/apps`, `GET /v1/ontology/overflow`, `GET /v1/graph/facts` (`as_of_iso` + `include_historical`), `POST /v1/graph/facts/invalidate` (closes `t_invalid` + logs `GRAPH_FACT_INVALIDATE` revision), `GET /v1/playbooks`, `DELETE /v1/playbooks/{playbook_id}` (logs `PLAYBOOK_DELETE` revision), and `GET /v1/outbox/status` (`PLATFORM_ADMIN` global `tenant_id="*"`).
  - Upgraded `/openapi.json`, `/docs`, and `/redoc` with 9 structured OpenAPI 3.1 tag groups, typed Pydantic response models, `BearerAuth` (JWT) + `ApiKeyAuth` (`X-API-Key`) `components.securitySchemes`, and matching Console UI (`/ui`) tabs (*Graph & Playbooks*, *Overflow Quarantine Queue*, *Storage Topology*) plus matching `RemoteCompositeMemoryService` client methods.
  - Hardened `graph_seed_write_policy` and `graph_seed_update_policy` in `001_postgres_rls_and_partitions.sql` so `platform_app_user` (`NOBYPASSRLS` + `FORCE ROW LEVEL SECURITY`) can insert and promote `Bucket-2` overflow (`app:{tenant}:{app}`) and cross-app `user:{tenant}:{user}` vertices.
  - Added [`docs/enterprise_adoption_and_rollout_guide.md`](docs/enterprise_adoption_and_rollout_guide.md) and live Docker E2E Test #6 (`test_live_docker_enterprise_multi_domain_connected_agents_human_governance_and_openapi`).
- **Independent Episodic / Semantic / Graph Adapter Ports, Native ADK & LangGraph Zero-Boilerplate Extraction, and 7-Stage Auto-Dreaming Background Task Engine (`ports.py`, `background_tasks.py`, `service.py`, `adk_integration.py`, `langgraph_integration.py`, `server/api.py`, `server/mcp_server.py`)**:
  - Split `EpisodicAndSeedStoreAdapter` into independent `@runtime_checkable` `EpisodicStoreAdapter` and `SemanticStoreAdapter` ports (preserving composite backwards compatibility), added `CompositeMemoryService.from_modular_adapters(...)`, `ADK_EPISODIC_BACKEND` + `ADK_SEMANTIC_BACKEND` + `ADK_GRAPH_BACKEND` env/CLI flags, and `PostgresEpisodicAdapter` / `PostgresSemanticAdapter` / `OpenSearchEpisodicAdapter` / `OpenSearchSemanticAdapter` / `RedisEpisodicAdapter` / `RedisSemanticAdapter` exports.
  - Added app-managed `BackgroundTaskManager` (bounded async worker pool, `AuthPrincipal` tenant context preservation, exponential-backoff retries, `POST /v1/tasks/{task_id}/retry` replay, durable RLS-protected `platform_background_tasks` table, event-woken outbox relay, and distributed Postgres/Redis-locked `AutoDreamConfig` scheduler with write-threshold wakeups) and 7-Stage `run_auto_dream_cycle` (including Stage-5 implicit `[AUTO_DREAM_SOP]` Playbook synthesis from recurring multi-step tool traces, Stage-6 overflow consensus recommendations/auto-evolution, and Stage-7 Layer-3 semantic entity dossiers).
  - Added native Google ADK `CompositeMemoryAdkPlugin` (`BasePlugin` + `create_adk_memory_callbacks`) and native LangGraph `create_langgraph_model_hooks` (`pre_model_hook` + `post_model_hook` for `create_react_agent`) + `LangGraphCompositeMemoryStore.abatch` write coalescing + `dream_node`, plus 5 new MCP tools (`23` total) and `memory://tasks/status`, verified across **`36/36` passing tests** (`29` unit/stat + `7` live Docker E2E).

## [0.6.0] - 2026-12-23

### Added
- **Dual-Layer Decontextualized Atomic-Fact Distiller & Clustered Parent-Segment Hydration (`HarmonicAtomicFactDistiller`, `extract_atomic_facts=True`, `collapse_covered_children=True`)**:
  - Added `HarmonicAtomicFactDistiller` (`DistilledAtomicFact`, `ATOMIC_FACT_DISTILL_PROMPT_TEMPLATE`) with deterministic stdlib weekday/ISO timestamp enrichment (`_enrich_reference_timestamp`) to distill multi-turn topical conversation segments into self-contained, pronoun-resolved, and calendar-anchored atomic factual memories bidirectionally linked (`parent_segment_episode_id`) to their parent segment and committed inside the same single-transaction ACID batch.
  - Wired `extract_atomic_facts: bool = False` and `fact_distiller_llm_fn` across `CompositeMemoryService`, `POST /v1/memory/events`, `RemoteCompositeMemoryService`, and `ADK_LLM_PROVIDER=ollama` (`server/main.py`).
  - Upgraded `HarmonicFrontierExpander.hydrate_parent_segments(..., collapse_covered_children=True)` and `HarmonicRelevanceFilter.sort_chronologically` (`[Parent Segment -> Raw Turn -> Atomic Fact]`) to collapse redundant covered child turns into deduplicated chronological parent segments.
- **Two-Tier Held-Out Production PostgreSQL RLS LoCoMo Benchmarks + Independent `qwen2.5:14b` Judge + 50-Item Human Audits (`benchmarks/locomo_ablation.py`, `docs/benchmarks_locomo.md`)**:
  - **Tier B — LLM-Distilled Dual-Layer Mode (`conversations 2..5`, `n = 652` unseen paired questions, live PostgreSQL RLS, `qwen3:8b` distiller, identical CoT answering across all arms, `top-K = 15`, independent `qwen2.5:14b` judge)**: `iterative_policy` achieved **`72.55%`** vs. **`66.56%`** `flat_rag` (**`+5.98 pp`**, 100W/61L, exact McNemar $p = 0.002635$; Multi-Hop **`+10.85 pp`** [$p = 0.0243$], Open-Domain **`+10.00 pp`**, Temporal **`+6.84 pp`**, Single-Hop **`+3.55 pp`**) and **`0.8436` (`84.36%`) strict verbatim Evidence Recall@K** (**`+13.30 pp`** over `0.7106`, 94W/22L, $p < 10^{-11}$; `91.94%` Single-Hop, `91.24%` Temporal), while single-pass `harmonic_rrf` reached **`70.40%`** (`+3.83 pp`, $p = 0.0614$, Token F1 **`0.4488`**) using `-3.2%` fewer tokens than `flat_rag`. Stratified 50-question human audit (`audit_sample.md`): **`141 / 150` (`94.0%`)** judge agreement.
  - **Tier A — Zero-LLM Fast-Path Mode (`conversations 2..9`, `n = 1,307` unseen paired questions, `0` LLM calls at ingest or retrieval, live PostgreSQL RLS, independent `qwen2.5:14b` judge)**: `iterative_policy` reached **`63.96%`** vs. **`58.68%`** `flat_rag` (**`+5.28 pp`**, 146W/77L, $p = 4 \times 10^{-6}$, Token F1 `0.4582` vs. `0.4252`, Evidence Recall `0.7224` vs. `0.6384` [`+8.40 pp`, $p < 10^{-17}$]). Stratified 50-question human audit: **`139 / 150` (`92.7%`)** judge agreement.
- **Adversarial Consistency, Dual-Layer & Minimal-Install Regression Tests (`tests/`)**: Added 4 new unit and live Docker PostgreSQL E2E tests (**`32/32` total tests**: `27` unit/statistical + `5` live Docker E2E) covering PostgreSQL ACID transaction rollback, once-per-batch reconciliation reads, >50-character colliding-prefix tenant partitions, zero-extra minimal SDK imports, and Dual-Layer atomic-fact distillation + parent-segment clustering + API parity.

### Changed
- **Atomic Ingestion Commit & Single-Fetch Batch Reconciliation (`service.py`, `postgres_pgvector.py`, `in_memory.py`)**:
  - `add_events_to_memory` and `ingest_document` now complete all turn/cue embedding and ontology extraction before mutating storage, then commit reconciliation patches, cue unlinks, episodes, seed vertices, cue anchors, `MemoryRevisionRecord`s, and the graph outbox inside **one atomic transaction** (`PostgresPgVectorAdapter.commit_ingestion_batch` via `conn.transaction()`, and $O(\text{patches})$ undo-log rollback on `InMemoryUnifiedAdapter.commit_ingestion_batch`), preventing orphaned revisions or half-mutated superseded targets on failure.
  - `add_events_to_memory` now fetches existing user episodes **once per batch** (instead of once per turn), reconciles against and updates an in-memory working pool (supporting intra-batch superseding), and records `reconciliation_db_fetches`, `reconciliation_ms`, and `atomic_commit_ms` in `MemoryObservability` (`234` SQL reads vs. `5,094` across `5,094` LoCoMo turns — **`21.8×` fewer DB reads**, `1.26 ms`/turn reconciliation overhead).
- **Lightweight Base Install & Modular Extras (`pyproject.toml`, `server/api.py`, `cli.py`)**:
  - Reduced base `dependencies` to `["pydantic>=2.7.0", "httpx>=0.27.0"]` and moved optional integrations behind modular extras (`postgres`, `neo4j`, `redis`, `server`, `mcp`, `adk`, `langgraph`, `aws`, `gcp`, `azure`, `opensearch`, `neptune`, `ontology`, `local-embed`, `all`), with lazy `fastapi`/`uvicorn` guards and CI minimal-install verification.

### Fixed
- **PostgreSQL 63-Byte `NAMEDATALEN` Tenant Partition Collision (`001_postgres_rls_and_partitions.sql`)**:
  - Fixed `provision_tenant_memory_partitions(p_tenant_id)` so >28-character or hyphenated `tenant_id`s check `pg_inherits` partition bounds and append a deterministic 10-char `md5` suffix (`<= 57` bytes total), preventing colliding truncated partition table names.
- **PostgreSQL FTS Speaker Attribution & Okapi BM25 Re-Ranking (`postgres_pgvector.py`)**:
  - Included `author` in `PostgresPgVectorAdapter.hybrid_lexical_episodes` `to_tsvector` and re-ranked FTS candidate pools with IDF-weighted Okapi BM25 so rare entities/dates outrank high-frequency speaker names.

## [0.5.0] - 2026-12-11

### Changed
- **Plain-Spoken Architectural Naming (`IterativePolicyRetriever`, `ITERATIVE_POLICY_PROMPT`)**:
  - Standardized all public SDK exports, prompts, benchmarks, tests, and documentation around plain-spoken architectural names (`IterativePolicyRetriever`, `ITERATIVE_POLICY_PROMPT`, `Dual-Fidelity Cue-Anchored Retrieval`, benchmark arm `iterative_policy`).
- **Substantial Retrieval & Accuracy Lift Over Bare Vector RAG (`service.py`, `harmonic.py`)**:
  - **Calibrated Over-Retrieved Weighted RRF (`max(3*K, 24)`, weights `[3.5, 0.6, 0.7]`)**: Fetches `3*K` candidates per channel before RRF fusion so genuine top-rank BM25 + Cue-Anchor hits enter top-K without displacing semantic paraphrases, beating `flat_rag` by **`+4.56 pp`** (`76.07%` vs. `71.51%`, exact McNemar $p = 0.0365$) at **identical `top-K = 10` token budget** (`737` vs. `732` tokens) on 351 unseen held-out LoCoMo questions.
  - **Session-Turn Adjacency (`prev_episode_id` / `next_episode_id`), `±1` Neighbor Hydration (`hydrate_session_window=True`) & Chronological Timeline Ordering (`chronological_order=True`)**: Links consecutive session turns bidirectionally, hydrates `±1` Q&A turn neighbors for top hits, and orders retrieved episodes chronologically, lifting zero-LLM `iterative_policy` to **`78.63%`** (**`+7.12 pp` over `flat_rag`**, exact McNemar $p = 0.00187$; Evidence Recall **`+8.43 pp`**, $p = 0.000112$; Temporal **`+13.43 pp`**, $p = 0.049$) across all 4 LoCoMo categories.
  - Upgraded `HarmonicQueryDecomposer` (preserving the original query in `sub_queries[0]`) and `HarmonicRelevanceFilter` (short `M1`..`Mn` memory aliases, `max_keep`, `min_keep_count`, and `chronological_order`).

## [0.4.1] - 2026-12-11

### Added
- **Local Ollama `qwen3:8b` Integration Across SDK, Server & Live Docker E2E Suite (`llm_extractors.py`, `server/main.py`, `tests/test_a2a_docker_e2e.py`)**:
  - Upgraded `OllamaOntologyExtractorAdapter` (default `model="qwen3:8b"`, `think=False`, fast `format="json"` prompt schema avoiding `llama.cpp` nested-`$defs` GBNF compile overhead, `<think>...</think>` reasoning stripping) and exported `build_ollama_json_llm_fn(model="qwen3:8b")`.
  - Added optional service-level `policy_llm_fn`, `segmenter_llm_fn`, `query_decomposer_llm_fn`, and `relevance_filter_llm_fn` defaults on `CompositeMemoryService` (automatically wired when `ADK_LLM_PROVIDER=ollama`).
  - Added 4th live Docker E2E test `test_live_docker_postgres_rls_neo4j_redis_with_ollama_qwen3` and `ADK_LLM_PROVIDER=ollama` support in `examples/enterprise_agent_lift_benchmark.py` and `examples/realistic_enterprise_stress_test.py`.
- **Public LoCoMo Paired Retrieval Ablation (`benchmarks/locomo_ablation.py`, `benchmarks/stats.py`, `docs/benchmarks_locomo.md`, `tests/test_benchmark_stats.py`)**:
  - Runs the unmodified public LoCoMo dataset (SHA-256 verified) with live Ollama embeddings (`nomic-embed-text`) and LLM answerer/judge (`qwen3:8b` / `qwen2.5:7b`), supporting `--start-conversation` held-out splits, `--retrieval-only`, `--policy-model`, shared SQLite embedding cache, frozen source SHA-256 manifests, Wilson 95% CIs, and exact two-sided McNemar $p$-values.

### Fixed
- **Eliminated `v0.4.0` Zero-LLM Harmonic Retrieval Regression on Conversational Text (`service.py`, `harmonic.py`, `in_memory.py`, `redis_unified.py`, `postgres_pgvector.py`)**:
  - **Dual-Fidelity Harmonic Indexing**: Preserves full speaker-attributed turn embeddings (`f"{author}: {clean_text}"`) on `ep.embedding` when no explicit LLM `primary_abstraction` is supplied, while continuing to embed explicit LLM `primary_abstraction`s and entity-anchored `cue_anchors`.
  - **True Okapi BM25 & Cue Hygiene**: Replaced un-weighted stopword-inclusive lexical token overlap with IDF-weighted, length-normalized Okapi BM25 ($k_1 = 1.5, b = 0.75$), expanded conversational pronoun/interjection stopwords in `HarmonicDistiller`, and accelerated `InMemoryUnifiedAdapter` cosine search ~15× via C-level `operator.mul` + precomputed query norms.
  - **LLM Frontier Alias & Pointer-Resolution Guard (`IterativePolicyRetriever`)**: Added short `F1`/`F2` frontier aliases (eliminating 36-char UUID transcription misses on 7B/8B models) and guarded against premature `STOP` when an explicit relative pointer (`"same X as Y"`) remains unresolved in the working set.
  - **Held-Out Verification (`conversations 2..9`, `n = 1,307` unseen questions)**: `harmonic_rrf` Evidence Recall@10 improved from `0.1955` (`v0.4.0`) to **`0.6376`** (matching `flat_rag` `0.6384`, $p = 1.00$), and `iterative_policy` improved from `0.2508` to **`0.6601`** (`+2.17 pp` over `flat_rag`, 25 full-evidence wins vs. 1 loss, exact McNemar $p = 10^{-6}$). On end-to-end `qwen3:8b` QA (`conversations 2..3`, `n = 351`), `flat_rag` scored `72.36%` (F1 `0.4142`), `harmonic_rrf` `70.09%` (F1 `0.4163`, $p = 0.169$ n.s.), and `iterative_policy` `71.51%` (**F1 `0.4302`**, Recall@10 `0.6708`, $p = 0.0156$, single-hop `84.26%` vs. `80.71%`; `+61%` prompt tokens, lower temporal accuracy `49.25%` vs. `61.19%`).
- **Docs: `extraction_mode` value**: Fixed `"hot_path"` references across docs and MCP `commit_episode` description to actual enum value `"hot"` (`ExtractionMode.HOT`).

## [0.4.0] - 2026-12-10

### Added
- **Dual-Fidelity Cue-Anchored Memory Representation (`HarmonicDistiller`, `HarmonicCueAnchorRecord`, `harmonic_cue_anchors` RLS Table)**:
  - Implemented 3-part episodic decoupling natively across **all 4 storage backends** (`InMemoryUnifiedAdapter`, `PostgresPgVectorAdapter` with fail-closed RLS, `RedisUnifiedAdapter`, and `OpenSearchSeedAdapter`): embeds concise 6–10 word `primary_abstraction` keys and 2–5 word `[Main Entity] + [Key Aspect]` many-to-many `cue_anchors` while storing full lossless `content_text`.
  - Extended `ExtractionPayload`, `EpisodicRecord`, `build_tbox_system_instruction()`, manual memory edits, cognitive reconciliation (`MemoryReconciliationEngine`), bidirectional cue unlinking on item delete, GDPR `purge_user_lineage()`, and the Visual Governance Console UI (`GET /ui` Primary Abstraction & Cue Anchor badges + `Documents & Runbooks` tab).
- **Multi-Channel Weighted RRF, Cue-Graph Frontier Expander & Iterative Policy Retriever (`harmonic.py`)**:
  - Added `HarmonicQueryMode` (`both`, `primary_only`, `cue_only`) and `RetrievalStrategy` (`harmonic_rrf`, `iterative_policy`).
  - Added `HarmonicFrontierExpander` (including Relaxed Frontier cue-to-cue semantic lookup and parent/child topical segment traversal) and `IterativePolicyRetriever` (`INIT_RETRIEVE` -> `EXPAND` | `RE_QUERY` | `STOP` with relative-pointer resolution, deterministic zero-LLM policy, and pluggable `policy_llm_fn` JSON controller).
- **Advanced Conversational Retrieval & Ingestion Extensions (`TopicalConversationSegmenter`, `HarmonicQueryDecomposer`, `HarmonicRelevanceFilter`, `HarmonicDocumentProcessor`)**:
  - **Topical Conversation Segmentation (`segment_topically=True`, `hydrate_parent_segments=True`)**: Hybrid discourse-marker, temporal-gap, entity-shift, and embedding-cosine segmenter (plus optional `segmenter_llm_fn` with 100%-coverage index auto-repair) creating bidirectional links between atomic turn memories and coherent multi-turn parent topical segments.
  - **Pre-Retrieval Multi-Query & Exact-Phrase Decomposition (`decompose_query=True`)**: Splits compound multi-intent questions into parallel Cross-Query Weighted RRF sub-queries and exact entity/aspect phrases (with pronoun subject propagation and optional `query_decomposer_llm_fn`).
  - **Post-Retrieval 1–3 Relevance Filter & Guardrail Pinning (`enable_relevance_filter=True`)**: Prunes `score == 1` off-topic noise while pinning active `p:PolicyGuardrail` compliance rules and tolerating partial/fuzzy LLM filter outputs.
  - **Hierarchical Multi-Format Document & Runbook Builder (`service.ingest_document`, `POST /v1/memory/documents`, 18th MCP tool `ingest_document`)**: Zero-hard-dependency parsers for Markdown, Text, HTML, CSV/TSV, JSON, YAML, Word (`.docx`), PowerPoint (`.pptx`), Excel (`.xlsx`), and PDF (`.pdf`) preserving `Document > H1 > H2` breadcrumbs in `primary_abstraction` and automatically registering numbered SOPs/runbooks into Tier-3 Procedural Playbooks (`PlaybookRecord`).
- **Live Docker 12-Scenario Enterprise Agent Lift Benchmark**:
  - Added Scenarios 11 & 12 verifying `harmonic_cue_anchors` fail-closed PostgreSQL RLS under non-superuser `platform_app_user`, `cue_only` dereferencing on both Postgres and live Redis, `iterative_policy` relative-pointer `RE_QUERY` resolution, topical segmentation, multi-query decomposition, 1–3 relevance filtering, and runbook-to-Redis-playbook ingestion.

### Fixed
- Upgraded PostgreSQL `hybrid_lexical_episodes` to disjunctive multi-term FTS (`OR` ranking over `primary_abstraction + cue_anchors + content_text`) and added hybrid lexical + semantic trigger-intent matching to `PlaybookStoreAdapter.match_playbooks`.
- Resolved MCP Server version dynamically via `importlib.metadata` instead of a static version string in `mcp_server.py`.

## [0.3.0] - 2026-11-23

### Breaking Changes
- **Removed `--jwt-secret` and `--admin-api-key` CLI flags from `adk-memory serve-api`**: Secrets passed on the command line are exposed in OS process listings (`ps` / `top`). Configure secrets strictly via environment variables (`MEMORY_JWT_SECRET`, `MEMORY_ADMIN_API_KEY`, `MEMORY_AGENT_API_KEY`, `MEMORY_API_KEYS_JSON`).
- **Minimum JWT Secret Length**: `AuthPolicyConfig(enabled=True, jwt_secret=...)` now requires a secret of at least **32 bytes**.

### Security
- **Service-Layer `AuthPrincipal` Enforcement (Tenant, App & User Isolation)**: Propagated the authenticated `AuthPrincipal` via `contextvars` (`get_current_principal` / `set_current_principal`) into `CompositeMemoryService` and MCP tool/resource handlers:
  - Bare `app_name` values (without `tenant:` prefix) resolve to the caller's own `tenant_id` instead of falling back to `default_tenant_id` (`t1`).
  - Unfiltered `GET /v1/memory/revisions` always scopes to the caller's `tenant_id` (and `allowed_users`).
  - `allowed_users` is enforced directly inside `CompositeMemoryService` across all user-scoped methods (closing `/mcp/sse` and direct-call bypasses).
  - MCP resource reads (`memory://apps/{tenant_id}/{app_name}/tbox`, `memory://audit/ontology`) and `/mcp/sse` tool calls enforce tenant isolation and per-tool RBAC directly inside `mcp_server.py`.
  - Global cross-tenant routes (`/v1/maintenance/run`, `/v1/outbox/flush`, MCP `run_memory_maintenance`) now require `PLATFORM_ADMIN` with `tenant_id == "*"`.
  - `READER` principals can now list MCP tools/resources/prompts and invoke read-only MCP tools over `/mcp/http` and `/mcp/sse`.
- **Bounded & Redis-Backed Distributed API Rate Limiting**: Added `ApiRateLimiter` (`AuthPolicyConfig(api_rate_limit_rpm=...)`, returning `429`) with bounded key eviction (`max_keys=10_000`) and automatic Redis `INCR`/`EXPIRE` backing when Redis is configured.

### Added
- **Bring-Your-Own-Auth (BYOA) Request-Header Hook**: Added `AuthPolicyConfig.custom_request_authenticator(headers)` for API Gateways, Istio/Envoy mTLS, Kong, Apigee, and Cloud IAP trusted-header authentication alongside `custom_token_verifier(token)` and exported `set_current_principal` / `reset_current_principal` for embedded SDK callers.
- **`adk-memory migrate-db` CLI command**: Idempotent schema upgrade path for existing PostgreSQL deployments (provisions `platform_app_user` login, `memory_revisions`, `working_memory_blocks`, and RLS policies without wiping volumes).

## [0.2.2] - 2026-11-23

### Security (Critical & High Fixes)
- **Wired Auth into Packaged Server & Guarded Public Bind**: `server/main.py` now loads `AuthPolicyConfig.from_env()` (`MEMORY_AUTH_ENABLED`, `MEMORY_JWT_SECRET`, `MEMORY_ADMIN_API_KEY`, `MEMORY_AGENT_API_KEY`, `MEMORY_API_KEYS_JSON`), and `adk-memory serve-api` adds `--auth-enabled`, `--jwt-secret`, `--admin-api-key`, and refuses to bind to `0.0.0.0` without authentication unless `--allow-insecure-public-bind` is explicitly passed.
- **Closed Query-vs-Body Tenant Smuggling & Path/MCP Scope Bypasses**: `auth_and_rbac_middleware` now checks query params, path params (`/v1/apps/{tenant_id}/{app_name}`, `/v1/domains/evolve/{app_name}`), request body fields, and nested MCP tool `arguments` (`/v1/mcp/call` and `/mcp/http/` `tools/call`) independently, rejecting any conflicting query-vs-body parameters (`403`) and enforcing per-tool RBAC via `AuthPolicyConfig.required_role_for_mcp_tool()`.
- **Fixed Route-to-RBAC Mapping**: Aligned `required_role_for_route()` with actual FastAPI routes (`/v1/lineage/purge`, `/v1/traces`, `/v1/playbooks/register`, `/v1/apps/onboard`, `/v1/outbox/flush`) with a safe default requiring at least `AGENT` for all mutating endpoints.
- **Strict JWT Validation**: `verify_hs256_jwt` now requires the `exp` claim, and `AuthPolicyConfig.authenticate` requires a non-empty `tenant_id` claim instead of defaulting to `default_tenant`.
- **Complete GDPR Right-to-be-Forgotten Purge**: `purge_user_lineage()` now also erases the user's `working_memory_blocks` and `memory_revisions` (both in-memory and PostgreSQL).
- **Enforced PostgreSQL Row-Level Security by Default**: `server/main.py` now defaults to the non-superuser `platform_app_user` role (`NOBYPASSRLS`) instead of `platform_admin`, and `docs/sql/001_postgres_rls_and_partitions.sql` provisions `platform_app_user` login credentials plus RLS-protected durable `memory_revisions` and `working_memory_blocks` tables.
- **CI-Gated Releases**: `.github/workflows/release.yml` now runs a mandatory `verify` gate (`ruff check` + `pytest`) before `build` and `publish-pypi`.

### Fixed & Cleanup
- Relabeled `examples/locomo_longmemeval_harness.py` honestly as a lightweight 6-category synthetic evaluation harness (LoCoMo/LongMemEval-inspired categories, not the official external datasets).
- Added `langgraph`, `langchain-core`, and `sentence-transformers` to `[project.optional-dependencies].all` in `pyproject.toml`; FastAPI app version is now resolved dynamically from package metadata.
- Updated `README.md` test counts (`20` tests) and authenticated `serve-api` examples.

## [0.2.1] - 2026-11-23

### Added
- **Configurable, Multi-Replica-Safe Built-In Sleep-Time Maintenance Worker**:
  - Added `CompositeMemoryService.start_maintenance_worker(interval_sec=300.0, ...)` and `stop_maintenance_worker()` with in-process `asyncio.Lock` plus non-blocking PostgreSQL session advisory lock (`pg_try_advisory_lock`) so even multi-replica deployments never race on the same Sleep-Time extraction/compaction/TTL batch.
  - Wired into FastAPI `create_memory_platform_app(..., enable_maintenance_worker=False, maintenance_interval_sec=300.0)` and `/health` (`maintenance_worker_running`, `maintenance_last_stats`).
  - Added CLI flags (`adk-memory serve-api --enable-maintenance-worker --maintenance-interval-sec 300`) and environment variables (`ENABLE_MAINTENANCE_WORKER`, `MAINTENANCE_INTERVAL_SEC`, `MAINTENANCE_MIN_EPISODES_TO_COMPACT`, `MAINTENANCE_MIN_OVERFLOW_CONFIDENCE`).

## [0.2.0] - 2026-11-23

### Added
- **Free-Text Cognitive Reconciliation & Immutable Memory Revisions (`MemoryReconciliationEngine`, `MemoryRevisionRecord`)**:
  - Automatically reconciles non-functional cognitive memories (`p:UserPreference`, `p:ProspectiveGoal`, `p:WorkingHypothesis`, `p:EpisodicLesson`) via `ADD`, `UPDATE`, `RESOLVE`, `DELETE`, and `NOOP` decisions (Mem0 & Vertex AI Memory Bank parity), logging immutable `MemoryRevisionRecord` entries.
  - Added manual inspection, inline editing (with re-embedding + `MANUAL_EDIT` revision), and single-item deletion (`list_user_memories`, `edit_user_memory`, `delete_user_memory`, `get_memory_revisions`).
- **Configurable Per-App Retention / TTL Policy & Few-Shot Custom Topics (`MemoryRetentionPolicy`, `FewShotExtractionExample`)**:
  - Configurable `default_episode_ttl_days`, `hypothesis_ttl_days`, `completed_goal_ttl_days`, and Ebbinghaus recency decay (`compute_recency_decay`), enforced via an automatic TTL expiration sweep in `run_memory_maintenance()` (both InMemory and PostgreSQL).
  - Per-app `custom_extraction_topics` and `few_shot_examples` on `AppMemoryManifest` automatically injected into `build_tbox_system_instruction()` across all LLM extractors (Vertex AI Memory Bank parity).
- **Letta / MemGPT-Style Self-Editable Core Working Memory Blocks (`WorkingMemoryBlock`)**:
  - Added `upsert_working_memory_block` (`replace` / `append`, PII-scrubbed, character-bounded) and `get_working_memory_blocks`, automatically prepended to `search_memory` context as `[WORKING_MEMORY_BLOCKS]`.
  - Exposed across Python SDK, FastAPI REST (`/v1/memory/blocks`), `RemoteCompositeMemoryService`, and MCP Server (expanding MCP to **17 annotated tools**, **4 resources**, and **2 prompts**).
- **Enterprise API AuthN/AuthZ (HS256 JWT + API Key + Pluggable OIDC + RBAC + Tenant Isolation) & Observability (`security.py`)**:
  - Added `AuthPolicyConfig`, `AuthPrincipal`, `MemoryRole` (`READER`, `AGENT`, `ONTOLOGY_STEWARD`, `COMPLIANCE_ADMIN`, `PLATFORM_ADMIN`), `mint_hs256_jwt`, `verify_hs256_jwt`, and `MemoryObservability` (OpenTelemetry auto-detection + `GET /v1/metrics` JSON + `GET /metrics` Prometheus text format).
- **Bundled Visual Memory & Ontology Governance Console UI (`GET /ui`)**:
  - Self-contained interactive SPA served directly by FastAPI (`server/ui_console.py`) for inspecting/editing/deleting user memories, managing Working Memory Blocks, auditing Memory Revisions, certifying/evolving Domain Packs, and monitoring live metrics.
- **Synthetic 6-Category Memory Evaluation Harness (`examples/locomo_longmemeval_harness.py`)**:
  - Lightweight 6-scenario synthetic check covering LoCoMo/LongMemEval-inspired reasoning categories (not the official external datasets), supporting `--mode deterministic`, `--mode gemini`, `--mode openai`, and `--mode ollama`.

## [0.1.7] - 2026-11-21

### Added
- **12-Class Layer-0 Cognitive Upper Ontology (`UpperConceptType` & Universal Relations)**:
  - Expanded Layer-0 from 6 to **12 cognitive memory primitives** and **22 universal relations** inspired by cognitive architectures (CoALA, ACT-R, Soar, Mem0, Letta/MemGPT) and enterprise upper ontologies (BFO, DOLCE, PROV-O):
    - `p:PolicyGuardrail` (`CONSTRAINED_BY`, `VIOLATES`) — Hard negative constraints & compliance rules (`pinned_cognitive` compaction immunity + `1.5x` salience boost).
    - `p:WorkingHypothesis` (`HYPOTHESIZES`, `SUPPORTED_BY`, `REFUTED_BY`) — Speculative beliefs with **Epistemic Collapse Protection** (never invalidate `CONFIRMED` functional edges in Neo4j/InMemory; rendered with `[UNCONFIRMED_HYPOTHESIS]` and `0.6x` salience penalty).
    - `p:EpisodicLesson` (`LEARNED_FROM`, `MITIGATED_BY`) — Post-mortem reflections & failure-avoidance lessons (`pinned_cognitive` compaction immunity + `1.25x` salience boost).
    - `p:ProspectiveGoal` (`HAS_GOAL`, `BLOCKED_BY`, `DEPENDS_ON_GOAL`) — Future intentions & reminders (`1.3x` salience boost).
    - `p:QuantitativeMetric` (`HAS_METRIC`, `BREACHES_THRESHOLD`) — Typed KPIs, SLAs, and thresholds for structured bi-temporal tracking.
    - `p:SpatialLocation` (`LOCATED_AT`) — Physical & logical places (warehouses, cloud regions, clinics, stores).
- **Live Docker 9-Scenario Enterprise Agent Lift Benchmark (`examples/enterprise_agent_lift_benchmark.py`)**:
  - Added **Scenario 9 (`9_layer0_cognitive_memory_contracts`)** verifying `p:PolicyGuardrail` and `p:EpisodicLesson` compaction immunity directly in live **PostgreSQL 16 + `pgvector`** and `p:WorkingHypothesis` Epistemic Collapse Protection directly in live **Neo4j 5** alongside **Redis 7**, **FastAPI**, **MCP `2026-07-28`**, **Google ADK**, and **LangGraph**.
  - Updated [`docs/enterprise_agent_lift_report.json`](docs/enterprise_agent_lift_report.json), [`docs/architecture_and_ontology_guide.md`](docs/architecture_and_ontology_guide.md), [`docs/domain_pack_authoring_guide.md`](docs/domain_pack_authoring_guide.md), and [`README.md`](README.md).

## [0.1.6] - 2026-11-21

### Added
- **LangGraph & LangChain First-Class Memory Adapters (`agentic_composite_memory.langgraph_integration`)**:
  - `LangGraphCompositeMemoryStore`: Drop-in `langgraph.store.base.BaseStore` implementation (`aput`, `aget`, `asearch`, `adelete`, `alist_namespaces`, `abatch`, `batch`) backed by either in-process `CompositeMemoryService` or stateless `RemoteCompositeMemoryService`.
  - `create_langgraph_memory_nodes`: Pre-built `StateGraph` nodes (`recall_node`, `check_answerable_node`, `commit_node` with automatic extraction of `AIMessage.tool_calls` into Tier-3 Procedural Reasoning Traces).
  - `get_langgraph_memory_tools`: 5 ready-to-bind LangGraph ReAct / `ToolNode` tools (`recall_memory_context`, `check_memory_answerable`, `commit_memory_episode`, `register_memory_playbook`, `record_memory_decision_trace`).
  - `CompositeMemoryChatMessageHistory`: LangChain `BaseChatMessageHistory` implementation for `RunnableWithMessageHistory`.
  - Added optional `[langgraph]` extra (`pip install "agentic-composite-memory[langgraph]"`).
- **Domain Pack Authoring & Ontology Engineering Guide (`docs/domain_pack_authoring_guide.md`)**:
  - Comprehensive guide covering all 6 ways to create a Layer-1 Domain Pack (JSON/YAML, Python Pydantic, W3C OWL 2 / SHACL `.ttl`, Relational SQL DDL, Apache Ossie YAML, and Cold-Start Autonomous Transcript Induction) with complete blueprints for **Omnichannel Retail & Supply Chain** and **Payment Transaction Processing, Clearing & Dispute Resolution**.

## [0.1.5] - 2026-11-20

### Added
- **Pre-Flight Ontology & 3-Tier Memory Answerability / Coverage Check (`check_answerable`)**:
  - Evaluates whether an app's governed `CompiledTBox` (classes, predicates, synonyms) and 3-Tier Memory (Bi-Temporal Graph ABox, Episodic Seed Store, and Procedural Playbooks) cover every domain concept and entity in a user query before the agent attempts an answer.
  - Returns `answerable` (`bool`), `status` (`"ANSWERABLE"` | `"PARTIAL"` | `"UNANSWERABLE"`), `coverage_score` (`0.0–1.0`), `covered_concepts`, `unmatched_concepts`, `matched_tbox_classes`, `matched_entities`, `evidence_counts`, and an actionable `clarification_hint`.
  - Exposed across Python SDK (`service.check_answerable`), FastAPI REST (`POST /v1/memory/check-answerable`, `RemoteCompositeMemoryService.check_answerable`), and MCP Server (`check_answerable` read-only tool).
- **Relational SQL DDL & Apache Ossie Semantic Model Loaders (`DomainPackLoader`)**:
  - `DomainPackLoader.from_sql_ddl` & `POST /v1/domains/packs/sql-ddl`: compiles `CREATE TABLE` schemas, inline/table/ALTER foreign keys, and many-to-many bridge/junction tables into a Layer-1 `DomainPackSpec`.
  - `DomainPackLoader.from_ossie_yaml` & `POST /v1/domains/packs/ossie`: compiles Apache Ossie / BI Semantic Model YAML or JSON (`terms`, `synonyms`, `relationships`, `sql_attributes`) into a Layer-1 `DomainPackSpec`.
- **Steward Domain Pack Certification (`certify_domain_pack`)**:
  - Added `certified` (`bool`), `certified_by`, and `synonyms` to `DomainPackSpec`, and exposed `registrar.certify_domain_pack`, `POST /v1/domains/packs/certify`, and MCP `certify_domain_pack` (expanding the MCP Server to **14 annotated tools**, **4 resources**, and **2 prompts**).

## [0.1.4] - 2026-11-20

### Added
- **Cold-Start Autonomous Ontology Induction Engine (`induce_domain_pack`)**:
  - Synthesizes a complete Layer-1 `DomainPackSpec` (canonicalized `PascalCase` singular classes anchored under Layer 0 Upper Ontology, `UPPER_SNAKE_CASE` domain/range relations, and empirical + lexical `is_functional` / `is_transitive` rules) from sample conversation transcripts or stored app episodes.
  - Exposed across Python SDK (`service.induce_domain_pack`, `registrar.induce_domain_pack_from_payloads`), FastAPI REST (`POST /v1/domains/packs/induce`, `RemoteCompositeMemoryService.induce_domain_pack`), and MCP Server (`induce_domain_pack` — 12th annotated MCP tool).
- **Multi-Occurrence Support Gating (`min_support_count`), Canonicalization & Empirical ABox Cardinality**:
  - Added `PlatformOntologyRegistrar.canonicalize_class_name` and `canonicalize_predicate_name` to merge plural/casing variants (`ColdChainShipments` / `cold_chain_shipment` -> `ColdChainShipment`) and pool support counts before overflow promotion.
  - Added `min_support_count` parameter to `evolve_app_ontology_from_overflow`, `POST /v1/ontology/evolve`, and MCP `evolve_app_ontology` to prevent single-occurrence hallucinations from mutating the governed TBox.
  - Upgraded `infer_upper_concept_parent` with head-noun-aware multi-domain semantic alignment (Retail, Supply Chain, Healthcare, Finance, SRE, SecOps, CRM) and upgraded `infer_relation_flags` with empirical `(source_id, target_id)` graph cardinality analysis.
  - Updated `build_tbox_system_instruction` across Gemini, Bedrock, OpenAI/vLLM, and Ollama extractors to instruct models to emit descriptive `PascalCase` classes and `UPPER_SNAKE_CASE` predicates when `allow_emergent_overflow=True`.
- **Enterprise Best Practices Guide**:
  - Added [`docs/best_practices_guide.md`](docs/best_practices_guide.md) covering consumption pattern selection, database topology tuning, functional vs. multi-valued relation modeling, Hot-Path vs. Sleep-Time extraction, and the Production Go-Live Checklist.

## [0.1.3] - 2026-11-14

### Added
- **100% Data-Plane + Control-Plane Parity Across SDK, FastAPI, `RemoteCompositeMemoryService` & MCP**:
  - Expanded MCP Server (`create_mcp_server`, `MemoryMcpServerTools`, `/v1/mcp/call`) to **11 tools** (`recall_context`, `commit_episode`, `ingest_memory`, `record_decision_trace`, `register_playbook`, `register_domain_pack`, `register_app_manifest`, `evolve_app_ontology`, `run_memory_maintenance`, `inspect_platform_governance`, `purge_user_lineage`).
  - Added FastAPI routes (`GET /healthz`, `GET /v1/domains/packs`, `GET /v1/apps/{tenant_id}/{app_name}`, `POST /v1/playbooks/register`, `POST /v1/ontology/evolve`) and `extraction_mode` / `defer_extraction` support on `POST /v1/memory/events`.
  - Expanded `RemoteCompositeMemoryService` with `register_domain_pack`, `inspect_app_governance`, `register_playbook`, `evolve_app_ontology`, and `run_memory_maintenance`.
- **Latest Model Context Protocol (`2026-07-28` & `2025-11-25`) Compliance**:
  - Full support for MCP `2026-07-28` Stateless Request/Response Core over Streamable HTTP (`/mcp/http/`) with `Mcp-Method` & `Mcp-Name` header routing and `structuredContent` / `outputSchema`.
  - Added explicit `ToolAnnotations` (`title`, `readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) across all 11 MCP tools.
  - Added 4 MCP Resources (`memory://governance/health`, `memory://domains/packs`, `memory://audit/ontology`, and dynamic template `memory://apps/{tenant_id}/{app_name}/tbox`) and 2 MCP Prompts (`memory_grounded_assistant`, `ontology_steward_domain_designer`).
  - Wired `StreamableHTTPSessionManager` lifespan and auto-initializing ASGI wrapper for zero-friction Streamable HTTP mounting inside FastAPI.
- **Omnichannel Retail Domain Suite & 3 Consumption Patterns**:
  - Added `examples/domain_packs/retail_omnichannel.json`, `examples/domain_packs/retail_omnichannel_tbox.ttl`, `examples/retail_omnichannel_suite.py`, `examples/three_consumption_patterns_demo.py`, and comprehensive documentation in `docs/`.

## [0.1.2] - 2026-11-14

### Fixed & Optimized
- **Batched Cypher Edge Mutations & Neo4j Composite Index**: Replaced per-edge Cypher loops in `NeptuneOpenCypherAdapter` / `Neo4jGraphAdapter` with single-round-trip `UNWIND $edges` and `UNWIND $func_edges` batches, and auto-created `:Entity(tenant_id, vertex_id)` composite index on Neo4j initialization.
- **Complete Live PostgreSQL + Neo4j Maintenance Wiring**: Wired raw episode session compaction (`[AUTO_SESSION_SUMMARY]`), Cypher low-confidence overflow edge pruning, and Layer-3 Entity Dossier synthesis (`[Dossier: ...]`) in `run_memory_maintenance()` for production PostgreSQL and Neo4j/Neptune stores.
- **Parallel Entity Embedding & Playbook Context Injection**: Parallelized entity embedding generation during extraction via `asyncio.gather` and aligned `register_playbook` trigger intent embeddings so `search_memory()` automatically injects `[MATCHED_PROCEDURAL_PLAYBOOKS]` into the recalled context window.

## [0.1.1] - 2026-11-14

### Changed
- Added full Apache 2.0 `LICENSE` text and `NOTICE` attribution file (`Copyright 2026 Sthitaprajna Sahoo`).
- Added complete PyPI project metadata (`authors`, `maintainers`, `[project.urls]` for Homepage, Repository, Documentation, Changelog, and Issues, and Python 3.11–3.13 classifiers).

## [0.1.0] - 2026-11-13

### Added
- **3-Layer Ontology-Grounded Memory Architecture**:
  - Layer 0 built-in Upper Ontology (`p:Actor`, `p:Object`, `p:Event`, `p:Concept`, `p:CandidateConcept`).
  - Layer 1 Federated Domain Pack loader (`DomainPackLoader`) supporting JSON/YAML, Python Pydantic models, and W3C OWL/SHACL Turtle (`.ttl`) specifications.
  - Layer 2 App-Local Extensions & Two-Bucket Runtime Governance (`TBoxRuntimeValidator`) with automated overflow promotion (`evolve_app_ontology_from_overflow`).
- **3-Tier Context Graph & Procedural Playbooks**:
  - Tier 1 Episodic & Seed Store with Reciprocal Rank Fusion (RRF) hybrid search (`pgvector` HNSW + BM25 GIN) and pinned user preferences.
  - Tier 2 Bi-Temporal Semantic Subgraph (`t_valid`, `t_invalid`, `t_created`), 2-hop multi-hop reasoning, and `EntityResolutionGuard`.
  - Tier 3 Procedural Reasoning Traces and reusable Playbook caching (`PlaybookRecord`).
- **Hot-Path vs. Sleep-Time Batch Extraction**:
  - Configurable `ExtractionMode.HOT_PATH` and `ExtractionMode.SLEEP_TIME_BATCH` with `run_memory_maintenance()` background batch extraction.
- **Modular Per-Port & Single-Stack Database Adapters**:
  - Unified PostgreSQL stack (`PostgresUnifiedAdapter`, `PostgresPgVectorAdapter`, `PostgresGraphAdapter`, `PostgresPlaybookAdapter`).
  - Unified Redis stack (`RedisUnifiedAdapter`, `RedisRegistryAdapter`, `RedisEpisodicAndSeedAdapter`, `RedisGraphAdapter`, `RedisPlaybookAndWorkingAdapter`).
  - Dedicated Graph & Search adapters (`Neo4jGraphAdapter`, `NeptuneOpenCypherAdapter`, `OpenSearchSeedAdapter`, `InMemoryUnifiedAdapter`).
- **Enterprise Cloud Database Authentication (`agentic_memory_sdk.auth`)**:
  - `AwsIamDatabaseAuthProvider` (RDS/Aurora IAM, ElastiCache/MemoryDB IAM, STS AssumeRole), `GcpCloudSqlIamAuthProvider`, `AzureEntraDatabaseAuthProvider`, `VaultOrSecretManagerAuthProvider`, and `EnterpriseTlsConfig` (mTLS).
- **Multi-Provider LLM & Embedding Adapters (`agentic_memory_sdk.llm_extractors`)**:
  - Google Gemini, Amazon Bedrock (Converse API + Titan/Cohere embeddings), OpenAI / Azure OpenAI / vLLM, Ollama, and local SentenceTransformers.
- **Unified FastAPI + MCP Server & Google ADK Integration**:
  - Co-hosted FastAPI REST (`/v1/*`) and MCP Server (`/mcp/http`, `/mcp/sse`, `/v1/mcp/tools`, `/v1/mcp/call`) via `create_memory_platform_app` and `adk-memory` CLI.
  - Lightweight `RemoteCompositeMemoryService` client, `get_adk_memory_tools`, and `non_blocking_memory_commit_callback` for Google ADK agents.
