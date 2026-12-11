# Session Handoff — `adk-memory-platform`

1. **Last Updated**: 2026-12-11 16:22 EST (`Windows`)
2. **Current Goal & Status**:
   - **Released `v0.4.1` (GitHub `main` + tag `v0.4.1` -> PyPI)**:
     1. **Wired Local Ollama `qwen3:8b` + `nomic-embed-text` into SDK, Server, Live Docker E2E & Enterprise Lift Benchmarks**:
        - `OllamaOntologyExtractorAdapter` defaults to `model="qwen3:8b"`, `think=False`, fast `format="json"` prompt schema (~70× faster than nested `$defs` GBNF compilation), and `<think>...</think>` stripping; exported `build_ollama_json_llm_fn(model="qwen3:8b")`.
        - Added optional `policy_llm_fn`, `segmenter_llm_fn`, `query_decomposer_llm_fn`, and `relevance_filter_llm_fn` defaults on `CompositeMemoryService` (wired automatically in `server/main.py` when `ADK_LLM_PROVIDER=ollama`).
        - Added `F1`/`F2` short frontier aliases and unresolved-pointer `STOP` guard in `MemoraControlPolicyRetriever` after catching an 8B UUID-transcription / premature-STOP bug on live Docker Postgres.
        - **All `28 / 28` pytest tests pass (`26.05s`)**: `22` unit tests + `2` stats tests + `4` live Docker E2E tests (including `test_live_docker_postgres_rls_neo4j_redis_with_ollama_qwen3`), AND **all `12 / 12` scenarios in `examples/enterprise_agent_lift_benchmark.py` pass (`"all_assertions_passed": true`, `23s`)** with `ADK_LLM_PROVIDER=ollama` (`qwen3:8b` + `nomic-embed-text`) on live Docker PostgreSQL (`platform_app_user` fail-closed RLS) + Neo4j + Redis.
     2. **Fixed `v0.4.0` Conversational Retrieval Regression & Verified on Strictly Held-Out Public LoCoMo Splits**:
        - Implemented **Dual-Fidelity Harmonic Indexing** (`service.py`), **IDF-weighted Okapi BM25** (`in_memory.py`, `redis_unified.py`, `postgres_pgvector.py`), conversational interjection/pronoun stopword hygiene (`harmonic.py`), and ~15× faster C-level `operator.mul` in-memory cosine search.
        - **Full Held-Out Retrieval (`conversations 2..9`, `n = 1,307` unseen questions, `nomic-embed-text`)**: `flat_rag` Recall@10 **`0.6384`**, `harmonic_rrf` **`0.6376`** (up from `0.1955` in `v0.4.0`, exact parity $p = 1.00$), **`memora_policy` `0.6601`** (**`+2.17 pp`** over `flat_rag`, 25 full-evidence wins vs. 1 loss, exact McNemar **$p = 1.0 \times 10^{-6}$**, beating `flat_rag` on recall in all 4 categories).
        - **End-to-End Held-Out `qwen3:8b` Answerer + Judge (`conversations 2..3`, `n = 351` unseen questions, 0 errors across 2,106 LLM calls)**: `flat_rag` **72.36%** (F1 `0.4142`, Recall@10 `0.6464`), `harmonic_rrf` **70.09%** (F1 `0.4163`, Recall@10 `0.6464`, $p = 0.169$ n.s.), `memora_policy` **71.51%** (**highest Token F1 `0.4302`**, **highest Recall@10 `0.6708`**, $p = 0.0156$, single-hop **84.26%** vs. `80.71%`; tradeoff: `+61%` prompt tokens and lower temporal accuracy `49.25%` vs. `61.19%`).
3. **Recent Changes**:
   - `adk-memory-platform/src/agentic_memory_sdk/{llm_extractors.py,harmonic.py,service.py,__init__.py}`
   - `adk-memory-platform/src/agentic_memory_sdk/adapters/{in_memory.py,redis_unified.py,postgres_pgvector.py}`
   - `adk-memory-platform/src/agentic_memory_sdk/server/main.py`
   - `adk-memory-platform/tests/{test_a2a_docker_e2e.py,test_benchmark_stats.py}`
   - `adk-memory-platform/examples/{enterprise_agent_lift_benchmark.py,realistic_enterprise_stress_test.py}`
   - `adk-memory-platform/benchmarks/{locomo_ablation.py,stats.py}` & `benchmarks/results/{locomo_full_v040,locomo_heldout_c2_c9_retrieval,locomo_heldout_c2_c3_qwen3}/`
   - `adk-memory-platform/{README.md,CHANGELOG.md,docs/benchmarks_locomo.md,docs/local_setup_and_testing.md,docs/best_practices_guide.md,docs/enterprise_agent_lift_report.json}`
4. **Next Steps / Blockers**:
   - Execute full LongMemEval (500 long multi-session histories) paired ablation or test `enable_relevance_filter=True` + Tier-2 bi-temporal graph extraction on LoCoMo temporal questions (`2_temporal`).
