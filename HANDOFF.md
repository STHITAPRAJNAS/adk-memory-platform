# Session Handoff — `adk-memory-platform`

1. **Last Updated**: 2026-12-11 19:10 EST (`Windows`)
2. **Current Goal & Status**:
   - **Released `v0.5.0` (GitHub `main` + tag `v0.5.0` -> PyPI — `28/28` pytest + `12/12` live Docker + `qwen3:8b` enterprise lift scenarios + `ruff` 0 errors)**:
     1. **Standardized plain-spoken SDK & benchmark naming across all code, tests, examples, and docs** (`0` third-party paper product names remaining): `IterativePolicyRetriever`, `ITERATIVE_POLICY_PROMPT`, `Dual-Fidelity Cue-Anchored Retrieval`, and benchmark arm `iterative_policy`.
     2. **Engineered & Verified Statistically Significant Lift Over Bare Vector RAG on Unseen Held-Out Public LoCoMo (`conversations 2..3`, `n = 351` paired questions, `nomic-embed-text` + `qwen3:8b`, zero retrieval-time LLM calls)**:
        - **Over-Retrieved Calibrated Hybrid RRF** (`pool_k = max(3*K, 24)`, weights `[3.5, 0.6, 0.7]`) + **Bidirectional Session-Turn Adjacency (`prev_episode_id` / `next_episode_id`)** + **`±1` Neighbor Hydration (`hydrate_session_window=True`)** + **Chronological Timeline Ordering (`chronological_order=True`)** + **`M1`..`Mn` Relevance Filter aliases**:
        - **`flat_rag`**: **71.51%** `[66.57, 75.98]` · Token F1 `0.4160` · Evidence Recall@10 `0.6464` · `731.6` prompt tokens
        - **`harmonic_rrf` (same `top-K = 10`)**: **76.07%** `[71.34, 80.23]` (**`+4.56 pp`**, 34 wins vs. 18 losses, exact McNemar **$p = 0.0365$**) · Token F1 `0.4386` · Evidence Recall@10 `0.6795` · `737.2` prompt tokens (`+0.8%`)
        - **`iterative_policy` (zero retrieval-time LLM calls)**: **78.63%** `[74.05, 82.60]` (**`+7.12 pp`**, 43 wins vs. 18 losses, exact McNemar **$p = 0.00187$**) · **Token F1 `0.4577`** · **Evidence Recall `0.7307` (`+8.43 pp`, 33 vs. 8 full-evidence wins, $p = 0.000112$)**, beating `flat_rag` in **all 4 categories** (`multi_hop` `+4.41 pp`, `temporal` **`+13.43 pp`, $p = 0.049$**, `open_domain` `+10.53 pp`, `single_hop` `+5.58 pp`; tradeoff: `1,579.9` prompt tokens vs. `731.6`).
3. **Recent Changes**:
   - `adk-memory-platform/src/agentic_memory_sdk/{harmonic.py,service.py,models.py,__init__.py}`
   - `adk-memory-platform/tests/{test_composite_memory_platform.py,test_a2a_docker_e2e.py}`
   - `adk-memory-platform/examples/enterprise_agent_lift_benchmark.py`
   - `adk-memory-platform/benchmarks/locomo_ablation.py` & `benchmarks/results/locomo_heldout_c2_c3_qwen3_v2/`
   - `adk-memory-platform/{NOTICE,README.md,CHANGELOG.md,docs/README.md,docs/benchmarks_locomo.md,docs/best_practices_guide.md,docs/local_setup_and_testing.md,docs/api_and_mcp_reference.md,docs/architecture_and_ontology_guide.md,docs/real_world_usage_and_recipes.md}`
4. **Next Steps / Blockers**:
   - Optional: Run full 10-conversation (`n = 1,540`) or LongMemEval (500-history) paired evaluation with `qwen3:8b` and Tier-2 bi-temporal ontology extraction enabled (`--extractor-model qwen3:8b`).
