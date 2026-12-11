# Session Handoff — `adk-memory-platform`

1. **Last Updated**: 2026-12-11 01:10 EST (`Windows`)
2. **Current Goal & Status**:
   - **Released `v0.4.0`** (PyPI + GitHub, tag `v0.4.0`): Harmonic Memory Representation, Memora-Control policy retrieval, topical segmentation, query decomposition, relevance filter, multi-format document ingestion.
   - **New (committed locally, not yet pushed)**: Public **LoCoMo** paired ablation (`benchmarks/locomo_ablation.py`, `benchmarks/stats.py`, `tests/test_benchmark_stats.py`, `docs/benchmarks_locomo.md`, results in `benchmarks/results/locomo_full_v040/`).
   - **Key finding (negative)**: On 1,540 LoCoMo questions with live `nomic-embed-text` + `qwen2.5:7b` answerer/judge: `flat_rag` 59.6%, `harmonic_rrf` 29.7% (−29.9 pp), `memora_policy` 34.9% (−24.7 pp), exact McNemar `p < 1e-6`; evidence recall@10 0.64 vs 0.20 / 0.25. Root cause: zero-LLM `HarmonicDistiller` produces lossy `primary_abstraction`s (which `v0.4.0` embeds instead of full turn text, unlike `v0.3.0`) and noisy cue anchors. `v0.4.0` default retrieval is likely a regression vs `v0.3.0` for conversational memory. Documented prominently in README, CHANGELOG `Known Issues`, best practices, and local setup docs.
   - **Docs bug fixed**: `extraction_mode="hot_path"` in docs/MCP description → actual value is `"hot"`.
3. **Recent Changes**:
   - `adk-memory-platform/benchmarks/locomo_ablation.py`, `adk-memory-platform/benchmarks/stats.py`, `adk-memory-platform/tests/test_benchmark_stats.py`
   - `adk-memory-platform/docs/benchmarks_locomo.md`, `README.md`, `CHANGELOG.md`, `docs/README.md`, `docs/best_practices_guide.md`, `docs/local_setup_and_testing.md`, `docs/api_and_mcp_reference.md`, `docs/architecture_and_ontology_guide.md`
   - `adk-memory-platform/src/agentic_memory_sdk/server/mcp_server.py` (description text only)
   - `adk-memory-platform/.gitignore` (ignores `benchmarks/data/`, embedding cache, per-question `.jsonl`)
4. **Next Steps / Blockers**:
   - Ask user whether to push the benchmark + docs commit.
   - Proposed fix (`v0.4.1`): embed full `content_text` as the primary vector (restoring `v0.3.0` recall) and treat abstraction/cues as additional RRF channels; optionally LLM-generated abstractions/cues. Validate with a held-out protocol (tune on 2 LoCoMo conversations, report on the other 8) to avoid test-set overfitting.
   - Run requires local Ollama (`nomic-embed-text`, `qwen2.5:7b`); full run ~1 h 48 min on RTX 3080.
