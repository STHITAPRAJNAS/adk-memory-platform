"""60-Second Minimal Quickstart for `agentic-composite-memory`.

Runs out of the box with ONLY the base install (`pip install agentic-composite-memory` —
zero databases or API keys required). Set `ADK_LLM_PROVIDER=ollama` (with `ollama serve`)
to swap the deterministic local adapters for live `nomic-embed-text` + `qwen3:8b`.

Run:
    python examples/01_minimal_quickstart.py
"""

from __future__ import annotations

import asyncio
import os

from agentic_composite_memory import (
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    Event,
    InMemoryUnifiedAdapter,
    OllamaEmbeddingAdapter,
    OllamaOntologyExtractorAdapter,
    RuleBasedMockExtractorAdapter,
    types,
)


def _turn(text: str, author: str = "user") -> Event:
    return Event(
        author=author,
        content=types.Content(role=author, parts=[types.Part.from_text(text=text)]),
    )


async def main() -> None:
    # 1. Bootstrap (0 external infra; swap to `CompositeMemoryService.from_postgres_stack(...)` in prod)
    store = InMemoryUnifiedAdapter()
    if os.environ.get("ADK_LLM_PROVIDER") == "ollama":
        embedder = OllamaEmbeddingAdapter(model="nomic-embed-text")
        extractor = OllamaOntologyExtractorAdapter(model="qwen3:8b")
    else:
        embedder = DeterministicHashEmbeddingAdapter(dim=128)
        extractor = RuleBasedMockExtractorAdapter()

    memory = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=embedder,
        extractor_adapter=extractor,
    )
    app, user = "retail_demo:concierge", "maya_lin"

    # 2. Ingest multi-session turns (PII is auto-scrubbed; later updates supersede older preferences)
    await memory.add_events_to_memory(
        app_name=app,
        user_id=user,
        session_id="sess_day1",
        events=[
            _turn("I prefer FedEx Ground delivery. My backup card is 4532-0151-1283-0366."),
            _turn("Order ORD-88410 is assigned to carrier hub FC-Seattle-01."),
            _turn("FC-Seattle-01 routes cold-chain freight through customs broker Kuehne-Nagel-01."),
        ],
    )
    await memory.add_events_to_memory(
        app_name=app,
        user_id=user,
        session_id="sess_day2",
        events=[_turn("Update my shipping preference: I prefer UPS Next Day Air instead of FedEx.")],
    )

    # 3. Multi-hop cue-anchored & bridge retrieval (`iterative_policy`, 0 query-time LLM calls)
    resp, trace = await memory.search_memory_with_trace(
        app_name=app,
        user_id=user,
        query="Which customs broker handles Order ORD-88410, and what shipping speed do I prefer?",
        retrieval_strategy="iterative_policy",
    )
    print(f"=== Recalled {len(resp.memories)} Memory Blocks ({len(trace)} Policy Steps) ===")
    for step in trace:
        print(f"  Step {step.step}: {step.action} ({step.reason})")

    # 4. Single-call 5-layer token-budgeted prompt hydration
    hydrated = await memory.hydrate_session_prompt(
        app_name=app,
        user_id=user,
        query="Summarize my current shipping preference and ORD-88410 routing.",
        max_tokens=900,
    )
    assert "4532-0151-1283-0366" not in hydrated.system_instruction, "Raw card number must be redacted!"
    print(
        f"\n=== Hydrated Prompt ({hydrated.estimated_tokens} tokens, "
        f"layers={hydrated.layers_included}, truncated={hydrated.truncated}) ==="
    )
    print(hydrated.system_instruction[:420] + "...\n")

    # 5. Fact-Aware Semantic Cache (auto-invalidates when user memory mutates -> 0% stale answers)
    await memory.store_semantic_cache(
        app_name=app,
        user_id=user,
        query="What shipping speed does Maya prefer?",
        response_text="Maya prefers UPS Next Day Air.",
    )
    hit_before = await memory.lookup_semantic_cache(
        app_name=app, user_id=user, query="What shipping speed does Maya prefer?"
    )
    await memory.add_events_to_memory(
        app_name=app,
        user_id=user,
        session_id="sess_day3",
        events=[_turn("Actually switch my shipping preference to DHL Express Worldwide.")],
    )
    hit_after = await memory.lookup_semantic_cache(
        app_name=app, user_id=user, query="What shipping speed does Maya prefer?"
    )
    print(
        f"=== Fact-Aware Semantic Cache ===\n"
        f"  Hit before update: {hit_before['hit']} | "
        f"Hit after conflicting update: {hit_after['hit']} (stale_evicted={hit_after['stale_evicted']})"
    )
    assert hit_before["hit"] is True and hit_after["hit"] is False


if __name__ == "__main__":
    asyncio.run(main())
