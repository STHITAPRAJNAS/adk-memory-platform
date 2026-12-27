"""Zero-Boilerplate Google ADK & LangGraph `v0.7+` Integration Quickstart.

Demonstrates how Google ADK and LangGraph agents share one `CompositeMemoryService`
using the `v0.7+` drop-in session, plugin, checkpointer, and model-hook adapters:
  1. `CompositeAdkSessionService` — Durable multi-pod ADK `BaseSessionService` with
     rolling working-window compaction & automatic long-term memory consolidation.
  2. `CompositeMemoryAdkPlugin` — Native ADK `BasePlugin` (`before_model` recall,
     `after_tool` trace capture, and `after_run` commit).
  3. `CompositeLangGraphCheckpointer` + `LangGraphCompositeMemoryStore` +
     `create_langgraph_model_hooks` — Cross-framework recall & checkpoint persistence.
  4. `run_auto_dream_cycle` — 7-stage background consolidation & dossier synthesis.

Works even without `google-adk` or `langgraph` installed (graceful built-in shims),
and binds natively to `google.adk.runners.Runner` and `langgraph.prebuilt.create_react_agent`
when `[adk,langgraph]` extras are installed.

Run:
    python examples/02_adk_and_langgraph_v07.py
"""

from __future__ import annotations

import asyncio

from agentic_composite_memory import (
    AutoDreamConfig,
    CompositeAdkSessionService,
    CompositeLangGraphCheckpointer,
    CompositeMemoryAdkPlugin,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    Event,
    InMemoryUnifiedAdapter,
    LangGraphCompositeMemoryStore,
    RuleBasedMockExtractorAdapter,
    create_langgraph_model_hooks,
    types,
)


def _adk_event(text: str, author: str = "user") -> Event:
    role = "user" if author == "user" else "model"
    return Event(
        author=author,
        content=types.Content(role=role, parts=[types.Part.from_text(text=text)]),
    )


async def main() -> None:
    store = InMemoryUnifiedAdapter()
    memory = CompositeMemoryService(
        registry_adapter=store,
        seed_store_adapter=store,
        graph_adapter=store,
        embedding_adapter=DeterministicHashEmbeddingAdapter(dim=128),
        extractor_adapter=RuleBasedMockExtractorAdapter(),
        auto_dream_config=AutoDreamConfig(enabled=True, dream_after_n_writes=50),
    )

    app_name = "acme_retail:omnichannel_concierge"
    user_id = "shopper_elena"

    # =========================================================================
    # 1. Google ADK: Durable Session Service + Zero-Boilerplate Memory Plugin
    # =========================================================================
    adk_sessions = CompositeAdkSessionService(
        memory,
        max_verbatim_events=6,
        auto_consolidate_every_n=2,  # Promotes active turns into 4-tier long-term memory every 2 events
    )
    adk_plugin = CompositeMemoryAdkPlugin(
        memory,
        default_app_name=app_name,
        default_user_id=user_id,
        retrieval_strategy="iterative_policy",
        background_commit=False,
    )
    # In a live ADK app:
    #   runner = Runner(app_name=app_name, agent=agent, session_service=adk_sessions,
    #                   memory_service=memory, plugins=[adk_plugin])

    session = await adk_sessions.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id="adk_sess_101",
        state={"user:loyalty_tier": "Diamond"},
    )
    await adk_sessions.append_event(
        session,
        _adk_event("Order ORD-55100 requires temperature-controlled packaging at FC-Chicago-01."),
    )
    await adk_sessions.append_event(
        session,
        _adk_event(
            "Confirmed: ORD-55100 is staged in cold-chain bay B4 at FC-Chicago-01.",
            author="concierge_agent",
        ),
    )
    reloaded = await adk_sessions.get_session(
        app_name=app_name, user_id=user_id, session_id="adk_sess_101"
    )
    assert reloaded is not None
    print(
        f"[1. ADK Session Service] Persisted {len(reloaded.events)} turns | "
        f"Cross-session state={reloaded.state} | Plugin ready={adk_plugin.name}"
    )

    # =========================================================================
    # 2. LangGraph: Checkpointer + BaseStore + Pre/Post Model Hooks
    # =========================================================================
    lg_checkpointer = CompositeLangGraphCheckpointer(
        memory,
        default_app_name=app_name,
        default_user_id=user_id,
        consolidate_every_n_messages=4,
    )
    lg_store = LangGraphCompositeMemoryStore(
        memory,
        default_app_name=app_name,
        default_user_id=user_id,
        retrieval_strategy="iterative_policy",
    )
    lg_hooks = create_langgraph_model_hooks(
        memory,
        default_app_name=app_name,
        default_user_id=user_id,
        retrieval_strategy="iterative_policy",
        background_commit=False,
    )
    # In a live LangGraph app:
    #   graph = create_react_agent(model, tools, checkpointer=lg_checkpointer, store=lg_store,
    #                              pre_model_hook=lg_hooks.pre_model_hook,
    #                              post_model_hook=lg_hooks.post_model_hook)

    # Verify LangGraph `pre_model_hook` automatically recalls facts written in the ADK session above
    hook_out = await lg_hooks.pre_model_hook(
        {"messages": [{"role": "user", "content": "Where is ORD-55100 staged?"}]},
        {"configurable": {"thread_id": "lg_thread_202"}},
    )
    injected_msgs = hook_out["llm_input_messages"]
    system_context = str(getattr(injected_msgs[0], "content", ""))
    assert "FC-Chicago-01" in system_context, f"Expected ADK fact in LangGraph context: {system_context}"
    print(
        f"[2. LangGraph Model Hooks] Recalled ADK memory into LangGraph SystemMessage "
        f"({len(system_context)} chars; checkpointer={type(lg_checkpointer).__name__}, "
        f"store={type(lg_store).__name__})"
    )

    # =========================================================================
    # 3. 7-Stage Auto-Dreaming Consolidation Cycle
    # =========================================================================
    dream_report = await memory.run_auto_dream_cycle(
        triggered_by="quickstart_demo",
        app_name=app_name,
    )
    print(
        f"[3. Auto-Dreaming] Completed cycle {dream_report.dream_id} in "
        f"{dream_report.duration_ms:.1f} ms (compacted={dream_report.compacted_raw_episodes}, "
        f"playbooks={dream_report.synthesized_playbooks})"
    )
    await memory.stop_background_workers(drain=True)


if __name__ == "__main__":
    asyncio.run(main())
