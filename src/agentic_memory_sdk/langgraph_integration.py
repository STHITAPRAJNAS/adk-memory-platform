from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Callable, Iterable, Sequence
import uuid

from .adk_integration import RemoteCompositeMemoryService
from .models import ExtractionMode, ReasoningTraceStep
from .service import CompositeMemoryService, Event, types

MemoryServiceLike = CompositeMemoryService | RemoteCompositeMemoryService

# Optional LangGraph BaseStore & Item imports (graceful fallback when langgraph is not installed)
try:
    from langgraph.store.base import BaseStore as _LGStoreBase  # type: ignore
    from langgraph.store.base import GetOp, Item, ListNamespacesOp, PutOp, SearchItem, SearchOp  # type: ignore

    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False

    class _LGStoreBase:  # type: ignore
        pass

    @dataclass
    class Item:  # type: ignore
        value: dict[str, Any]
        key: str
        namespace: tuple[str, ...]
        created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
        updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @dataclass
    class SearchItem(Item):  # type: ignore
        score: float | None = None

    GetOp = PutOp = SearchOp = ListNamespacesOp = Any  # type: ignore

# Optional LangChain Core imports (graceful fallback when langchain-core is not installed)
try:
    from langchain_core.chat_history import BaseChatMessageHistory as _LCChatHistoryBase  # type: ignore
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage  # type: ignore
    from langchain_core.tools import StructuredTool  # type: ignore

    HAS_LANGCHAIN_CORE = True
except ImportError:
    HAS_LANGCHAIN_CORE = False

    class _LCChatHistoryBase:  # type: ignore
        pass

    @dataclass
    class BaseMessage:  # type: ignore
        content: str
        type: str = "human"
        additional_kwargs: dict[str, Any] = field(default_factory=dict)

    class HumanMessage(BaseMessage):  # type: ignore
        def __init__(self, content: str, **kwargs: Any):
            super().__init__(content=content, type="human", additional_kwargs=kwargs)

    class AIMessage(BaseMessage):  # type: ignore
        def __init__(self, content: str, **kwargs: Any):
            super().__init__(content=content, type="ai", additional_kwargs=kwargs)

    class SystemMessage(BaseMessage):  # type: ignore
        def __init__(self, content: str, **kwargs: Any):
            super().__init__(content=content, type="system", additional_kwargs=kwargs)

    StructuredTool = None  # type: ignore


def _extract_message_role_and_text(msg: Any) -> tuple[str, str]:
    """Extracts `(role, text)` from a LangChain `BaseMessage`, OpenAI-style dict, or `(role, text)` tuple."""
    if isinstance(msg, tuple) and len(msg) == 2:
        return str(msg[0]), str(msg[1])
    if isinstance(msg, dict):
        role = str(msg.get("role") or msg.get("type") or msg.get("author") or "user")
        content = msg.get("content") or msg.get("text") or ""
        if isinstance(content, list):
            content = "\n".join(
                str(b.get("text", "")) if isinstance(b, dict) else str(b)
                for b in content
            )
        return role, str(content)
    role = str(getattr(msg, "type", None) or getattr(msg, "role", None) or "user")
    content = getattr(msg, "content", "")
    if isinstance(content, list):
        content = "\n".join(
            str(b.get("text", "")) if isinstance(b, dict) else str(b)
            for b in content
        )
    return role, str(content)


# =============================================================================
# 1. LangGraph `BaseStore` Implementation (`LangGraphCompositeMemoryStore`)
# =============================================================================


class LangGraphCompositeMemoryStore(_LGStoreBase):
    """
    Drop-in LangGraph `BaseStore` adapter (`builder.compile(store=LangGraphCompositeMemoryStore(...))`)
    backed by either in-process `CompositeMemoryService` or stateless `RemoteCompositeMemoryService`.

    Namespace Mapping Convention:
      - `namespace = ("acme:sre_agent", "alice_vp", ...)` -> `app_name="acme:sre_agent"`, `user_id="alice_vp"`
      - `namespace = ("users", "alice_vp")` or `("alice_vp",)` -> `app_name=default_app_name`, `user_id="alice_vp"`
      - `aput` / `put`: commits structured facts or conversation turns into Tier-1 Episodic Memory +
        Tier-2 Bi-Temporal Knowledge Graph (with PII scrubbing & Two-Bucket TBox validation).
      - `asearch` / `search`: executes 3-Tier Hybrid Recall (Playbooks + 2-Hop Bi-Temporal Graph + Episodes)
        and returns LangGraph `SearchItem` records.
    """

    def __init__(
        self,
        memory_service: MemoryServiceLike,
        *,
        default_app_name: str = "default:langgraph_app",
        default_user_id: str = "default_user",
        extraction_mode: ExtractionMode | str | None = None,
        background_commit: bool = False,
        segment_topically: bool = False,
        extract_atomic_facts: bool = False,
        retrieval_strategy: str = "harmonic_rrf",
    ):
        self.memory_service = memory_service
        self.default_app_name = default_app_name
        self.default_user_id = default_user_id
        self.extraction_mode = extraction_mode
        self.background_commit = background_commit
        self.segment_topically = segment_topically
        self.extract_atomic_facts = extract_atomic_facts
        self.retrieval_strategy = retrieval_strategy
        self._items: dict[tuple[tuple[str, ...], str], Item] = {}
        self.submitted_task_ids: list[str] = []

    def _resolve_app_and_user(
        self, namespace: tuple[str, ...] | Sequence[str]
    ) -> tuple[str, str]:
        ns = tuple(namespace)
        if not ns:
            return self.default_app_name, self.default_user_id
        if len(ns) >= 2 and ":" in ns[0]:
            return ns[0], ns[1]
        if len(ns) >= 2 and ns[0] in ("users", "user", "memories", "threads"):
            return self.default_app_name, ns[1]
        if len(ns) >= 2:
            return ns[0], ns[1]
        if ":" in ns[0]:
            return ns[0], self.default_user_id
        return self.default_app_name, ns[0]

    async def aput(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
        index: Any = None,
        *,
        ttl: float | None = None,
    ) -> None:
        ns = tuple(namespace)
        now = datetime.now(timezone.utc)
        existing = self._items.get((ns, key))
        created = existing.created_at if existing else now
        self._items[(ns, key)] = Item(
            value=value,
            key=key,
            namespace=ns,
            created_at=created,
            updated_at=now,
        )

        if index is False:
            return

        app_name, user_id = self._resolve_app_and_user(ns)
        text = (
            value.get("text")
            or value.get("content")
            or value.get("memory")
            or value.get("fact")
            or json.dumps(value)
        )
        author = str(value.get("author") or value.get("role") or "user")
        session_id = str(value.get("session_id") or value.get("thread_id") or key)
        mode = value.get("extraction_mode") or self.extraction_mode

        ev = Event(
            author=author,
            content=types.Content(
                role="user", parts=[types.Part.from_text(text=str(text))]
            ),
        )
        use_bg = bool(value.get("background", self.background_commit))
        seg_top = bool(value.get("segment_topically", self.segment_topically))
        ext_facts = bool(value.get("extract_atomic_facts", self.extract_atomic_facts))
        if use_bg and hasattr(self.memory_service, "enqueue_events_to_memory"):
            rec = await getattr(self.memory_service, "enqueue_events_to_memory")(
                app_name=app_name,
                user_id=user_id,
                events=[ev],
                session_id=session_id,
                extraction_mode=mode,
                segment_topically=seg_top,
                extract_atomic_facts=ext_facts,
            )
            tid = rec.get("task_id") if isinstance(rec, dict) else getattr(rec, "task_id", None)
            if tid:
                self.submitted_task_ids.append(str(tid))
        else:
            await self.memory_service.add_events_to_memory(
                app_name=app_name,
                user_id=user_id,
                events=[ev],
                session_id=session_id,
                extraction_mode=mode,
                segment_topically=seg_top,
                extract_atomic_facts=ext_facts,
            )

    async def aget(
        self,
        namespace: tuple[str, ...],
        key: str,
        *,
        refresh_ttl: bool | None = None,
    ) -> Item | None:
        return self._items.get((tuple(namespace), key))

    async def adelete(
        self,
        namespace: tuple[str, ...],
        key: str,
    ) -> None:
        self._items.pop((tuple(namespace), key), None)

    async def asearch(
        self,
        namespace_prefix: tuple[str, ...],
        *,
        query: str | None = None,
        filter: dict[str, Any] | None = None,
        limit: int = 10,
        offset: int = 0,
        refresh_ttl: bool | None = None,
    ) -> list[SearchItem]:
        ns_prefix = tuple(namespace_prefix)
        app_name, user_id = self._resolve_app_and_user(ns_prefix)
        if filter:
            app_name = str(filter.get("app_name", app_name))
            user_id = str(filter.get("user_id", user_id))
        as_of_iso = filter.get("as_of_iso") if filter else None
        max_hops = int(filter.get("max_hops", 2)) if filter else 2
        strategy = (
            str(filter.get("retrieval_strategy", self.retrieval_strategy))
            if filter
            else self.retrieval_strategy
        )

        if query:
            resp = await self.memory_service.search_memory(
                app_name=app_name,
                user_id=user_id,
                query=query,
                as_of_iso=as_of_iso,
                max_hops=max_hops,
                retrieval_strategy=strategy,
            )
            now_dt = datetime.now(timezone.utc)
            results: list[SearchItem] = []
            for idx, m in enumerate(resp.memories):
                text_val = ""
                if getattr(m, "content", None) and getattr(m.content, "parts", None):
                    text_val = "\n".join(
                        p.text for p in m.content.parts if getattr(p, "text", None)
                    )
                author = getattr(m, "author", None) or "memory"
                score = round(max(0.1, 1.0 - (idx * 0.08)), 3)
                results.append(
                    SearchItem(
                        namespace=ns_prefix or (app_name, user_id),
                        key=f"recalled_{idx}_{author}",
                        value={
                            "author": author,
                            "text": text_val,
                            "timestamp": getattr(m, "timestamp", None),
                            "as_of_iso": as_of_iso,
                        },
                        created_at=now_dt,
                        updated_at=now_dt,
                        score=score,
                    )
                )
            return results[offset : offset + limit]

        # When query is None, return matching in-memory items under namespace_prefix
        matched: list[SearchItem] = []
        for (item_ns, key), item in self._items.items():
            if item_ns[: len(ns_prefix)] == ns_prefix:
                matched.append(
                    SearchItem(
                        namespace=item.namespace,
                        key=key,
                        value=item.value,
                        created_at=item.created_at,
                        updated_at=item.updated_at,
                        score=1.0,
                    )
                )
        return matched[offset : offset + limit]

    async def alist_namespaces(
        self,
        *,
        prefix: tuple[str, ...] | None = None,
        suffix: tuple[str, ...] | None = None,
        max_depth: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[tuple[str, ...]]:
        seen: list[tuple[str, ...]] = []
        for ns, _ in self._items:
            if prefix and ns[: len(prefix)] != tuple(prefix):
                continue
            if suffix and ns[-len(suffix) :] != tuple(suffix):
                continue
            cand = ns[:max_depth] if max_depth is not None else ns
            if cand not in seen:
                seen.append(cand)
        return seen[offset : offset + limit]

    async def abatch(self, ops: Iterable[Any]) -> list[Any]:
        """
        Executes a batch of LangGraph `BaseStore` operations (`GetOp`, `PutOp`, `SearchOp`, `ListNamespacesOp`),
        coalescing multi-turn `PutOp` writes within the same `(app_name, user_id, session_id)` scope into
        a single atomic batch ingestion call (`segment_topically`, `extract_atomic_facts`, single-fetch reconciliation).
        """
        from collections import defaultdict

        op_list = list(ops)
        results: list[Any] = [None] * len(op_list)
        batched_puts: dict[tuple[str, str, str, Any, bool, bool, bool], list[Event]] = defaultdict(list)

        for idx, op in enumerate(op_list):
            op_cls = type(op).__name__
            if op_cls == "PutOp":
                ns = tuple(op.namespace)
                val = getattr(op, "value", None)
                if val is None:
                    await self.adelete(ns, op.key)
                    continue
                now = datetime.now(timezone.utc)
                existing = self._items.get((ns, op.key))
                self._items[(ns, op.key)] = Item(
                    value=val,
                    key=op.key,
                    namespace=ns,
                    created_at=existing.created_at if existing else now,
                    updated_at=now,
                )
                if getattr(op, "index", None) is False:
                    continue
                app_name, user_id = self._resolve_app_and_user(ns)
                text = (
                    val.get("text")
                    or val.get("content")
                    or val.get("memory")
                    or val.get("fact")
                    or json.dumps(val)
                )
                author = str(val.get("author") or val.get("role") or "user")
                session_id = str(val.get("session_id") or val.get("thread_id") or "lg_batch_session")
                mode = val.get("extraction_mode") or self.extraction_mode
                use_bg = bool(val.get("background", self.background_commit))
                seg_top = bool(val.get("segment_topically", self.segment_topically))
                ext_facts = bool(val.get("extract_atomic_facts", self.extract_atomic_facts))
                batched_puts[(app_name, user_id, session_id, mode, use_bg, seg_top, ext_facts)].append(
                    Event(
                        author=author,
                        content=types.Content(
                            role="user", parts=[types.Part.from_text(text=str(text))]
                        ),
                    )
                )

        for (
            app_name,
            user_id,
            session_id,
            mode,
            use_bg,
            seg_top,
            ext_facts,
        ), events_batch in batched_puts.items():
            if use_bg and hasattr(self.memory_service, "enqueue_events_to_memory"):
                rec = await getattr(self.memory_service, "enqueue_events_to_memory")(
                    app_name=app_name,
                    user_id=user_id,
                    events=events_batch,
                    session_id=session_id,
                    extraction_mode=mode,
                    segment_topically=seg_top,
                    extract_atomic_facts=ext_facts,
                )
                tid = rec.get("task_id") if isinstance(rec, dict) else getattr(rec, "task_id", None)
                if tid:
                    self.submitted_task_ids.append(str(tid))
            else:
                await self.memory_service.add_events_to_memory(
                    app_name=app_name,
                    user_id=user_id,
                    events=events_batch,
                    session_id=session_id,
                    extraction_mode=mode,
                    segment_topically=seg_top,
                    extract_atomic_facts=ext_facts,
                )

        for idx, op in enumerate(op_list):
            op_cls = type(op).__name__
            if op_cls == "GetOp":
                results[idx] = await self.aget(op.namespace, op.key)
            elif op_cls == "SearchOp":
                results[idx] = await self.asearch(
                    op.namespace_prefix,
                    query=getattr(op, "query", None),
                    filter=getattr(op, "filter", None),
                    limit=getattr(op, "limit", 10),
                    offset=getattr(op, "offset", 0),
                )
            elif op_cls == "ListNamespacesOp":
                results[idx] = await self.alist_namespaces(
                    max_depth=getattr(op, "max_depth", None),
                    limit=getattr(op, "limit", 100),
                    offset=getattr(op, "offset", 0),
                )
        return results

    def batch(self, ops: Iterable[Any]) -> list[Any]:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            raise RuntimeError(
                "Use async methods (`aget`, `aput`, `asearch`, `abatch`) inside an active event loop."
            )
        return asyncio.run(self.abatch(list(ops)))


# =============================================================================
# 2. LangGraph StateGraph Nodes (`create_langgraph_memory_nodes`)
# =============================================================================


@dataclass
class LangGraphMemoryNodes:
    """
    Pre-built async LangGraph `StateGraph` nodes for automatic 3-Tier Memory Recall,
    Pre-Flight Answerability Checking, Turn/Trace Commit, and Auto-Dreaming:
      - `recall_node(state, config=None)`
      - `commit_node(state, config=None)`
      - `check_answerable_node(state, config=None)`
      - `dream_node(state, config=None)`
    """

    recall_node: Callable[..., Any]
    commit_node: Callable[..., Any]
    check_answerable_node: Callable[..., Any]
    dream_node: Callable[..., Any]


def _extract_turn_events_and_paired_traces(
    messages: Sequence[Any],
) -> tuple[list[Event], list[ReasoningTraceStep]]:
    """
    Extracts non-system turn `Event`s and pairs `AIMessage.tool_calls` with their
    matching `ToolMessage` outputs (`tool_call_id`) from the active turn window.
    """
    # Slice from the latest user/human message onwards so multi-step ReAct loops capture
    # the user prompt, all intermediate tool calls + ToolMessage results, and final answer.
    start_idx = 0
    for idx in range(len(messages) - 1, -1, -1):
        role, _ = _extract_message_role_and_text(messages[idx])
        if role in ("user", "human"):
            start_idx = idx
            break
    window = list(messages[start_idx:])

    tool_outputs_by_id: dict[str, str] = {}
    for msg in window:
        role, txt = _extract_message_role_and_text(msg)
        tc_id = getattr(msg, "tool_call_id", None) or (
            msg.get("tool_call_id") if isinstance(msg, dict) else None
        )
        if (role == "tool" or tc_id) and tc_id:
            tool_outputs_by_id[str(tc_id)] = txt[:300]

    adk_events: list[Event] = []
    trace_steps: list[ReasoningTraceStep] = []
    for idx, msg in enumerate(window, start=1):
        role, text = _extract_message_role_and_text(msg)
        if role in ("system", "tool"):
            continue
        author = "user" if role in ("user", "human") else "agent"
        if text.strip():
            adk_events.append(
                Event(
                    author=author,
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=text)],
                    ),
                )
            )
        tool_calls = getattr(msg, "tool_calls", None) or (
            msg.get("tool_calls") if isinstance(msg, dict) else None
        )
        for t_idx, tc in enumerate(tool_calls or [], start=1):
            t_name = tc.get("name", "tool") if isinstance(tc, dict) else getattr(tc, "name", "tool")
            t_args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
            t_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            out_sum = (
                tool_outputs_by_id.get(str(t_id), "Executed via LangGraph tool node")
                if t_id
                else "Executed via LangGraph tool node"
            )
            trace_steps.append(
                ReasoningTraceStep(
                    step_index=idx * 10 + t_idx,
                    tool_name=str(t_name),
                    tool_input_summary=json.dumps(t_args, default=str)[:300],
                    tool_output_summary=out_sum,
                    touched_vertex_ids=[],
                )
            )
    return adk_events, trace_steps


def create_langgraph_memory_nodes(
    memory_service: MemoryServiceLike,
    *,
    default_app_name: str = "default:langgraph_app",
    default_user_id: str = "default_user",
    inject_system_message: bool = False,
    extraction_mode: ExtractionMode | str | None = None,
    background_commit: bool = False,
    segment_topically: bool = False,
    extract_atomic_facts: bool = False,
    retrieval_strategy: str = "harmonic_rrf",
) -> LangGraphMemoryNodes:
    """
    Builds ready-to-wire LangGraph `StateGraph` nodes (`recall_node`, `commit_node`,
    `check_answerable_node`, `dream_node`) compatible with `MessagesState` or custom state dicts.
    """

    def _extract_cfg(state: dict[str, Any], config: dict[str, Any] | None) -> tuple[str, str, str, str | None]:
        cfg = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
        app_name = str(
            state.get("app_name")
            or cfg.get("app_name")
            or default_app_name
        )
        user_id = str(
            state.get("user_id")
            or cfg.get("user_id")
            or default_user_id
        )
        session_id = str(
            state.get("session_id")
            or cfg.get("thread_id")
            or cfg.get("session_id")
            or "langgraph_thread"
        )
        as_of_iso = state.get("as_of_iso") or cfg.get("as_of_iso")
        return app_name, user_id, session_id, as_of_iso

    def _latest_user_query(state: dict[str, Any]) -> str:
        if state.get("query"):
            return str(state["query"])
        messages = state.get("messages") or []
        for msg in reversed(messages):
            role, text = _extract_message_role_and_text(msg)
            if role in ("user", "human") and text.strip():
                return text.strip()
        if messages:
            _, text = _extract_message_role_and_text(messages[-1])
            return text.strip()
        return ""

    async def recall_node(
        state: dict[str, Any], config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        app_name, user_id, _session_id, as_of_iso = _extract_cfg(state, config)
        query = _latest_user_query(state)
        if not query:
            return {"memory_context": "", "memory_blocks": []}

        resp = await memory_service.search_memory(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_iso,
            retrieval_strategy=str(state.get("retrieval_strategy") or retrieval_strategy),
        )
        blocks: list[str] = []
        for m in resp.memories:
            if getattr(m, "content", None) and getattr(m.content, "parts", None):
                text = "\n".join(
                    p.text for p in m.content.parts if getattr(p, "text", None)
                )
                if text:
                    blocks.append(text)
        combined = "\n\n".join(blocks)
        updates: dict[str, Any] = {
            "memory_context": combined,
            "memory_blocks": blocks,
        }
        if inject_system_message and combined:
            sys_msg = SystemMessage(
                content=(
                    "Ground your response in the following 3-Tier Composite Memory context "
                    "(Procedural Playbooks + Bi-Temporal Knowledge Graph + Episodic Memory):\n\n"
                    f"{combined}"
                )
            )
            updates["messages"] = [sys_msg, *(state.get("messages") or [])]
        return updates

    async def check_answerable_node(
        state: dict[str, Any], config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        app_name, user_id, _session_id, as_of_iso = _extract_cfg(state, config)
        query = _latest_user_query(state)
        if not query or not hasattr(memory_service, "check_answerable"):
            return {"answerability": {"answerable": False, "status": "UNANSWERABLE", "coverage_score": 0.0}}
        res = await getattr(memory_service, "check_answerable")(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_iso,
        )
        return {"answerability": res}

    async def commit_node(
        state: dict[str, Any], config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        app_name, user_id, session_id, _ = _extract_cfg(state, config)
        messages = state.get("messages") or []
        adk_events, trace_steps = _extract_turn_events_and_paired_traces(messages)
        task_ids: list[str] = []
        eff_mode = state.get("extraction_mode") or extraction_mode
        use_bg = bool(state.get("background_commit", background_commit))

        if adk_events:
            if use_bg and hasattr(memory_service, "enqueue_events_to_memory"):
                rec = await getattr(memory_service, "enqueue_events_to_memory")(
                    app_name=app_name,
                    user_id=user_id,
                    events=adk_events,
                    session_id=session_id,
                    extraction_mode=eff_mode,
                    segment_topically=segment_topically,
                    extract_atomic_facts=extract_atomic_facts,
                )
                tid = rec.get("task_id") if isinstance(rec, dict) else getattr(rec, "task_id", None)
                if tid:
                    task_ids.append(str(tid))
            else:
                await memory_service.add_events_to_memory(
                    app_name=app_name,
                    user_id=user_id,
                    events=adk_events,
                    session_id=session_id,
                    extraction_mode=eff_mode,
                    segment_topically=segment_topically,
                    extract_atomic_facts=extract_atomic_facts,
                )
        if trace_steps:
            run_id = f"lg_run_{uuid.uuid4().hex[:10]}"
            if use_bg and hasattr(memory_service, "enqueue_decision_trace"):
                rec_tr = await getattr(memory_service, "enqueue_decision_trace")(
                    app_name=app_name,
                    user_id=user_id,
                    run_id=run_id,
                    session_id=session_id,
                    steps=trace_steps,
                )
                tid = rec_tr.get("task_id") if isinstance(rec_tr, dict) else getattr(rec_tr, "task_id", None)
                if tid:
                    task_ids.append(str(tid))
            else:
                await memory_service.record_decision_trace(
                    app_name=app_name,
                    user_id=user_id,
                    run_id=run_id,
                    session_id=session_id,
                    steps=trace_steps,
                )
        return {
            "memory_committed_events": len(adk_events),
            "memory_recorded_traces": len(trace_steps),
            "memory_task_ids": task_ids,
        }

    async def dream_node(
        state: dict[str, Any], config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        app_name, _user_id, _session_id, _ = _extract_cfg(state, config)
        wait = not bool(state.get("background_commit", background_commit))
        if hasattr(memory_service, "trigger_auto_dream"):
            rep = await getattr(memory_service, "trigger_auto_dream")(
                app_name=app_name, wait=wait
            )
            return {"auto_dream_report": rep}
        if wait and hasattr(memory_service, "run_auto_dream_cycle"):
            rep_obj = await getattr(memory_service, "run_auto_dream_cycle")(
                triggered_by="langgraph_node", app_name=app_name
            )
            return {"auto_dream_report": rep_obj.model_dump()}
        rec = await getattr(memory_service, "enqueue_auto_dream")(
            app_name=app_name, triggered_by="langgraph_node"
        )
        return {"auto_dream_report": rec.model_dump()}

    return LangGraphMemoryNodes(
        recall_node=recall_node,
        commit_node=commit_node,
        check_answerable_node=check_answerable_node,
        dream_node=dream_node,
    )


@dataclass
class LangGraphModelHooks:
    """
    Native `pre_model_hook` + `post_model_hook` bundle for `langgraph.prebuilt.create_react_agent`:
      `agent = create_react_agent(model, tools, store=lg_store, pre_model_hook=hooks.pre_model_hook, post_model_hook=hooks.post_model_hook)`
    """

    pre_model_hook: Callable[..., Any]
    post_model_hook: Callable[..., Any]
    submitted_task_ids: list[str]


def create_langgraph_model_hooks(
    memory_service: MemoryServiceLike,
    *,
    default_app_name: str = "default:langgraph_app",
    default_user_id: str = "default_user",
    background_commit: bool = True,
    extraction_mode: ExtractionMode | str | None = None,
    segment_topically: bool = False,
    extract_atomic_facts: bool = False,
    retrieval_strategy: str = "harmonic_rrf",
    max_hops: int = 2,
) -> LangGraphModelHooks:
    """
    Creates zero-boilerplate LangGraph `pre_model_hook` and `post_model_hook` callables
    for `langgraph.prebuilt.create_react_agent`:
      - `pre_model_hook`: recalls 3-Tier Composite Memory for the active user query and returns
        `{"llm_input_messages": [SystemMessage(memory_context), *messages]}` without mutating
        persistent state messages.
      - `post_model_hook`: when the model emits its final turn response (no pending `tool_calls`),
        automatically extracts the full turn + paired `AIMessage.tool_calls <-> ToolMessage`
        trajectories and commits them via `BackgroundTaskManager` (or inline).
    """
    cached_context_by_turn: dict[tuple[str, str, str], str] = {}
    committed_turns: set[tuple[str, str, int]] = set()
    submitted_task_ids: list[str] = []

    def _cfg(state: dict[str, Any], config: dict[str, Any] | None) -> tuple[str, str, str]:
        cfg = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
        app_name = str(state.get("app_name") or cfg.get("app_name") or default_app_name)
        user_id = str(state.get("user_id") or cfg.get("user_id") or default_user_id)
        session_id = str(
            state.get("session_id")
            or cfg.get("thread_id")
            or cfg.get("session_id")
            or "langgraph_react_thread"
        )
        return app_name, user_id, session_id

    async def pre_model_hook(
        state: dict[str, Any], config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        app_name, user_id, session_id = _cfg(state, config)
        messages = list(state.get("messages") or [])
        query = ""
        for msg in reversed(messages):
            role, txt = _extract_message_role_and_text(msg)
            if role in ("user", "human") and txt.strip():
                query = txt.strip()
                break
        if not query:
            return {"llm_input_messages": messages}

        cache_key = (app_name, session_id, query)
        if cache_key in cached_context_by_turn:
            combined = cached_context_by_turn[cache_key]
        else:
            resp = await memory_service.search_memory(
                app_name=app_name,
                user_id=user_id,
                query=query,
                max_hops=max_hops,
                retrieval_strategy=retrieval_strategy,
            )
            blocks = []
            for m in resp.memories:
                if getattr(m, "content", None) and getattr(m.content, "parts", None):
                    txt = "\n".join(
                        p.text for p in m.content.parts if getattr(p, "text", None)
                    )
                    if txt:
                        blocks.append(txt)
            combined = "\n\n".join(blocks)
            cached_context_by_turn[cache_key] = combined
            if len(cached_context_by_turn) > 512:
                cached_context_by_turn.clear()

        if not combined:
            return {"llm_input_messages": messages}

        mem_sys = SystemMessage(
            content=(
                "Ground your response in the following 3-Tier Composite Memory context "
                "(Working Memory + Procedural Playbooks + Bi-Temporal Knowledge Graph + Episodic Memory):\n\n"
                f"{combined}"
            )
        )
        return {"llm_input_messages": [mem_sys, *messages]}

    async def post_model_hook(
        state: dict[str, Any], config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        if not messages:
            return {}
        last_msg = messages[-1]
        pending_tcs = getattr(last_msg, "tool_calls", None) or (
            last_msg.get("tool_calls") if isinstance(last_msg, dict) else None
        )
        # Wait until the ReAct tool loop completes and emits the final assistant message
        if pending_tcs:
            return {}

        app_name, user_id, session_id = _cfg(state, config)
        dedup_key = (app_name, session_id, len(messages))
        if dedup_key in committed_turns:
            return {}
        committed_turns.add(dedup_key)

        adk_events, trace_steps = _extract_turn_events_and_paired_traces(messages)
        if adk_events:
            if background_commit and hasattr(memory_service, "enqueue_events_to_memory"):
                rec = await getattr(memory_service, "enqueue_events_to_memory")(
                    app_name=app_name,
                    user_id=user_id,
                    events=adk_events,
                    session_id=session_id,
                    extraction_mode=extraction_mode,
                    segment_topically=segment_topically,
                    extract_atomic_facts=extract_atomic_facts,
                )
                tid = rec.get("task_id") if isinstance(rec, dict) else getattr(rec, "task_id", None)
                if tid:
                    submitted_task_ids.append(str(tid))
            else:
                await memory_service.add_events_to_memory(
                    app_name=app_name,
                    user_id=user_id,
                    events=adk_events,
                    session_id=session_id,
                    extraction_mode=extraction_mode,
                    segment_topically=segment_topically,
                    extract_atomic_facts=extract_atomic_facts,
                )
        if trace_steps:
            run_id = f"lg_hook_{uuid.uuid4().hex[:10]}"
            if background_commit and hasattr(memory_service, "enqueue_decision_trace"):
                rec_tr = await getattr(memory_service, "enqueue_decision_trace")(
                    app_name=app_name,
                    user_id=user_id,
                    run_id=run_id,
                    session_id=session_id,
                    steps=trace_steps,
                )
                tid = rec_tr.get("task_id") if isinstance(rec_tr, dict) else getattr(rec_tr, "task_id", None)
                if tid:
                    submitted_task_ids.append(str(tid))
            else:
                await memory_service.record_decision_trace(
                    app_name=app_name,
                    user_id=user_id,
                    run_id=run_id,
                    session_id=session_id,
                    steps=trace_steps,
                )
        return {}

    return LangGraphModelHooks(
        pre_model_hook=pre_model_hook,
        post_model_hook=post_model_hook,
        submitted_task_ids=submitted_task_ids,
    )


# =============================================================================
# 3. LangGraph / LangChain Toolset (`get_langgraph_memory_tools`)
# =============================================================================


class _CompatibleAsyncTool:
    """Lightweight tool wrapper matching LangChain's `BaseTool` / `StructuredTool` interface when `langchain-core` is absent."""

    def __init__(self, fn: Callable[..., Any], name: str, description: str):
        self.coroutine = fn
        self.func = fn
        self.name = name
        self.description = description
        self.__name__ = name
        self.__doc__ = description

    async def ainvoke(self, input_data: dict[str, Any] | str, **kwargs: Any) -> Any:
        if isinstance(input_data, dict):
            return await self.coroutine(**input_data)
        return await self.coroutine(input_data)

    def invoke(self, input_data: dict[str, Any] | str, **kwargs: Any) -> Any:
        return asyncio.run(self.ainvoke(input_data, **kwargs))

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return await self.coroutine(*args, **kwargs)


def _wrap_langchain_tool(fn: Callable[..., Any], name: str, description: str) -> Any:
    if HAS_LANGCHAIN_CORE and StructuredTool is not None:
        return StructuredTool.from_function(
            coroutine=fn,
            name=name,
            description=description,
        )
    return _CompatibleAsyncTool(fn=fn, name=name, description=description)


def get_langgraph_memory_tools(
    memory_service: MemoryServiceLike,
    default_app_name: str = "default:langgraph_app",
    default_user_id: str = "default_user",
) -> list[Any]:
    """
    Returns ready-to-bind LangGraph / LangChain tools (`StructuredTool` when `langchain-core`
    is installed, or compatible callable tool objects with `.ainvoke()` / `.name` / `.description`):
      1. `recall_memory_context`
      2. `check_memory_answerable`
      3. `commit_memory_episode`
      4. `register_memory_playbook`
      5. `record_memory_decision_trace`
    """

    async def recall_memory_context(
        query: str,
        as_of_timestamp: str | None = None,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Recall 3-Tier Composite Memory (Procedural Playbooks + Bi-Temporal Knowledge Graph + Episodic Memory)."""
        resp = await memory_service.search_memory(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_timestamp,
        )
        blocks = []
        for m in resp.memories:
            if getattr(m, "content", None) and getattr(m.content, "parts", None):
                text = "\n".join(
                    p.text for p in m.content.parts if getattr(p, "text", None)
                )
                blocks.append({"author": m.author, "timestamp": m.timestamp, "text": text})
        return {"query": query, "as_of": as_of_timestamp, "memories": blocks}

    async def check_memory_answerable(
        query: str,
        as_of_timestamp: str | None = None,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Pre-flight coverage check: verify whether the governed ontology and 3-Tier Memory cover the concepts in `query`."""
        return await memory_service.check_answerable(
            app_name=app_name,
            user_id=user_id,
            query=query,
            as_of_iso=as_of_timestamp,
        )

    async def commit_memory_episode(
        fact_or_observation: str,
        extraction_mode: str | None = None,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Commit an interaction turn or domain observation into Episodic Memory and the Bi-Temporal Knowledge Graph."""
        ev = Event(
            author="agent",
            content=types.Content(
                role="user", parts=[types.Part.from_text(text=fact_or_observation)]
            ),
        )
        await memory_service.add_events_to_memory(
            app_name=app_name,
            user_id=user_id,
            events=[ev],
            extraction_mode=extraction_mode,
        )
        return {"status": "committed", "app_name": app_name}

    async def register_memory_playbook(
        trigger_intent: str,
        workflow_steps: list[str],
        resolution_summary: str,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Register or reinforce a reusable Tier-3 Procedural Playbook (`trigger_intent -> workflow_steps`)."""
        res = await memory_service.register_playbook(
            app_name=app_name,
            user_id=user_id,
            trigger_intent=trigger_intent,
            workflow_steps=workflow_steps,
            resolution_summary=resolution_summary,
        )
        if isinstance(res, dict):
            return res
        return {
            "status": "registered",
            "playbook_id": res.playbook_id,
            "success_count": res.success_count,
            "namespace": res.namespace,
        }

    async def record_memory_decision_trace(
        tool_name: str,
        input_summary: str,
        output_summary: str,
        referenced_entities: list[str] | None = None,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Record a Tier-3 Procedural Reasoning Trace step (`AgentRun -> ToolCall -> Entity`)."""
        run_id = f"lg_trace_{uuid.uuid4().hex[:10]}"
        step = ReasoningTraceStep(
            step_index=1,
            tool_name=tool_name,
            tool_input_summary=input_summary,
            tool_output_summary=output_summary,
            touched_vertex_ids=referenced_entities or [],
        )
        await memory_service.record_decision_trace(
            app_name=app_name,
            user_id=user_id,
            run_id=run_id,
            session_id="langgraph_tool_trace",
            steps=[step],
        )
        return {"status": "recorded", "run_id": run_id}

    async def ingest_memory_document(
        document_title: str,
        content: str,
        filename: str = "runbook.md",
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Ingest a structured document or Markdown SOP runbook into Episodic Memory, Ontology Graph, and Procedural Playbooks."""
        res = await getattr(memory_service, "ingest_document")(
            app_name=app_name,
            user_id=user_id,
            document_title=document_title,
            content=content,
            filename=filename,
        )
        return res if isinstance(res, dict) else res.model_dump()

    async def edit_working_memory_block(
        label: str,
        value: str,
        mode: str = "replace",
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Pin, replace, or append a Letta-style Core Working Memory block (`label` -> `value`)."""
        if hasattr(memory_service, "async_upsert_working_memory_block"):
            blk = await getattr(memory_service, "async_upsert_working_memory_block")(
                app_name=app_name, user_id=user_id, label=label, value=value, mode=mode
            )
            return blk.model_dump()
        return await getattr(memory_service, "upsert_working_memory_block")(
            app_name=app_name, user_id=user_id, label=label, value=value, mode=mode
        )

    async def trigger_memory_dream(
        wait: bool = False,
        app_name: str = default_app_name,
    ) -> dict[str, Any]:
        """Trigger or enqueue an Auto-Dreaming cognitive consolidation cycle."""
        if hasattr(memory_service, "trigger_auto_dream"):
            return await getattr(memory_service, "trigger_auto_dream")(
                app_name=app_name, wait=wait
            )
        if wait and hasattr(memory_service, "run_auto_dream_cycle"):
            rep = await getattr(memory_service, "run_auto_dream_cycle")(
                triggered_by="langgraph_tool", app_name=app_name
            )
            return rep.model_dump()
        rec = await getattr(memory_service, "enqueue_auto_dream")(
            app_name=app_name, triggered_by="langgraph_tool"
        )
        return rec.model_dump()

    return [
        _wrap_langchain_tool(
            recall_memory_context,
            "recall_memory_context",
            recall_memory_context.__doc__ or "",
        ),
        _wrap_langchain_tool(
            check_memory_answerable,
            "check_memory_answerable",
            check_memory_answerable.__doc__ or "",
        ),
        _wrap_langchain_tool(
            commit_memory_episode,
            "commit_memory_episode",
            commit_memory_episode.__doc__ or "",
        ),
        _wrap_langchain_tool(
            register_memory_playbook,
            "register_memory_playbook",
            register_memory_playbook.__doc__ or "",
        ),
        _wrap_langchain_tool(
            record_memory_decision_trace,
            "record_memory_decision_trace",
            record_memory_decision_trace.__doc__ or "",
        ),
        _wrap_langchain_tool(
            ingest_memory_document,
            "ingest_memory_document",
            ingest_memory_document.__doc__ or "",
        ),
        _wrap_langchain_tool(
            edit_working_memory_block,
            "edit_working_memory_block",
            edit_working_memory_block.__doc__ or "",
        ),
        _wrap_langchain_tool(
            trigger_memory_dream,
            "trigger_memory_dream",
            trigger_memory_dream.__doc__ or "",
        ),
    ]


# =============================================================================
# 4. LangChain `BaseChatMessageHistory` Adapter (`CompositeMemoryChatMessageHistory`)
# =============================================================================


class CompositeMemoryChatMessageHistory(_LCChatHistoryBase):
    """
    LangChain `BaseChatMessageHistory` implementation backed by `CompositeMemoryService`
    or `RemoteCompositeMemoryService` (usable with `RunnableWithMessageHistory`).
    """

    def __init__(
        self,
        memory_service: MemoryServiceLike,
        *,
        app_name: str,
        user_id: str,
        session_id: str = "default_session",
        extraction_mode: ExtractionMode | str | None = None,
    ):
        self.memory_service = memory_service
        self.app_name = app_name
        self.user_id = user_id
        self.session_id = session_id
        self.extraction_mode = extraction_mode
        self.messages: list[BaseMessage] = []

    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        adk_events: list[Event] = []
        for m in messages:
            self.messages.append(m)
            role, text = _extract_message_role_and_text(m)
            if not text.strip():
                continue
            author = "user" if role in ("user", "human") else "agent"
            adk_events.append(
                Event(
                    author=author,
                    content=types.Content(
                        role="user", parts=[types.Part.from_text(text=text)]
                    ),
                )
            )
        if adk_events:
            await self.memory_service.add_events_to_memory(
                app_name=self.app_name,
                user_id=self.user_id,
                events=adk_events,
                session_id=self.session_id,
                extraction_mode=self.extraction_mode,
            )

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        asyncio.run(self.aadd_messages(messages))

    async def aget_messages(self, query: str = "recent conversation history") -> list[BaseMessage]:
        if self.messages:
            return list(self.messages)
        resp = await self.memory_service.search_memory(
            app_name=self.app_name,
            user_id=self.user_id,
            query=query,
        )
        hydrated: list[BaseMessage] = []
        for m in resp.memories:
            text_val = ""
            if getattr(m, "content", None) and getattr(m.content, "parts", None):
                text_val = "\n".join(
                    p.text for p in m.content.parts if getattr(p, "text", None)
                )
            author = getattr(m, "author", None) or "user"
            if author in ("user", "human"):
                hydrated.append(HumanMessage(content=text_val))
            else:
                hydrated.append(AIMessage(content=text_val))
        return hydrated

    async def aclear(self) -> None:
        self.messages.clear()
        await self.memory_service.purge_user_lineage(
            app_name=self.app_name, user_id=self.user_id
        )

    def clear(self) -> None:
        asyncio.run(self.aclear())
