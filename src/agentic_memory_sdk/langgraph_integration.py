from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Callable, Iterable, Mapping, Sequence
import uuid

from .adapters.session_stores import StaleSessionRevisionError
from .adk_integration import RemoteCompositeMemoryService
from .models import ActiveSessionTurn, ExtractionMode, ManagedSessionRecord, ReasoningTraceStep
from .service import CompositeMemoryService, Event, types

MemoryServiceLike = CompositeMemoryService | RemoteCompositeMemoryService

# Optional LangGraph BaseStore, Item & InMemorySaver imports (graceful fallback when langgraph is not installed)
try:
    from langgraph.checkpoint.memory import InMemorySaver as _LGInMemorySaver  # type: ignore
    from langgraph.store.base import BaseStore as _LGStoreBase  # type: ignore
    from langgraph.store.base import GetOp, Item, ListNamespacesOp, PutOp, SearchItem, SearchOp  # type: ignore

    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False

    class _LGStoreBase:  # type: ignore
        pass

    class _LGInMemorySaver:  # type: ignore
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.storage: dict[str, Any] = {}
            self.writes: dict[Any, Any] = {}
            self.blobs: dict[Any, Any] = {}
            self.transcripts: dict[Any, Any] = {}
            self.transcript_entries: dict[Any, Any] = {}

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
        self._episode_ids_by_key: dict[tuple[tuple[str, ...], str], str] = {}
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
        value: Mapping[str, Any],
        index: Any = None,
        *,
        ttl: Any = None,
    ) -> None:
        ns = tuple(namespace)
        val_dict = dict(value)
        now = datetime.now(timezone.utc)
        existing = self._items.get((ns, key))
        created = existing.created_at if existing else now
        self._items[(ns, key)] = Item(
            value=val_dict,
            key=key,
            namespace=ns,
            created_at=created,
            updated_at=now,
        )

        if index is False:
            return

        app_name, user_id = self._resolve_app_and_user(ns)
        text = (
            val_dict.get("text")
            or val_dict.get("content")
            or val_dict.get("memory")
            or val_dict.get("fact")
            or json.dumps(val_dict)
        )
        author = str(val_dict.get("author") or val_dict.get("role") or "user")
        session_id = str(val_dict.get("session_id") or val_dict.get("thread_id") or key)
        mode = val_dict.get("extraction_mode") or self.extraction_mode

        prior_ep_id = self._episode_ids_by_key.get((ns, key))
        if (
            existing is not None
            and prior_ep_id is None
            and hasattr(self.memory_service, "list_user_memories")
        ):
            stored_mems = await getattr(self.memory_service, "list_user_memories")(
                app_name, user_id, limit=250
            )
            for sm in stored_mems:
                if (sm.get("metadata") or {}).get("langgraph_store_key") == key:
                    prior_ep_id = str(sm["episode_id"])
                    self._episode_ids_by_key[(ns, key)] = prior_ep_id
                    break

        if prior_ep_id and hasattr(self.memory_service, "edit_user_memory"):
            await getattr(self.memory_service, "edit_user_memory")(
                app_name,
                user_id,
                prior_ep_id,
                str(text),
                actor="langgraph_store",
                reason=f"LangGraph BaseStore aput overwrite for key '{key}'",
            )
            return

        ev = Event(
            author=author,
            content=types.Content(
                role="user", parts=[types.Part.from_text(text=str(text))]
            ),
        )
        use_bg = bool(value.get("background", self.background_commit))
        seg_top = bool(value.get("segment_topically", self.segment_topically))
        ext_facts = bool(value.get("extract_atomic_facts", self.extract_atomic_facts))
        store_meta = {"langgraph_store_key": key}
        if use_bg and hasattr(self.memory_service, "enqueue_events_to_memory"):
            rec = await getattr(self.memory_service, "enqueue_events_to_memory")(
                app_name=app_name,
                user_id=user_id,
                events=[ev],
                session_id=session_id,
                custom_metadata=store_meta,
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
                custom_metadata=store_meta,
                extraction_mode=mode,
                segment_topically=seg_top,
                extract_atomic_facts=ext_facts,
            )
            if hasattr(self.memory_service, "list_user_memories"):
                stored_after = await getattr(self.memory_service, "list_user_memories")(
                    app_name, user_id, limit=50
                )
                for sm in stored_after:
                    if (sm.get("metadata") or {}).get("langgraph_store_key") == key:
                        self._episode_ids_by_key[(ns, key)] = str(sm["episode_id"])
                        break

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
        ns = tuple(namespace)
        self._items.pop((ns, key), None)
        ep_id = self._episode_ids_by_key.pop((ns, key), None)
        app_name, user_id = self._resolve_app_and_user(ns)
        if ep_id is None and hasattr(self.memory_service, "list_user_memories"):
            stored_mems = await getattr(self.memory_service, "list_user_memories")(
                app_name, user_id, limit=250
            )
            for sm in stored_mems:
                if (sm.get("metadata") or {}).get("langgraph_store_key") == key:
                    ep_id = str(sm["episode_id"])
                    break
        if ep_id and hasattr(self.memory_service, "delete_user_memory"):
            try:
                await getattr(self.memory_service, "delete_user_memory")(
                    app_name,
                    user_id,
                    ep_id,
                    actor="langgraph_store",
                    reason=f"LangGraph BaseStore adelete for key '{key}'",
                )
            except ValueError:
                pass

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
            topics_f = filter.get("topics") if filter else None
            entities_f = filter.get("entities") if filter else None
            created_after_f = filter.get("created_after") if filter else None
            created_before_f = filter.get("created_before") if filter else None
            session_id_f = filter.get("session_id") if filter else None
            recency_w_f = filter.get("recency_weight") if filter else None
            recency_hl_f = filter.get("recency_half_life_days") if filter else None
            decay_mode_f = filter.get("decay_mode") if filter else None
            record_reh_f = filter.get("record_rehearsal") if filter else None
            resp = await self.memory_service.search_memory(
                app_name=app_name,
                user_id=user_id,
                query=query,
                as_of_iso=as_of_iso,
                max_hops=max_hops,
                retrieval_strategy=strategy,
                topics=topics_f,
                entities=entities_f,
                created_after=created_after_f,
                created_before=created_before_f,
                session_id=session_id_f,
                recency_weight=recency_w_f,
                recency_half_life_days=recency_hl_f,
                decay_mode=decay_mode_f,
                record_rehearsal=record_reh_f,
            )
            now_dt = datetime.now(timezone.utc)
            results: list[SearchItem] = []
            for idx, m in enumerate(resp.memories):
                text_val = ""
                if getattr(m, "content", None) and getattr(m.content, "parts", None):
                    text_val = "\n".join(
                        str(p.text) for p in (m.content.parts or []) if getattr(p, "text", None)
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
        batched_puts: dict[tuple[str, str, str, Any, bool, bool, bool], list[tuple[tuple[str, ...], str, Event]]] = defaultdict(list)

        for idx, op in enumerate(op_list):
            op_cls = type(op).__name__
            if op_cls == "PutOp":
                ns = tuple(op.namespace)
                val = getattr(op, "value", None)
                if val is None:
                    await self.adelete(ns, op.key)
                    continue
                if ns in [k[0] for k in self._items if k == (ns, op.key)]:
                    await self.aput(ns, op.key, val, index=getattr(op, "index", None))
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
                    (
                        ns,
                        str(op.key),
                        Event(
                            author=author,
                            content=types.Content(
                                role="user", parts=[types.Part.from_text(text=str(text))]
                            ),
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
        ), put_triples in batched_puts.items():
            events_batch = [ev for (_ns, _k, ev) in put_triples]
            batch_meta = (
                {"langgraph_store_key": put_triples[0][1]}
                if len(put_triples) == 1
                else {
                    "langgraph_store_keys": [k for (_ns, k, _ev) in put_triples]
                }
            )
            if use_bg and hasattr(self.memory_service, "enqueue_events_to_memory"):
                rec = await getattr(self.memory_service, "enqueue_events_to_memory")(
                    app_name=app_name,
                    user_id=user_id,
                    events=events_batch,
                    session_id=session_id,
                    custom_metadata=batch_meta,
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
                    custom_metadata=batch_meta,
                    extraction_mode=mode,
                    segment_topically=seg_top,
                    extract_atomic_facts=ext_facts,
                )
                if hasattr(self.memory_service, "list_user_memories"):
                    stored_after = await getattr(self.memory_service, "list_user_memories")(
                        app_name, user_id, limit=max(50, len(put_triples) * 3)
                    )
                    by_norm_txt: dict[str, str] = {}
                    for sm in stored_after:
                        s_meta = sm.get("metadata") or {}
                        if s_meta.get("langgraph_store_key"):
                            for p_ns, p_k, _p_ev in put_triples:
                                if p_k == s_meta.get("langgraph_store_key"):
                                    self._episode_ids_by_key[(p_ns, p_k)] = str(sm["episode_id"])
                        norm_s = " ".join(str(sm.get("content_text") or "").strip().lower().split())
                        if norm_s:
                            by_norm_txt.setdefault(norm_s, str(sm["episode_id"]))
                    for p_ns, p_k, p_ev in put_triples:
                        if (p_ns, p_k) not in self._episode_ids_by_key:
                            p_content = getattr(p_ev, "content", None)
                            p_parts = (
                                (getattr(p_content, "parts", None) or [])
                                if p_content is not None
                                else []
                            )
                            ev_txt = "\n".join(
                                str(pt.text)
                                for pt in p_parts
                                if getattr(pt, "text", None)
                            )
                            norm_ev = " ".join(ev_txt.strip().lower().split())
                            if norm_ev in by_norm_txt:
                                self._episode_ids_by_key[(p_ns, p_k)] = by_norm_txt[norm_ev]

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
                    str(p.text) for p in (m.content.parts or []) if getattr(p, "text", None)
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
    cached_context_by_turn: dict[tuple[str, str, str, str], str] = {}
    committed_turns: set[tuple[str, str, str, int]] = set()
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

        cache_key = (app_name, user_id, session_id, query)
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
                        str(p.text) for p in (m.content.parts or []) if getattr(p, "text", None)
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
        dedup_key = (app_name, user_id, session_id, len(messages))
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
                    str(p.text) for p in (m.content.parts or []) if getattr(p, "text", None)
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

    async def hydrate_memory_prompt(
        query: str,
        session_id: str | None = None,
        max_tokens: int = 2000,
        app_name: str = default_app_name,
        user_id: str = default_user_id,
    ) -> dict[str, Any]:
        """Hydrate a single-call token-budgeted 5-layer prompt (Working Blocks + Playbooks + Bi-Temporal Graph + Recency Episodes + Rolling Session)."""
        res = await getattr(memory_service, "hydrate_session_prompt")(
            app_name=app_name,
            user_id=user_id,
            query=query,
            session_id=session_id,
            max_tokens=max_tokens,
        )
        return res if isinstance(res, dict) else res.model_dump()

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
        _wrap_langchain_tool(
            hydrate_memory_prompt,
            "hydrate_memory_prompt",
            hydrate_memory_prompt.__doc__ or "",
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
                    str(p.text) for p in (m.content.parts or []) if getattr(p, "text", None)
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


# =============================================================================
# 5. Durable Multi-Pod LangGraph Checkpointer (`CompositeLangGraphCheckpointer`)
# =============================================================================


class CompositeLangGraphCheckpointer(_LGInMemorySaver):
    """
    Durable Multi-Pod LangGraph `BaseCheckpointSaver` (`create_react_agent(..., checkpointer=..., store=...)`)
    backed by `CompositeMemoryService` (PostgreSQL RLS / Redis TTL / InMemory) or `RemoteCompositeMemoryService`.

    - Encodes LangGraph `JsonPlusSerializer` typed byte blobs into 100% safe JSON + base64
      (`ManagedSessionRecord.checkpoint_blob_b64`) with zero `pickle` deserialization surface.
    - Hydrates thread checkpoints transparently across stateless replicas (`aget_tuple`, `alist`, `aput`, `aput_writes`, `adelete_thread`).
    - Maintains rolling session summary compaction and automatically promotes delta conversation
      messages (`channel_values['messages']`) into 4-Tier Long-Term Memory every `consolidate_every_n_messages` turns.
    """

    def __init__(
        self,
        memory_service: MemoryServiceLike,
        *,
        default_app_name: str = "default:langgraph_app",
        default_user_id: str = "default_user",
        ttl_seconds: int | None = None,
        max_verbatim_messages: int = 12,
        consolidate_every_n_messages: int = 4,
        consolidate_in_background: bool = False,
        serde: Any = None,
    ) -> None:
        if HAS_LANGGRAPH:
            super().__init__(serde=serde)
        else:
            super().__init__()
        self.memory_service = memory_service
        self.default_app_name = default_app_name
        self.default_user_id = default_user_id
        self.ttl_seconds = ttl_seconds
        self.max_verbatim_messages = max_verbatim_messages
        self.consolidate_every_n_messages = consolidate_every_n_messages
        self.consolidate_in_background = consolidate_in_background
        self._loaded_threads: set[tuple[str, str, str]] = set()
        self._thread_locks: dict[tuple[str, str, str], asyncio.Lock] = {}
        self._thread_scopes: dict[str, tuple[str, str]] = {}

    def _get_thread_lock(self, config: Any) -> asyncio.Lock:
        scope_key = self._resolve_scope(config)
        lock = self._thread_locks.get(scope_key)
        if lock is None:
            lock = asyncio.Lock()
            self._thread_locks[scope_key] = lock
        return lock

    def _resolve_scope(self, config: Any) -> tuple[str, str, str]:
        cfg = (config or {}).get("configurable") or {}
        app_name = str(cfg.get("app_name") or self.default_app_name)
        user_id = str(cfg.get("user_id") or self.default_user_id)
        thread_id = str(cfg.get("thread_id") or "default_thread")
        return app_name, user_id, thread_id

    @staticmethod
    def _encode_typed_blob(tb: tuple[str, bytes]) -> list[str]:
        import base64

        return [tb[0], base64.b64encode(tb[1]).decode("ascii")]

    @staticmethod
    def _decode_typed_blob(arr: Sequence[str]) -> tuple[str, bytes]:
        import base64

        return (str(arr[0]), base64.b64decode(arr[1].encode("ascii")))

    def _serialize_thread_state(self, thread_id: str) -> str:
        import base64

        ns_map: dict[str, Any] = {}
        for ns, cp_dict in (self.storage.get(thread_id) or {}).items():
            ns_map[ns] = {
                cp_id: [
                    self._encode_typed_blob(val[0]),
                    self._encode_typed_blob(val[1]),
                    val[2],
                ]
                for cp_id, val in cp_dict.items()
            }

        writes_list: list[Any] = []
        for (t_id, ns, cp_id), w_dict in self.writes.items():
            if t_id != thread_id:
                continue
            entries = [
                [
                    [k[0], k[1]],
                    [v[0], v[1], self._encode_typed_blob(v[2]), v[3]],
                ]
                for k, v in w_dict.items()
            ]
            writes_list.append([[t_id, ns, cp_id], entries])

        blobs_list: list[Any] = []
        for (t_id, ns, chan, ver), tb in self.blobs.items():
            if t_id != thread_id:
                continue
            ver_type = (
                "int"
                if isinstance(ver, int)
                else ("float" if isinstance(ver, float) else "str")
            )
            blobs_list.append([[t_id, ns, chan, str(ver), ver_type], self._encode_typed_blob(tb)])

        trans_list: list[Any] = []
        for (t_id, ns, tr_id), tr_val in getattr(self, "transcripts", {}).items():
            if t_id == thread_id:
                trans_list.append([[t_id, ns, tr_id], list(tr_val) if tr_val is not None else None])

        trans_entries_list: list[Any] = []
        for (t_id, ns, tr_id), seq_map in getattr(self, "transcript_entries", {}).items():
            if t_id != thread_id:
                continue
            seq_items = [
                [int(seq), [msg_id, self._encode_typed_blob(tb)]]
                for seq, (msg_id, tb) in seq_map.items()
            ]
            trans_entries_list.append([[t_id, ns, tr_id], seq_items])

        raw_json = json.dumps(
            {
                "v": 1,
                "storage": ns_map,
                "writes": writes_list,
                "blobs": blobs_list,
                "transcripts": trans_list,
                "transcript_entries": trans_entries_list,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return base64.b64encode(raw_json).decode("ascii")

    def _deserialize_thread_state(self, thread_id: str, blob_b64: str) -> None:
        import base64

        payload = json.loads(base64.b64decode(blob_b64.encode("ascii")).decode("utf-8"))
        for ns, cp_dict in (payload.get("storage") or {}).items():
            for cp_id, triple in cp_dict.items():
                self.storage[thread_id][ns][cp_id] = (
                    self._decode_typed_blob(triple[0]),
                    self._decode_typed_blob(triple[1]),
                    triple[2],
                )
        for key_triple, entries in payload.get("writes") or []:
            w_key = (str(key_triple[0]), str(key_triple[1]), str(key_triple[2]))
            merged_w = self.writes.setdefault(w_key, {})
            for k, v in entries:
                merged_w[(str(k[0]), int(k[1]))] = (
                    str(v[0]),
                    str(v[1]),
                    self._decode_typed_blob(v[2]),
                    str(v[3]),
                )
        for key_five, tb_arr in payload.get("blobs") or []:
            v_raw, v_type = key_five[3], key_five[4]
            ver: str | int | float = (
                int(v_raw)
                if v_type == "int"
                else (float(v_raw) if v_type == "float" else str(v_raw))
            )
            b_key = (str(key_five[0]), str(key_five[1]), str(key_five[2]), ver)
            self.blobs[b_key] = self._decode_typed_blob(tb_arr)
        if hasattr(self, "transcripts"):
            for key_tr, tr_val in payload.get("transcripts") or []:
                tk = (str(key_tr[0]), str(key_tr[1]), str(key_tr[2]))
                self.transcripts[tk] = (
                    (str(tr_val[0]), int(tr_val[1])) if tr_val is not None else None
                )
        if hasattr(self, "transcript_entries"):
            for key_tr, seq_items in payload.get("transcript_entries") or []:
                tk = (str(key_tr[0]), str(key_tr[1]), str(key_tr[2]))
                merged_te = self.transcript_entries.setdefault(tk, {})
                for seq, val in seq_items:
                    merged_te[int(seq)] = (str(val[0]), self._decode_typed_blob(val[1]))

    async def _ensure_hydrated(self, config: Any) -> tuple[str, str, str, ManagedSessionRecord | None]:
        app_name, user_id, thread_id = self._resolve_scope(config)
        self._thread_scopes[thread_id] = (app_name, user_id)
        rec = await self.memory_service.get_managed_session(
            app_name=app_name, user_id=user_id, session_id=thread_id
        )
        scope_key = (app_name, user_id, thread_id)
        if rec is not None and scope_key not in self._loaded_threads:
            blob = rec.checkpoint_blob_b64 or rec.state.get("_lg_checkpoint_blob_b64")
            if blob:
                self._deserialize_thread_state(thread_id, str(blob))
                self._loaded_threads.add(scope_key)
        return app_name, user_id, thread_id, rec

    async def _persist_snapshot(
        self,
        app_name: str,
        user_id: str,
        thread_id: str,
        existing_rec: ManagedSessionRecord | None,
        messages: Sequence[Any] = (),
        *,
        strict_cas: bool = False,
        max_cas_retries: int = 8,
    ) -> ManagedSessionRecord:
        import random as _random

        local_delta_b64 = self._serialize_thread_state(thread_id)
        current_rec = existing_rec
        for attempt in range(max(1, max_cas_retries)):
            if current_rec is None:
                t_part = app_name.split(":", 1)[0] if ":" in app_name else "default"
                a_part = app_name.split(":", 1)[1] if ":" in app_name else app_name
                rec = ManagedSessionRecord(
                    session_id=thread_id,
                    tenant_id=t_part,
                    app_name=a_part,
                    user_id=user_id,
                    revision=0,
                )
                expected_rev: int | None = 0
            else:
                rec = current_rec.model_copy(deep=True)
                expected_rev = rec.revision

            if messages:
                extracted_turns: list[ActiveSessionTurn] = []
                for m in messages:
                    role, txt = _extract_message_role_and_text(m)
                    if not txt.strip():
                        continue
                    if role in ("tool", "function", "system"):
                        continue
                    author = "user" if role in ("user", "human") else "agent"
                    extracted_turns.append(
                        ActiveSessionTurn(
                            author=author,
                            role="user" if author == "user" else "assistant",
                            text=txt,
                        )
                    )
                if len(extracted_turns) > len(rec.events):
                    rec.events = extracted_turns

            uncompacted = rec.events[rec.compacted_event_count :]
            if self.max_verbatim_messages > 0 and len(uncompacted) > self.max_verbatim_messages:
                keep = max(2, self.max_verbatim_messages // 2)
                cut = len(rec.events) - keep
                if cut > rec.compacted_event_count:
                    newly_compacted = rec.events[rec.compacted_event_count : cut]
                    rec.rolling_summary = CompositeMemoryService._build_rolling_window_summary(
                        rec.rolling_summary,
                        newly_compacted,
                        scrubber_fn=getattr(self.memory_service, "_scrub_text", None),
                    )
                    rec.compacted_event_count = cut

            delta_to_promote: list[ActiveSessionTurn] = []
            unconsolidated = len(rec.events) - rec.consolidated_event_count
            if (
                self.consolidate_every_n_messages > 0
                and unconsolidated >= self.consolidate_every_n_messages
            ):
                delta_to_promote = list(rec.events[rec.consolidated_event_count :])
                rec.consolidated_event_count = len(rec.events)

            blob_b64 = self._serialize_thread_state(thread_id)
            rec.checkpoint_blob_b64 = blob_b64
            rec.last_update_time = datetime.now(timezone.utc).timestamp()

            try:
                saved = await self.memory_service.upsert_managed_session_checkpoint(
                    app_name=app_name,
                    user_id=user_id,
                    session_id=thread_id,
                    checkpoint_blob_b64=blob_b64,
                    expected_revision=expected_rev,
                    events=rec.events,
                    rolling_summary=rec.rolling_summary,
                    compacted_event_count=rec.compacted_event_count,
                    consolidated_event_count=rec.consolidated_event_count,
                    state=rec.state,
                    ttl_seconds=self.ttl_seconds,
                )
                if delta_to_promote:
                    adk_events = [
                        Event(
                            author=dt.author,
                            content=types.Content(
                                role="user", parts=[types.Part.from_text(text=dt.text)]
                            ),
                        )
                        for dt in delta_to_promote
                        if dt.text.strip()
                    ]
                    if adk_events:
                        if self.consolidate_in_background and hasattr(
                            self.memory_service, "enqueue_events_to_memory"
                        ):
                            await getattr(self.memory_service, "enqueue_events_to_memory")(
                                app_name=app_name,
                                user_id=user_id,
                                events=adk_events,
                                session_id=thread_id,
                            )
                        else:
                            await self.memory_service.add_events_to_memory(
                                app_name=app_name,
                                user_id=user_id,
                                events=adk_events,
                                session_id=thread_id,
                            )
                self._loaded_threads.add((app_name, user_id, thread_id))
                return saved
            except StaleSessionRevisionError:
                if strict_cas or attempt + 1 >= max_cas_retries:
                    raise
                await asyncio.sleep(_random.uniform(0.002, 0.02 * (attempt + 1)))
                current_rec = await self.memory_service.get_managed_session(
                    app_name=app_name, user_id=user_id, session_id=thread_id
                )
                if current_rec is not None and current_rec.checkpoint_blob_b64:
                    self._deserialize_thread_state(thread_id, current_rec.checkpoint_blob_b64)
                self._deserialize_thread_state(thread_id, local_delta_b64)
        raise StaleSessionRevisionError(
            thread_id,
            int(current_rec.revision if current_rec is not None else 0),
            None,
        )

    async def aget_tuple(self, config: Any) -> Any:
        async with self._get_thread_lock(config):
            await self._ensure_hydrated(config)
            return await super().aget_tuple(config)

    async def alist(
        self,
        config: Any,
        *,
        filter: dict[str, Any] | None = None,
        before: Any = None,
        limit: int | None = None,
    ) -> Any:
        if config is not None:
            async with self._get_thread_lock(config):
                await self._ensure_hydrated(config)
        async for item in super().alist(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: Any,
        checkpoint: Any,
        metadata: Any,
        new_versions: Any,
    ) -> Any:
        async with self._get_thread_lock(config):
            app_name, user_id, thread_id, rec = await self._ensure_hydrated(config)
            saved_cfg = await super().aput(config, checkpoint, metadata, new_versions)
            chan_vals = checkpoint.get("channel_values") if isinstance(checkpoint, dict) else {}
            msgs = list((chan_vals or {}).get("messages") or [])
            await self._persist_snapshot(app_name, user_id, thread_id, rec, messages=msgs)
            return saved_cfg

    async def aput_writes(
        self,
        config: Any,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        async with self._get_thread_lock(config):
            app_name, user_id, thread_id, rec = await self._ensure_hydrated(config)
            await super().aput_writes(config, writes, task_id, task_path=task_path)
            await self._persist_snapshot(app_name, user_id, thread_id, rec)

    async def adelete_thread(self, thread_id: str) -> None:
        eff_app, eff_user = self._thread_scopes.pop(
            thread_id, (self.default_app_name, self.default_user_id)
        )
        cfg = {
            "configurable": {
                "app_name": eff_app,
                "user_id": eff_user,
                "thread_id": thread_id,
            }
        }
        async with self._get_thread_lock(cfg):
            await super().adelete_thread(thread_id)
            await self.memory_service.delete_managed_session(
                app_name=eff_app,
                user_id=eff_user,
                session_id=thread_id,
                consolidate_before_delete=True,
            )
            self._loaded_threads.discard((eff_app, eff_user, thread_id))

    async def aflush_thread_to_memory(
        self,
        thread_id: str,
        *,
        app_name: str | None = None,
        user_id: str | None = None,
        background: bool = False,
    ) -> dict[str, Any]:
        return await self.memory_service.consolidate_managed_session(
            app_name=app_name or self.default_app_name,
            user_id=user_id or self.default_user_id,
            session_id=thread_id,
            background=background,
        )
