from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Graceful import fallback when running outside a Google ADK environment
try:
    from google.adk.events.event import Event
    from google.adk.memory.base_memory_service import (
        BaseMemoryService,
        SearchMemoryResponse,
    )
    from google.adk.memory.memory_entry import MemoryEntry
    from google.adk.sessions.session import Session
    from google.genai import types

    HAS_ADK = True
except ImportError:
    HAS_ADK = False

    @dataclass
    class _Part:
        text: str | None = None

        @classmethod
        def from_text(cls, *, text: str) -> "_Part":
            return cls(text=text)

    @dataclass
    class _Content:
        role: str = "user"
        parts: list[_Part] = field(default_factory=list)

    class _TypesNamespace:
        Part = _Part
        Content = _Content

    types = _TypesNamespace()  # type: ignore

    @dataclass
    class Event:  # type: ignore
        author: str = "user"
        content: Any = None

    @dataclass
    class MemoryEntry:  # type: ignore
        content: Any
        author: str | None = None
        timestamp: str | None = None
        id: str | None = None
        custom_metadata: dict[str, Any] = field(default_factory=dict)

    @dataclass
    class SearchMemoryResponse:  # type: ignore
        memories: list[MemoryEntry] = field(default_factory=list)

    @dataclass
    class Session:  # type: ignore
        id: str
        app_name: str
        user_id: str
        events: list[Event] = field(default_factory=list)

    class BaseMemoryService:  # type: ignore
        pass
