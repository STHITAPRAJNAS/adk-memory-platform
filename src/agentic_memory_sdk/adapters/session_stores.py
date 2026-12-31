from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import time
from typing import Any

from ..models import ActiveSessionTurn, ManagedSessionRecord
from ..ports import SessionStoreAdapter

try:
    from google.adk.sessions.base_session_service import StaleSessionError as _AdkStaleBase  # type: ignore
except ImportError:
    _AdkStaleBase = RuntimeError  # type: ignore


class StaleSessionRevisionError(_AdkStaleBase):
    """
    Optimistic Concurrency Control exception raised when a persistent session update
    supplies an `expected_revision` that has been superseded by a concurrent writer.
    Subclasses Google ADK's `StaleSessionError` when `google-adk` is installed.
    """

    def __init__(self, session_id: str, expected_revision: int, actual_revision: int | None):
        self.session_id = session_id
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(
            f"Stale session revision for '{session_id}': expected revision={expected_revision}, "
            f"actual stored revision={actual_revision}"
        )


class InMemorySessionStoreAdapter(SessionStoreAdapter):
    """
    Zero-dependency in-memory `SessionStoreAdapter` enforcing strict `(tenant_id, app_name, user_id)`
    isolation, optimistic-CAS `expected_revision` locking, and TTL expiration semantics.
    """

    def __init__(self) -> None:
        self.sessions: dict[tuple[str, str, str, str], ManagedSessionRecord] = {}
        self.user_states: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    def _is_expired(self, rec: ManagedSessionRecord) -> bool:
        return rec.expires_at is not None and rec.expires_at <= time.time()

    async def upsert_session(
        self,
        tenant_id: str,
        record: ManagedSessionRecord,
        ttl_seconds: int | None = None,
        expected_revision: int | None = None,
    ) -> ManagedSessionRecord:
        if record.tenant_id != tenant_id:
            raise PermissionError(
                f"Session RLS violation: record tenant '{record.tenant_id}' != '{tenant_id}'"
            )
        async with self._lock:
            key = (tenant_id, record.app_name, record.user_id, record.session_id)
            existing = self.sessions.get(key)
            if existing is not None and self._is_expired(existing):
                self.sessions.pop(key, None)
                existing = None

            if expected_revision is not None:
                cur_rev = existing.revision if existing is not None else 0
                if (existing is None and expected_revision != 0) or (
                    existing is not None and cur_rev != expected_revision
                ):
                    raise StaleSessionRevisionError(
                        record.session_id,
                        expected_revision,
                        existing.revision if existing is not None else None,
                    )
            next_rev = (existing.revision + 1) if existing is not None else 1
            now = time.time()
            exp = (now + ttl_seconds) if ttl_seconds and ttl_seconds > 0 else record.expires_at
            stored = record.model_copy(
                deep=True,
                update={
                    "revision": next_rev,
                    "last_update_time": record.last_update_time or now,
                    "expires_at": exp,
                },
            )
            self.sessions[key] = stored
            return stored.model_copy(deep=True)

    async def get_session(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> ManagedSessionRecord | None:
        key = (tenant_id, app_name, user_id, session_id)
        rec = self.sessions.get(key)
        if rec is None:
            return None
        if self._is_expired(rec):
            self.sessions.pop(key, None)
            return None
        return rec.model_copy(deep=True)

    async def list_sessions(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str | None = None,
    ) -> list[ManagedSessionRecord]:
        out: list[ManagedSessionRecord] = []
        expired_keys: list[tuple[str, str, str, str]] = []
        for k, rec in list(self.sessions.items()):
            t_id, a_name, u_id, _s_id = k
            if t_id != tenant_id or a_name != app_name:
                continue
            if user_id is not None and u_id != user_id:
                continue
            if self._is_expired(rec):
                expired_keys.append(k)
                continue
            out.append(rec.model_copy(deep=True))
        for ek in expired_keys:
            self.sessions.pop(ek, None)
        out.sort(key=lambda r: r.last_update_time)
        return out

    async def delete_session(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> bool:
        async with self._lock:
            return self.sessions.pop((tenant_id, app_name, user_id, session_id), None) is not None

    async def get_user_state(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
    ) -> dict[str, Any]:
        return dict(self.user_states.get((tenant_id, app_name, user_id), {}))

    async def upsert_user_state(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        state_patch: dict[str, Any],
    ) -> dict[str, Any]:
        async with self._lock:
            key = (tenant_id, app_name, user_id)
            cur = dict(self.user_states.get(key, {}))
            for k, v in state_patch.items():
                clean_k = k[5:] if k.startswith("user:") else k
                if v is None:
                    cur.pop(clean_k, None)
                else:
                    cur[clean_k] = v
            self.user_states[key] = cur
            return dict(cur)

    async def purge_user_sessions(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
    ) -> int:
        async with self._lock:
            keys = [
                k
                for k in self.sessions
                if k[0] == tenant_id and (app_name == "*" or k[1] == app_name) and k[2] == user_id
            ]
            for k in keys:
                self.sessions.pop(k, None)
            u_keys = [
                uk
                for uk in self.user_states
                if uk[0] == tenant_id
                and (app_name == "*" or uk[1] == app_name)
                and uk[2] == user_id
            ]
            for uk in u_keys:
                self.user_states.pop(uk, None)
            return len(keys)

    async def close(self) -> None:
        return None


class PostgresSessionStoreAdapter(SessionStoreAdapter):
    """
    PostgreSQL `SessionStoreAdapter` backed by `platform_agent_sessions` and
    `platform_user_session_state` with fail-closed kernel `FORCE ROW LEVEL SECURITY`
    under `platform_app_user` (`NOBYPASSRLS`) and row-level `SELECT ... FOR UPDATE`
    optimistic-CAS `revision` locking.
    """

    def __init__(
        self,
        pool_source: Any = None,
        *,
        dsn: str | None = None,
        auth_provider: Any = None,
        tls_config: Any = None,
    ) -> None:
        self._pool_source = pool_source
        self._dsn = dsn
        self._auth_provider = auth_provider
        self._tls_config = tls_config
        self._own_pg_adapter: Any = None

    async def _get_pool(self) -> Any:
        if self._pool_source is not None and hasattr(self._pool_source, "_get_pool"):
            return await self._pool_source._get_pool()
        if self._pool_source is not None and hasattr(self._pool_source, "acquire"):
            return self._pool_source
        if self._own_pg_adapter is None:
            if not self._dsn:
                raise ValueError(
                    "PostgresSessionStoreAdapter requires either `pool_source` or `dsn`."
                )
            from .postgres_pgvector import PostgresPgVectorAdapter

            self._own_pg_adapter = PostgresPgVectorAdapter(
                dsn=self._dsn,
                auth_provider=self._auth_provider,
                tls_config=self._tls_config,
            )
        return await self._own_pg_adapter._get_pool()

    @staticmethod
    def _row_to_record(row: Any) -> ManagedSessionRecord:
        raw_state = row["state_json"]
        if isinstance(raw_state, str):
            raw_state = json.loads(raw_state)
        raw_events = row["events_json"]
        if isinstance(raw_events, str):
            raw_events = json.loads(raw_events)
        events = [ActiveSessionTurn.model_validate(ev) for ev in (raw_events or [])]
        rev = int(row["revision"]) if "revision" in row and row["revision"] is not None else 0
        return ManagedSessionRecord(
            session_id=str(row["session_id"]),
            tenant_id=str(row["tenant_id"]),
            app_name=str(row["app_name"]),
            user_id=str(row["user_id"]),
            state=dict(raw_state or {}),
            events=events,
            rolling_summary=str(row["rolling_summary"] or ""),
            compacted_event_count=int(row["compacted_event_count"] or 0),
            consolidated_event_count=int(row["consolidated_event_count"] or 0),
            revision=rev,
            created_at=float(row["created_at_epoch"]),
            last_update_time=float(row["last_update_epoch"]),
            expires_at=float(row["expires_at_epoch"])
            if row["expires_at_epoch"] is not None
            else None,
            checkpoint_blob_b64=row["checkpoint_blob_b64"],
        )

    async def upsert_session(
        self,
        tenant_id: str,
        record: ManagedSessionRecord,
        ttl_seconds: int | None = None,
        expected_revision: int | None = None,
    ) -> ManagedSessionRecord:
        if record.tenant_id != tenant_id:
            raise PermissionError(
                f"Session RLS violation: record tenant '{record.tenant_id}' != '{tenant_id}'"
            )
        now = time.time()
        exp = (now + ttl_seconds) if ttl_seconds and ttl_seconds > 0 else record.expires_at
        pool = await self._get_pool()
        state_str = json.dumps(record.state)
        events_str = json.dumps([ev.model_dump(mode="json") for ev in record.events])

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                cur_row = await conn.fetchrow(
                    """
                    SELECT revision, expires_at_epoch
                    FROM platform_agent_sessions
                    WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND session_id = $4
                    FOR UPDATE
                    """,
                    tenant_id,
                    record.app_name,
                    record.user_id,
                    record.session_id,
                )
                if (
                    cur_row is not None
                    and cur_row["expires_at_epoch"] is not None
                    and float(cur_row["expires_at_epoch"]) <= now
                ):
                    await conn.execute(
                        """
                        DELETE FROM platform_agent_sessions
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND session_id = $4
                        """,
                        tenant_id,
                        record.app_name,
                        record.user_id,
                        record.session_id,
                    )
                    cur_row = None

                if expected_revision is not None:
                    cur_rev = int(cur_row["revision"]) if cur_row is not None else 0
                    if (cur_row is None and expected_revision != 0) or (
                        cur_row is not None and cur_rev != expected_revision
                    ):
                        raise StaleSessionRevisionError(
                            record.session_id,
                            expected_revision,
                            int(cur_row["revision"]) if cur_row is not None else None,
                        )

                next_rev = (int(cur_row["revision"]) + 1) if cur_row is not None else 1
                try:
                    if cur_row is None and expected_revision is None:
                        up_row = await conn.fetchrow(
                            """
                            INSERT INTO platform_agent_sessions (
                                tenant_id, app_name, user_id, session_id,
                                state_json, events_json, rolling_summary,
                                compacted_event_count, consolidated_event_count,
                                revision, created_at_epoch, last_update_epoch,
                                expires_at_epoch, checkpoint_blob_b64
                            )
                            VALUES ($1, $2, $3, $4, $5::jsonb, $6::jsonb, $7, $8, $9, 1, $10, $11, $12, $13)
                            ON CONFLICT (tenant_id, app_name, user_id, session_id) DO UPDATE SET
                                state_json               = EXCLUDED.state_json,
                                events_json              = EXCLUDED.events_json,
                                rolling_summary          = EXCLUDED.rolling_summary,
                                compacted_event_count    = EXCLUDED.compacted_event_count,
                                consolidated_event_count = EXCLUDED.consolidated_event_count,
                                revision                 = platform_agent_sessions.revision + 1,
                                last_update_epoch        = EXCLUDED.last_update_epoch,
                                expires_at_epoch         = EXCLUDED.expires_at_epoch,
                                checkpoint_blob_b64      = EXCLUDED.checkpoint_blob_b64
                            RETURNING revision
                            """,
                            tenant_id,
                            record.app_name,
                            record.user_id,
                            record.session_id,
                            state_str,
                            events_str,
                            record.rolling_summary,
                            record.compacted_event_count,
                            record.consolidated_event_count,
                            record.created_at,
                            record.last_update_time or now,
                            exp,
                            record.checkpoint_blob_b64,
                        )
                        if up_row is not None:
                            next_rev = int(up_row["revision"])
                    elif cur_row is None:
                        await conn.execute(
                            """
                            INSERT INTO platform_agent_sessions (
                                tenant_id, app_name, user_id, session_id,
                                state_json, events_json, rolling_summary,
                                compacted_event_count, consolidated_event_count,
                                revision, created_at_epoch, last_update_epoch,
                                expires_at_epoch, checkpoint_blob_b64
                            )
                            VALUES ($1, $2, $3, $4, $5::jsonb, $6::jsonb, $7, $8, $9, $10, $11, $12, $13, $14)
                            """,
                            tenant_id,
                            record.app_name,
                            record.user_id,
                            record.session_id,
                            state_str,
                            events_str,
                            record.rolling_summary,
                            record.compacted_event_count,
                            record.consolidated_event_count,
                            next_rev,
                            record.created_at,
                            record.last_update_time or now,
                            exp,
                            record.checkpoint_blob_b64,
                        )
                    else:
                        await conn.execute(
                            """
                            UPDATE platform_agent_sessions SET
                                state_json               = $5::jsonb,
                                events_json              = $6::jsonb,
                                rolling_summary          = $7,
                                compacted_event_count    = $8,
                                consolidated_event_count = $9,
                                revision                 = $10,
                                last_update_epoch        = $11,
                                expires_at_epoch         = $12,
                                checkpoint_blob_b64      = $13
                            WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND session_id = $4
                            """,
                            tenant_id,
                            record.app_name,
                            record.user_id,
                            record.session_id,
                            state_str,
                            events_str,
                            record.rolling_summary,
                            record.compacted_event_count,
                            record.consolidated_event_count,
                            next_rev,
                            record.last_update_time or now,
                            exp,
                            record.checkpoint_blob_b64,
                        )
                except Exception as exc:
                    # Concurrent INSERT race when two writers both saw cur_row is None at expected_revision == 0
                    is_unique_violation = (
                        getattr(exc, "sqlstate", None) == "23505"
                        or type(exc).__name__ == "UniqueViolationError"
                    )
                    if expected_revision is not None and is_unique_violation:
                        raise StaleSessionRevisionError(
                            record.session_id, expected_revision, 1
                        ) from exc
                    raise

        return record.model_copy(
            deep=True,
            update={
                "revision": next_rev,
                "last_update_time": record.last_update_time or now,
                "expires_at": exp,
            },
        )

    async def get_session(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> ManagedSessionRecord | None:
        pool = await self._get_pool()
        now = time.time()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    """
                    SELECT * FROM platform_agent_sessions
                    WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND session_id = $4
                    """,
                    tenant_id,
                    app_name,
                    user_id,
                    session_id,
                )
                if row is None:
                    return None
                if row["expires_at_epoch"] is not None and float(row["expires_at_epoch"]) <= now:
                    await conn.execute(
                        """
                        DELETE FROM platform_agent_sessions
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND session_id = $4
                        """,
                        tenant_id,
                        app_name,
                        user_id,
                        session_id,
                    )
                    return None
        return self._row_to_record(row)

    async def list_sessions(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str | None = None,
    ) -> list[ManagedSessionRecord]:
        pool = await self._get_pool()
        now = time.time()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                if user_id is not None:
                    rows = await conn.fetch(
                        """
                        SELECT * FROM platform_agent_sessions
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                          AND (expires_at_epoch IS NULL OR expires_at_epoch > $4)
                        ORDER BY last_update_epoch ASC
                        """,
                        tenant_id,
                        app_name,
                        user_id,
                        now,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT * FROM platform_agent_sessions
                        WHERE tenant_id = $1 AND app_name = $2
                          AND (expires_at_epoch IS NULL OR expires_at_epoch > $3)
                        ORDER BY last_update_epoch ASC
                        """,
                        tenant_id,
                        app_name,
                        now,
                    )
        return [self._row_to_record(r) for r in rows]

    async def delete_session(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> bool:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                res = await conn.execute(
                    """
                    DELETE FROM platform_agent_sessions
                    WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3 AND session_id = $4
                    """,
                    tenant_id,
                    app_name,
                    user_id,
                    session_id,
                )
        return res.endswith(" 1")

    async def get_user_state(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
    ) -> dict[str, Any]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    """
                    SELECT user_state_json FROM platform_user_session_state
                    WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                    """,
                    tenant_id,
                    app_name,
                    user_id,
                )
        if row is None:
            return {}
        raw = row["user_state_json"]
        if isinstance(raw, str):
            raw = json.loads(raw)
        return dict(raw or {})

    async def upsert_user_state(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        state_patch: dict[str, Any],
    ) -> dict[str, Any]:
        pool = await self._get_pool()
        now = datetime.now(timezone.utc).timestamp()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    """
                    SELECT user_state_json FROM platform_user_session_state
                    WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                    FOR UPDATE
                    """,
                    tenant_id,
                    app_name,
                    user_id,
                )
                cur: dict[str, Any] = {}
                if row is not None and row["user_state_json"] is not None:
                    raw = row["user_state_json"]
                    cur = dict(json.loads(raw) if isinstance(raw, str) else raw)
                for k, v in state_patch.items():
                    clean_k = k[5:] if k.startswith("user:") else k
                    if v is None:
                        cur.pop(clean_k, None)
                    else:
                        cur[clean_k] = v
                await conn.execute(
                    """
                    INSERT INTO platform_user_session_state (
                        tenant_id, app_name, user_id, user_state_json, updated_at_epoch
                    )
                    VALUES ($1, $2, $3, $4::jsonb, $5)
                    ON CONFLICT (tenant_id, app_name, user_id) DO UPDATE SET
                        user_state_json  = EXCLUDED.user_state_json,
                        updated_at_epoch = EXCLUDED.updated_at_epoch
                    """,
                    tenant_id,
                    app_name,
                    user_id,
                    json.dumps(cur),
                    now,
                )
        return cur

    async def purge_user_sessions(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
    ) -> int:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                if app_name == "*":
                    rows = await conn.fetch(
                        """
                        DELETE FROM platform_agent_sessions
                        WHERE tenant_id = $1 AND user_id = $2
                        RETURNING session_id
                        """,
                        tenant_id,
                        user_id,
                    )
                    await conn.execute(
                        """
                        DELETE FROM platform_user_session_state
                        WHERE tenant_id = $1 AND user_id = $2
                        """,
                        tenant_id,
                        user_id,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        DELETE FROM platform_agent_sessions
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                        RETURNING session_id
                        """,
                        tenant_id,
                        app_name,
                        user_id,
                    )
                    await conn.execute(
                        """
                        DELETE FROM platform_user_session_state
                        WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3
                        """,
                        tenant_id,
                        app_name,
                        user_id,
                    )
        return len(rows)

    async def close(self) -> None:
        if self._own_pg_adapter is not None:
            await self._own_pg_adapter.close()
            self._own_pg_adapter = None


class RedisSessionStoreAdapter(SessionStoreAdapter):
    """
    Low-latency Redis `SessionStoreAdapter` using native Redis key TTL (`EXPIRE`) and
    atomic server-side Lua Compare-And-Swap (`EVAL`) optimistic concurrency locking across pods.
    """

    _LUA_CAS_UPSERT = """
    local cur_raw = redis.call('GET', KEYS[1])
    local expected_str = ARGV[1]
    local new_payload_json = ARGV[2]
    local ttl_sec = tonumber(ARGV[3])

    local cur_rev = 0
    local exists = 0
    if cur_raw then
        exists = 1
        local ok, parsed = pcall(cjson.decode, cur_raw)
        if ok and parsed and parsed['revision'] then
            cur_rev = tonumber(parsed['revision']) or 0
        end
    end

    if expected_str ~= '' then
        local exp_rev = tonumber(expected_str)
        if (exists == 0 and exp_rev ~= 0) or (exists == 1 and cur_rev ~= exp_rev) then
            if exists == 0 then
                return 'STALE:NONE'
            else
                return 'STALE:' .. tostring(cur_rev)
            end
        end
    end

    local next_rev = cur_rev + 1
    local encoded = string.gsub(new_payload_json, '^%{"revision":%d+', '{"revision":' .. tostring(next_rev), 1)
    if ttl_sec and ttl_sec > 0 then
        redis.call('SET', KEYS[1], encoded, 'EX', ttl_sec)
    else
        redis.call('SET', KEYS[1], encoded)
    end
    return 'OK:' .. tostring(next_rev)
    """

    def __init__(
        self,
        redis_source: Any = None,
        *,
        redis_url: str | None = None,
        key_prefix: str = "adk_memory",
        auth_provider: Any = None,
        tls_config: Any = None,
    ) -> None:
        self._redis_source = redis_source
        self._redis_url = redis_url
        self.key_prefix = key_prefix
        self._auth_provider = auth_provider
        self._tls_config = tls_config
        self._own_client: Any = None
        self._init_lock = asyncio.Lock()
        self._active_auth_creds: tuple[str, str] | None = None
        self._bg_close_tasks: set[asyncio.Task[None]] = set()

    @property
    def redis_url(self) -> str | None:
        if self._redis_url:
            return self._redis_url
        if self._redis_source is not None:
            return getattr(self._redis_source, "redis_url", None) or getattr(
                self._redis_source, "_redis_url", None
            )
        return None

    async def _get_redis(self) -> Any:
        if self._redis_source is not None and hasattr(self._redis_source, "_get_redis"):
            return await self._redis_source._get_redis()
        if self._redis_source is not None and hasattr(self._redis_source, "get"):
            return self._redis_source
        latest_creds: tuple[str, str] | None = None
        if self._auth_provider is not None:
            latest_creds = await self._auth_provider.get_credentials()
        if self._own_client is not None and (
            latest_creds is None or latest_creds == self._active_auth_creds
        ):
            return self._own_client
        async with self._init_lock:
            if self._auth_provider is not None:
                latest_creds = await self._auth_provider.get_credentials()
            if self._own_client is None or (
                latest_creds is not None and latest_creds != self._active_auth_creds
            ):
                if not self._redis_url:
                    raise ValueError(
                        "RedisSessionStoreAdapter requires either `redis_source` or `redis_url`."
                    )
                import redis.asyncio as aioredis

                old_client = self._own_client
                conn_kwargs: dict[str, Any] = {"decode_responses": True}
                if latest_creds is not None:
                    user, pwd = latest_creds
                    if user and user != "default":
                        conn_kwargs["username"] = user
                    conn_kwargs["password"] = pwd
                if self._tls_config is not None and getattr(self._tls_config, "enabled", False):
                    import ssl as _ssl

                    conn_kwargs["ssl"] = True
                    verify_host = bool(getattr(self._tls_config, "verify_hostname", True))
                    conn_kwargs["ssl_cert_reqs"] = "required" if verify_host else "none"
                    conn_kwargs["ssl_check_hostname"] = verify_host
                    min_ver = getattr(self._tls_config, "min_tls_version", _ssl.TLSVersion.TLSv1_2)
                    if hasattr(_ssl, "TLSVersion"):
                        if isinstance(min_ver, _ssl.TLSVersion):
                            conn_kwargs["ssl_min_version"] = min_ver
                        elif min_ver in ("TLSv1.3", "1.3", int(_ssl.TLSVersion.TLSv1_3)):
                            conn_kwargs["ssl_min_version"] = _ssl.TLSVersion.TLSv1_3
                        else:
                            conn_kwargs["ssl_min_version"] = _ssl.TLSVersion.TLSv1_2
                    if getattr(self._tls_config, "ca_file", None):
                        conn_kwargs["ssl_ca_certs"] = self._tls_config.ca_file
                    if getattr(self._tls_config, "client_cert_file", None):
                        conn_kwargs["ssl_certfile"] = self._tls_config.client_cert_file
                    if getattr(self._tls_config, "client_key_file", None):
                        conn_kwargs["ssl_keyfile"] = self._tls_config.client_key_file

                self._own_client = aioredis.from_url(self._redis_url, **conn_kwargs)
                self._active_auth_creds = latest_creds
                if old_client is not None:
                    async def _graceful_close_sess_redis(cli: Any) -> None:
                        try:
                            await asyncio.sleep(5.0)
                            if hasattr(cli, "aclose"):
                                await cli.aclose()
                        except Exception:
                            pass

                    bg_task = asyncio.create_task(_graceful_close_sess_redis(old_client))
                    self._bg_close_tasks.add(bg_task)
                    bg_task.add_done_callback(self._bg_close_tasks.discard)
        return self._own_client

    def _sess_key(self, tenant_id: str, app_name: str, user_id: str, session_id: str) -> str:
        return f"{self.key_prefix}:sess:{tenant_id}:{app_name}:{user_id}:{session_id}"

    def _ustate_key(self, tenant_id: str, app_name: str, user_id: str) -> str:
        return f"{self.key_prefix}:ustate:{tenant_id}:{app_name}:{user_id}"

    async def upsert_session(
        self,
        tenant_id: str,
        record: ManagedSessionRecord,
        ttl_seconds: int | None = None,
        expected_revision: int | None = None,
    ) -> ManagedSessionRecord:
        if record.tenant_id != tenant_id:
            raise PermissionError(
                f"Session RLS violation: record tenant '{record.tenant_id}' != '{tenant_id}'"
            )
        now = time.time()
        exp = (now + ttl_seconds) if ttl_seconds and ttl_seconds > 0 else record.expires_at
        stored = record.model_copy(
            deep=True,
            update={"last_update_time": record.last_update_time or now, "expires_at": exp},
        )
        r = await self._get_redis()
        skey = self._sess_key(tenant_id, stored.app_name, stored.user_id, stored.session_id)
        dumped = stored.model_dump(mode="json")
        dumped.pop("revision", None)
        payload = json.dumps({"revision": 0, **dumped}, separators=(",", ":"))
        eff_ttl = (
            int(ttl_seconds)
            if (ttl_seconds and ttl_seconds > 0)
            else (max(1, int(stored.expires_at - now)) if stored.expires_at is not None else 0)
        )
        exp_str = "" if expected_revision is None else str(int(expected_revision))
        res_raw = str(
            await r.eval(self._LUA_CAS_UPSERT, 1, skey, exp_str, payload, str(eff_ttl))
        )
        if res_raw.startswith("STALE:"):
            actual_str = res_raw.split(":", 1)[1]
            actual_rev = None if actual_str == "NONE" else int(actual_str)
            raise StaleSessionRevisionError(
                stored.session_id,
                int(expected_revision or 0),
                actual_rev,
            )
        next_rev = int(res_raw.split(":", 1)[1])
        return stored.model_copy(deep=True, update={"revision": next_rev})

    async def get_session(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> ManagedSessionRecord | None:
        r = await self._get_redis()
        skey = self._sess_key(tenant_id, app_name, user_id, session_id)
        raw = await r.get(skey)
        if not raw:
            return None
        rec = ManagedSessionRecord.model_validate(json.loads(raw))
        if rec.expires_at is not None and rec.expires_at <= time.time():
            await r.delete(skey)
            return None
        return rec

    async def list_sessions(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str | None = None,
    ) -> list[ManagedSessionRecord]:
        r = await self._get_redis()
        pattern = (
            f"{self.key_prefix}:sess:{tenant_id}:{app_name}:{user_id}:*"
            if user_id is not None
            else f"{self.key_prefix}:sess:{tenant_id}:{app_name}:*"
        )
        now = time.time()
        out: list[ManagedSessionRecord] = []
        async for k in r.scan_iter(match=pattern):
            raw = await r.get(k)
            if not raw:
                continue
            rec = ManagedSessionRecord.model_validate(json.loads(raw))
            if rec.expires_at is not None and rec.expires_at <= now:
                await r.delete(k)
                continue
            out.append(rec)
        out.sort(key=lambda s: s.last_update_time)
        return out

    async def delete_session(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> bool:
        r = await self._get_redis()
        deleted = await r.delete(self._sess_key(tenant_id, app_name, user_id, session_id))
        return int(deleted) > 0

    async def get_user_state(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
    ) -> dict[str, Any]:
        r = await self._get_redis()
        raw = await r.get(self._ustate_key(tenant_id, app_name, user_id))
        return dict(json.loads(raw)) if raw else {}

    async def upsert_user_state(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
        state_patch: dict[str, Any],
    ) -> dict[str, Any]:
        r = await self._get_redis()
        ukey = self._ustate_key(tenant_id, app_name, user_id)
        try:
            from redis.exceptions import WatchError as _RedisWatchError
        except ImportError:
            class _RedisWatchError(Exception):  # type: ignore[no-redef]
                pass

        for _attempt in range(16):
            pipe = r.pipeline()
            try:
                if hasattr(pipe, "watch"):
                    await pipe.watch(ukey)
                raw = await (pipe.get(ukey) if hasattr(pipe, "watch") else r.get(ukey))
                cur: dict[str, Any] = dict(json.loads(raw)) if raw else {}
                for k, v in state_patch.items():
                    clean_k = k[5:] if k.startswith("user:") else k
                    if v is None:
                        cur.pop(clean_k, None)
                    else:
                        cur[clean_k] = v
                if hasattr(pipe, "multi"):
                    pipe.multi()
                pipe.set(ukey, json.dumps(cur))
                await pipe.execute()
                return cur
            except _RedisWatchError:
                continue
            finally:
                if hasattr(pipe, "reset"):
                    res_fn = pipe.reset()
                    if hasattr(res_fn, "__await__"):
                        await res_fn
        raise RuntimeError(f"Redis WATCH conflict limit exceeded updating user_state '{ukey}'")

    async def purge_user_sessions(
        self,
        tenant_id: str,
        app_name: str,
        user_id: str,
    ) -> int:
        r = await self._get_redis()
        app_pat = "*" if app_name == "*" else app_name
        sess_keys = [
            k
            async for k in r.scan_iter(
                match=f"{self.key_prefix}:sess:{tenant_id}:{app_pat}:{user_id}:*"
            )
        ]
        ustate_keys = [
            k
            async for k in r.scan_iter(
                match=f"{self.key_prefix}:ustate:{tenant_id}:{app_pat}:{user_id}"
            )
        ]
        if sess_keys:
            await r.delete(*sess_keys)
        if ustate_keys:
            await r.delete(*ustate_keys)
        return len(sess_keys)

    async def close(self) -> None:
        if self._own_client is not None:
            if hasattr(self._own_client, "aclose"):
                await self._own_client.aclose()
            elif hasattr(self._own_client, "close"):
                await self._own_client.close()
            self._own_client = None
