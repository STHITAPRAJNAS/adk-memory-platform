from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import time
from typing import TYPE_CHECKING, Any, Awaitable, Callable
import uuid

from .models import (
    AutoDreamConfig,
    AutoDreamReport,
    BackgroundTaskRecord,
    BackgroundTaskType,
)
from .security import (
    AuthPrincipal,
    MemoryRole,
    get_current_principal,
    reset_current_principal,
    set_current_principal,
)

if TYPE_CHECKING:
    from .service import CompositeMemoryService

logger = logging.getLogger(__name__)


@dataclass
class _QueuedJob:
    record: BackgroundTaskRecord
    principal: AuthPrincipal | None
    runner_factory: Callable[[], Awaitable[dict[str, Any]]]


class BackgroundTaskManager:
    """
    Enterprise App-Managed Background Task Supervisor & Auto-Dreaming Scheduler.

    Manages 3 coordinated background subsystems inside `CompositeMemoryService`:
      1. **Bounded Async Extraction & Job Queue (`worker_concurrency` workers)**:
         Executes non-blocking episodic/document ingestion, tool-trace recording,
         ontology evolution, and on-demand Auto-Dreaming jobs with captured
         `AuthPrincipal` security context, exponential backoff retries, durable
         PostgreSQL state persistence (when Postgres-backed), manual `retry_task`,
         and zero-loss graceful drain on shutdown.
      2. **Event-Woken Transactional Outbox Relay (`outbox_relay_worker`)**:
         Flushes pending ACID graph outbox batches to Neo4j / Amazon Neptune / Postgres / Redis
         immediately on write activity or periodic tick.
      3. **Multi-Replica-Safe Auto-Dreaming Daemon (`auto_dream_scheduler`)**:
         Triggers 7-stage offline cognitive consolidation either periodically
         (`dream_config.interval_sec`) or reactively as soon as write activity crosses
         `dream_config.write_trigger_threshold`, coordinated across pods via
         PostgreSQL `pg_try_advisory_lock` or Redis `SET NX PX`.
    """

    def __init__(
        self,
        service: "CompositeMemoryService",
        *,
        dream_config: AutoDreamConfig | None = None,
        worker_concurrency: int = 2,
        max_queue_size: int = 1024,
        outbox_interval_sec: float = 2.0,
        outbox_batch_size: int = 25,
        max_history: int = 500,
        retry_base_delay_sec: float = 0.05,
    ):
        self.service = service
        self.dream_config = dream_config or AutoDreamConfig()
        self.worker_concurrency = max(1, int(worker_concurrency))
        self.max_queue_size = max(8, int(max_queue_size))
        self.outbox_interval_sec = max(0.05, float(outbox_interval_sec))
        self.outbox_batch_size = max(1, int(outbox_batch_size))
        self.max_history = max(50, int(max_history))
        self.retry_base_delay_sec = max(0.01, float(retry_base_delay_sec))

        self._queue: asyncio.Queue[_QueuedJob | None] | None = None
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._outbox_task: asyncio.Task[None] | None = None
        self._dream_task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._outbox_wakeup: asyncio.Event | None = None
        self._dream_wakeup: asyncio.Event | None = None

        self._dream_lock = asyncio.Lock()
        self._tasks: OrderedDict[str, BackgroundTaskRecord] = OrderedDict()
        self._replay_factories: dict[str, _QueuedJob] = {}
        self._writes_since_last_dream: int = 0
        self._last_dream_report: AutoDreamReport | None = None
        self._pg_tasks_table_ready: bool = False
        self._pg_tasks_table_unavailable: bool = False
        self._pg_tasks_ddl_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Worker Lifecycle (`start`, `drain`, `stop`)
    # ------------------------------------------------------------------
    @property
    def queue_workers_running(self) -> bool:
        return any(not t.done() for t in self._worker_tasks)

    @property
    def outbox_worker_running(self) -> bool:
        return self._outbox_task is not None and not self._outbox_task.done()

    @property
    def dream_scheduler_running(self) -> bool:
        return self._dream_task is not None and not self._dream_task.done()

    @property
    def pending_queue_depth(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0

    @property
    def last_dream_report(self) -> AutoDreamReport | None:
        return self._last_dream_report

    def _ensure_queue_workers_started(self) -> asyncio.Queue[_QueuedJob | None]:
        if self._stop_event is None or self._stop_event.is_set():
            self._stop_event = asyncio.Event()
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self.max_queue_size)
        self._worker_tasks = [t for t in self._worker_tasks if not t.done()]
        while len(self._worker_tasks) < self.worker_concurrency:
            idx = len(self._worker_tasks)
            self._worker_tasks.append(
                asyncio.create_task(
                    self._queue_worker_loop(idx),
                    name=f"adk-memory-bg-worker-{idx}",
                )
            )
        return self._queue

    async def start(
        self,
        *,
        enable_queue_workers: bool = True,
        enable_outbox_relay: bool = True,
        enable_auto_dream: bool | None = None,
        run_dream_immediately: bool = False,
    ) -> dict[str, Any]:
        """Starts the managed queue workers, outbox relay, and Auto-Dreaming scheduler."""
        if self._stop_event is None or self._stop_event.is_set():
            self._stop_event = asyncio.Event()
        if enable_queue_workers:
            self._ensure_queue_workers_started()

        if enable_outbox_relay and not self.outbox_worker_running:
            self._outbox_wakeup = asyncio.Event()
            self._outbox_task = asyncio.create_task(
                self._outbox_relay_loop(),
                name="adk-memory-outbox-relay",
            )

        should_dream = (
            self.dream_config.enabled if enable_auto_dream is None else enable_auto_dream
        )
        if should_dream and not self.dream_scheduler_running:
            self.dream_config.enabled = True
            self._dream_wakeup = asyncio.Event()
            self._dream_task = asyncio.create_task(
                self._auto_dream_loop(run_immediately=run_dream_immediately),
                name="adk-memory-auto-dream-scheduler",
            )
        return self.status_snapshot()

    async def drain(self, timeout_sec: float = 15.0) -> bool:
        """Waits until all queued & currently executing background jobs complete."""
        if self._queue is None:
            return True
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout_sec)
            return True
        except asyncio.TimeoutError:
            return False

    async def stop(self, *, drain: bool = True, timeout_sec: float = 10.0) -> None:
        """Gracefully drains queued tasks and stops all managed background daemons."""
        if drain and self._queue is not None:
            await self.drain(timeout_sec=timeout_sec)

        if self._stop_event is not None:
            self._stop_event.set()
        if self._outbox_wakeup is not None:
            self._outbox_wakeup.set()
        if self._dream_wakeup is not None:
            self._dream_wakeup.set()

        if self._queue is not None and self._worker_tasks:
            for _ in self._worker_tasks:
                try:
                    self._queue.put_nowait(None)
                except asyncio.QueueFull:
                    break
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._worker_tasks, return_exceptions=True),
                    timeout=timeout_sec,
                )
            except asyncio.TimeoutError:
                for t in self._worker_tasks:
                    t.cancel()
            self._worker_tasks.clear()
            self._queue = None

        for attr in ("_outbox_task", "_dream_task"):
            task: asyncio.Task[None] | None = getattr(self, attr)
            if task is not None:
                try:
                    await asyncio.wait_for(task, timeout=3.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    task.cancel()
                setattr(self, attr, None)

    def notify_outbox(self) -> None:
        """Wakes the outbox relay worker immediately when new graph operations arrive."""
        if self._outbox_wakeup is not None:
            self._outbox_wakeup.set()

    def notify_write_activity(self, write_count: int = 1) -> None:
        """
        Records write activity and wakes the Auto-Dreaming scheduler early when
        `writes_since_last_dream >= dream_config.write_trigger_threshold`.
        """
        if write_count <= 0:
            return
        self._writes_since_last_dream += write_count
        if (
            self.dream_scheduler_running
            and self._dream_wakeup is not None
            and self._writes_since_last_dream >= self.dream_config.write_trigger_threshold
        ):
            self._dream_wakeup.set()

    # ------------------------------------------------------------------
    # Job Submission & Retry APIs
    # ------------------------------------------------------------------
    async def submit_job(
        self,
        *,
        task_type: BackgroundTaskType,
        tenant_id: str,
        app_name: str,
        user_id: str = "system",
        payload_summary: dict[str, Any] | None = None,
        max_attempts: int = 3,
        runner_factory: Callable[[], Awaitable[dict[str, Any]]],
    ) -> BackgroundTaskRecord:
        """
        Enqueues an async background task with captured `AuthPrincipal`, backpressure check,
        automatic retries, and optional PostgreSQL durability.
        """
        queue = self._ensure_queue_workers_started()
        captured_principal = get_current_principal()
        record = BackgroundTaskRecord(
            task_type=task_type,
            tenant_id=tenant_id,
            app_name=app_name,
            user_id=user_id,
            status="QUEUED",
            max_attempts=max(1, int(max_attempts)),
            payload_summary=dict(payload_summary or {}),
        )
        job = _QueuedJob(
            record=record,
            principal=captured_principal,
            runner_factory=runner_factory,
        )
        if queue.full():
            self.service.observability.inc("background_queue_rejected")
            raise RuntimeError(
                f"Background task queue is full (max_queue_size={self.max_queue_size}); apply backpressure or scale workers."
            )
        self._store_task_record(record, job=job)
        await self._persist_task_record_pg(record)
        queue.put_nowait(job)
        self.service.observability.inc("background_tasks_enqueued")
        return record

    async def retry_task(self, task_id: str) -> BackgroundTaskRecord:
        """Re-queues a previously failed background task while enforcing caller tenant scope."""
        rec = await self.get_task(task_id)
        if rec is None:
            raise ValueError(f"Background task '{task_id}' not found.")
        if rec.status not in ("FAILED", "SUCCEEDED"):
            raise ValueError(
                f"Background task '{task_id}' is currently '{rec.status}' and cannot be retried."
            )
        job_template = self._replay_factories.get(task_id)
        if job_template is None:
            raise ValueError(
                f"Background task '{task_id}' has no in-process replay factory on this replica."
            )
        queue = self._ensure_queue_workers_started()
        rec.status = "QUEUED"
        rec.attempts = 0
        rec.started_at = None
        rec.finished_at = None
        rec.duration_ms = 0.0
        rec.last_error = None
        await self._persist_task_record_pg(rec)
        queue.put_nowait(
            _QueuedJob(
                record=rec,
                principal=job_template.principal,
                runner_factory=job_template.runner_factory,
            )
        )
        self.service.observability.inc("background_tasks_retried")
        return rec

    # ------------------------------------------------------------------
    # Inspection & Tenant-Scoped Querying
    # ------------------------------------------------------------------
    def status_snapshot(self) -> dict[str, Any]:
        counts: dict[str, int] = {
            "QUEUED": 0,
            "RUNNING": 0,
            "RETRYING": 0,
            "SUCCEEDED": 0,
            "FAILED": 0,
        }
        principal = get_current_principal()
        is_global = principal is None or (
            principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
        )
        for rec in self._tasks.values():
            if not is_global and principal is not None and rec.tenant_id != principal.tenant_id:
                continue
            counts[rec.status] = counts.get(rec.status, 0) + 1

        last_dream_dict: dict[str, Any] | None = None
        if self._last_dream_report is not None:
            if is_global or (
                principal is not None
                and self._last_dream_report.tenant_filter in (principal.tenant_id,)
            ):
                last_dream_dict = self._last_dream_report.model_dump()

        return {
            "queue_workers_running": self.queue_workers_running,
            "worker_concurrency": self.worker_concurrency,
            "pending_queue_depth": self.pending_queue_depth,
            "max_queue_size": self.max_queue_size,
            "outbox_worker_running": self.outbox_worker_running,
            "auto_dream_scheduler_running": self.dream_scheduler_running,
            "writes_since_last_dream": self._writes_since_last_dream,
            "dream_config": self.dream_config.model_dump(),
            "task_counts_by_status": counts,
            "last_dream_report": last_dream_dict,
        }

    async def get_task(self, task_id: str) -> BackgroundTaskRecord | None:
        principal = get_current_principal()
        rec = self._tasks.get(task_id)
        if rec is None:
            rec = await self._fetch_task_record_pg(task_id)
        if rec is None:
            return None
        if principal is not None:
            is_global = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN)
                and principal.tenant_id == "*"
            )
            if not is_global and rec.tenant_id != principal.tenant_id:
                raise PermissionError(
                    f"Tenant isolation violation: principal '{principal.subject}' cannot inspect task '{task_id}'"
                )
            if (
                not is_global
                and principal.allowed_apps is not None
                and rec.app_name != "*"
                and rec.app_name not in {a.split(":", 1)[-1] for a in principal.allowed_apps}
            ):
                raise PermissionError(
                    f"App scope violation: principal '{principal.subject}' cannot inspect task for app '{rec.app_name}'"
                )
        return rec

    async def list_tasks(
        self,
        *,
        tenant_id: str | None = None,
        app_name: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[BackgroundTaskRecord]:
        principal = get_current_principal()
        eff_tenant = tenant_id
        allowed_apps: set[str] | None = None
        if principal is not None:
            is_global = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN)
                and principal.tenant_id == "*"
            )
            if not is_global:
                if tenant_id and tenant_id != principal.tenant_id:
                    raise PermissionError(
                        f"Tenant isolation violation: principal '{principal.subject}' cannot list tasks for tenant '{tenant_id}'"
                    )
                eff_tenant = principal.tenant_id
                if principal.allowed_apps is not None:
                    allowed_apps = {a.split(":", 1)[-1] for a in principal.allowed_apps}

        clean_app = app_name.split(":", 1)[-1] if app_name else None
        if clean_app and allowed_apps is not None and clean_app not in allowed_apps:
            subj = principal.subject if principal is not None else "anonymous"
            raise PermissionError(
                f"App scope violation: principal '{subj}' is not authorized for app '{clean_app}'"
            )

        pg_rows = await self._list_task_records_pg(
            tenant_id=eff_tenant, app_name=clean_app, status=status, limit=limit
        )
        merged: OrderedDict[str, BackgroundTaskRecord] = OrderedDict()
        for rec in reversed(list(self._tasks.values())):
            if eff_tenant and rec.tenant_id != eff_tenant:
                continue
            if clean_app and rec.app_name != clean_app:
                continue
            if allowed_apps is not None and rec.app_name not in allowed_apps:
                continue
            if status and rec.status != status.upper():
                continue
            merged[rec.task_id] = rec
        for pg_rec in pg_rows:
            if allowed_apps is not None and pg_rec.app_name not in allowed_apps:
                continue
            merged.setdefault(pg_rec.task_id, pg_rec)
        return list(merged.values())[:limit]

    # ------------------------------------------------------------------
    # Internal Loops & Distributed Dream Coordination
    # ------------------------------------------------------------------
    def _store_task_record(
        self, record: BackgroundTaskRecord, *, job: _QueuedJob | None = None
    ) -> None:
        self._tasks[record.task_id] = record
        self._tasks.move_to_end(record.task_id)
        if job is not None:
            self._replay_factories[record.task_id] = job
        while len(self._tasks) > self.max_history:
            old_id, _ = self._tasks.popitem(last=False)
            self._replay_factories.pop(old_id, None)

    async def _queue_worker_loop(self, _worker_idx: int) -> None:
        assert self._queue is not None
        queue = self._queue
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                break
            rec = item.record
            t0 = time.perf_counter()
            rec.started_at = datetime.now(timezone.utc).isoformat()
            while rec.attempts < rec.max_attempts:
                rec.attempts += 1
                rec.status = "RUNNING" if rec.attempts == 1 else "RETRYING"
                await self._persist_task_record_pg(rec)
                tok = set_current_principal(item.principal)
                try:
                    res = await item.runner_factory()
                    rec.status = "SUCCEEDED"
                    rec.result = dict(res or {})
                    rec.last_error = None
                    rec.finished_at = datetime.now(timezone.utc).isoformat()
                    rec.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.service.observability.inc("background_tasks_succeeded")
                    await self._persist_task_record_pg(rec)
                    break
                except Exception as exc:
                    rec.last_error = f"{type(exc).__name__}: {exc}"
                    if rec.attempts >= rec.max_attempts:
                        rec.status = "FAILED"
                        rec.finished_at = datetime.now(timezone.utc).isoformat()
                        rec.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        self.service.observability.inc("background_tasks_failed")
                        logger.warning(
                            "Background task %s (%s) failed after %d attempts: %s",
                            rec.task_id,
                            rec.task_type,
                            rec.attempts,
                            rec.last_error,
                        )
                        await self._persist_task_record_pg(rec)
                        break
                    delay = min(2.0, self.retry_base_delay_sec * (2 ** (rec.attempts - 1)))
                    await asyncio.sleep(delay)
                finally:
                    reset_current_principal(tok)
            queue.task_done()

    async def _outbox_relay_loop(self) -> None:
        while self._stop_event is not None and not self._stop_event.is_set():
            try:
                await self.service.process_outbox_batch(batch_size=self.outbox_batch_size)
            except Exception as exc:
                logger.warning("Managed outbox relay error: %s", exc)
            if self._outbox_wakeup is None:
                await asyncio.sleep(self.outbox_interval_sec)
                continue
            try:
                await asyncio.wait_for(
                    self._outbox_wakeup.wait(), timeout=self.outbox_interval_sec
                )
                self._outbox_wakeup.clear()
            except asyncio.TimeoutError:
                pass

    async def _auto_dream_loop(self, *, run_immediately: bool = False) -> None:
        first_tick = True
        while self._stop_event is not None and not self._stop_event.is_set():
            triggered_by: str | None = None
            if first_tick and run_immediately:
                triggered_by = "scheduler_startup"
            elif not first_tick:
                triggered_by = (
                    "write_threshold"
                    if self._writes_since_last_dream
                    >= self.dream_config.write_trigger_threshold
                    else "scheduler_interval"
                )
            first_tick = False

            if triggered_by is not None:
                try:
                    await self.run_dream_with_distributed_lock(triggered_by=triggered_by)
                except Exception as exc:
                    logger.warning("Managed Auto-Dreaming cycle error: %s", exc)

            if self._dream_wakeup is None:
                await asyncio.sleep(self.dream_config.interval_sec)
                continue
            try:
                await asyncio.wait_for(
                    self._dream_wakeup.wait(), timeout=self.dream_config.interval_sec
                )
                self._dream_wakeup.clear()
            except asyncio.TimeoutError:
                pass

    async def run_dream_with_distributed_lock(
        self,
        *,
        triggered_by: str = "scheduler",
        tenant_id: str | None = None,
        app_name: str | None = None,
        registrar: Any = None,
    ) -> AutoDreamReport:
        """
        Executes a 7-stage Auto-Dreaming consolidation cycle guarded by in-process,
        PostgreSQL advisory (`pg_try_advisory_lock`), or Redis (`SET NX PX`) distributed locks.
        """
        if self._dream_lock.locked():
            self.service.observability.inc("maintenance_lock_skipped")
            return AutoDreamReport(
                triggered_by=triggered_by,
                tenant_filter=tenant_id,
                app_filter=app_name,
                skipped_due_to_lock=True,
            )

        _LUA_RENEW_LOCK = (
            "if redis.call('GET', KEYS[1]) == ARGV[1] then "
            "return redis.call('PEXPIRE', KEYS[1], ARGV[2]) else return 0 end"
        )
        _LUA_RELEASE_LOCK = (
            "if redis.call('GET', KEYS[1]) == ARGV[1] then "
            "return redis.call('DEL', KEYS[1]) else return 0 end"
        )

        async with self._dream_lock:
            pg_conn = None
            pg_pool = None
            acquired_pg = False
            redis_client = None
            redis_lock_key = ""
            redis_lock_token = uuid.uuid4().hex
            redis_renew_task: asyncio.Task[None] | None = None
            lease_ms = max(300_000, int(self.dream_config.interval_sec * 1000))
            try:
                rc = None
                prefix = "adk_memory"
                for _cand in (
                    self.service.playbook_adapter,
                    self.service.session_store,
                    self.service.episodic_store,
                    self.service.semantic_store,
                    self.service.registry,
                ):
                    _direct = (
                        getattr(_cand, "_redis", None)
                        or getattr(_cand, "_own_client", None)
                        or getattr(_cand, "_redis_client", None)
                    )
                    if _direct is None:
                        _src = getattr(_cand, "_redis_source", None)
                        if _src is not None and hasattr(_src, "set") and not hasattr(_src, "_get_redis"):
                            _direct = _src
                    if _direct is not None:
                        rc = _direct
                        prefix = getattr(_cand, "key_prefix", "adk_memory")
                        break
                    if (
                        getattr(_cand, "redis_url", None)
                        or getattr(_cand, "_redis_url", None)
                    ) and hasattr(_cand, "_get_redis"):
                        rc = await getattr(_cand, "_get_redis")()
                        if rc is not None:
                            prefix = getattr(_cand, "key_prefix", "adk_memory")
                            break
                if rc is not None:
                    redis_lock_key = f"{prefix}:auto_dream_lock:{self.dream_config.advisory_lock_id}"
                    ok = await rc.set(
                        redis_lock_key, redis_lock_token, nx=True, px=lease_ms
                    )
                    if not ok:
                        self.service.observability.inc("maintenance_lock_skipped")
                        return AutoDreamReport(
                            triggered_by=triggered_by,
                            tenant_filter=tenant_id,
                            app_filter=app_name,
                            skipped_due_to_lock=True,
                        )
                    redis_client = rc

                    async def _renew_redis_lease() -> None:
                        interval_s = max(5.0, (lease_ms / 1000.0) / 3.0)
                        while True:
                            await asyncio.sleep(interval_s)
                            if hasattr(rc, "eval"):
                                renewed = await rc.eval(
                                    _LUA_RENEW_LOCK, 1, redis_lock_key, redis_lock_token, str(lease_ms)
                                )
                                if not renewed:
                                    return

                    redis_renew_task = asyncio.create_task(_renew_redis_lease())
                else:
                    pg_store = self.service._pg_lifecycle_store()
                    if pg_store is not None:
                        pg_pool = await getattr(pg_store, "_get_pool")()
                        pg_conn = await pg_pool.acquire()
                        acquired_pg = bool(
                            await pg_conn.fetchval(
                                "SELECT pg_try_advisory_lock($1)",
                                self.dream_config.advisory_lock_id,
                            )
                        )
                        if not acquired_pg:
                            self.service.observability.inc("maintenance_lock_skipped")
                            return AutoDreamReport(
                                triggered_by=triggered_by,
                                tenant_filter=tenant_id,
                                app_filter=app_name,
                                skipped_due_to_lock=True,
                            )

                report = await self.service.run_auto_dream_cycle(
                    triggered_by=triggered_by,
                    tenant_id=tenant_id,
                    app_name=app_name,
                    config=self.dream_config,
                    registrar=registrar,
                )
                self._writes_since_last_dream = 0
                self._last_dream_report = report
                self.service._maintenance_last_stats = report.model_dump()
                self.service.observability.inc("auto_dream_cycles_completed")
                self.service.observability.inc("maintenance_cycles_completed")
                return report
            finally:
                if redis_renew_task is not None:
                    redis_renew_task.cancel()
                    try:
                        await redis_renew_task
                    except (asyncio.CancelledError, Exception):
                        pass
                if pg_conn is not None:
                    try:
                        if acquired_pg:
                            await pg_conn.execute(
                                "SELECT pg_advisory_unlock($1)",
                                self.dream_config.advisory_lock_id,
                            )
                    finally:
                        if pg_pool is not None:
                            await pg_pool.release(pg_conn)
                if redis_client is not None and redis_lock_key:
                    try:
                        if hasattr(redis_client, "eval"):
                            await redis_client.eval(
                                _LUA_RELEASE_LOCK, 1, redis_lock_key, redis_lock_token
                            )
                        else:
                            cur = await redis_client.get(redis_lock_key)
                            if cur == redis_lock_token:
                                await redis_client.delete(redis_lock_key)
                    except (OSError, RuntimeError) as exc:
                        logger.debug("Redis distributed lock cleanup error: %s", exc)

    # ------------------------------------------------------------------
    # Optional Durable PostgreSQL Task State Persistence (RLS-Scoped)
    # ------------------------------------------------------------------
    async def purge_user_tasks(
        self, tenant_id: str, user_id: str, *, app_name: str | None = None
    ) -> int:
        """GDPR Right-to-be-Forgotten cleanup of user-associated background task records."""
        to_remove = [
            tid
            for tid, rec in self._tasks.items()
            if rec.tenant_id == tenant_id
            and rec.user_id == user_id
            and (app_name is None or rec.app_name == app_name)
        ]
        for tid in to_remove:
            self._tasks.pop(tid, None)
            self._replay_factories.pop(tid, None)
        pool = await self._ensure_pg_tasks_table()
        if pool is not None:
            try:
                async with pool.acquire() as conn:
                    async with conn.transaction():
                        await conn.execute(
                            "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                        )
                        if app_name is not None:
                            await conn.execute(
                                "DELETE FROM platform_background_tasks WHERE tenant_id = $1 AND app_name = $2 AND user_id = $3",
                                tenant_id,
                                app_name,
                                user_id,
                            )
                        else:
                            await conn.execute(
                                "DELETE FROM platform_background_tasks WHERE tenant_id = $1 AND user_id = $2",
                                tenant_id,
                                user_id,
                            )
            except Exception as exc:
                logger.warning("Failed to purge PostgreSQL background tasks for %s/%s: %s", tenant_id, user_id, exc)
        return len(to_remove)

    async def _ensure_pg_tasks_table(self) -> Any:
        if self._pg_tasks_table_unavailable:
            return None
        pg_store = self.service._pg_lifecycle_store()
        if pg_store is None:
            return None
        pool = await getattr(pg_store, "_get_pool")()
        if not self._pg_tasks_table_ready:
            async with self._pg_tasks_ddl_lock:
                if self._pg_tasks_table_unavailable:
                    return None
                if not self._pg_tasks_table_ready:
                    from .adapters.postgres_pgvector import is_pg_privilege_or_readonly_error

                    async with pool.acquire() as conn:
                        exists = await conn.fetchval(
                            "SELECT to_regclass('platform_background_tasks') IS NOT NULL"
                        )
                        if not exists:
                            try:
                                await conn.execute(
                                    """
                                    CREATE TABLE IF NOT EXISTS platform_background_tasks (
                                        task_id         TEXT PRIMARY KEY,
                                        task_type       TEXT NOT NULL,
                                        tenant_id       TEXT NOT NULL,
                                        app_name        TEXT NOT NULL,
                                        user_id         TEXT NOT NULL DEFAULT 'system',
                                        status          TEXT NOT NULL,
                                        attempts        INTEGER NOT NULL DEFAULT 0,
                                        max_attempts    INTEGER NOT NULL DEFAULT 3,
                                        created_at      TEXT NOT NULL,
                                        started_at      TEXT,
                                        finished_at     TEXT,
                                        duration_ms     DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                                        payload_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
                                        result          JSONB NOT NULL DEFAULT '{}'::jsonb,
                                        last_error      TEXT
                                    );
                                    ALTER TABLE platform_background_tasks ENABLE ROW LEVEL SECURITY;
                                    ALTER TABLE platform_background_tasks FORCE ROW LEVEL SECURITY;
                                    DROP POLICY IF EXISTS bg_tasks_tenant_policy ON platform_background_tasks;
                                    CREATE POLICY bg_tasks_tenant_policy ON platform_background_tasks
                                        USING (tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*')
                                        WITH CHECK (tenant_id = current_setting('app.tenant_id', true) OR current_setting('app.tenant_id', true) = '*');
                                    """
                                )
                            except Exception as exc:
                                if is_pg_privilege_or_readonly_error(exc):
                                    self._pg_tasks_table_unavailable = True
                                    logger.warning(
                                        "Table 'platform_background_tasks' missing and DB role lacks DDL privilege; "
                                        "run 'adk-memory migrate-db'. Disabling durable PG task audit persistence."
                                    )
                                    return None
                                raise
                    self._pg_tasks_table_ready = True
        return pool

    async def _persist_task_record_pg(self, rec: BackgroundTaskRecord) -> None:
        pool = await self._ensure_pg_tasks_table()
        if pool is None:
            return
        try:
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rec.tenant_id
                    )
                    await conn.execute(
                        """
                        INSERT INTO platform_background_tasks
                            (task_id, task_type, tenant_id, app_name, user_id, status, attempts,
                             max_attempts, created_at, started_at, finished_at, duration_ms,
                             payload_summary, result, last_error)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb, $14::jsonb, $15)
                        ON CONFLICT (task_id) DO UPDATE
                        SET status = EXCLUDED.status,
                            attempts = EXCLUDED.attempts,
                            started_at = EXCLUDED.started_at,
                            finished_at = EXCLUDED.finished_at,
                            duration_ms = EXCLUDED.duration_ms,
                            result = EXCLUDED.result,
                            last_error = EXCLUDED.last_error
                        """,
                        rec.task_id,
                        rec.task_type,
                        rec.tenant_id,
                        rec.app_name,
                        rec.user_id,
                        rec.status,
                        rec.attempts,
                        rec.max_attempts,
                        rec.created_at,
                        rec.started_at,
                        rec.finished_at,
                        rec.duration_ms,
                        json.dumps(rec.payload_summary),
                        json.dumps(rec.result),
                        rec.last_error,
                    )
        except Exception as exc:
            self.service.observability.inc("bg_task_pg_persist_error")
            logger.warning("PostgreSQL background task persistence failed for %s: %s", rec.task_id, exc)

    async def _fetch_task_record_pg(self, task_id: str) -> BackgroundTaskRecord | None:
        pool = await self._ensure_pg_tasks_table()
        if pool is None:
            return None
        principal = get_current_principal()
        tid = (
            principal.tenant_id
            if principal is not None
            else self.service.default_tenant_id
        )
        try:
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tid
                    )
                    row = await conn.fetchrow(
                        "SELECT * FROM platform_background_tasks WHERE task_id = $1",
                        task_id,
                    )
            if not row:
                return None
            return self._row_to_task_record(dict(row))
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            logger.debug("PostgreSQL background task fetch skipped: %s", exc)
            return None

    async def _list_task_records_pg(
        self,
        *,
        tenant_id: str | None,
        app_name: str | None,
        status: str | None,
        limit: int,
    ) -> list[BackgroundTaskRecord]:
        pool = await self._ensure_pg_tasks_table()
        if pool is None:
            return []
        rls_tid = tenant_id or "*"
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id:
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if status:
            args.append(status.upper())
            clauses.append(f"status = ${len(args)}")
        args.append(limit)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        try:
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_tid
                    )
                    rows = await conn.fetch(
                        f"""
                        SELECT * FROM platform_background_tasks
                        {where_sql}
                        ORDER BY created_at DESC
                        LIMIT ${len(args)}
                        """,
                        *args,
                    )
            return [self._row_to_task_record(dict(r)) for r in rows]
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            logger.debug("PostgreSQL background task list skipped: %s", exc)
            return []

    @staticmethod
    def _row_to_task_record(d: dict[str, Any]) -> BackgroundTaskRecord:
        ps = d.get("payload_summary")
        rs = d.get("result")
        return BackgroundTaskRecord(
            task_id=str(d["task_id"]),
            task_type=d["task_type"],
            tenant_id=str(d["tenant_id"]),
            app_name=str(d["app_name"]),
            user_id=str(d.get("user_id") or "system"),
            status=d["status"],
            attempts=int(d.get("attempts") or 0),
            max_attempts=int(d.get("max_attempts") or 3),
            created_at=str(d["created_at"]),
            started_at=d.get("started_at"),
            finished_at=d.get("finished_at"),
            duration_ms=float(d.get("duration_ms") or 0.0),
            payload_summary=json.loads(ps) if isinstance(ps, str) else dict(ps or {}),
            result=json.loads(rs) if isinstance(rs, str) else dict(rs or {}),
            last_error=d.get("last_error"),
        )
