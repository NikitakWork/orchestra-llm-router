"""Bounded priority scheduler.

Single-process asyncio scheduler. NOT distributed; see docs for limitations.

Features:
- bounded admission (max_queue_size) -> QueueFullError backpressure
- priority (lower number = higher priority; FIFO within priority)
- fair scheduling: within a priority, least-recently-served user first
- global concurrency, per-user concurrency, per-backend concurrency
- queue-wait timeout + total timeout (for ``run``)
- cancellation: acquire/stream release slots in ``finally``
- backend instance selection key

Continuous batching and token-level scheduling are delegated to inference engines.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from orchestra.core.errors import PerUserLimitExceededError, QueueFullError, TimeoutError_

_DEFAULT_PRIORITY = 5


@dataclass
class Job:
    id: int
    request_id: str
    user: str
    backend_key: str
    priority: int
    seq: int
    per_backend_limit: int = 32
    enqueued_at: float = field(default_factory=time.monotonic)


@dataclass
class Permit:
    job: Job
    acquired_at: float = field(default_factory=time.monotonic)
    wait_seconds: float = 0.0


class Scheduler:
    def __init__(
        self,
        *,
        max_queue_size: int = 1000,
        global_concurrency: int = 64,
        per_user_concurrency: int = 8,
        per_backend_concurrency: int = 32,
        request_timeout_s: float = 120.0,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1")
        self.max_queue_size = max_queue_size
        self.global_concurrency = max(1, global_concurrency)
        self.per_user_concurrency = max(1, per_user_concurrency)
        self.per_backend_concurrency = max(1, per_backend_concurrency)
        self.request_timeout_s = request_timeout_s

        self._cond = asyncio.Condition()
        self._ready: list[Job] = []
        self._active = 0
        self._active_per_user: Counter[str] = Counter()
        self._active_per_backend: Counter[str] = Counter()
        self._user_served: Counter[str] = Counter()
        self._seq = 0
        self._next_id = 0

        # observability
        self.total_admitted = 0
        self.total_completed = 0
        self.total_rejected = 0
        self.total_cancelled = 0

    # ----------------------------- metrics ----------------------------- #
    def queue_depth(self) -> int:
        return len(self._ready)

    def active(self) -> int:
        return self._active

    def snapshot(self) -> dict:
        return {
            "queue_depth": len(self._ready),
            "active": self._active,
            "max_queue_size": self.max_queue_size,
            "global_concurrency": self.global_concurrency,
            "per_user_concurrency": self.per_user_concurrency,
            "per_backend_concurrency": self.per_backend_concurrency,
            "active_per_user": dict(self._active_per_user),
            "active_per_backend": dict(self._active_per_backend),
            "total_admitted": self.total_admitted,
            "total_completed": self.total_completed,
            "total_rejected": self.total_rejected,
            "total_cancelled": self.total_cancelled,
        }

    def pending_for_backend(self, backend_key: str) -> int:
        queued = sum(1 for j in self._ready if j.backend_key == backend_key)
        return self._active_per_backend[backend_key] + queued

    # ----------------------------- core ----------------------------- #
    def _can_run(self, job: Job) -> bool:
        if self._active >= self.global_concurrency:
            return False
        if self._active_per_user[job.user] >= self.per_user_concurrency:
            return False
        return self._active_per_backend[job.backend_key] < job.per_backend_limit

    def _fair_choice(self) -> Job | None:
        eligible = [j for j in self._ready if self._can_run(j)]
        if not eligible:
            return None
        best_prio = min(j.priority for j in eligible)
        cand = [j for j in eligible if j.priority == best_prio]
        users = sorted({j.user for j in cand}, key=lambda u: (self._user_served[u], u))
        chosen_user = users[0]
        return min((j for j in cand if j.user == chosen_user), key=lambda j: j.seq)

    @asynccontextmanager
    async def acquire(
        self,
        *,
        request_id: str,
        user: str = "anonymous",
        backend_key: str = "",
        priority: int = _DEFAULT_PRIORITY,
        per_backend_limit: int | None = None,
        queue_wait_timeout_s: float | None = None,
    ) -> AsyncIterator[Permit]:
        resolved_limit = per_backend_limit if per_backend_limit is not None else self.per_backend_concurrency
        # per-user hard limit on concurrently active + queued
        async with self._cond:
            if len(self._ready) >= self.max_queue_size:
                self.total_rejected += 1
                raise QueueFullError(
                    "request queue is full",
                    request_id=request_id,
                    details={"queue_depth": len(self._ready), "max_queue_size": self.max_queue_size},
                )
            if self._active_per_user[user] + self._queued_per_user(user) >= self.per_user_concurrency:
                self.total_rejected += 1
                raise PerUserLimitExceededError(
                    f"user '{user}' has too many in-flight or queued requests",
                    request_id=request_id,
                    details={
                        "limit": self.per_user_concurrency,
                        "active": self._active_per_user[user],
                        "queued": self._queued_per_user(user),
                    },
                )
            self._next_id += 1
            job = Job(
                id=self._next_id,
                request_id=request_id,
                user=user,
                backend_key=backend_key,
                priority=priority,
                seq=self._seq,
                per_backend_limit=resolved_limit,
            )
            self._seq += 1
            self._ready.append(job)
            self.total_admitted += 1
            self._cond.notify_all()

        permit: Permit | None = None
        try:
            permit = await self._wait_for_slot(job, queue_wait_timeout_s, request_id)
            try:
                yield permit
            finally:
                # release slot on completion, cancellation, error, or client disconnect
                async with self._cond:
                    self._active -= 1
                    self._active_per_user[job.user] -= 1
                    self._active_per_backend[job.backend_key] -= 1
                    self.total_completed += 1
                    self._cond.notify_all()
        except asyncio.CancelledError:
            self.total_cancelled += 1
            raise
        finally:
            # ensure job removed from ready if still there (e.g. cancelled while waiting)
            async with self._cond:
                if job in self._ready:
                    self._ready.remove(job)
                self._cond.notify_all()

    async def _wait_for_slot(
        self, job: Job, timeout_s: float | None, request_id: str
    ) -> Permit:
        start = time.monotonic()
        async with self._cond:
            while True:
                chosen = self._fair_choice()
                if chosen is job:
                    self._ready.remove(job)
                    self._active += 1
                    self._active_per_user[job.user] += 1
                    self._active_per_backend[job.backend_key] += 1
                    self._user_served[job.user] += 1
                    return Permit(
                        job=job, acquired_at=time.monotonic(), wait_seconds=time.monotonic() - job.enqueued_at
                    )
                wait_timeout = None
                if timeout_s is not None:
                    remaining = timeout_s - (time.monotonic() - start)
                    if remaining <= 0:
                        self._ready.remove(job)
                        self.total_rejected += 1
                        raise TimeoutError_("timed out waiting for scheduler slot", request_id=request_id)
                    wait_timeout = remaining
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=wait_timeout)
                except TimeoutError:
                    self._ready.remove(job)
                    self.total_rejected += 1
                    raise TimeoutError_(
                        "timed out waiting for scheduler slot", request_id=request_id
                    ) from None

    def _queued_per_user(self, user: str) -> int:
        return sum(1 for j in self._ready if j.user == user)

    # ----------------------------- convenience ----------------------------- #
    async def run(
        self,
        fn: Callable[[], Awaitable[Any]],
        *,
        request_id: str,
        user: str = "anonymous",
        backend_key: str = "",
        priority: int = _DEFAULT_PRIORITY,
        per_backend_limit: int | None = None,
        timeout_s: float | None = None,
        queue_wait_timeout_s: float | None = None,
    ) -> Any:
        timeout_s = self.request_timeout_s if timeout_s is None else timeout_s
        async with self.acquire(
            request_id=request_id,
            user=user,
            backend_key=backend_key,
            priority=priority,
            per_backend_limit=per_backend_limit,
            queue_wait_timeout_s=queue_wait_timeout_s,
        ):
            try:
                return await asyncio.wait_for(fn(), timeout=timeout_s)
            except TimeoutError as e:
                raise TimeoutError_(f"request timed out after {timeout_s}s", request_id=request_id) from e

    def check_per_user_limit(self, user: str) -> None:
        if self._active_per_user[user] >= self.per_user_concurrency:
            raise PerUserLimitExceededError(
                f"user '{user}' has too many in-flight requests", details={"limit": self.per_user_concurrency}
            )
