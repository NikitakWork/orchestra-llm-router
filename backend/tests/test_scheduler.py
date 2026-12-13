"""Scheduler tests: bounded queue, concurrency limits, priorities, cancellation."""

from __future__ import annotations

import asyncio

import pytest

from orchestra.core.errors import PerUserLimitExceededError, QueueFullError, TimeoutError_
from orchestra.scheduler.scheduler import Permit, Scheduler


@pytest.mark.asyncio
async def test_scheduler_admit_and_release():
    s = Scheduler(max_queue_size=10, global_concurrency=2, per_user_concurrency=2, per_backend_concurrency=2)
    async with s.acquire(request_id="r1", user="u1", backend_key="m:b1") as permit:
        assert isinstance(permit, Permit)
        assert s.active() == 1
    assert s.active() == 0


@pytest.mark.asyncio
async def test_scheduler_queue_full_backpressure():
    # r1 holds the only slot (user u1). r2 (user u2) waits in the queue (depth=1 == max_queue_size).
    # r3, arriving while queue is full, must get QueueFullError.
    s = Scheduler(max_queue_size=1, global_concurrency=1, per_user_concurrency=4, per_backend_concurrency=4)

    async def hold_r2():
        async with s.acquire(request_id="r2", user="u2", backend_key="m:b1"):
            await asyncio.sleep(10)

    async with s.acquire(request_id="r1", user="u1", backend_key="m:b1"):
        # Start r2 so it blocks inside the queue.
        r2_task = asyncio.create_task(hold_r2())
        await asyncio.sleep(0.05)  # let r2 enter the ready queue
        assert s.queue_depth() == 1

        # r3 should fail immediately because the queue is full.
        with pytest.raises(QueueFullError):
            async with s.acquire(request_id="r3", user="u3", backend_key="m:b1"):
                pass

        r2_task.cancel()
        try:
            await r2_task
        except asyncio.CancelledError:
            pass

    # After r1 releases, queue should drain.
    await asyncio.sleep(0.05)
    assert s.queue_depth() == 0
    assert s.active() == 0


@pytest.mark.asyncio
async def test_scheduler_global_concurrency_limit():
    s = Scheduler(
        max_queue_size=100, global_concurrency=2, per_user_concurrency=100, per_backend_concurrency=100
    )
    active_max = 0
    current = 0
    lock = asyncio.Lock()

    async def hold(rid: str):
        nonlocal active_max, current
        async with s.acquire(request_id=rid, user="u", backend_key="m:b1"):
            async with lock:
                current += 1
                active_max = max(active_max, current)
            await asyncio.sleep(0.05)
            async with lock:
                current -= 1

    await asyncio.gather(*(hold(f"r{i}") for i in range(5)))
    assert active_max <= 2


@pytest.mark.asyncio
async def test_scheduler_per_user_limit():
    s = Scheduler(
        max_queue_size=100, global_concurrency=100, per_user_concurrency=1, per_backend_concurrency=100
    )

    async def hold(rid: str):
        async with s.acquire(request_id=rid, user="u1", backend_key="m:b1"):
            await asyncio.sleep(0.05)

    async with s.acquire(request_id="r1", user="u1", backend_key="m:b1"):
        with pytest.raises(PerUserLimitExceededError):
            async with s.acquire(request_id="r2", user="u1", backend_key="m:b2"):
                pass


@pytest.mark.asyncio
async def test_scheduler_priority_order():
    s = Scheduler(
        max_queue_size=100, global_concurrency=1, per_user_concurrency=100, per_backend_concurrency=100
    )
    order = []

    async def job(rid: str, priority: int, delay: float = 0.05):
        async with s.acquire(request_id=rid, user="u", backend_key="m:b1", priority=priority):
            order.append(rid)
            await asyncio.sleep(delay)

    # Hold the only slot with a low-priority job, then enqueue more lows + one high.
    # When the slot releases, high-priority waiting job should run before low-priority ones.
    async with s.acquire(request_id="first", user="u", backend_key="m:b1", priority=9):
        order.append("first")
        await asyncio.sleep(0.02)

        low2 = asyncio.create_task(job("low2", priority=9))
        high = asyncio.create_task(job("high", priority=1))
        low3 = asyncio.create_task(job("low3", priority=9))
        await asyncio.sleep(0.05)  # let them all enter the ready queue

    await asyncio.gather(low2, high, low3)

    assert order[0] == "first"
    high_idx = order.index("high")
    low2_idx = order.index("low2")
    low3_idx = order.index("low3")
    assert high_idx < low2_idx, f"High priority should run before low2, got {order}"
    assert high_idx < low3_idx, f"High priority should run before low3, got {order}"


@pytest.mark.asyncio
async def test_scheduler_cancellation_releases_slot():
    s = Scheduler(
        max_queue_size=10, global_concurrency=1, per_user_concurrency=10, per_backend_concurrency=10
    )

    async def slow_job():
        async with s.acquire(request_id="r1", user="u", backend_key="m:b1"):
            await asyncio.sleep(10)  # never completes naturally

    task = asyncio.create_task(slow_job())
    await asyncio.sleep(0.05)
    assert s.active() == 1
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    await asyncio.sleep(0.05)
    assert s.active() == 0


@pytest.mark.asyncio
async def test_scheduler_queue_wait_timeout():
    s = Scheduler(
        max_queue_size=100, global_concurrency=1, per_user_concurrency=100, per_backend_concurrency=100
    )

    async with s.acquire(request_id="r1", user="u", backend_key="m:b1"):
        await asyncio.sleep(0.02)
        with pytest.raises(TimeoutError_):
            async with s.acquire(request_id="r2", user="u", backend_key="m:b1", queue_wait_timeout_s=0.02):
                pass


@pytest.mark.asyncio
async def test_scheduler_snapshot():
    s = Scheduler(max_queue_size=10, global_concurrency=4, per_user_concurrency=4, per_backend_concurrency=4)
    snap = s.snapshot()
    assert snap["max_queue_size"] == 10
    assert snap["global_concurrency"] == 4
    assert snap["queue_depth"] == 0
    assert snap["active"] == 0


@pytest.mark.asyncio
async def test_scheduler_check_per_user_limit():
    s = Scheduler(
        max_queue_size=100, global_concurrency=100, per_user_concurrency=1, per_backend_concurrency=100
    )
    s.check_per_user_limit("u1")  # OK, no active requests
    s._active_per_user["u1"] = 1
    with pytest.raises(PerUserLimitExceededError):
        s.check_per_user_limit("u1")


@pytest.mark.asyncio
async def test_scheduler_run():
    s = Scheduler(max_queue_size=10, global_concurrency=4, per_user_concurrency=4, per_backend_concurrency=4)

    async def fn():
        return 42

    result = await s.run(fn, request_id="r1", user="u", backend_key="m:b1")
    assert result == 42
