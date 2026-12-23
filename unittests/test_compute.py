"""Queueing, refusal, cancellation and slot release in the compute helper."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from app import compute

WAIT_S = 5.0


class StubRequest:
    """A request whose caller leaves when ``leave()`` is called."""

    def __init__(self, age_ms: float = 0.0):
        self.state = SimpleNamespace(received_at=time.perf_counter() - age_ms / 1000)
        self._left = asyncio.Event()

    def leave(self) -> None:
        self._left.set()

    async def receive(self) -> dict:
        await self._left.wait()
        return {"type": "http.disconnect"}


class HeldWork:
    """Work that occupies its slot until ``finish()``, ignoring cancellation."""

    def __init__(self):
        self._started = threading.Event()
        self._finish = threading.Event()

    def __call__(self, ticket):
        self._started.set()
        assert self._finish.wait(WAIT_S)
        return "held"

    async def started(self) -> None:
        assert await asyncio.to_thread(self._started.wait, WAIT_S)

    def finish(self) -> None:
        self._finish.set()


@pytest.fixture(autouse=True)
def limiter(monkeypatch):
    """One fresh slot per test."""
    monkeypatch.setenv("MAX_CONCURRENT_COMPUTE", "1")
    fresh = compute.ComputeLimiter()
    monkeypatch.setattr(compute, "compute_limiter", fresh)
    return fresh


async def hold_the_slot():
    held = HeldWork()
    task = asyncio.create_task(compute.run_compute(StubRequest(), held))
    await held.started()
    return held, task


def never_runs(ticket):
    raise AssertionError("the work must not run")


def test_a_free_slot_is_taken_even_when_the_deadline_is_nearly_spent():
    async def scenario():
        return await compute.run_compute(
            StubRequest(age_ms=5), lambda ticket: ticket, deadline_ms=50
        )

    ticket = asyncio.run(scenario())
    assert ticket.queued_ms >= 5
    assert ticket.remaining_ms < 45.1
    assert ticket.cancelled() is False


def test_queue_time_comes_out_of_the_deadline(limiter):
    async def scenario():
        held, holder = await hold_the_slot()
        queued = asyncio.create_task(
            compute.run_compute(StubRequest(), lambda ticket: ticket, deadline_ms=1000)
        )
        await asyncio.sleep(0.1)
        held.finish()
        assert await holder == "held"
        return await queued

    ticket = asyncio.run(scenario())
    assert ticket.queued_ms >= 90
    assert ticket.remaining_ms + ticket.queued_ms == pytest.approx(1000, abs=1)
    waits = limiter.snapshot()["queue_wait_ms"]
    assert waits["window_size"] == 2
    assert waits["p99"] >= 90


def test_a_request_that_cannot_start_in_time_is_refused_before_its_deadline(limiter):
    async def scenario():
        held, holder = await hold_the_slot()
        started = time.perf_counter()
        response = await compute.run_compute(StubRequest(), never_runs, deadline_ms=200)
        elapsed_ms = (time.perf_counter() - started) * 1000
        held.finish()
        await holder
        return response, elapsed_ms

    response, elapsed_ms = asyncio.run(scenario())
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert elapsed_ms < 200
    assert limiter.snapshot()["refused"] == 1


def test_work_without_a_deadline_waits_for_the_configured_timeout(monkeypatch):
    monkeypatch.setenv("COMPUTE_QUEUE_TIMEOUT_S", "0.05")

    async def scenario():
        held, holder = await hold_the_slot()
        refused = await compute.run_compute(StubRequest(), never_runs)
        held.finish()
        await holder
        return refused, await compute.run_compute(StubRequest(), lambda ticket: ticket)

    refused, ticket = asyncio.run(scenario())
    assert refused.status_code == 503
    assert ticket.remaining_ms is None


def test_a_caller_who_leaves_the_queue_never_takes_a_slot(limiter):
    async def scenario():
        held, holder = await hold_the_slot()
        request = StubRequest()
        queued = asyncio.create_task(compute.run_compute(request, never_runs))
        await asyncio.sleep(0.03)
        request.leave()
        response = await asyncio.wait_for(queued, 1.0)
        assert limiter.snapshot()["in_flight"] == 1
        held.finish()
        await holder
        return response

    assert asyncio.run(scenario()).status_code == 499
    assert limiter.snapshot()["abandoned"] == 1
    assert limiter.snapshot()["refused"] == 0
    assert limiter.snapshot()["in_flight"] == 0


def test_a_caller_who_leaves_as_the_slot_frees_does_not_leak_it(limiter):
    async def scenario():
        held, holder = await hold_the_slot()
        request = StubRequest()
        queued = asyncio.create_task(compute.run_compute(request, never_runs))
        await asyncio.sleep(0.03)
        request.leave()
        held.finish()
        await holder
        return await queued

    assert asyncio.run(scenario()).status_code == 499
    assert limiter.snapshot()["in_flight"] == 0


def test_the_slot_is_held_until_the_thread_ends(limiter):
    async def scenario():
        held = HeldWork()
        request = StubRequest()
        running = asyncio.create_task(compute.run_compute(request, held))
        await held.started()
        request.leave()
        await asyncio.sleep(0.05)
        assert limiter.snapshot()["in_flight"] == 1
        assert not running.done()
        held.finish()
        return await running

    assert asyncio.run(scenario()).status_code == 499
    assert limiter.snapshot()["in_flight"] == 0


def test_running_work_is_told_that_its_caller_left(limiter):
    async def scenario():
        started = threading.Event()

        def work(ticket):
            started.set()
            give_up = time.monotonic() + WAIT_S
            while not ticket.cancelled():
                assert time.monotonic() < give_up
                time.sleep(0.001)
            raise RuntimeError("stopped early")

        request = StubRequest()
        running = asyncio.create_task(compute.run_compute(request, work))
        await asyncio.to_thread(started.wait, WAIT_S)
        request.leave()
        return await running

    # An error raised after the caller left is an abandoned request, not a 500.
    assert asyncio.run(scenario()).status_code == 499
    assert limiter.snapshot()["abandoned"] == 1
    assert limiter.snapshot()["in_flight"] == 0


def test_an_error_frees_the_slot(limiter):
    def work(ticket):
        raise RuntimeError("engine failed")

    async def scenario():
        await compute.run_compute(StubRequest(), work)

    with pytest.raises(RuntimeError, match="engine failed"):
        asyncio.run(scenario())
    assert limiter.snapshot()["in_flight"] == 0
    assert limiter.snapshot()["abandoned"] == 0
