"""Compute slots: who may run, for how long, and when to stop.

Every endpoint that runs Monte Carlo or calls a market-data provider goes
through ``run_compute``. It caps how many run at once, counts queue time
against the caller's deadline, and stops work whose caller has gone.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from app import settings
from app.services.operations_monitoring import percentile

logger = logging.getLogger(__name__)

# A request with a deadline stops queueing once this much of it is left. It is
# also the smallest deadline the API accepts.
MIN_COMPUTE_MS = 50.0
# nginx's convention for a client that closed the connection. Nobody receives
# it; it marks the request in the logs and metrics.
CLIENT_CLOSED_REQUEST = 499


@dataclass(frozen=True)
class ComputeTicket:
    """What a piece of work needs to know about its caller."""

    queued_ms: float
    remaining_ms: float | None
    cancelled: Callable[[], bool]


class ComputeLimiter:
    """Cap concurrent compute requests without binding to one event loop.

    A thread lock is used instead of an ``asyncio.Semaphore`` so the limiter
    works across event loops (tests create several). Waiting polls with
    ``asyncio.sleep`` and therefore never blocks the loop.
    """

    _POLL_SECONDS = 0.02

    def __init__(self, *, window_size: int = 1_000) -> None:
        self._lock = threading.Lock()
        self._capacity = 0
        self._in_flight = 0
        self._refused = 0
        self._abandoned = 0
        self._waits_ms: deque[float] = deque(maxlen=window_size)

    def _try_acquire(self, capacity: int) -> bool:
        with self._lock:
            self._capacity = capacity
            if self._in_flight >= capacity:
                return False
            self._in_flight += 1
            return True

    async def acquire(
        self,
        capacity: int,
        timeout_seconds: float,
        gave_up: Callable[[], bool] = lambda: False,
    ) -> bool:
        """Take a slot, or return False on the timeout or once ``gave_up()``.

        A free slot is taken even when the timeout has already passed.
        """
        deadline = time.monotonic() + timeout_seconds
        while not self._try_acquire(capacity):
            left = deadline - time.monotonic()
            if left <= 0 or gave_up():
                return False
            await asyncio.sleep(min(self._POLL_SECONDS, left))
        return True

    def release(self) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)

    def record_wait(self, queued_ms: float) -> None:
        with self._lock:
            self._waits_ms.append(queued_ms)

    def record_refused(self) -> None:
        with self._lock:
            self._refused += 1

    def record_abandoned(self) -> None:
        with self._lock:
            self._abandoned += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            waits = list(self._waits_ms)
            counts = {
                "in_flight": self._in_flight,
                "capacity": self._capacity,
                "refused": self._refused,
                "abandoned": self._abandoned,
            }
        return {
            **counts,
            "queue_wait_ms": {
                "window_size": len(waits),
                "p50": percentile(waits, 0.50),
                "p99": percentile(waits, 0.99),
            },
        }


compute_limiter = ComputeLimiter()


async def _watch_for_disconnect(request: Request, gone: threading.Event) -> None:
    # ``request.is_disconnected()`` never reports a disconnect behind the app's
    # ``@app.middleware("http")`` layers; waiting for the message does.
    while (await request.receive())["type"] != "http.disconnect":
        pass
    gone.set()


def _refused() -> Response:
    compute_limiter.record_refused()
    logger.warning("compute capacity exhausted; rejecting request")
    return JSONResponse(
        {"status": "error", "message": "server busy; retry shortly"},
        status_code=503,
        headers={"Retry-After": "5"},
    )


def _abandoned() -> Response:
    compute_limiter.record_abandoned()
    return Response(status_code=CLIENT_CLOSED_REQUEST)


async def run_compute(
    request: Request,
    work: Callable[[ComputeTicket], Any],
    *,
    deadline_ms: float | None = None,
) -> Any:
    """Run ``work`` in a thread once a slot is free, and return its result.

    ``deadline_ms`` counts from when the request reached the app. Returns a 503
    if no slot frees up in time, and a 499 if the caller leaves. The slot is
    held until the thread ends, even when nobody is waiting for it, so the cap
    is on work that is really running.
    """

    def elapsed_ms() -> float:
        return (time.perf_counter() - request.state.received_at) * 1000.0

    wait_seconds = settings.compute_queue_timeout_seconds()
    if deadline_ms is not None:
        spare_ms = deadline_ms - MIN_COMPUTE_MS - elapsed_ms()
        wait_seconds = min(wait_seconds, spare_ms / 1000.0)

    gone = threading.Event()
    watcher = asyncio.create_task(_watch_for_disconnect(request, gone))
    try:
        if not await compute_limiter.acquire(
            settings.max_concurrent_compute(), wait_seconds, gone.is_set
        ):
            return _abandoned() if gone.is_set() else _refused()
        try:
            if gone.is_set():
                return _abandoned()
            queued_ms = elapsed_ms()
            compute_limiter.record_wait(queued_ms)
            ticket = ComputeTicket(
                queued_ms=queued_ms,
                remaining_ms=None if deadline_ms is None else deadline_ms - queued_ms,
                cancelled=gone.is_set,
            )
            # Waits for the thread even if this request's scope is cancelled.
            result = await run_in_threadpool(work, ticket)
        except Exception:
            if gone.is_set():
                return _abandoned()
            raise
        finally:
            compute_limiter.release()
        return _abandoned() if gone.is_set() else result
    finally:
        watcher.cancel()
