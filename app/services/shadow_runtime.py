"""Shared runtime helpers that keep shadow models off the request's critical path.

Shadow models are observational. A slow inference or a busy telemetry
database must never delay the Monte Carlo reference response, so:

* inference runs on a small dedicated pool and is abandoned after its budget;
* telemetry is written by one background worker with a bounded backlog, and
  observations are dropped, counted and logged rather than queued without
  limit when the database falls behind.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

_INFERENCE_EXECUTOR = ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="shadow-inference"
)


class ShadowTimeoutError(TimeoutError):
    pass


def run_with_timeout(function: Callable[..., T], timeout_s: float, *args: Any) -> T:
    """Run ``function`` on the shadow pool and give up after ``timeout_s``.

    A started Python task cannot be interrupted, so an abandoned inference
    keeps one of the two shadow workers busy until it finishes; the request
    itself is released immediately.
    """
    future = _INFERENCE_EXECUTOR.submit(function, *args)
    try:
        return future.result(timeout=timeout_s)
    except FutureTimeout as exc:
        future.cancel()
        raise ShadowTimeoutError("shadow inference exceeded its budget") from exc


class BackgroundTelemetryWriter:
    """Single-worker writer so SQLite telemetry never blocks a response."""

    def __init__(self, *, max_pending: int = 256) -> None:
        self._max_pending = max_pending
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="shadow-telemetry"
        )
        self._lock = threading.Lock()
        self._pending = 0
        self._dropped = 0
        self._failed = 0
        self._written = 0
        self._futures: set[Future] = set()

    def submit(self, function: Callable[..., bool], /, **kwargs: Any) -> bool:
        """Queue one write; return ``False`` if the backlog is full."""
        with self._lock:
            if self._pending >= self._max_pending:
                self._dropped += 1
                dropped = self._dropped
            else:
                self._pending += 1
                dropped = 0
        if dropped:
            if dropped == 1 or dropped % 100 == 0:
                logger.warning("shadow telemetry backlog full; dropped %d", dropped)
            return False
        future = self._executor.submit(self._run, function, kwargs)
        with self._lock:
            self._futures.add(future)
        future.add_done_callback(self._forget)
        return True

    def _run(self, function: Callable[..., bool], kwargs: dict[str, Any]) -> None:
        try:
            recorded = function(**kwargs)
            with self._lock:
                if recorded:
                    self._written += 1
        except Exception:
            with self._lock:
                self._failed += 1
            logger.warning("shadow telemetry write failed", exc_info=True)
        finally:
            with self._lock:
                self._pending -= 1

    def _forget(self, future: Future) -> None:
        with self._lock:
            self._futures.discard(future)

    def flush(self, timeout_s: float = 10.0) -> bool:
        """Wait for queued writes; used by tests and orderly shutdown."""
        with self._lock:
            futures = list(self._futures)
        for future in futures:
            try:
                future.result(timeout=timeout_s)
            except FutureTimeout:
                return False
        return True

    def status(self) -> dict[str, int]:
        with self._lock:
            return {
                "pending": self._pending,
                "written": self._written,
                "dropped": self._dropped,
                "failed": self._failed,
                "max_pending": self._max_pending,
            }


telemetry_writer = BackgroundTelemetryWriter()
