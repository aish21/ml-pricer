"""Request-level protection and observability for the public API.

The API is unauthenticated, and a single Monte Carlo request can hold hundreds
of megabytes for about a second. Several layers keep anonymous traffic from
exhausting one container:

* a per-client fixed-window rate limit on compute routes,
* a process-wide cap on concurrent compute requests with a short wait queue,
* a request-body size cap, and
* feature flags that hide the demo and legacy surfaces unless enabled.

Every request carries an ``X-Request-ID`` that is attached to its log records.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Awaitable, Callable

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response

from app import settings

logger = logging.getLogger("app.access")

REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)

# Paths that run Monte Carlo or call upstream market-data providers.
_COMPUTE_PREFIXES = ("/api/v1/", "/bb/", "/price/")
_COMPUTE_GET_PATHS = frozenset({"/api/v1/market-data/quote"})
_UNTRACKED_PATHS = frozenset({"/health/live", "/health/metrics"})


# --- Logging ----------------------------------------------------------------


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


_logging_configured = False


def configure_logging() -> None:
    """Install one stream handler that stamps records with the request id."""
    global _logging_configured
    if _logging_configured:
        return
    handler = logging.StreamHandler()
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(request_id)s] %(name)s.%(funcName)s: "
            "%(message)s"
        )
    )
    app_logger = logging.getLogger("app")
    app_logger.addHandler(handler)
    app_logger.setLevel(settings.log_level())
    app_logger.propagate = False
    _logging_configured = True


def current_request_id() -> str:
    return _request_id.get()


def _incoming_request_id(request: Request) -> str:
    supplied = request.headers.get(REQUEST_ID_HEADER, "")
    if _REQUEST_ID_PATTERN.fullmatch(supplied):
        return supplied
    return uuid.uuid4().hex


# --- Classification ---------------------------------------------------------


def is_compute_request(method: str, path: str) -> bool:
    if method == "GET":
        return path in _COMPUTE_GET_PATHS
    if method != "POST":
        return False
    return path.startswith(_COMPUTE_PREFIXES)


def client_key(request: Request) -> str:
    # uvicorn runs with --proxy-headers in the container, so request.client is
    # the forwarded client address when the platform proxy supplies one.
    return request.client.host if request.client else "unknown"


# --- Rate limiting ----------------------------------------------------------


class FixedWindowRateLimiter:
    """Small in-process fixed-window limiter with bounded memory."""

    def __init__(self, *, window_seconds: float = 60.0, max_clients: int = 10_000):
        self._window_seconds = window_seconds
        self._max_clients = max_clients
        self._lock = threading.Lock()
        self._windows: OrderedDict[str, tuple[float, int]] = OrderedDict()

    def check(
        self, key: str, limit: int, now: float | None = None
    ) -> tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)`` and count the request."""
        if limit <= 0:
            return True, 0.0
        current = time.monotonic() if now is None else now
        with self._lock:
            started, count = self._windows.get(key, (current, 0))
            if current - started >= self._window_seconds:
                started, count = current, 0
            if count >= limit:
                return False, max(0.0, self._window_seconds - (current - started))
            self._windows[key] = (started, count + 1)
            self._windows.move_to_end(key)
            while len(self._windows) > self._max_clients:
                self._windows.popitem(last=False)
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()


# --- Concurrency limiting ---------------------------------------------------


class ComputeLimiter:
    """Cap concurrent compute requests without binding to one event loop.

    A thread semaphore is used instead of an ``asyncio.Semaphore`` so the
    limiter works across event loops (tests create several). Waiting polls
    with ``asyncio.sleep`` and therefore never blocks the loop.
    """

    _POLL_SECONDS = 0.02

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._capacity = 0
        self._in_flight = 0

    def _try_acquire(self, capacity: int) -> bool:
        with self._lock:
            self._capacity = capacity
            if self._in_flight >= capacity:
                return False
            self._in_flight += 1
            return True

    async def acquire(self, capacity: int, timeout_seconds: float) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while not self._try_acquire(capacity):
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(self._POLL_SECONDS)
        return True

    def release(self) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"in_flight": self._in_flight, "capacity": self._capacity}


rate_limiter = FixedWindowRateLimiter()
compute_limiter = ComputeLimiter()


def protection_status() -> dict[str, object]:
    return {
        "rate_limit_per_minute": settings.rate_limit_per_minute(),
        "max_concurrent_compute": settings.max_concurrent_compute(),
        "compute": compute_limiter.snapshot(),
        "bb_terminal_enabled": settings.bb_terminal_enabled(),
        "legacy_routes_enabled": settings.legacy_routes_enabled(),
    }


def _error(status_code: int, message: str, **headers: str) -> JSONResponse:
    return JSONResponse(
        {"status": "error", "message": message},
        status_code=status_code,
        headers=headers or None,
    )


async def protect_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Apply body, rate and concurrency limits before the handler runs."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError:
            return _error(400, "invalid Content-Length header")
        if declared > settings.max_request_body_bytes():
            return _error(413, "request body too large")

    if not is_compute_request(request.method, request.url.path):
        return await call_next(request)

    allowed, retry_after = rate_limiter.check(
        client_key(request), settings.rate_limit_per_minute()
    )
    if not allowed:
        logger.warning("rate limit exceeded for %s", client_key(request))
        return _error(
            429,
            "too many requests; retry shortly",
            **{"Retry-After": str(max(1, int(retry_after) + 1))},
        )

    acquired = await compute_limiter.acquire(
        settings.max_concurrent_compute(), settings.compute_queue_timeout_seconds()
    )
    if not acquired:
        logger.warning("compute capacity exhausted; rejecting request")
        return _error(503, "server busy; retry shortly", **{"Retry-After": "5"})
    try:
        return await call_next(request)
    finally:
        compute_limiter.release()


async def observe_request(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
    *,
    on_started: Callable[[], None],
    on_finished: Callable[[int, float], None],
) -> Response:
    """Assign the request id, time the request and write one access record."""
    request_id = _incoming_request_id(request)
    token = _request_id.set(request_id)
    path = request.url.path
    tracked = path not in _UNTRACKED_PATHS
    if tracked:
        on_started()
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    except Exception:
        logger.exception("unhandled error for %s %s", request.method, path)
        raise
    finally:
        duration_ms = (time.perf_counter() - started) * 1_000.0
        if tracked:
            on_finished(status_code, duration_ms)
            logger.info(
                "%s %s -> %s in %.1f ms",
                request.method,
                path,
                status_code,
                duration_ms,
            )
        _request_id.reset(token)


# --- Feature flags ----------------------------------------------------------


def require_bb_terminal() -> None:
    if not settings.bb_terminal_enabled():
        raise HTTPException(status_code=404, detail="Not Found")


def require_legacy_routes() -> None:
    if not settings.legacy_routes_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
