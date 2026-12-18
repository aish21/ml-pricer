"""Retry and cache plumbing shared by the market-data providers.

Every provider used to carry its own copy of the same backoff loop and TTL
cache. The copies had already drifted (one cache was unbounded), so they now
share this module and differ only in how they classify upstream errors.
"""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import Callable, Generic, Hashable, Optional, TypeVar

from yfinance.exceptions import YFRateLimitError


class LiveMarketDataError(Exception):
    pass


class MarketDataConfigurationError(LiveMarketDataError):
    pass


class MarketDataNotFoundError(LiveMarketDataError):
    pass


class MarketDataRateLimitError(LiveMarketDataError):
    pass


class MarketDataUpstreamError(LiveMarketDataError):
    pass


class MarketDataInvalidResponseError(LiveMarketDataError):
    pass


class MarketDataStaleError(LiveMarketDataError):
    pass


class MarketDataTypeMismatchError(LiveMarketDataError):
    pass


class MarketDataRequestError(LiveMarketDataError):
    pass


T = TypeVar("T")
V = TypeVar("V")

# translate(exc) -> (error to raise, whether another attempt may succeed)
Translator = Callable[[Exception], tuple[LiveMarketDataError, bool]]


def backoff_seconds(attempt: int) -> float:
    return min(0.25 * (2**attempt), 2.0)


def call_with_retries(
    operation: Callable[[], T],
    *,
    attempts: int,
    sleeper: Callable[[float], None],
    translate: Translator,
) -> T:
    """Run ``operation`` with capped exponential backoff.

    Errors the providers raise themselves (``LiveMarketDataError``) are final.
    Everything else goes through ``translate``, which decides the public error
    and whether retrying is worthwhile.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(attempts):
        try:
            return operation()
        except LiveMarketDataError:
            raise
        except Exception as exc:
            error, retryable = translate(exc)
            if not retryable or attempt + 1 == attempts:
                raise error from exc
        sleeper(backoff_seconds(attempt))
    raise AssertionError("unreachable: the final attempt always returns or raises")


def yfinance_translator(
    *,
    rate_limit_message: str,
    unavailable_message: str,
    final: Optional[Callable[[Exception], Optional[LiveMarketDataError]]] = None,
) -> Translator:
    """Yahoo Finance errors: rate limits and outages retry, ``final`` does not."""

    def translate(exc: Exception) -> tuple[LiveMarketDataError, bool]:
        if final is not None:
            error = final(exc)
            if error is not None:
                return error, False
        if isinstance(exc, YFRateLimitError):
            return MarketDataRateLimitError(rate_limit_message), True
        return MarketDataUpstreamError(unavailable_message), True

    return translate


class TTLCache(Generic[V]):
    """Thread-safe LRU cache whose entries expire at a caller-given time."""

    def __init__(self, max_entries: Optional[int] = None) -> None:
        self._entries: OrderedDict[Hashable, tuple[float, V]] = OrderedDict()
        self._lock = Lock()
        self._max_entries = max_entries

    def get(self, key: Hashable, now: float) -> tuple[bool, Optional[V]]:
        with self._lock:
            cached = self._entries.get(key)
            if cached is None:
                return False, None
            expires_at, value = cached
            if expires_at <= now:
                del self._entries[key]
                return False, None
            self._entries.move_to_end(key)
            return True, value

    def put(self, key: Hashable, value: V, expires_at: float) -> None:
        with self._lock:
            self._entries[key] = (expires_at, value)
            self._entries.move_to_end(key)
            if self._max_entries is not None:
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
