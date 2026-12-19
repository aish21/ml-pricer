import pytest
from yfinance.exceptions import YFRateLimitError

from app.services.market_data_common import (
    MarketDataNotFoundError,
    MarketDataRateLimitError,
    MarketDataUpstreamError,
    TTLCache,
    call_with_retries,
    yfinance_translator,
)

TRANSLATE = yfinance_translator(
    rate_limit_message="rate limited",
    unavailable_message="unavailable",
    final=lambda exc: (
        MarketDataNotFoundError("missing") if isinstance(exc, KeyError) else None
    ),
)


def test_retries_transient_errors_with_capped_backoff():
    sleeps = []
    outcomes = iter([RuntimeError("blip"), RuntimeError("blip"), "ok"])

    def operation():
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert (
        call_with_retries(
            operation, attempts=3, sleeper=sleeps.append, translate=TRANSLATE
        )
        == "ok"
    )
    assert sleeps == [0.25, 0.5]


def test_final_attempt_raises_the_translated_error():
    def operation():
        raise YFRateLimitError()

    with pytest.raises(MarketDataRateLimitError, match="rate limited"):
        call_with_retries(
            operation, attempts=2, sleeper=lambda _s: None, translate=TRANSLATE
        )


def test_non_retryable_errors_fail_on_the_first_attempt():
    calls = []

    def operation():
        calls.append(1)
        raise KeyError("symbol")

    with pytest.raises(MarketDataNotFoundError):
        call_with_retries(
            operation, attempts=5, sleeper=lambda _s: None, translate=TRANSLATE
        )
    assert len(calls) == 1


def test_provider_errors_pass_through_untranslated():
    def operation():
        raise MarketDataUpstreamError("already classified")

    with pytest.raises(MarketDataUpstreamError, match="already classified"):
        call_with_retries(
            operation, attempts=3, sleeper=lambda _s: None, translate=TRANSLATE
        )


def test_ttl_cache_expires_and_evicts_least_recently_used():
    cache = TTLCache(max_entries=2)
    cache.put("a", 1, expires_at=10.0)
    cache.put("b", 2, expires_at=10.0)
    assert cache.get("a", now=5.0) == (True, 1)  # "a" is now most recent
    cache.put("c", 3, expires_at=10.0)

    assert cache.get("b", now=5.0) == (False, None)
    assert cache.get("c", now=10.0) == (False, None)  # expired at its deadline
    assert len(cache) == 1
