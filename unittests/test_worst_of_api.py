"""The worst-of endpoints: what they accept, what they return, and live inputs."""

import math
from datetime import date, datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.backend import app
from app.services import worst_of_service
from app.services.market_data_common import MarketDataUpstreamError
from app.services.research_market_data import (
    ResearchMarketInvalidResponseError,
    YFinanceDividendProvider,
)
from app.services.worst_of_service import build_basket_market
from src.final.worst_of.network import HedgeNetworkError

client = TestClient(app)
URL = "/api/v2/worst-of/price"
MARKET_URL = "/api/v2/worst-of/market"
NOW = datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc)

REQUEST = {
    "note": {
        "observations": 4,
        "autocall_barrier_frac": 1.0,
        "coupon_barrier_frac": 0.7,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.6,
        "memory_coupon": True,
    },
    "stocks": [
        {"symbol": "MSFT", "volatility": 0.24, "dividend_yield": 0.007},
        {"symbol": "AMZN", "volatility": 0.31, "dividend_yield": 0.0},
        {"symbol": "META", "volatility": 0.34, "dividend_yield": 0.003},
    ],
    "correlation": 0.55,
    "risk_free_rate": 0.04,
    "accuracy": {"half_width": 0.002, "deadline_ms": 2000},
}


def changed(**changes):
    return {**REQUEST, **changes}


def with_note(**terms):
    return changed(note={**REQUEST["note"], **terms})


def test_prices_with_ml_by_default():
    response = client.post(URL, json=REQUEST)

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["pricing_method"] == "monte_carlo_ml_hedge"
    assert result["ml"]["used"] is True
    assert result["ml"]["plain_paths"] > result["n_paths"]
    assert result["ml"]["unavailable_reason"] is None
    assert result["accuracy"]["target_half_width"] == 0.002
    assert result["accuracy"]["achieved_half_width"] <= 0.002
    assert result["accuracy"]["engine_version"] == "worst-of-mc-v1"
    low, high = result["confidence_interval"]
    assert low < result["price"] < high


def test_ml_can_be_switched_off():
    result = client.post(URL, json=changed(use_ml=False)).json()["result"]

    assert result["pricing_method"] == "monte_carlo_adaptive"
    assert result["ml"] == {
        "used": False,
        "plain_paths": None,
        "unavailable_reason": None,
    }


def test_prices_without_ml_and_says_so_when_the_network_cannot_be_loaded(monkeypatch):
    def fail():
        raise HedgeNetworkError("the hedge network is not the audited one")

    monkeypatch.setattr(worst_of_service, "load_hedge_network", fail)
    worst_of_service.hedge_network.cache_clear()
    try:
        result = client.post(URL, json=REQUEST).json()["result"]
        ready = client.get("/health/ready")
    finally:
        worst_of_service.hedge_network.cache_clear()

    assert result["pricing_method"] == "monte_carlo_adaptive"
    assert result["ml"]["used"] is False
    assert "network" in result["ml"]["unavailable_reason"]
    # The page still prices, so the service is still ready.
    assert ready.status_code == 200
    assert ready.json()["worst_of_hedge_network"] == "unavailable"


def test_readiness_reports_the_network():
    assert client.get("/health/ready").json()["worst_of_hedge_network"] == "available"


@pytest.mark.parametrize(
    "body, message",
    [
        (with_note(observations=3), "2, 4, 6 or 12"),
        (with_note(autocall_barrier_frac=1.2), "1.1"),
        (with_note(coupon_rate=0.06), "0.05"),
        (with_note(coupon_barrier_frac=1.0, autocall_barrier_frac=0.95), "autocall"),
        (with_note(knock_in_frac=0.75), "coupon barrier"),
        (changed(correlation=0.95), "0.9"),
        (changed(risk_free_rate=0.07), "0.06"),
        (changed(stocks=REQUEST["stocks"][:1]), "at least 2"),
        (changed(stocks=REQUEST["stocks"] * 4), "at most 10"),
        (changed(stocks=REQUEST["stocks"][:1] * 2), "once"),
        (
            changed(
                stocks=[
                    *REQUEST["stocks"],
                    {"symbol": "COIN", "volatility": 0.9, "dividend_yield": 0.0},
                ]
            ),
            "0.8",
        ),
    ],
)
def test_refuses_what_the_network_was_not_audited_on(body, message):
    response = client.post(URL, json=body)

    assert response.status_code == 422
    assert message in str(response.json())


# --- Live inputs --------------------------------------------------------------


def closes(seed_weight, days=262):
    """Prices that share one driver with weight ``seed_weight``."""
    index = pd.bdate_range(end="2026-07-14", periods=days, tz="UTC")
    shared = np.random.default_rng(1).standard_normal(days)
    own = np.random.default_rng(int(seed_weight * 1000)).standard_normal(days)
    moves = seed_weight * shared + math.sqrt(1 - seed_weight**2) * own
    return pd.Series(100 * np.exp(np.cumsum(0.01 * moves)), index=index)


class FakeProviders:
    """The four data sources, for any symbol in ``series``."""

    def __init__(self, series):
        self.series = series
        self.quote_service = self.treasury_provider = self
        self.dividend_provider = self.option_provider = self

    def get_quote(self, symbol):
        quote = SimpleNamespace(symbol=symbol, spot=100.0, currency="USD")
        return SimpleNamespace(quote=quote), 1.0

    def get_curve(self, valuation_time):
        return SimpleNamespace(
            continuous_zero_rate=lambda tenor: 0.04, as_of_date=date(2026, 7, 14)
        )

    def get_yield(self, symbol, spot, valuation_time):
        return SimpleNamespace(continuous_yield=0.01)

    def get_closes(self, symbol, valuation_time):
        return self.series[symbol]

    def get_points(self, symbol, spot, valuation_time, target_tenors):
        assert tuple(target_tenors) == (1.0,)
        return (SimpleNamespace(volatility=0.3),)


def test_basket_market_averages_the_pairwise_correlations():
    series = {"A": closes(0.9), "B": closes(0.8), "C": closes(0.3)}
    basket = build_basket_market(
        ["A", "B", "C"], providers=FakeProviders(series), now=NOW
    )

    returns = np.array([np.diff(np.log(s)) for s in series.values()])
    pairs = np.corrcoef(returns)[np.triu_indices(3, 1)]
    assert basket["correlation"] == pytest.approx(pairs.mean())
    assert basket["risk_free_rate"] == 0.04
    assert [s["symbol"] for s in basket["stocks"]] == ["A", "B", "C"]
    assert basket["stocks"][0]["volatility"] == 0.3
    assert basket["stocks"][0]["dividend_yield"] == 0.01


def test_basket_market_refuses_histories_that_barely_overlap():
    series = {"A": closes(0.9), "B": closes(0.8).iloc[:50]}
    with pytest.raises(ResearchMarketInvalidResponseError, match="history"):
        build_basket_market(["A", "B"], providers=FakeProviders(series), now=NOW)


def test_dividend_provider_shares_one_download_between_yield_and_closes():
    prices = closes(0.5)
    history = pd.DataFrame({"Close": prices, "Dividends": 0.0})
    calls = []

    def ticker(symbol):
        def fetch(**kwargs):
            calls.append(symbol)
            return history

        return SimpleNamespace(history=fetch)

    provider = YFinanceDividendProvider(ticker_factory=ticker)
    provider.get_yield("MSFT", 100.0, NOW)

    pd.testing.assert_series_equal(
        provider.get_closes("MSFT", NOW), prices, check_names=False, check_freq=False
    )
    assert calls == ["MSFT"]


def test_market_endpoint_returns_the_basket_and_hides_provider_failures(monkeypatch):
    fake = FakeProviders({"MSFT": closes(0.9), "AMZN": closes(0.8)})
    monkeypatch.setattr(
        worst_of_service, "get_research_market_data_service", lambda: fake
    )
    served = client.post(MARKET_URL, json={"symbols": ["MSFT", "AMZN"]})
    assert served.status_code == 200
    assert 0 < served.json()["market"]["correlation"] < 1

    def down(symbol):
        raise MarketDataUpstreamError("Yahoo Finance is unavailable")

    monkeypatch.setattr(fake, "get_quote", down)
    failed = client.post(MARKET_URL, json={"symbols": ["MSFT", "AMZN"]})
    assert failed.status_code == 502
    assert failed.json()["message"] == "Yahoo Finance is unavailable"


def test_one_market_build_at_a_time_leaves_the_other_slots_for_pricing(monkeypatch):
    fake = FakeProviders({"MSFT": closes(0.9), "AMZN": closes(0.8)})
    monkeypatch.setattr(
        worst_of_service, "get_research_market_data_service", lambda: fake
    )
    body = {"symbols": ["MSFT", "AMZN"]}
    with worst_of_service._market_build:
        busy = client.post(MARKET_URL, json=body)
    assert busy.status_code == 503
    assert "another basket" in busy.json()["message"]
    assert client.post(MARKET_URL, json=body).status_code == 200


@pytest.mark.parametrize(
    "symbols", [["MSFT"], ["MSFT", "MSFT"], ["MSFT", "A/../B"], ["X"] * 11]
)
def test_market_endpoint_refuses_bad_symbol_lists(symbols):
    assert client.post(MARKET_URL, json={"symbols": symbols}).status_code == 422
