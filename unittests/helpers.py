"""Plain builders for test contracts, markets and the golden case."""

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from src.final.market import EquityMarketSegment, EquityMarketTermStructure
from src.final.phoenix_contract import PhoenixSingleV3Contract

GOLDEN_FIXTURE = Path(__file__).parent / "golden" / "phoenix-single-v3.json"

# A small, valid API price request.
PRICE_REQUEST = {
    "market": {
        "symbol": "SPY",
        "underlier_type": "etf",
        "currency": "USD",
        "valuation_time": "2026-07-13T12:00:00Z",
        "market_data_time": "2026-07-13T11:59:58Z",
        "spot": 100.0,
        "segments": [
            {
                "end_time_years": 1.0,
                "risk_free_rate": 0.03,
                "dividend_yield": 0.0,
                "volatility": 0.2,
            }
        ],
        "calendar": "XNYS",
        "day_count": "ACT/365F",
        "source": "protection-test",
    },
    "contract": {
        "reference_level": 100.0,
        "maturity_years": 1.0,
        "observation_times_years": [0.5, 1.0],
        "autocall_barrier_fracs": [1.05, 1.05],
        "coupon_barrier_frac": 1.0,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.7,
        "prior_knock_in_breached": False,
        "memory_coupon": False,
    },
    "n_paths": 20,
}


def make_contract(**overrides):
    """A one-year note with four observations; overrides replace any term."""
    values = {
        "reference_level": 100.0,
        "maturity_years": 1.0,
        "observation_times_years": (0.2, 0.45, 0.7, 1.0),
        "autocall_barrier_fracs": (1.05,) * 4,
        "coupon_barrier_frac": 1.0,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.7,
        "prior_knock_in_breached": False,
        "memory_coupon": False,
    }
    values.update(overrides)
    return PhoenixSingleV3Contract(**values)


def make_term_structure(segments=None, spot=100.0):
    timestamp = datetime(2026, 7, 13, 12, 0, tzinfo=timezone.utc)
    return EquityMarketTermStructure(
        symbol="SPY",
        underlier_type="etf",
        currency="USD",
        valuation_time=timestamp,
        market_data_time=timestamp,
        spot=spot,
        segments=tuple(
            segments
            or [
                EquityMarketSegment(
                    end_time_years=1.0,
                    risk_free_rate=0.03,
                    dividend_yield=0.0,
                    volatility=0.2,
                )
            ]
        ),
        calendar="XNYS",
        day_count="ACT/365F",
        source="test-fixture",
    )


def make_market(spot=100.0, rate=0.0, dividend=0.0, volatility=0.2, horizon=1.0):
    """A flat market whose single segment runs to ``horizon`` years."""
    valuation_time = datetime(2026, 1, 2, tzinfo=timezone.utc)
    return EquityMarketTermStructure(
        symbol="SPY",
        underlier_type="etf",
        currency="USD",
        valuation_time=valuation_time,
        market_data_time=valuation_time,
        spot=spot,
        segments=(
            EquityMarketSegment(
                end_time_years=horizon,
                risk_free_rate=rate,
                dividend_yield=dividend,
                volatility=volatility,
            ),
        ),
        calendar="XNYS",
        day_count="ACT/365F",
        source="test-fixture",
    )


def load_golden_fixture():
    return json.loads(GOLDEN_FIXTURE.read_text(encoding="utf-8"))


def golden_contract_and_market(case):
    """The contract and flat market stored in one golden case."""
    contract_values = case["contract"]
    contract = PhoenixSingleV3Contract(
        **{
            **contract_values,
            "observation_times_years": tuple(
                contract_values["observation_times_years"]
            ),
            "autocall_barrier_fracs": tuple(contract_values["autocall_barrier_fracs"]),
        }
    )
    (segment,) = case["market"]["segments"]
    market = make_market(
        spot=case["market"]["spot"],
        rate=segment["risk_free_rate"],
        dividend=segment["dividend_yield"],
        volatility=segment["volatility"],
        horizon=segment["end_time_years"],
    )
    return contract, market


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
