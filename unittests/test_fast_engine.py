from datetime import datetime, timezone

import numpy as np
import pytest

from src.final.fast_engine import build_path_plan, simulate_payoffs
from src.final.market import EquityMarketSegment, EquityMarketTermStructure
from src.final.payoffs import discounted_payoffs
from src.final.reference_pricer import phoenix_ledger
from src.final.simulation import simulate_piecewise_gbm_paths, standard_normal_shocks
from unittests.test_phoenix_payoff import make_contract, make_market

VALUATION_TIME = datetime(2026, 1, 2, tzinfo=timezone.utc)


def two_year_market():
    return EquityMarketTermStructure(
        symbol="SPY",
        underlier_type="etf",
        currency="USD",
        valuation_time=VALUATION_TIME,
        market_data_time=VALUATION_TIME,
        spot=100.0,
        segments=(
            EquityMarketSegment(
                end_time_years=2.0,
                risk_free_rate=0.03,
                dividend_yield=0.01,
                volatility=0.25,
            ),
        ),
        calendar="XNYS",
        day_count="ACT/365F",
        source="test-fixture",
    )


def sixths():
    return tuple(i / 6 for i in range(1, 7))


CASES = {
    "golden-baseline": lambda: (
        make_contract(
            observation_times_years=sixths(), autocall_barrier_fracs=(1.10,) * 6
        ),
        make_market(),
    ),
    "memory-coupons": lambda: (
        make_contract(
            observation_times_years=sixths(),
            memory_coupon=True,
            unpaid_coupon_count=2,
            reference_level=120.0,
            autocall_barrier_fracs=(1.10,) * 6,
        ),
        make_market(rate=0.02, dividend=0.01),
    ),
    "prior-knock-in": lambda: (
        make_contract(
            observation_times_years=sixths(),
            prior_knock_in_breached=True,
            autocall_barrier_fracs=(1.10,) * 6,
        ),
        make_market(),
    ),
    "step-down": lambda: (
        make_contract(
            observation_times_years=sixths(),
            autocall_barrier_fracs=(1.10, 1.08, 1.06, 1.04, 1.02, 1.00),
        ),
        make_market(rate=0.01),
    ),
    "two-year-monthly": lambda: (
        make_contract(
            maturity_years=2.0,
            observation_times_years=tuple(i / 12 for i in range(1, 25)),
            autocall_barrier_fracs=(1.05,) * 24,
        ),
        two_year_market(),
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_streaming_payoffs_match_the_reference_ledger_on_the_same_draws(case):
    contract, market = CASES[case]()
    plan = build_path_plan(contract, market)
    steps = len(plan.time_grid) - 1
    shocks = standard_normal_shocks(7, 64, steps)

    payoffs, terminal = simulate_payoffs(plan, lambda k: shocks[:, k], 64)

    expected = discounted_payoffs(
        phoenix_ledger(contract, market, plan.time_grid, shocks)
    )
    np.testing.assert_allclose(payoffs, expected, rtol=0, atol=1e-12)
    paths = simulate_piecewise_gbm_paths(market, plan.time_grid, shocks)
    np.testing.assert_allclose(
        terminal,
        market.discount_factor(contract.maturity_years) * paths[:, -1],
        rtol=0,
        atol=1e-12,
    )
