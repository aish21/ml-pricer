import json
import math
from statistics import NormalDist

import numpy as np
import pytest

from benchmarks.reference_values import DEFAULT_OUT, pool_chunks

from src.final import fast_engine
from src.final.fast_engine import (
    MAX_BATCH_PATHS,
    MAX_FAST_PATHS,
    _control_coefficient,
    build_path_plan,
    price_phoenix_fast,
    simulate_payoffs,
)
from src.final.payoffs import discounted_payoffs
from src.final.reference_pricer import phoenix_ledger
from src.final.simulation import simulate_piecewise_gbm_paths, standard_normal_shocks
from unittests.helpers import (
    golden_contract_and_market,
    load_golden_fixture,
    make_contract,
    make_market,
    make_term_structure,
)


def sixths():
    return tuple(i / 6 for i in range(1, 7))


CASES = {
    "golden-baseline": lambda: golden_contract_and_market(
        load_golden_fixture()["cases"][0]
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
        make_market(rate=0.03, dividend=0.01, volatility=0.25, horizon=2.0),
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


def fast_price(contract=None, market=None, **options):
    options = {"seed": 11, "half_width": None, "deadline_ms": None, **options}
    return price_phoenix_fast(
        contract or make_contract(), market or make_term_structure(), **options
    )


@pytest.fixture
def batch_sizes(monkeypatch):
    """Record the path count of every ``simulate_payoffs`` call."""
    sizes = []

    def spy(plan, normals, n_paths):
        sizes.append(n_paths)
        return simulate_payoffs(plan, normals, n_paths)

    monkeypatch.setattr(fast_engine, "simulate_payoffs", spy)
    return sizes


def test_target_stop_is_deterministic_and_honest():
    first = fast_price(half_width=0.002)
    second = fast_price(half_width=0.002)

    first.pop("elapsed_ms")
    second.pop("elapsed_ms")
    assert first == second
    assert first["stopped_by"] == "target"
    assert first["target_met"] is True
    assert first["achieved_half_width"] <= 0.002
    assert first["batches"] >= 2


def test_target_never_stops_after_one_batch():
    result = fast_price(half_width=0.05)

    assert result["batches"] == 2
    assert result["n_paths"] == 4096 + 8192


def test_first_batch_runs_even_past_the_deadline():
    ticks = iter(range(1000))

    result = fast_price(half_width=0.002, deadline_ms=50, clock=lambda: next(ticks))

    assert result["batches"] == 1
    assert result["n_paths"] == 4096
    assert result["stopped_by"] == "deadline"
    assert result["target_met"] is False
    assert result["elapsed_ms"] > 50


def test_path_cap_stops_a_fixed_run(batch_sizes):
    result = fast_price(max_paths=20_000)

    assert result["n_paths"] == 20_000
    assert result["stopped_by"] == "path_cap"
    assert result["batches"] == 3
    assert batch_sizes == [4096, 8192, 7712]
    assert result["target_met"] is False
    assert result["target_half_width"] is None


def test_flat_payoff_is_finite():
    # Every path autocalls at the first date, so the payoff is the same on all.
    contract = make_contract(
        coupon_barrier_frac=0.01,
        autocall_barrier_fracs=(0.01,) * 4,
        knock_in_frac=0.005,
    )

    result = fast_price(contract, half_width=0.0002)

    assert np.isfinite(result["standard_error"])
    assert np.isfinite(result["control_variate_beta"])
    assert result["target_met"] is True
    assert result["batches"] == 2


def test_constant_control_gives_a_zero_coefficient():
    payoffs = np.random.default_rng(0).standard_normal(2048)
    # 0.1 is not exact in binary, so its float mean carries rounding noise.
    assert _control_coefficient(payoffs, np.full(2048, 0.1)) == 0.0


@pytest.mark.parametrize("antithetic", [True, False])
def test_constant_control_is_finite_on_the_smallest_legal_volatility(antithetic):
    # The step variance underflows to zero, so every path is the same.
    market = make_market(rate=0.03, volatility=1e-200)

    result = fast_price(market=market, half_width=0.0002, antithetic=antithetic)

    assert result["control_variate_beta"] == 0.0
    assert np.isfinite(result["standard_error"])
    assert result["target_met"] is True


def test_tightest_target_on_long_note_respects_caps(batch_sizes):
    contract, market = CASES["two-year-monthly"]()

    result = fast_price(contract, market, half_width=0.0002, deadline_ms=2000)

    assert result["n_paths"] <= MAX_FAST_PATHS
    assert result["target_met"] == (result["stopped_by"] == "target")
    if result["target_met"]:
        assert result["achieved_half_width"] <= 0.0002
    assert max(batch_sizes) <= MAX_BATCH_PATHS
    assert sum(batch_sizes) == result["n_paths"]


@pytest.fixture(scope="module")
def all_on_baseline():
    return fast_price(seed=101, max_paths=200_000)


@pytest.mark.parametrize(
    "antithetic, control_variate",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_variance_reduction_flags_are_unbiased(
    all_on_baseline, antithetic, control_variate
):
    baseline = all_on_baseline
    result = fast_price(
        seed=102,
        max_paths=200_000,
        antithetic=antithetic,
        control_variate=control_variate,
    )

    tolerance = 2.5 * np.hypot(baseline["standard_error"], result["standard_error"])
    assert abs(result["price"] - baseline["price"]) <= tolerance


def test_pooled_chunks_equal_one_variance_over_all_samples():
    rng = np.random.default_rng(5)
    first = rng.normal(1.0, 2.0, 500)
    second = rng.normal(1.5, 3.0, 500)
    samples = np.concatenate([first, second])

    mean, standard_error = pool_chunks(
        [first.mean(), second.mean()],
        [first.var(ddof=1), second.var(ddof=1)],
        500,
    )

    assert mean == pytest.approx(samples.mean(), rel=0, abs=1e-12)
    expected = math.sqrt(samples.var(ddof=1) / samples.size)
    assert standard_error == pytest.approx(expected, rel=1e-12)


REFERENCE_CASES = [
    case["case_id"]
    for case in json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))["cases"]
    if case["case_id"] != "coverage"
]
AGREEMENT_PATHS = 500_000
AGREEMENT_SEED = 2026
AGREEMENT_Z = NormalDist().inv_cdf(1 - 0.05 / (2 * 4))


@pytest.mark.parametrize("case_id", REFERENCE_CASES)
def test_fast_engine_agrees_with_high_precision_reference(case_id):
    (case,) = (
        stored
        for stored in json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))["cases"]
        if stored["case_id"] == case_id
    )
    contract, market = golden_contract_and_market(case)

    fast = price_phoenix_fast(
        contract,
        market,
        seed=AGREEMENT_SEED,
        half_width=None,
        deadline_ms=None,
        max_paths=AGREEMENT_PATHS,
    )

    tolerance = AGREEMENT_Z * math.hypot(fast["standard_error"], case["standard_error"])
    assert abs(fast["price"] - case["price"]) <= tolerance
