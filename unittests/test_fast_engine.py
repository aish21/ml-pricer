import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from benchmarks.reference_values import DEFAULT_OUT, pool_chunks

from src.final import fast_engine
from src.final.evaluation_stats import wilson_interval
from src.final.fast_engine import (
    CONFIDENCE_Z,
    MAX_BATCH_PATHS,
    MAX_FAST_PATHS,
    PricingCancelledError,
    _control_coefficient,
    build_path_plan,
    price_phoenix_fast,
    simulate_payoffs,
)
from src.final.market import EquityMarketSegment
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


def test_cancellation_stops_within_one_time_step():
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls == 10

    with pytest.raises(PricingCancelledError):
        fast_price(max_paths=4096, cancelled=cancelled)
    assert calls == 10


@pytest.mark.parametrize("antithetic", [True, False])
def test_a_cancellation_check_that_never_fires_changes_nothing(antithetic):
    options = {"half_width": 0.002, "antithetic": antithetic}
    plain = fast_price(**options)
    checked = fast_price(**options, cancelled=lambda: False)

    plain.pop("elapsed_ms")
    checked.pop("elapsed_ms")
    assert checked == plain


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


def test_control_mean_matches_its_expectation_with_dividends():
    # Pre-registered: seed, z, market and path count were fixed before the
    # first run. Outside the Bonferroni agreement family.
    contract = make_contract(
        maturity_years=2.0,
        observation_times_years=(0.5, 1.0, 1.5, 2.0),
    )
    market = make_term_structure(
        [
            EquityMarketSegment(
                end_time_years=0.5,
                risk_free_rate=0.03,
                dividend_yield=0.010,
                volatility=0.20,
            ),
            EquityMarketSegment(
                end_time_years=1.0,
                risk_free_rate=0.035,
                dividend_yield=0.015,
                volatility=0.22,
            ),
            EquityMarketSegment(
                end_time_years=2.0,
                risk_free_rate=0.04,
                dividend_yield=0.020,
                volatility=0.25,
            ),
        ]
    )
    plan = build_path_plan(contract, market)
    n_paths = 200_000
    rng = np.random.Generator(np.random.PCG64(2027))

    _, controls = simulate_payoffs(
        plan, lambda _: rng.standard_normal(n_paths), n_paths
    )

    z = NormalDist().inv_cdf(1 - 0.001 / 2)
    standard_error = controls.std(ddof=1) / math.sqrt(n_paths)
    assert abs(controls.mean() - plan.control_expectation) <= z * standard_error
    # Strong enough to catch an expectation that ignores dividends.
    assert abs(plan.spot - plan.control_expectation) > 3 * z * standard_error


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


REFERENCE = {
    case["case_id"]: case
    for case in json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))["cases"]
}
AGREEMENT_CASES = [case_id for case_id in REFERENCE if case_id != "coverage"]
AGREEMENT_CASE_COUNT = 4
AGREEMENT_PATHS = 500_000
AGREEMENT_SEED = 2026
# Bonferroni: each case at 1 - 0.05 / k keeps the whole set at 95%.
AGREEMENT_Z = NormalDist().inv_cdf(1 - 0.05 / (2 * AGREEMENT_CASE_COUNT))


def test_agreement_z_matches_the_number_of_cases():
    assert len(AGREEMENT_CASES) == AGREEMENT_CASE_COUNT


@pytest.mark.parametrize("case_id", AGREEMENT_CASES)
def test_fast_engine_agrees_with_high_precision_reference(case_id):
    case = REFERENCE[case_id]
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


# Both coverage scenarios price the stored ``coverage`` note. Each target was
# chosen by a pilot on seeds disjoint from the test's that looked only at batch
# counts, and fixed before any coverage result was seen; seeds and threshold
# are never changed to make a test pass.
COVERAGE_MIN_SHARE = 0.92
# Pilot on seeds 10,000 to 10,019: every run took 4 batches.
COVERAGE_SEEDS = range(400)
COVERAGE_HALF_WIDTH = 0.001
# Pilot on seeds 20,000 to 20,039: 22 runs took 3 batches and 18 took 4, so the
# data-dependent stopping time itself is exercised.
VARYING_STOP_SEEDS = range(400, 800)
VARYING_STOP_HALF_WIDTH = 0.0011


def coverage_runs(seeds, half_width):
    """Share of runs whose interval covers the reference, and their batch counts."""
    reference = REFERENCE["coverage"]
    contract, market = golden_contract_and_market(reference)

    covered, batches, stops = 0, [], []
    for seed in seeds:
        result = price_phoenix_fast(
            contract, market, seed=seed, half_width=half_width, deadline_ms=None
        )
        stops.append(result["stopped_by"])
        error = abs(result["price"] - reference["price"])
        covered += error <= result["achieved_half_width"]
        batches.append(result["batches"])

    trials = len(seeds)
    share = covered / trials
    low, high = wilson_interval(covered, trials)
    print(
        f"coverage at +/-{half_width}: {covered}/{trials} = {share:.4f}, "
        f"Wilson 95% interval ({low:.4f}, {high:.4f})"
    )
    # A run stopped by the path cap would not test the stopping rule. Checked
    # after the print so a failure still shows the share and interval.
    assert set(stops) == {"target"}
    return share, batches


def test_stopping_rule_covers_the_true_price():
    share, _ = coverage_runs(COVERAGE_SEEDS, COVERAGE_HALF_WIDTH)

    assert share >= COVERAGE_MIN_SHARE


def test_stopping_rule_covers_when_stop_times_vary():
    share, batches = coverage_runs(VARYING_STOP_SEEDS, VARYING_STOP_HALF_WIDTH)

    assert share >= COVERAGE_MIN_SHARE
    assert len(set(batches)) >= 2


FAST_GOLDEN = Path(__file__).parent / "golden" / "phoenix-fast-mc-v1.json"


def test_fast_engine_matches_frozen_golden_case():
    golden = json.loads(FAST_GOLDEN.read_text(encoding="utf-8"))
    contract, market = golden_contract_and_market(golden)

    result = price_phoenix_fast(
        contract,
        market,
        seed=golden["seed"],
        half_width=golden["half_width"],
        deadline_ms=golden["deadline_ms"],
    )

    expected = golden["expected"]
    assert result["engine_version"] == golden["engine_version"]
    assert result["price"] == pytest.approx(expected["price"], rel=0, abs=1e-12)
    assert result["standard_error"] == pytest.approx(
        expected["standard_error"], rel=0, abs=1e-12
    )
    assert result["n_paths"] == expected["n_paths"]
    assert result["batches"] == expected["batches"]
    assert result["stopped_by"] == expected["stopped_by"]
    assert result["achieved_half_width"] == pytest.approx(
        CONFIDENCE_Z * expected["standard_error"], rel=0, abs=1e-12
    )
    assert result["target_met"] is True
