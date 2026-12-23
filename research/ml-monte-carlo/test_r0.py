"""Checks on the exact grid and the hedged kernel. Run with pytest from the root."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from hedged_kernel import simulate_hedged  # noqa: E402
from phoenix_grid import PhoenixGrid, hedge_schedule  # noqa: E402
from src.final.fast_engine import build_path_plan, simulate_payoffs  # noqa: E402
from unittests.helpers import (  # noqa: E402
    golden_contract_and_market,
    make_contract,
    make_market,
)

REFERENCES = HERE.parents[1] / "unittests/golden/phoenix-high-precision-reference.json"
CASES = json.loads(REFERENCES.read_text(encoding="utf-8"))["cases"]
by_case = pytest.mark.parametrize("case", CASES, ids=lambda case: case["case_id"])


def plan_of(case):
    return build_path_plan(*golden_contract_and_market(case))


def normals(seed, n_paths):
    rng = np.random.default_rng(seed)
    return lambda _: rng.standard_normal(n_paths)


@by_case
def test_grid_matches_the_frozen_reference_price(case):
    plan = plan_of(case)
    price, _, _ = PhoenixGrid(plan).solve(hedge_schedule(plan, 1))
    assert abs(price - case["price"]) < 2.58 * case["standard_error"]


def test_grid_refuses_to_skip_an_observation_date():
    with pytest.raises(ValueError, match="every observation date"):
        PhoenixGrid(plan_of(CASES[0])).solve((0,))


@by_case
def test_grid_has_converged(case):
    plan = plan_of(case)
    schedule = hedge_schedule(plan, 1)
    coarse, _, _ = PhoenixGrid(plan).solve(schedule)
    fine, _, _ = PhoenixGrid(plan, panel_stds=1.0).solve(schedule)
    assert abs(coarse - fine) < 1e-8


@by_case
def test_hedged_kernel_pays_what_the_engine_pays(case):
    plan = plan_of(case)
    schedule = hedge_schedule(plan, 1)
    _, hedge, _ = PhoenixGrid(plan).solve(schedule, table=True)
    payoffs, _ = simulate_hedged(plan, normals(1, 4_000), 4_000, hedge)
    expected, _ = simulate_payoffs(plan, normals(1, 4_000), 4_000)
    np.testing.assert_allclose(payoffs, expected, rtol=0, atol=1e-14)


@by_case
@pytest.mark.parametrize("parts", [1, 6])
def test_hedge_is_unbiased_and_the_right_size(case, parts):
    """The best multiple of an optimal hedge is 1, and its gain has mean zero."""
    plan = plan_of(case)
    n_paths = 60_000
    price, hedge, _ = PhoenixGrid(plan).solve(hedge_schedule(plan, parts), table=True)
    payoffs, gain = simulate_hedged(plan, normals(2, n_paths), n_paths, hedge)
    residual = payoffs - gain
    assert abs(residual.mean() - price) < 4 * residual.std() / np.sqrt(n_paths)
    assert abs(gain.mean()) < 4 * gain.std() / np.sqrt(n_paths)
    products = (gain - gain.mean()) * (residual - residual.mean())
    assert abs(products.mean()) < 4 * products.std() / np.sqrt(n_paths)


def test_value_function_variance_matches_a_binned_simulation():
    """With one interval it is the payoff's variance given the final level."""
    contract = make_contract(
        observation_times_years=(1.0,), autocall_barrier_fracs=(1.05,)
    )
    plan = build_path_plan(contract, make_market(volatility=0.3))
    grid = PhoenixGrid(plan)
    _, _, arrivals = grid.solve((0,))
    n_paths, n_bins = 400_000, 1_000
    payoffs, final = simulate_payoffs(plan, normals(3, n_paths), n_paths)
    binned = payoffs[np.argsort(final)].reshape(n_bins, -1)
    simulated = binned.var(axis=1, ddof=1).mean()
    assert grid.value_function_variance((0,), arrivals) == pytest.approx(
        simulated, rel=0.03
    )
