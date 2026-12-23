"""Checks on the worst-of simulator. Run with pytest from the repository root."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
from phoenix_grid import PhoenixGrid, hedge_schedule  # noqa: E402
from worst_of import RandomSource, WorstOfNote, sample_note, simulate  # noqa: E402
from src.final.fast_engine import build_path_plan, simulate_payoffs  # noqa: E402
from unittests.helpers import golden_contract_and_market  # noqa: E402

REFERENCES = HERE.parents[1] / "unittests/golden/phoenix-high-precision-reference.json"
CASES = json.loads(REFERENCES.read_text(encoding="utf-8"))["cases"]
by_case = pytest.mark.parametrize("case", CASES, ids=lambda case: case["case_id"])
N_PATHS = 65_536


def basket_of(case, n_assets=1, rho=0.0):
    contract, market = golden_contract_and_market(case)
    (segment,) = market.segments
    correlation = np.full((n_assets, n_assets), rho) + (1 - rho) * np.eye(n_assets)
    return WorstOfNote(
        contract,
        np.full(n_assets, market.spot / contract.reference_level),
        segment.risk_free_rate,
        np.full(n_assets, segment.dividend_yield),
        np.full(n_assets, segment.volatility),
        correlation,
    )


def estimators(note):
    hedge = classical.fit_hedge(note, 11, parts=3, n_bins=32)
    return {
        "terminal": lambda s: classical.terminal_control(note, N_PATHS, s),
        "hedge": lambda s: classical.regression_hedge(note, N_PATHS, s, hedge),
        "survival": lambda s: classical.survival(note, N_PATHS, s),
        "sobol": lambda s: classical.sobol(note, N_PATHS, s, 1, replicates=16),
    }


@by_case
def test_one_asset_pays_what_the_engine_pays(case):
    plan = build_path_plan(*golden_contract_and_market(case))
    note, n_paths = basket_of(case), 4_000
    rng, twin = np.random.default_rng(1), np.random.default_rng(1)
    source = RandomSource(note, n_paths, lambda d, n: twin.standard_normal((d, n)))
    expected, _ = simulate_payoffs(
        plan, lambda _: rng.standard_normal(n_paths), n_paths
    )
    ours = simulate(note, source, n_paths).payoffs
    np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-12)


def test_perfectly_correlated_assets_price_like_one():
    case, n_paths = CASES[1], 4_000
    three = basket_of(case, 3, rho=1 - 1e-13)
    first = np.random.default_rng(1).standard_normal((300, 3, n_paths))
    draws, twin = iter(first), iter(first)
    many = simulate(
        three, RandomSource(three, n_paths, lambda d, n: next(draws)), n_paths
    )
    note = basket_of(case)
    one = simulate(
        note, RandomSource(note, n_paths, lambda d, n: next(twin)[:1]), n_paths
    )
    np.testing.assert_allclose(many.payoffs, one.payoffs, rtol=0, atol=1e-5)


@by_case
def test_every_estimator_agrees_with_the_exact_grid(case):
    plan = build_path_plan(*golden_contract_and_market(case))
    price, _, _ = PhoenixGrid(plan).solve(hedge_schedule(plan, 1))
    for name, estimate in estimators(basket_of(case)).items():
        samples = estimate(5)
        error = samples.std(ddof=1) / np.sqrt(samples.size)
        assert abs(samples.mean() - price) < 4 * error, name


def test_every_estimator_agrees_on_a_basket():
    note = sample_note(np.random.default_rng(7))(4)
    results = {}
    for name, estimate in estimators(note).items():
        samples = estimate(6 + len(results))
        results[name] = samples.mean(), samples.var(ddof=1) / samples.size
    base, base_error = results.pop("terminal")
    for name, (mean, error) in results.items():
        assert abs(mean - base) < 4 * np.sqrt(base_error + error), name


def test_fitted_hedge_removes_variance():
    note = sample_note(np.random.default_rng(7))(1)
    kinds = estimators(note)
    assert kinds["hedge"](9).var() < kinds["terminal"](9).var() / 1.5
