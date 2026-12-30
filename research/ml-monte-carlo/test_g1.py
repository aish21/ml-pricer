"""Checks on the one-simulation risk report. Run with pytest."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import greeks  # noqa: E402
import report  # noqa: E402
from general_hedge import hedge_steps  # noqa: E402
from greeks import Bump  # noqa: E402
from test_r1 import CASES, basket_of  # noqa: E402
from worst_of import sample_note  # noqa: E402

N_PATHS = 8_192
RULES = ("plain", "survive", "smooth")
by_case = pytest.mark.parametrize("case", CASES, ids=lambda case: case["case_id"])


def basket(n_assets=3, seed=7):
    return sample_note(np.random.default_rng(seed))(n_assets)


def values(note, rule, seed, blocks=1, **settings):
    """Every market's payoffs: (market, path)."""
    engine = report.ReportEngine(note, rule, **settings)
    runs = [
        engine.payoffs(greeks.normals_of(note, N_PATHS, [seed, block]))
        for block in range(blocks)
    ]
    return engine, np.concatenate(runs, axis=1)


def distance(samples, truth=0.0, error=0.0):
    return (samples.mean() - truth) / np.hypot(
        samples.std(ddof=1) / np.sqrt(samples.size), error
    )


def pairs(samples):
    first, second = np.split(samples.reshape(*samples.shape[:-1], -1, N_PATHS), 2, -1)
    return ((first + second) / 2).reshape(*samples.shape[:-1], -1)


def test_a_report_lists_two_numbers_per_stock_and_two_more():
    bumps = report.bumps_of(3)
    assert [b.kind for b in bumps] == ["delta"] * 3 + ["vega"] * 3 + [
        "correlation",
        "rate",
    ]
    assert [b.kind for b in report.bumps_of(1)] == ["delta", "vega", "rate"]


@pytest.mark.parametrize("n_assets", [1, 4])
def test_plain_pays_what_separate_pricings_pay(n_assets):
    note = basket(n_assets)
    engine, ours = values(note, "plain", 1)
    normals = list(greeks.normals_of(note, N_PATHS, [1, 0]))
    markets = [note] + [m for b in report.bumps_of(n_assets) for m in b.markets(note)]
    assert len(ours) == len(markets)
    for row, market in zip(ours, markets):
        expected = greeks.price_paths(market, normals, None).payoffs
        np.testing.assert_allclose(row, expected, rtol=0, atol=1e-12)


@by_case
@pytest.mark.parametrize("rule", RULES)
def test_report_agrees_with_the_exact_grid(case, rule):
    note, steps = basket_of(case), hedge_steps(basket_of(case))
    _, ours = values(note, rule, 2, blocks=16)
    ours = pairs(ours)
    exact = [greeks.exact_solution(note, steps)[0]]
    for bump in report.bumps_of(1):
        exact += [greeks.exact_solution(m, steps)[0] for m in bump.markets(note)]
    assert abs(distance(ours[0], exact[0])) < 4
    for number, bump in enumerate(report.bumps_of(1)):
        down, up = 1 + 2 * number, 2 + 2 * number
        slope = (ours[up] - ours[down]) / (2 * bump.size)
        truth = (exact[up] - exact[down]) / (2 * bump.size)
        assert abs(distance(slope, truth)) < 4, bump


@pytest.mark.parametrize("n_assets, seed", [(2, 7), (3, 8), (5, 9)])
def test_rules_agree_on_baskets(n_assets, seed):
    note = basket(n_assets, seed)
    _, plain = values(note, "plain", 3, blocks=12)
    plain = pairs(plain)
    for rule in RULES[1:]:
        _, other = values(note, rule, 4, blocks=12)
        other = pairs(other)
        greek = lambda v: np.concatenate([v[:1], v[2::2] - v[1::2]])  # noqa: E731
        for a, b in zip(greek(other), greek(plain)):
            error = b.std(ddof=1) / np.sqrt(b.size)
            assert abs(distance(a, b.mean(), error)) < 4, rule


def test_smooth_has_no_jumps_and_plain_does(monkeypatch):
    note = basket()
    growth = {}
    for rule in ("plain", "smooth"):
        variances = []
        for divisor in (1, 4):
            with monkeypatch.context() as patch:
                patch.setitem(greeks.SIZES, "delta", 0.01 / divisor)
                _, paid = values(note, rule, 5, blocks=2)
                slope = (paid[2] - paid[1]) / (2 * Bump("delta").size)
                variances.append(slope.var())
        growth[rule] = variances[1] / variances[0]
    assert growth["smooth"] < 1.5
    assert growth["plain"] > 2.5


def test_controls_have_mean_zero():
    note = basket()
    engine = report.ReportEngine(note, "smooth")
    controls = []
    for block in range(8):
        engine.payoffs(greeks.normals_of(note, N_PATHS, [6, block]))
        controls.append(engine.controls())
    assert len(controls[0]) == 3 + 3 + 2
    for row in pairs(np.concatenate(controls, axis=1)):
        assert abs(distance(row)) < 4
