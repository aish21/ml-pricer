"""Checks on the one-simulation risk report. Run with pytest."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import greeks  # noqa: E402
import report  # noqa: E402
import run_g1  # noqa: E402
import slopes  # noqa: E402
from general_hedge import hedge_steps  # noqa: E402
from greeks import Bump  # noqa: E402
from sobol import DatePoints  # noqa: E402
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


@pytest.mark.parametrize("n_assets, seed", [(1, 7), (3, 8), (4, 12), (5, 9)])
def test_slopes_match_a_tiny_bump_on_single_paths(monkeypatch, n_assets, seed):
    note = basket(n_assets, seed)
    normals = list(greeks.normals_of(note, 2_048, 1))
    price, ours = slopes.SlopeEngine(note).values(iter(normals))
    for kind in greeks.SIZES:
        monkeypatch.setitem(greeks.SIZES, kind, 1e-6)
    paid = report.ReportEngine(note, "smooth").payoffs(iter(normals))
    np.testing.assert_allclose(price, paid[0], rtol=0, atol=1e-12)
    tiny = (paid[2::2] - paid[1::2]) / 2e-6
    assert ours.shape == tiny.shape
    # A path within a millionth of a kink may differ, and hardly any are.
    differs = np.abs(ours - tiny) > 1e-3 * (1 + np.abs(tiny))
    assert differs.mean() < 1e-3


@by_case
def test_slopes_handle_a_seasoned_note(monkeypatch, case):
    note = basket_of(case)
    normals = list(greeks.normals_of(note, 2_048, 1))
    _, ours = slopes.SlopeEngine(note).values(iter(normals))
    for kind in greeks.SIZES:
        monkeypatch.setitem(greeks.SIZES, kind, 1e-6)
    paid = report.ReportEngine(note, "smooth").payoffs(iter(normals))
    tiny = (paid[2::2] - paid[1::2]) / 2e-6
    differs = np.abs(ours - tiny) > 1e-3 * (1 + np.abs(tiny))
    assert differs.mean() < 1e-3


def test_sobol_days_are_independent_standard_normals():
    note = basket(3)
    points = DatePoints(note)
    runs = [list(points.normals(4_096, [8, number])) for number in range(4)]
    days = np.concatenate([np.array(run) for run in runs], axis=2)
    assert days.shape == (note.dt.size, 3, 4 * 4_096)
    rows = days.reshape(-1, days.shape[-1])
    spread = np.cov(rows)
    assert np.abs(rows.mean(axis=1)).max() < 0.05
    assert np.abs(spread - np.eye(len(rows))).max() < 0.06


def test_sobol_points_place_a_final_price_better_than_random_ones():
    note = basket(3)
    points = DatePoints(note)
    root = np.sqrt(note.dt)

    def mean_square(runs):
        ends = [np.tensordot(root, np.array(list(run)), 1) for run in runs]
        return np.var([np.maximum(end, 0).mean(axis=1) for end in ends], axis=0)

    sobol = mean_square(points.normals(4_096, [9, i]) for i in range(16))
    random = mean_square(greeks.normals_of(note, 4_096, [9, i]) for i in range(16))
    assert (sobol < random / 20).all()


@by_case
@pytest.mark.parametrize("capped", [False, True])
def test_slopes_with_the_correction_agree_with_the_exact_grid(case, capped):
    note, steps = basket_of(case), hedge_steps(basket_of(case))
    cell = run_g1.measure(note, [10], (), capped, blocks=8, scrambles=32)
    exact = [greeks.exact_solution(note, steps)[0]]
    for bump in report.bumps_of(1):
        down, up = (greeks.exact_solution(m, steps)[0] for m in bump.markets(note))
        exact.append((up - down) / (2 * bump.size))
    for method in ("slopes", "slopes-sobol"):
        mean, error = run_g1.estimate(cell, method)
        assert (np.abs(mean - exact) < 4 * error).all(), method


def test_a_tight_cap_changes_the_slopes_but_not_the_answer():
    note = basket(3)
    methods = run_g1.Methods(note)
    normals = [list(greeks.normals_of(note, N_PATHS, [11, i])) for i in range(2)]
    free = [methods.capped_slopes(block) for block in normals]
    whole = [methods.correction(block) for block in normals]
    methods.limits[1:] = 0.1
    for block, uncapped, before in zip(normals, free, whole):
        held = methods.capped_slopes(block)
        assert np.abs(held[1:]).max() == 0.1
        np.testing.assert_array_equal(held[0], uncapped[0])
        # What the cap takes from the slopes, the correction gives back.
        gained = methods.correction(block) - before
        np.testing.assert_allclose(gained, pairs(uncapped - held), atol=1e-12)


def test_the_worst_greek_decides_the_time_to_a_report():
    # Accurate to 0.002 in slope units, or 0.02 for the rate.
    kinds = ["delta", "rate"]
    seconds = run_g1.report_seconds(kinds, np.array([1.0, 50.0]), 1e-6)
    assert seconds == pytest.approx((1.96 / 0.002) ** 2 * 1e-6)
    seconds = run_g1.report_seconds(kinds, np.array([1.0, 200.0]), 1e-6)
    assert seconds == pytest.approx((1.96 / 0.02) ** 2 * 200 * 1e-6)


def test_a_simpler_method_wins_when_close():
    seconds = {"plain": 10.0, "smooth": 5.5, "slopes": 5.0}
    assert run_g1.rival(seconds) == "smooth"
    assert run_g1.rival({**seconds, "slopes": 4.0}) == "slopes"
