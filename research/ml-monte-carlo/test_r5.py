"""Checks on the sealed audit's arithmetic. Run with pytest from the root."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
import run_r5  # noqa: E402
from test_r2 import z_score  # noqa: E402


def timed(note, assets, method, variance, seconds, setup=0.0):
    keys = ("note", "assets", "method", "path_variance", "seconds", "setup")
    return dict(zip(keys, (note, assets, method, variance, seconds, setup)))


def timings(network_seconds=0.02):
    """The network needs a tenth of the paths, at twice the time for each."""
    rows = []
    for note in range(30):
        for n in run_r5.SIZES:
            rows += [
                timed(note, n, "terminal", 0.03, 0.01),
                timed(note, n, "quick", 0.01, 0.02, setup=0.5),
                timed(note, n, "network", 0.003, network_seconds, setup=0.001),
            ]
    return rows


def prices(error=0.0, covered=4):
    return [
        {
            "note": note,
            "assets": n,
            "price": 1.0,
            "price_error": 3e-5,
            "network": 1.0 + error,
            "network_error": 4e-5,
            "covered": [i < covered for i in range(4)] if note < 25 else [],
        }
        for note in range(30)
        for n in run_r5.SIZES
    ]


def test_time_to_a_target_counts_the_setup_and_whole_blocks():
    # 0.03 * (1.96 / 0.001)^2 = 115,248 paths, so 15 blocks of 8,192.
    row = timed(0, 3, "terminal", 0.03, 0.01, setup=0.5)
    assert run_r5.seconds_to(row, 0.001) == pytest.approx(0.5 + 15 * 0.01)


def test_a_note_without_any_noise_still_takes_one_block():
    row = timed(0, 3, "terminal", 0.0, 0.01)
    assert run_r5.seconds_to(row, 0.001) == pytest.approx(0.01)


def test_a_fast_unbiased_network_passes_every_rule():
    report = run_r5.verdict(timings(), prices())
    assert report["passed"], report


@pytest.mark.parametrize(
    "rule, evidence",
    [
        ("speed", (timings(network_seconds=0.06), prices())),
        ("no_bias", (timings(), prices(error=1e-3))),
        ("honest_error_bars", (timings(), prices(covered=3))),
        ("few_losers", (timings(network_seconds=0.12), prices())),
    ],
)
def test_each_rule_can_fail(rule, evidence):
    report = run_r5.verdict(*evidence)
    assert not report["rules"][rule]
    assert not report["passed"]


def test_the_rival_is_the_faster_method_in_each_case():
    rows = timings()
    for row in rows:  # A quick hedge that beats the engine on even notes only.
        if row["method"] == "quick" and row["note"] % 2 == 0:
            row["path_variance"], row["setup"] = 0.003, 0.0
    ratios = run_r5.ratios_to_rival(rows, 0.0005, 3)
    assert len(ratios) == 30
    assert max(ratios[::2]) < min(ratios[1::2])


def test_a_missing_case_is_an_error_and_not_a_pass():
    with pytest.raises(ValueError, match="cases"):
        run_r5.verdict(timings(), prices()[:-1])


@pytest.mark.parametrize("name", run_r5.QUICK_HEDGES)
def test_the_quick_hedges_are_unbiased_and_help(name):
    _, note = run_r5.cells_of("practice", 1)[1]
    hedge = run_r5.fit_quick(note, [1], *run_r5.QUICK_HEDGES[name])
    engine = classical.terminal_control(note, 262_144, 2)
    hedged = classical.regression_hedge(note, 65_536, 3, hedge)
    error = engine.std(ddof=1) / np.sqrt(engine.size)
    assert abs(z_score(hedged, engine.mean(), error)) < 4
    assert hedged.var() < engine.var()
