"""Checks on the rules of M1. Run with pytest from the repository root."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import run_m1  # noqa: E402

RESULTS = HERE / "results"


def rows_of(cuts, spread=0.05, notes=24):
    """Noise that each network cuts so many times, more on some notes than others."""
    rng = np.random.default_rng(1)
    rows = []
    for note in range(notes):
        for assets in (3, 5, 10):
            variance = {
                name: 0.01 / cut * float(np.exp(rng.normal(0, spread)))
                for name, cut in cuts.items()
            }
            rows.append({"note": note, "assets": assets, "variance": variance})
    return rows


def trial(told, untold, **more):
    slow = {"told-slow": told / 1.2, "untold-slow": untold / 1.2}
    cuts = {"today": 1, "told-fast": told, "untold-fast": untold, **slow}
    return run_m1.judge_trial(rows_of(cuts, **more))


def test_the_trial_keeps_the_better_rate_and_goes_on_when_noise_falls_enough():
    found = trial(1.4, 1.2)
    assert found["best"] == {"told": "told-fast", "untold": "untold-fast"}
    assert (found["C12"], found["goes_on"]) == ("holds", "told-fast")
    assert found["cut"]["told-fast"][0] == pytest.approx(1.4, rel=0.03)


def test_the_simpler_network_goes_on_if_telling_adds_little():
    found = trial(1.3, 1.27)
    assert (found["C12"], found["goes_on"]) == ("refuted", "untold-fast")


def test_a_gain_that_is_not_certain_is_undecided():
    found = trial(1.8, 1.2, spread=1.5)
    assert found["told_over_untold"][0] >= 1.1 and found["told_over_untold"][1] <= 1
    assert found["C12"] == "undecided" and found["goes_on"] != "told-fast"


def test_the_stage_stops_if_noise_hardly_falls():
    assert trial(1.12, 1.0)["goes_on"] is None


@pytest.mark.parametrize("name", ["all", "simple"])
def test_todays_network_has_the_noise_that_m0_measured(name):
    market = json.loads((RESULTS / "045-market.json").read_text(encoding="utf-8"))
    saved = json.loads((RESULTS / "045-noise.json").read_text(encoding="utf-8"))
    row = run_m1.noise_cell(market, {"today": str(run_m1.MODEL)}, 4, 3, name)
    wanted = next(
        r["variance"]["network"]
        for r in saved["rows"]
        if (r["market"], r["note"], r["assets"]) == (name, 4, 3)
    )
    assert row["variance"]["today"] == pytest.approx(wanted, rel=1e-5)


def exam_of(speed=2.6, today=1.9, bias=0.0, covered=1.0, slow=0, spread=0.1):
    """Made-up results: how many times faster than the fastest rival each network is."""
    rng = np.random.default_rng(4)
    prices, noise, times, bars = [], [], [], []
    for market in ("all", "simple"):
        for note in range(30):
            for assets in (3, 5, 10):
                case = {"market": market, "note": note, "assets": assets}
                shared = np.exp(rng.normal(0, spread))
                loses = market == "all" and len(bars) < slow
                variance = {
                    "engine": 1.5,
                    "log-12": 1.0,
                    "square-12": 1.2,
                    "log-48": 1.1,
                    "network": 2.0 if loses else shared / speed,
                    "today": shared / today,
                }
                same = dict.fromkeys(variance, 1e-3)
                noise.append(case | {"variance": variance, "tail": same})
                free = dict.fromkeys(variance, 0.0)
                times.append(case | {"seconds": same, "setup": free})
                gap, gain = rng.normal(0, 1e-5, 2)
                error = 1e-5 / np.sqrt(2)
                prices.append(
                    case
                    | {
                        "engine": [0.95, error],
                        "network": [0.95 + gap + bias, error],
                        "gain": [gain, 1e-5],
                    }
                )
                if market == "all":
                    off = [0.0 if rng.uniform() < covered else 0.01 for _ in range(5)]
                    bars.append(case | {"runs": [[0.95 + o, 1e-3] for o in off]})
    return run_m1.judge_exam(prices, noise, times, bars)


def test_a_fast_honest_network_passes_and_is_proposed():
    found = exam_of()
    assert found["passes"] and found["proposed"] == "new" and found["C11"] == "holds"
    assert found["over_today"][0] == pytest.approx(2.6 / 1.9, rel=0.01)
    assert found["speed"]["3 stocks, 0.0005"][0] == pytest.approx(2.6, rel=0.06)
    assert found["runs"] == 450 and found["covered"] == 1
    assert found["kept_of_todays_simple_speed"]["today"][0] == pytest.approx(1, rel=0.1)


def test_todays_network_is_never_the_rival():
    assert exam_of(speed=2.6, today=5)["speed"]["3 stocks, 0.001"][0] > 2.3


@pytest.mark.parametrize(
    "changed, rule, proposed",
    [
        ({"speed": 2.0, "today": 1.7}, "speed", "new"),  # Under 2 at the lower end.
        ({"speed": 1.8, "today": 1.9}, "speed", "today"),
        ({"bias": 4e-5}, "no_bias", None),
        ({"covered": 0.85}, "honest_bars", "today"),
        ({"slow": 6}, "few_losers", "today"),
    ],
)
def test_each_rule_can_fail_the_exam(changed, rule, proposed):
    found = exam_of(**changed)
    assert not found["passes"] and not found["rules"][rule]
    assert found["proposed"] == proposed


@pytest.mark.parametrize(
    "speed, verdict", [(1.9 * 1.15, "refuted"), (1.9 * 1.3, "holds")]
)
def test_c11_asks_for_a_fifth_more_speed(speed, verdict):
    assert exam_of(speed=speed)["C11"] == verdict


def test_the_five_percent_is_shared_by_four_checks():
    checks = exam_of()["checks"]
    assert checks["gain"]["limit"] == pytest.approx(3.98, abs=0.005)
    assert checks["price"]["average_limit"] == pytest.approx(2.50, abs=0.005)


def test_the_exams_notes_are_new_and_the_old_ones_have_not_changed():
    market = json.loads((RESULTS / "045-market.json").read_text(encoding="utf-8"))
    old = run_m1.run_m0.contracts_and_baskets(16, run_m1.run_m0.NOTE_SEED)
    saved = json.loads((RESULTS / "045-prices.json").read_text(encoding="utf-8"))
    assert len(old) == run_m1.EXAM_NOTES
    row = run_m1.run_m0.price_cell(market, "all", 23, 3)
    wanted = next(
        r
        for r in saved["rows"]
        if (r["market"], r["note"], r["assets"]) == ("all", 23, 3)
    )
    assert row["network"] == pytest.approx(wanted["network"], rel=1e-6)
    assert row["engine"] == pytest.approx(wanted["engine"], rel=1e-6)
