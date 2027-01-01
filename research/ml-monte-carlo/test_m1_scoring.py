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


def test_todays_network_has_the_noise_that_m0_measured():
    market = json.loads((RESULTS / "045-market.json").read_text(encoding="utf-8"))
    saved = json.loads((RESULTS / "045-noise.json").read_text(encoding="utf-8"))
    row = run_m1.noise_cell(market, {"today": str(run_m1.MODEL)}, 4, 3)
    wanted = next(
        r["variance"]["network"]
        for r in saved["rows"]
        if (r["market"], r["note"], r["assets"]) == ("all", 4, 3)
    )
    assert row["variance"]["today"] == pytest.approx(wanted, rel=1e-5)
