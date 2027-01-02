"""Checks on the rules of M2. Run with pytest from the repository root."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import random_vols  # noqa: E402
import run_m2  # noqa: E402

REAL = "real-separate", "real-together"


def prices_of(simple=0.03, skew_rule=0.01, uneven=0.0, bias=0.0):
    """Made-up prices: how far Simple and All are from the real markets. All may be
    much further off on some notes than on others."""
    rng = np.random.default_rng(3)
    sizes = np.exp(rng.normal(0, uneven, 24))
    skew_rule = skew_rule * sizes / sizes.mean()
    rows = []
    for market in run_m2.PRICED:
        for note in range(24):
            for assets in (3, 5, 10):
                off = {"simple": simple, "all": skew_rule[note]}.get(market, 0.0)
                price = 0.95 + off + rng.normal(0, 0.002)
                noise = rng.normal(0, 1e-4, 2)
                rows.append(
                    {
                        "market": market,
                        "note": note,
                        "assets": assets,
                        "engine": [price + noise[0], 1e-4],
                        "network": [price + bias, 1e-6],
                        "gain": [noise[1], 1e-4],
                    }
                )
    return rows


def test_the_skew_rule_passes_if_it_removes_most_of_the_error():
    found = run_m2.judge_prices(prices_of())
    assert found["C14"] == "holds" and found["unbiased"]
    for market in REAL:
        assert found["error_of_simple"][market][0] == pytest.approx(0.03, abs=0.002)
        assert found["error_of_all"][market][0] == pytest.approx(0.01, abs=0.002)


def test_the_skew_rule_fails_if_it_removes_less_than_half():
    assert run_m2.judge_prices(prices_of(skew_rule=0.02))["C14"] == "refuted"


def test_an_error_on_the_other_side_counts_as_an_error():
    assert run_m2.judge_prices(prices_of(skew_rule=-0.02))["C14"] == "refuted"


def test_a_close_call_is_undecided():
    found = run_m2.judge_prices(prices_of(skew_rule=0.0135, uneven=1.5))
    assert found["C14"] == "undecided"


def test_one_real_market_is_enough_to_refute():
    rows = prices_of()
    for row in rows:
        if row["market"] == "real-separate":
            row["network"][0] += 0.03
    assert run_m2.judge_prices(rows)["C14"] == "refuted"


def test_a_wrong_average_is_seen():
    assert not run_m2.judge_prices(prices_of(bias=0.001))["unbiased"]


def speeds_of(speed=2.6, in_all=3.0, today=1.5, slow=0, spread=0.05):
    """Made-up noise, with every block taking a second and nothing before it."""
    rng = np.random.default_rng(4)
    noise, times = [], []
    for market in ("all", *REAL):
        for note in range(24):
            for assets in (3, 5, 10):
                case = {"market": market, "note": note, "assets": assets}
                cut = in_all if market == "all" else speed
                cut *= np.exp(rng.normal(0, spread))
                if market == "real-together" and assets == 3 and note < slow:
                    cut = 0.8
                engine = 0.2 if cut > 1 else 0.1
                variance = {"engine": engine, "network": 0.2 / cut}
                variance |= {"today": 0.2 / today, "log-12": 0.2}
                variance |= {"square-12": 0.2, "log-48": 0.24}
                tail = {name: 1.0 for name in variance}
                noise.append({**case, "variance": variance, "tail": tail})
                seconds = {name: 1.0 for name in variance}
                setup = {name: 0.0 for name in variance}
                times.append({**case, "seconds": seconds, "setup": setup})
    return noise, times


def test_the_network_passes_at_twice_the_fastest_rival():
    found = run_m2.judge_speed(*speeds_of())
    assert found["C15"] == "holds"
    for value in found["speed"]["real-together"].values():
        assert value[0] == pytest.approx(2.6, rel=0.05)
    assert found["kept_of_all"]["real-together"][0] == pytest.approx(2.6 / 3, rel=0.05)
    assert found["over_today"]["real-separate"][0] == pytest.approx(2.6 / 1.5, rel=0.05)


def test_the_network_fails_below_twice():
    assert run_m2.judge_speed(*speeds_of(speed=1.8))["C15"] == "refuted"


def test_twice_on_average_is_not_enough_if_it_is_uncertain():
    found = run_m2.judge_speed(*speeds_of(speed=2.35, spread=0.6))
    assert found["C15"] in ("undecided", "refuted")
    assert min(v[1] for v in found["speed"]["real-together"].values()) < 2


def test_cases_slower_than_the_engine_are_counted():
    found = run_m2.judge_speed(*speeds_of(slow=5))
    assert found["slower_than_engine"] == {
        "all": 0,
        "real-separate": 0,
        "real-together": 5,
    }


def test_a_stock_is_fitted_to_its_own_market_and_to_alls():
    data = json.loads((HERE / "results" / "045-market.json").read_text("utf-8"))
    smile = {"0.6": [0.6, 0.37], "0.7": [0.69, 0.349], "0.8": [0.79, 0.325]}
    smile |= {"1.1": [1.11, 0.27], "0.9": [0.91, 0.29], "1.0": [1.01, 0.28]}
    smile |= {"0.5": [0.5, 0.41], "1.2": [1.2, 0.25]}
    stock = run_m2.fit(data, {"AAPL": smile}, "AAPL")
    assert stock["far"]["0.7"] == pytest.approx(0.349 - 0.024 * 0.1)
    for name in ("matched", "real", "real-fast"):
        assert stock[name]["miss"] < 0.003
        assert stock[name]["tie"] < 0 < stock[name]["swing"]
    # The market's low strikes cost more than All's do.
    low = random_vols.STRIKES.index(0.7)
    assert stock["real"]["wanted"][low] > stock["matched"]["wanted"][low]
    assert set(stock["check"]) == {"all", "real"}
