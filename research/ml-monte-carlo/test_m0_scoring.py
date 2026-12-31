"""Checks on how M0 is scored. Run with pytest from the repository root."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import run_m0  # noqa: E402
from markets import RicherNote  # noqa: E402

N = 16


def data():
    """Sixteen made-up stocks, as ``calibrate`` would describe them."""
    rng = np.random.default_rng(0)
    factors = rng.standard_normal((N, 4))
    pairs = factors @ factors.T + 2 * np.eye(N)
    size = np.sqrt(np.diag(pairs))
    stocks = {}
    for number in range(N):
        vol = 0.2 + 0.02 * number
        stocks[f"S{number}"] = {
            "vols": [1.3 * vol, 1.2 * vol, 1.1 * vol, vol],
            "at_90": vol + 0.03,
            "dividend_yield": 0.01,
            "skew": {"level": vol, "skew": 0.9},
            "all": {"level": vol, "skew": 0.8},
        }
    return {
        "rate": 0.04,
        "knots": [1 / 12, 0.25, 0.5, 1.0],
        "stocks": stocks,
        "correlations": (pairs / np.outer(size, size)).tolist(),
    }


def test_each_market_changes_only_what_it_should():
    notes = {m: run_m0.note_of(data(), 2, 5, m) for m in run_m0.MARKETS}
    simple = notes["simple"]
    assert not isinstance(simple, RicherNote)
    assert np.ptp(simple.correlation[np.triu_indices(5, 1)]) < 1e-12
    for name, note in notes.items():
        assert note.contract == simple.contract
        if name == "simple":
            continue
        unequal = np.ptp(note.correlation[np.triu_indices(5, 1)]) > 0.01
        changing = np.ptp(note.schedule, axis=0).max() > 0.01
        assert unequal == (name in ("pairs", "all"))
        assert changing == (name in ("term", "all"))
        assert (note.skew is not None) == (name in ("skew", "all"))
        if note.skew is None:
            np.testing.assert_allclose(note.vols, simple.vols, rtol=1e-9)


def test_smaller_baskets_are_the_start_of_larger_ones():
    small, large = (run_m0.note_of(data(), 3, n, "pairs") for n in (3, 10))
    np.testing.assert_allclose(small.vols, large.vols[:3], rtol=1e-12)
    np.testing.assert_array_equal(small.correlation, large.correlation[:3, :3])


@pytest.mark.parametrize("market", ["simple", "all"])
def test_a_price_cell_agrees_with_itself(market):
    cell = run_m0.price_cell(data(), market, 1, 3, blocks=32)
    assert abs(cell["gain"][0] / cell["gain"][1]) < 4
    gap = cell["network"][0] - cell["engine"][0]
    assert abs(gap) < 4 * np.hypot(cell["network"][1], cell["engine"][1])
    assert cell["network"][1] < cell["engine"][1]
    assert np.mean(cell["groups"]) == pytest.approx(cell["network"][0])


def rows(kept, spread=0.05, notes=24, markets=("simple", "pairs", "skew")):
    """Noise and times that keep the share ``kept`` of a three-fold speed-up."""
    rng, noise, times = np.random.default_rng(1), [], []
    for market in markets:
        for number in range(notes):
            for assets in run_m0.SIZES:
                share = (
                    1 if market == "simple" else kept * np.exp(rng.normal(0, spread))
                )
                case = {"market": market, "note": number, "assets": assets}
                variance = {"engine": 2.0, "log-12": 2.0, "network": 0.2 / share}
                noise.append(
                    {**case, "variance": variance, "tail": dict.fromkeys(variance, 1.1)}
                )
                times.append(
                    {
                        **case,
                        "seconds": {"engine": 0.1, "log-12": 0.03, "network": 0.1},
                        "setup": {"engine": 0.0, "log-12": 0.0, "network": 0.0},
                    }
                )
    return noise, times


@pytest.mark.parametrize(
    "kept, verdict", [(0.8, "holds"), (0.3, "refuted"), (0.505, "undecided")]
)
def test_the_share_kept_is_judged_by_its_interval(kept, verdict):
    result = run_m0.judge_speed(*rows(kept))
    assert result["C10"] == verdict
    average, low, high = result["kept"]["pairs, 0.0005"]
    assert low < average < high and average == pytest.approx(kept, rel=0.05)


def test_the_fastest_other_method_is_the_rival():
    result = run_m0.judge_speed(*rows(1.0, spread=0))
    assert result["speed"]["simple, 5 stocks, 0.0005"][0] == pytest.approx(3, rel=0.05)
    assert result["slower_than_engine"]["simple"] == 0


def price_rows(change, bias=0.0):
    rng, cells = np.random.default_rng(2), []
    for number in range(24):
        for assets in run_m0.SIZES:
            for market, moved in (("simple", 0.0), ("pairs", change)):
                sign = 1 if number % 2 else -1
                price = 0.95 + sign * moved
                found = price + rng.normal(0, 1e-5) + bias
                cells.append(
                    {
                        "market": market,
                        "note": number,
                        "assets": assets,
                        "engine": [price + rng.normal(0, 1e-4), 1e-4],
                        "network": [found, 1e-5],
                        "gain": [rng.normal(0, 1e-4) + bias, 1e-4],
                        "groups": (found + rng.normal(0, 1e-5, 32)).tolist(),
                    }
                )
    return cells


def test_a_change_counts_by_its_size_even_if_signs_cancel():
    result = run_m0.judge_prices(price_rows(0.002))
    change = result["change"]["pairs, 5 stocks"]
    assert change["size"][0] == pytest.approx(0.002, rel=0.05)
    assert abs(change["signed"][0]) < 1e-3
    assert result["moves"] == {"pairs": True}
    assert not run_m0.judge_prices(price_rows(0.0005))["moves"]["pairs"]


def test_a_small_steady_bias_is_caught_by_the_average():
    assert run_m0.judge_prices(price_rows(0.002))["unbiased"]
    result = run_m0.judge_prices(price_rows(0.002, bias=8e-5))
    assert not result["unbiased"]
    assert result["checks"]["gain"]["largest"] < result["checks"]["gain"]["limit"]


def test_the_five_percent_is_shared_by_both_runs_bias_checks():
    assert run_m0.bias_limits(144) == pytest.approx((4.09, 2.73), abs=0.01)
    assert run_m0.bias_limits(288) == pytest.approx((4.25, 2.73), abs=0.01)


@pytest.mark.parametrize("kept, verdict", [(0.8, "needs both"), (0.3, "refuted")])
def test_one_market_alone_can_refute_but_not_confirm(kept, verdict):
    result = run_m0.judge_speed(*rows(kept, markets=("simple", "pairs")))
    assert result["C10"] == verdict


def test_only_the_markets_asked_for_are_run():
    cases = run_m0.cases_of(("simple", "pairs"))
    assert len(cases) == 144 and {case[0] for case in cases} == {"simple", "pairs"}


def closer_rows(pairs, simple=lambda n: 0.95, spread=1e-4):
    """Run B's simple and all, and run C's pairs. The price in all is 0.96."""
    rng, rows = np.random.default_rng(3), []
    for number in range(24):
        for assets in run_m0.SIZES:
            for market, price in (
                ("simple", simple(assets)),
                ("pairs", pairs(assets)),
                ("all", 0.96),
            ):
                found = price + rng.normal(0, spread)
                rows.append(
                    {
                        "market": market,
                        "note": number,
                        "assets": assets,
                        "engine": [found + rng.normal(0, 1e-4), 1e-4],
                        "network": [found, 1e-5],
                        "gain": [rng.normal(0, 1e-4), 1e-4],
                    }
                )
    return rows


@pytest.mark.parametrize(
    "pairs, closer",
    [
        (lambda n: 0.957, True),
        (lambda n: 0.965, True),  # Past it, but still nearer.
        (lambda n: 0.98, False),
        (lambda n: 0.945 if n == 3 else 0.96, False),  # Further with 3 stocks.
        (lambda n: 0.95, False),  # No nearer.
    ],
)
def test_pairs_must_bring_the_price_closer_at_every_size(pairs, closer):
    result = run_m0.judge_closer(closer_rows(pairs))
    assert result["closer"] == closer
    assert result["checks"]["gain"]["tests"] == 72  # Run C's own.
