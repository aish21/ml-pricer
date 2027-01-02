"""Checks on the market with random volatility. Run with pytest from the repository
root. See stages/m2-random-volatility.md."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
import markets  # noqa: E402
import random_vols  # noqa: E402
import run_m0  # noqa: E402
import run_m1  # noqa: E402
from general_hedge import hedge_steps  # noqa: E402
from test_m0 import N_PATHS, distance, rich_note, source_of  # noqa: E402

NEW_NETWORK = str(HERE / "models" / "general-skew.npz")
LINKS = pytest.mark.parametrize("link", [0.0, 0.8])
RATE, DIVIDEND = 0.0469, 0.012


def random_note(link=0.8, swing=1.1, tie=-0.6, n_assets=4, speed=2.0):
    note = rich_note(n_assets, skew=0.8)
    swings = swing * np.linspace(0.8, 1.2, n_assets)
    ties = np.full(n_assets, tie)
    return random_vols.randomised(note, swings, ties, speed, link)


# Check 1: the factor is the intended one.


def capped_square(swing, variance):
    """The average of F squared, exactly. It would be 1 without the limits."""
    z = np.linspace(-9, 9, 20_001)
    weight = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi) * (z[1] - z[0])
    factor = np.exp(swing * np.sqrt(variance) * z - swing**2 * variance)
    return weight @ np.clip(factor, *random_vols.FACTORS) ** 2


@LINKS
def test_the_factors_average_square_is_one_but_for_the_limits(link):
    note = random_note(link)
    source = source_of(note, 131_072)
    factor = note.moving_factor(source)
    for day in range(len(note.dt)):
        factor.after(day, source.increment(day, None), None)
        if day % 50 == 49:
            square = classical.pair_means(factor.value**2)
            variance = (1 - np.exp(-4 * (day + 1) / 252)) / 4  # At speed 2.
            for swing, values in zip(note.swings, square):
                known = capped_square(swing, variance)
                assert abs(distance(values - known)) < 4
                assert known == pytest.approx(1, abs=0.03)


@LINKS
def test_volatilities_have_the_intended_tie_and_link(link):
    note = random_note(link)
    source = source_of(note, 131_072)
    factor = note.moving_factor(source)
    shock = source.increment(0, None)
    factor.after(0, shock, None)
    own = shock / np.sqrt(note.dt[0])
    change = np.log(factor.value.astype(float))
    change = (change - change.mean(axis=1, keepdims=True)) / change.std(
        axis=1, keepdims=True
    )
    for stock in range(note.n_assets):
        tie = np.corrcoef(change[stock], own[stock])[0, 1]
        assert tie == pytest.approx(note.ties[stock], abs=0.015)
    left = change - note.ties[:, None] * own
    found = np.corrcoef(left)[np.triu_indices(note.n_assets, 1)]
    np.testing.assert_allclose(found, link, atol=0.015)


def test_volatility_returns_to_normal_at_the_intended_speed():
    note = random_note(swing=0.3, speed=6.0)
    source = source_of(note, 65_536)
    factor, seen = note.moving_factor(source), {}
    for day in range(189):
        factor.after(day, source.increment(day, None), None)
        seen[day] = np.log(factor.value[0].astype(float))
    slope = np.cov(seen[125], seen[188])[0, 1] / seen[125].var()
    assert slope == pytest.approx(np.exp(-6 * 63 / 252), abs=0.015)


def test_without_a_swing_it_is_the_market_without_skew():
    note = random_note(swing=0.0)
    plain = replace(rich_note(4, skew=None))
    draw = classical.mirrored(classical.generator(1))
    second = classical.mirrored(classical.generator(2))
    source = random_vols.RandomSource(note, N_PATHS, draw, second)
    ours = markets.simulate(note, source, N_PATHS)
    theirs = markets.simulate(plain, source_of(plain), N_PATHS)
    np.testing.assert_allclose(ours.payoffs, theirs.payoffs, atol=1e-6)
    np.testing.assert_allclose(ours.terminal, theirs.terminal, atol=1e-6)


# Check 2: gains average zero.


class AnyWeights:
    """A hedge that holds more of a stock that has fallen, so its weights move with
    volatility. ``knows`` is whether it is given the factor."""

    fitted = True

    def __init__(self, note, knows=True):
        self.steps = hedge_steps(note)
        self.squares = markets.KnownSquares.of(note, self.steps)
        rng = np.random.default_rng(3)
        self.signs = rng.uniform(0.3, 1, (len(self.steps), note.n_assets, 1))
        self.knows = knows

    def observe(self, x, worst, knocked_in, missed):
        return np.clip(1 - 3 * x, 0.1, 4).astype(np.float32)

    def gain(self, trade, state, period):
        weight = (self.signs[trade] * state).astype(np.float32)
        if not self.knows:
            period = markets.Period(period.move, period.move, None)
        basket = np.einsum("in,in->n", weight, period.move)
        return basket + 5 * self.squares.excess(trade, weight, basket, period)


def gains_of(note, hedge, blocks=32):
    runs = (
        markets.simulate(note, source_of(note, seed=[4, block]), N_PATHS, hedge)
        for block in range(blocks)
    )
    return np.concatenate([classical.pair_means(run.gain) for run in runs])


@LINKS
def test_any_weights_gain_nothing_on_average(link):
    note = random_note(link)
    assert abs(distance(gains_of(note, AnyWeights(note)))) < 4
    # The check can see a wrong expected square.
    assert abs(distance(gains_of(note, AnyWeights(note, knows=False)))) > 4


@LINKS
@pytest.mark.parametrize("name", ["network", "log-12", "square-12"])
def test_every_hedge_gains_nothing_on_average(name, link):
    note = random_note(link)
    if name == "network":
        hedge = run_m1.hedge_from(NEW_NETWORK, note)
    else:
        hedge = run_m0.quick_for(note, [3], name)
    assert abs(distance(gains_of(note, hedge))) < 4


# Check 3: options simulated path by path agree with the fast formula.


def test_simulated_options_agree_with_the_fast_formula():
    strikes, level = (0.7, 0.9, 1.0), 0.33
    shape = np.repeat([1.3, 1.1, 1.0, 0.9], 63)
    shape /= np.sqrt(np.mean(shape**2))
    note = rich_note(1, skew=0.8)
    note = replace(note, rate=RATE, dividends=np.array([DIVIDEND]))
    note = replace(note, schedule=level * shape[:, None])
    note = random_vols.randomised(note, np.array([1.2]), np.array([-0.7]), 2.0, 0.8)
    fast = random_vols.Options(shape, 2.0, RATE, DIVIDEND, seed=5)
    known = fast.puts(level, 1.2, -0.7, strikes)
    ends = []
    for block in range(128):
        run = markets.simulate(note, source_of(note, seed=[8, block]), N_PATHS)
        ends.append((1 + run.terminal[0]) * np.exp(RATE - DIVIDEND))
    ends = np.concatenate(ends)
    for strike, values in zip(strikes, known):
        paid = classical.pair_means(np.exp(-RATE) * np.maximum(strike - ends, 0))
        error = np.hypot(
            paid.std(ddof=1) / np.sqrt(paid.size), values.std() / np.sqrt(values.size)
        )
        assert abs(paid.mean() - values.mean()) < 4 * error
        assert error < 0.0003


# Check 4: fitting gives the volatilities back.


def test_the_fitted_market_gives_back_its_volatilities():
    shape, wanted = np.ones(252), (0.346, 0.300, 0.284)  # Near Apple's.
    found = random_vols.fitted(shape, wanted, 2.0, RATE, DIVIDEND)
    assert found["miss"] < 0.001
    fresh = random_vols.Options(shape, 2.0, RATE, DIVIDEND, seed=99)
    terms = found["level"], found["swing"], found["tie"]
    np.testing.assert_allclose(
        fresh.vols(*terms, random_vols.STRIKES), wanted, atol=0.003
    )


# The markets of the stage.


@pytest.fixture
def data():
    data = json.loads((HERE / "results" / "045-market.json").read_text("utf-8"))
    terms = {"level": 0.3, "swing": 1.0, "tie": -0.5}
    for stock in data["stocks"].values():
        stock.update({name: terms for name in ("matched", "real", "real-fast")})
    return data


def test_the_stages_markets_differ_from_all_only_in_volatility(data):
    everything = run_m0.note_of(data, 3, 5, "all")
    for market, (_, speed, link) in random_vols.MARKETS.items():
        note = run_m0.note_of(data, 3, 5, market)
        assert (note.speed, note.link) == (speed, link)
        np.testing.assert_array_equal(note.correlation, everything.correlation)
        np.testing.assert_array_equal(note.skew, everything.skew)  # What is told.
        np.testing.assert_allclose(
            note.schedule / note.vols, everything.schedule / everything.vols
        )
        np.testing.assert_allclose(note.vols, 0.3)
        assert (note.swings == 1).all() and (note.ties == -0.5).all()


def test_prices_move_on_the_random_numbers_of_the_other_markets(data):
    for stock in data["stocks"].values():
        stock["real"] = {"level": stock["vols"][-1], "swing": 0.0, "tie": 0.0}
    ours = run_m0.note_of(data, 3, 5, "real-together")
    plain = replace(run_m0.note_of(data, 3, 5, "term"), correlation=ours.correlation)
    found = [run_m0.run_block(note, [1, 2]).payoffs for note in (ours, plain)]
    np.testing.assert_allclose(*found, atol=1e-6)
