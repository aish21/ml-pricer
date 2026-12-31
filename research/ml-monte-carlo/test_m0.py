"""Checks on the richer markets of M0. Run with pytest from the repository root."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
import markets  # noqa: E402
import run_r5  # noqa: E402
import worst_of  # noqa: E402
from general_hedge import Generator, features, hedge_steps  # noqa: E402
from phoenix_grid import PhoenixGrid, hedge_schedule  # noqa: E402
from src.final.fast_engine import build_path_plan  # noqa: E402
from test_r1 import CASES, basket_of  # noqa: E402
from unittests.helpers import golden_contract_and_market  # noqa: E402
from worst_of import WIDE, RandomSource, sample_note  # noqa: E402

NETWORK = Generator.load(HERE / "models" / "general.npz")
N_PATHS = 8_192
QUICK = {"log-12": ("log", 12, N_PATHS), "square-12": ("square", 12, N_PATHS)}


def simple_note(n_assets=4, seed=7):
    return sample_note(np.random.default_rng(seed), within=WIDE)(n_assets)


def flat(note):
    """The same simple market, for the richer code."""
    return markets.richer(note, note.correlation)


def rich_note(n_assets=4, skew=0.8, seed=7):
    """Unequal pairs, a changing volatility and, unless it is None, a skew."""
    note = simple_note(n_assets, seed)
    rng = np.random.default_rng(seed + 1)
    factors = rng.standard_normal((n_assets, 3))
    pairs = factors @ factors.T + np.eye(n_assets)
    size = np.sqrt(np.diag(pairs))
    schedule = np.outer(np.linspace(1.4, 0.6, len(note.dt)), note.vols)
    by_stock = None if skew is None else np.full(n_assets, skew)
    return markets.richer(note, pairs / np.outer(size, size), schedule, by_stock)


def source_of(note, n_paths=N_PATHS, seed=1):
    draw = classical.mirrored(classical.generator(seed))
    return RandomSource(note, n_paths, draw)


def distance(samples):
    return samples.mean() / samples.std(ddof=1) * np.sqrt(samples.size)


# Check 1: nothing changes in the simple market.


@pytest.mark.parametrize("skew", [None, 0.0])
@pytest.mark.parametrize("n_assets", [3, 10])
def test_the_simple_market_gives_the_old_payoffs_and_gains(n_assets, skew):
    note = simple_note(n_assets)
    old_hedge, new = NETWORK.hedge_for(note), flat(note)
    if skew is not None:
        new = replace(new, skew=np.zeros(n_assets))
    old = worst_of.simulate(note, source_of(note), N_PATHS, old_hedge)
    ours = markets.simulate(
        new, source_of(new), N_PATHS, markets.network_hedge(NETWORK, new)
    )
    np.testing.assert_allclose(ours.payoffs, old.payoffs, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ours.terminal, old.terminal, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ours.gain, old.gain, rtol=0, atol=1e-5)


@pytest.mark.parametrize("name", QUICK)
def test_the_simple_market_gives_the_old_quick_hedges(name):
    note = simple_note()
    old = run_r5.fit_quick(note, [3], *QUICK[name])
    new = markets.fit_quick(flat(note), [3], *QUICK[name])
    np.testing.assert_allclose(new.exposure, old.exposure, rtol=0, atol=1e-4)
    gains = [
        module.simulate(n, source_of(n), N_PATHS, hedge).gain
        for module, n, hedge in ((worst_of, note, old), (markets, flat(note), new))
    ]
    np.testing.assert_allclose(gains[1], gains[0], rtol=0, atol=1e-4)


# Check 2: the expected square is right.


@pytest.mark.parametrize("skew", [None, 0.8])
def test_the_expected_square_is_the_average_square(skew):
    note, paths = rich_note(skew=skew), 65_536
    steps, trade = hedge_steps(note), 5
    squares = markets.KnownSquares.of(note, steps)
    rng = np.random.default_rng(5)
    weight = rng.uniform(-1, 1, (4, 1)).astype(np.float32)
    factor = None if skew is None else rng.uniform(0.6, 1.6, (4, 1)).astype("f4")
    days = range(steps[trade], steps[trade + 1])
    excess, sizes = [], []
    for block in range(61):  # About 4 million moves.
        source = source_of(note, paths, [9, block])
        frozen = sum(
            note.schedule[day][:, None] * source.increment(day, None) for day in days
        ).astype(np.float32)
        period = markets.Period(frozen, frozen, factor)
        basket = np.einsum("in,in->n", np.broadcast_to(weight, frozen.shape), frozen)
        excess.append(squares.excess(trade, weight, basket, period))
        sizes.append(basket.var())
    assert abs(distance(np.concatenate(excess))) < 4
    assert np.concatenate(excess).std() > 0.5 * np.mean(sizes)  # It is not empty.


@pytest.mark.parametrize("skew", [None, 0.8])
@pytest.mark.parametrize("name", ["network", *QUICK])
def test_every_hedge_gains_nothing_on_average(name, skew):
    note = rich_note(skew=skew)
    if name == "network":
        hedge = markets.network_hedge(NETWORK, note)
    else:
        hedge = markets.fit_quick(note, [3], *QUICK[name])
    gains = []
    for block in range(32):
        run = markets.simulate(note, source_of(note, seed=[4, block]), N_PATHS, hedge)
        gains.append(classical.pair_means(run.gain))
        assert np.corrcoef(run.gain, run.payoffs)[0, 1] > 0.5
    assert abs(distance(np.concatenate(gains))) < 4


# Check 3: the exact answer with one stock and skew.


class SkewGrid(PhoenixGrid):
    """The exact grid when each day's volatility depends on the price."""

    skew = 0.0

    def transition(self, points, drift, std):
        low, high = markets.FACTORS
        factor = np.clip(1 - self.skew * (points - self.log_spot), low, high)
        own = std * factor[:, None]
        z = (self.x - points[:, None] - (drift + std**2 / 2 - own**2 / 2)) / own
        return np.exp(-z * z / 2) * self.weights / (own * np.sqrt(2 * np.pi))


@pytest.mark.parametrize("case", CASES[:3], ids=lambda case: case["case_id"])
def test_one_stock_with_skew_agrees_with_the_grid(case):
    plan = build_path_plan(*golden_contract_and_market(case))
    grid = SkewGrid(plan, panel_stds=1.0)
    plain, _, _ = grid.solve(hedge_schedule(plan, 1))
    grid = SkewGrid(plan, panel_stds=1.0)
    grid.skew = 0.8
    exact, _, _ = grid.solve(hedge_schedule(plan, 1))
    note = basket_of(case)
    note = markets.richer(note, note.correlation, None, np.array([0.8]))
    samples = []
    for block in range(64):
        run = markets.simulate(note, source_of(note, seed=[6, block]), N_PATHS)
        samples.append(
            classical.remove_controls(
                classical.pair_means(run.payoffs), classical.pair_means(run.terminal)
            )
        )
    samples = np.concatenate(samples)
    error = samples.std(ddof=1) / np.sqrt(samples.size)
    assert abs(samples.mean() - exact) < 4 * error
    assert abs(exact - plain) > 8 * error  # The skew matters here.


# Check 4: the market is the intended one.


@pytest.mark.parametrize("changing", [False, True])
def test_simulated_options_give_back_their_volatility(changing):
    wanted, rate, dividend = (0.33, 0.29), 0.0469, 0.012
    shape = np.repeat([1.3, 1.1, 1.0, 0.9], 63) if changing else np.ones(252)
    schedule, skew = markets.calibrate(shape, *wanted, rate, dividend)
    note = sample_note(np.random.default_rng(1))(1)
    note = replace(note, rate=rate, dividends=np.array([dividend]))
    note = markets.richer(note, note.correlation, schedule[:, None], np.array([skew]))
    ends = []
    for block in range(128):
        run = markets.simulate(note, source_of(note, seed=[8, block]), N_PATHS)
        ends.append((1 + run.terminal[0]) * np.exp(rate - dividend))
    ends = np.concatenate(ends)
    for strike, volatility in zip((0.9, 1.0), wanted):
        price = np.exp(-rate) * np.maximum(strike - ends, 0).mean()
        found = markets.implied_volatility(price, strike, rate, dividend)
        assert found == pytest.approx(volatility, abs=0.003)


# The volatility schedule, and what the network is told.


def test_the_schedule_adds_up_to_every_quoted_volatility():
    days = markets.day_vols((1 / 12, 0.25, 0.5, 1.0), (0.5, 0.4, 0.38, 0.35))
    for end, volatility in ((21, 0.5), (63, 0.4), (126, 0.38), (252, 0.35)):
        assert np.sqrt(np.mean(days[:end] ** 2)) == pytest.approx(volatility)


def test_a_maturity_with_more_variance_than_the_next_is_left_out():
    days = markets.day_vols((1 / 12, 0.25, 0.5, 1.0), (0.3, 0.6, 0.4, 0.35))
    assert np.sqrt(np.mean(days[:126] ** 2)) == pytest.approx(0.4)
    assert np.sqrt(np.mean(days[:21] ** 2)) == pytest.approx(0.3)
    assert days[21:126].std() == pytest.approx(0)  # Three months is gone.


def test_the_network_is_told_the_volatility_that_is_left():
    note = rich_note(3)
    steps = hedge_steps(note)
    shared, own = markets.told(note, steps)
    average = note.correlation[np.triu_indices(3, 1)].mean()
    for date in (0, 40, len(steps) - 1):
        left = np.sqrt(np.mean(note.schedule[steps[date] :] ** 2, axis=0))
        twin = markets.simple_twin(replace(note, vols=left))
        assert twin.correlation[0, 1] == pytest.approx(np.clip(average, 0, 0.9))
        for ours, theirs in zip((shared, own), features(twin, steps)):
            np.testing.assert_allclose(ours[date], theirs[date], atol=1e-5)
