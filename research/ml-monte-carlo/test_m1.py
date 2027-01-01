"""Checks on the retrained network of M1. Needs PyTorch. Run with pytest from the
repository root."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
import markets  # noqa: E402
import skew_hedge  # noqa: E402
import train_m1  # noqa: E402
import worst_of  # noqa: E402
from general_hedge import Generator, hedge_steps  # noqa: E402
from worst_of import RandomSource  # noqa: E402

TODAY = Generator.load(HERE / "models" / "general.npz")
N_PATHS = 8_192
SIZES = 2, 3, 5, 10


def note_of(n_assets, seed=5):
    return skew_hedge.sample_market(np.random.default_rng(seed), n_assets)


def gains_of(note, hedge, seed=1, source=None):
    draw = classical.mirrored(classical.generator(seed))
    source = source or RandomSource(note, N_PATHS, draw)
    return markets.simulate(note, source, N_PATHS, hedge).gain


def shaken(told=True, seed=3):
    """Today's network with every weight moved, those of the new inputs as well."""
    start, rng = skew_hedge.start_from(TODAY, told), np.random.default_rng(seed)
    weights = {
        name: value + rng.normal(0, 0.02, value.shape).astype(np.float32)
        for name, value in start.weights.items()
    }
    return Generator(start.version, weights)


# Check 1: the start is today's network.


@pytest.mark.parametrize("told", [True, False])
@pytest.mark.parametrize("n_assets", SIZES)
def test_before_training_it_is_todays_network(n_assets, told):
    note = note_of(n_assets)
    start = skew_hedge.start_from(TODAY, told)
    ours = gains_of(note, skew_hedge.hedge_for(start, note))
    todays = gains_of(note, markets.network_hedge(TODAY, note))
    assert np.std(todays) > 1e-3
    np.testing.assert_allclose(ours, todays, rtol=0, atol=1e-5)


@pytest.mark.parametrize("told", [True, False])
def test_in_the_simple_market_too(told):
    note = markets.simple_twin(note_of(5))
    hedge = skew_hedge.hedge_for(skew_hedge.start_from(TODAY, told), note)
    ours, todays = (
        worst_of.simulate(note, RandomSource(note, N_PATHS, draw), N_PATHS, h).gain
        for h in (hedge, TODAY.hedge_for(note))
        for draw in [classical.mirrored(classical.generator(1))]
    )
    assert np.std(todays) > 1e-3
    np.testing.assert_allclose(ours, todays, rtol=0, atol=1e-5)


def test_what_it_is_told_changes_the_hedge():
    note, network = note_of(5), shaken()
    first = gains_of(note, skew_hedge.hedge_for(network, note))
    for other in (
        replace(note, skew=note.skew * 0.5),
        replace(note, correlation=(note.correlation + np.eye(5)) / 2),
    ):
        # The same market and paths. Only what the generator reads is different.
        hedge = skew_hedge.hedge_for(network, other)
        known = markets.KnownSquares.of(note, hedge_steps(note))
        assert (
            np.abs(gains_of(note, replace(hedge, squares=known)) - first).max() > 1e-3
        )


# Check 2: training equals serving.


@pytest.mark.parametrize("told", [True, False])
@pytest.mark.parametrize("n_assets", [2, 10])
def test_training_earns_what_pricing_earns(n_assets, told):
    plan = train_m1.Plan(seed=(9,), steps=8, told=told, stocks=(n_assets,))
    network = shaken(told)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = {k: torch.tensor(v, device=device) for k, v in network.weights.items()}
    with train_m1.Feed(plan, workers=2, device=device) as feed:
        pool = next(iter(feed))
    pairs = slice(0, plan.pool_paths // 2)
    trained = train_m1.gains_of(weights, network.version, pool, [0, 3], pairs)
    for row, number in enumerate((0, 3)):
        note, source = train_m1.note_and_source(plan, number)
        hedge = skew_hedge.hedge_for(network, note)
        gain = markets.simulate(note, source, plan.pool_paths, hedge).gain
        served = classical.pair_means(gain)
        assert served.std() > 1e-3
        np.testing.assert_allclose(trained[row].cpu(), served, rtol=0, atol=1e-4)


# Check 3: the random markets are valid.


def test_every_random_market_can_be_used_and_is_in_range():
    rng = np.random.default_rng(11)
    lowest, highest, strongest, first_months = 1.0, -1.0, 0.0, []
    for number in range(10_000):
        n = 2 + number % 9
        note = skew_hedge.sample_market(rng, n)
        pairs = note.correlation[~np.eye(n, dtype=bool)]
        assert np.linalg.eigvalsh(note.correlation)[0] > 1e-3
        np.testing.assert_allclose(np.diag(note.correlation), 1)
        strength = note.skew * note.vols
        assert strength.min() >= 0 and strength.max() <= 0.5 and note.skew.max() <= 2.5
        assert note.vols.min() >= 0.1 - 1e-9 and note.vols.max() <= 0.8 + 1e-9
        lowest, highest = min(lowest, pairs.min()), max(highest, pairs.max())
        strongest = max(strongest, strength.max())
        month = np.sqrt(np.mean(note.schedule[:21] ** 2, axis=0)) / note.vols
        first_months += [month.min(), month.max()]
    assert lowest < -0.29 and highest > 0.63 and strongest > 0.45
    assert 0.7 <= min(first_months) < 0.8 and 1.14 < max(first_months) <= 1.3


# Check 4: the order of the stocks does not matter.


class Shuffled(RandomSource):
    """The same random numbers for the same stocks, which now stand in ``order``."""

    def __init__(self, note, order, seed=1):
        draw = classical.mirrored(classical.generator(seed))
        super().__init__(note, N_PATHS, draw)
        self.order = order

    def increment(self, step, x):
        return super().increment(step, x)[self.order]


@pytest.mark.parametrize("n_assets", SIZES)
def test_the_order_of_the_stocks_does_not_matter(n_assets):
    note, network = note_of(n_assets), shaken()
    order = np.random.default_rng(2).permutation(n_assets)[::-1]
    moved = markets.RicherNote(
        note.contract,
        note.performance,
        note.rate,
        note.dividends[order],
        note.vols[order],
        note.correlation[np.ix_(order, order)],
        note.schedule[:, order],
        note.skew[order],
    )
    first = gains_of(note, skew_hedge.hedge_for(network, note))
    second = gains_of(
        moved, skew_hedge.hedge_for(network, moved), source=Shuffled(note, order)
    )
    np.testing.assert_allclose(first, second, rtol=0, atol=2e-5)


# Check 5: gains average zero.


@pytest.mark.parametrize("n_assets", [3, 10])
def test_any_weights_gain_nothing_on_average(n_assets):
    note = note_of(n_assets)
    hedge = skew_hedge.hedge_for(shaken(), note)
    gains = np.concatenate(
        [classical.pair_means(gains_of(note, hedge, seed)) for seed in range(20, 60)]
    )
    assert gains.std() > 1e-3
    assert abs(gains.mean() / gains.std(ddof=1) * np.sqrt(gains.size)) < 4


# Training itself.


def test_a_stopped_training_ends_the_same(tmp_path):
    plan = train_m1.Plan(seed=(9,), steps=32, told=True, stocks=(3,), saves=4)
    start = skew_hedge.start_from(TODAY, True)
    whole, _ = train_m1.train(plan, start, workers=2)
    saved = tmp_path / "run.pt"
    real = train_m1.torch.save

    def stop_halfway(state, path):
        real(state, path)
        if len(state["losses"]) == 16:
            raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train_m1.torch, "save", stop_halfway)
        with pytest.raises(KeyboardInterrupt):
            train_m1.train(plan, start, workers=2, saved=saved)
    saved.with_suffix(".part").replace(saved)
    carried_on, report = train_m1.train(plan, start, workers=2, saved=saved)
    assert len(report["losses"]) > 0
    for name, value in whole.weights.items():
        np.testing.assert_allclose(carried_on.weights[name], value, atol=1e-5)
        if name.endswith("weight_1"):
            assert np.abs(value[-1]).max() > 0  # The new inputs are in use.


def test_told_and_untold_train_on_the_same_paths():
    told, untold = (train_m1.Plan(seed=(9,), steps=8, told=t) for t in (True, False))
    for number in (0, 40):
        (a, one), (b, two) = (
            train_m1.note_and_source(p, number) for p in (told, untold)
        )
        np.testing.assert_array_equal(a.skew, b.skew)
        x = np.zeros((a.n_assets, told.pool_paths))
        np.testing.assert_array_equal(one.increment(0, x), two.increment(0, x))
