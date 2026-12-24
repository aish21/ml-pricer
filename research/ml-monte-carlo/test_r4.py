"""Checks on the network that serves many notes. Run with pytest from the root."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
from general_hedge import VERSIONS, Generator, blank_weights  # noqa: E402
from test_r2 import N_PATHS, z_score  # noqa: E402
from worst_of import RandomSource, WorstOfNote, sample_note, simulate  # noqa: E402


def random_generator(version, seed=0):
    """An untrained generator whose weights all differ from their start."""
    rng = np.random.default_rng(seed)
    weights = {
        name: value + rng.normal(0, 0.03, value.shape).astype(np.float32)
        for name, value in blank_weights(version, seed).items()
    }
    return Generator(version, weights)


def note_of(n_assets, seed=7):
    return sample_note(np.random.default_rng(seed))(n_assets)


def in_order(note, order):
    return WorstOfNote(
        note.contract,
        note.performance[order],
        note.rate,
        note.dividends[order],
        note.vols[order],
        note.correlation[np.ix_(order, order)],
    )


def run(note, hedge, n_paths=2_048):
    source = RandomSource(note, n_paths, classical.mirrored(classical.generator(1)))
    return simulate(note, source, n_paths, hedge)


@pytest.mark.parametrize("version", VERSIONS)
def test_an_untrained_generator_does_not_bias_the_price(version):
    note = note_of(4)
    base = classical.terminal_control(note, 4 * N_PATHS, 4)
    hedge = random_generator(version).hedge_for(note)
    samples = classical.regression_hedge(note, 2 * N_PATHS, 5, hedge)
    assert samples.var() != pytest.approx(base.var(), rel=1e-3)
    base_error = base.std(ddof=1) / np.sqrt(base.size)
    assert abs(z_score(samples, base.mean(), base_error)) < 4


@pytest.mark.parametrize("version", VERSIONS)
def test_the_order_of_the_stocks_does_not_matter(version):
    note, order = note_of(4), np.array([2, 0, 3, 1])
    generator, rng = random_generator(version), np.random.default_rng(3)
    x, move = rng.normal(0, 0.1, (2, 4, 500))
    path = (x.min(axis=0), np.zeros(500, bool), np.zeros(500))
    gains = []
    for assets in (np.arange(4), order):
        hedge = generator.hedge_for(in_order(note, assets))
        gains.append(hedge.log_gain(9, hedge.observe(x[assets], *path), move[assets]))
    np.testing.assert_allclose(*gains, rtol=1e-3, atol=1e-3)
    assert np.std(gains[0]) > 1e-3


@pytest.mark.parametrize("n_assets", [2, 3, 10])
def test_one_generator_serves_any_number_of_stocks(n_assets):
    note = note_of(n_assets)
    assert np.isfinite(run(note, random_generator("full").hedge_for(note)).gain).all()


def test_the_terms_of_the_note_change_the_hedge():
    generator = random_generator("full")
    one, other = (generator.hedge_for(note_of(3, seed)) for seed in (7, 8))
    assert np.abs(one.layers[0][0] - other.layers[0][0]).max() > 1e-3


def test_a_saved_generator_hedges_the_same(tmp_path):
    note, generator = note_of(3), random_generator("full")
    generator.save(tmp_path / "general.npz")
    again = Generator.load(tmp_path / "general.npz")
    np.testing.assert_array_equal(
        run(note, generator.hedge_for(note)).gain, run(note, again.hedge_for(note)).gain
    )


@pytest.mark.parametrize("version", VERSIONS)
def test_training_sees_the_gain_that_pricing_uses(version):
    torch = pytest.importorskip("torch")
    from train_general import Pool, tensors

    generator, notes = random_generator(version), [note_of(3, 7), note_of(3, 8)]
    pool = Pool(notes, [classical.generator(s) for s in (1, 2)], 2_048)
    with torch.no_grad():
        gains = pool.gains(tensors(generator.weights), version, [0, 1], slice(None))
    for note, seed, gain in zip(notes, (1, 2), gains):
        source = RandomSource(
            note, 2_048, classical.mirrored(classical.generator(seed))
        )
        exact = simulate(note, source, 2_048, generator.hedge_for(note)).gain
        np.testing.assert_allclose(
            gain, classical.pair_means(exact), rtol=1e-3, atol=1e-3
        )


def test_the_loss_is_the_share_of_the_engines_variance_that_is_left():
    torch = pytest.importorskip("torch")
    from train_general import Pool

    note = note_of(3)
    pool = Pool([note], [classical.generator(1)], 8_192)
    nothing = torch.zeros(1, 4_096)
    assert pool.loss(nothing, [0], slice(None)).item() == pytest.approx(1, rel=1e-3)
    half = pool.payoffs / 2
    assert pool.loss(half, [0], slice(None)).item() == pytest.approx(0.25, rel=1e-3)


def test_a_short_training_helps_a_note_it_never_saw():
    pytest.importorskip("torch")
    from train_general import train

    generator, report = train("full", [1], steps=400, sizes=(3,))
    note = note_of(3)
    samples = classical.regression_hedge(note, N_PATHS, 9, generator.hedge_for(note))
    assert samples.var() < classical.terminal_control(note, N_PATHS, 9).var() / 1.5
    assert report["losses"][-1] < report["losses"][0]
