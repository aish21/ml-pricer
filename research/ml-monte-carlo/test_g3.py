"""Checks on stage G3. Run with pytest. Most need PyTorch, and are skipped without it."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import greeks  # noqa: E402
import run_g3  # noqa: E402
from slope_hedge import steps_of  # noqa: E402
from slopes import SlopeEngine  # noqa: E402
from test_g1 import N_PATHS, basket, distance, pairs  # noqa: E402
from test_g2 import wild  # noqa: E402


def gains_of(note, hedge, blocks=6):
    draws = [list(greeks.normals_of(note, N_PATHS, [5, b])) for b in range(blocks)]
    return draws, [run_g3.price_gain(note, hedge, normals) for normals in draws]


def test_a_price_hedge_averages_zero_for_any_weights():
    pytest.importorskip("torch")
    note = basket(3)
    _, gains = gains_of(note, wild(note, dates=24))
    samples = pairs(np.concatenate(gains)[None])
    assert samples.std() > 1e-3 and abs(distance(samples[0])) < 4


def test_the_slopes_of_a_price_hedge_average_zero_and_do_not_depend_on_the_bump():
    pytest.importorskip("torch")
    note = basket(3)
    hedge = wild(note, dates=24)
    draws = [list(greeks.normals_of(note, 4_096, [6, b])) for b in range(6)]
    slopes = [run_g3.gain_slopes(note, hedge, normals) for normals in draws]
    assert slopes[0].shape == (6, 4_096)
    far = [distance(row) for row in pairs(np.concatenate(slopes, axis=1))]
    assert np.abs(far).max() < 4
    finer = run_g3.gain_slopes(note, hedge, draws[0], size=5e-4)
    for one, other in zip(slopes[0], finer):
        assert np.corrcoef(one, other)[0, 1] > 0.98


def test_training_on_the_price_removes_noise_from_the_price():
    pytest.importorskip("torch")
    import train_g2

    note, setting = basket(3), (24, 8)
    hedges, _ = train_g2.train(
        note, [7], [setting], np.inf, blocks=200, workers=2, aim="price"
    )
    normals = list(greeks.normals_of(note, 16_384, [8]))
    price, _ = SlopeEngine(note).values(normals)
    left = price - run_g3.price_gain(note, hedges[setting], normals)
    assert pairs(left[None]).var() < 0.5 * pairs(price[None]).var()


def test_a_scaled_hedge_gets_its_best_size():
    rng = np.random.default_rng(1)
    gains, controls = rng.normal(size=(2, 5_000)), rng.normal(size=(3, 5_000))
    noise = rng.normal(size=(2, 5_000)) / 10
    values = gains * [[2.0], [-1.0]] + controls[1] + noise
    fitted = run_g3.fit(values, gains, controls)
    left = run_g3.left(values, gains, controls, fitted)
    np.testing.assert_allclose(left.std(axis=1), 0.1, rtol=0.05)


def test_the_next_move_is_the_one_the_paths_took():
    note = basket(3)
    steps = steps_of(note, 12)
    normals = list(greeks.normals_of(note, 256, [3]))
    engine = SlopeEngine(note)
    engine.traders = [trader := run_g3.Trader(note, steps=steps)]
    engine.values(normals)
    for trade in (0, 5, 11):
        end = (*steps, len(note.dt))[trade + 1]
        move = run_g3.move_between(note, normals, steps[trade], end)
        found = np.linalg.solve(note.cholesky, trader.records[trade]["move"])
        np.testing.assert_allclose(move, found, atol=1e-5)


def test_the_cut_is_that_of_the_noisiest_number():
    before, share = np.array([4.0, 10.0, 6.0]), np.array([0.0, 0.8, 0.5])
    assert run_g3.cut(before, share) == pytest.approx(10 / 4)


def test_c7_and_c8_follow_their_rules():
    assert run_g3.judge(np.log([0.8, 0.75, 0.9]), 0.7)["holds"]
    assert not run_g3.judge(np.log([0.6, 0.75, 0.7]), 0.7)["holds"]
