"""Checks on the log-move hedges with squares. Run with pytest from the root."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
from network_hedge import in_logs  # noqa: E402
from test_r2 import N_PATHS, random_network, z_score  # noqa: E402
from worst_of import RandomSource, sample_note, simulate  # noqa: E402


def basket(n_assets=4):
    return sample_note(np.random.default_rng(7))(n_assets)


def random_squares(note, seed=0):
    """An untrained network with an extra output per reach, for the squares."""
    net = random_network(note, seed)
    more = np.random.default_rng(seed + 1).normal(0, 3, net.layers[-1].shape)
    last = np.concatenate([net.layers[-1], more.astype(np.float32)], axis=1)
    return in_logs(note, replace(net, layers=(*net.layers[:-1], last)))


def random_long(note, squares):
    blank = classical.fit_hedge(note, 1, 3, 8, "square" if squares else "log")
    noise = np.random.default_rng(2).normal(0, 1, blank.exposure.shape)
    return replace(blank, exposure=noise)


HEDGES = {
    "network": random_squares,
    "long-log": lambda note: random_long(note, False),
    "long-square": lambda note: random_long(note, True),
}


@pytest.fixture(scope="module")
def base():
    return classical.terminal_control(basket(), 8 * N_PATHS, 4)


@pytest.mark.parametrize("name", HEDGES)
def test_untrained_squares_do_not_bias_the_price(name, base):
    note = basket()
    samples = classical.regression_hedge(note, 2 * N_PATHS, 5, HEDGES[name](note))
    base_error = base.std(ddof=1) / np.sqrt(base.size)
    assert abs(z_score(samples, base.mean(), base_error)) < 4
    assert samples.var() > base.var()


@pytest.mark.parametrize("name", ["network", "long-square"])
def test_each_square_has_mean_zero_from_any_state(name):
    """One state, many moves: a wrong variance formula cannot hide in an average."""
    note, trade, draws = basket(), 5, 400_000
    hedge = HEDGES[name](note)
    steps = (*hedge.steps, len(note.dt))
    span = note.times[steps[trade + 1]] - note.times[steps[trade]]
    normals = np.random.default_rng(3).standard_normal((note.n_assets, draws))
    move = np.sqrt(span) * note.vols[:, None] * (note.cholesky @ normals)
    x = np.array([-0.02, -0.05, 0.02, 0.2])[:, None].repeat(draws, axis=1)
    path = (x, x.min(axis=0), np.zeros(draws, bool), np.zeros(draws))
    gain = hedge.log_gain(trade, hedge.observe(*path), move)
    linear = hedge.log_gain(trade, hedge.observe(*path), -move)
    squares = (gain + linear) / 2  # The linear part cancels between the two.
    assert squares.std() > 0
    assert abs(squares.mean()) < 4 * squares.std() / np.sqrt(draws)


def test_without_squares_the_gain_is_that_of_a_log_move_hedge():
    note = basket()
    plain = random_network(note)
    squares = random_squares(note)
    last = squares.layers[-1].copy()
    last[:, 3:] = 0
    silent = replace(squares, layers=(*squares.layers[:-1], last))

    def gain(hedge):
        source = RandomSource(note, 2_048, classical.mirrored(classical.generator(1)))
        return simulate(note, source, 2_048, hedge).gain

    np.testing.assert_allclose(gain(silent), gain(in_logs(note, plain)), atol=1e-6)
    assert np.abs(gain(silent) - gain(plain)).max() > 1e-3


def test_the_long_hedge_is_fitted_to_the_terms_it_trades():
    """The regression's columns times its coefficients are the simulated gain."""
    note, hedge = basket(), random_long(basket(), True)

    def run(h):
        source = RandomSource(note, 4_096, classical.mirrored(classical.generator(1)))
        return simulate(note, source, 4_096, h)

    designs = classical.designs_of(run(replace(hedge, exposure=None)), hedge)
    fitted = sum(x @ e for x, e in zip(designs, hedge.exposure))
    np.testing.assert_allclose(run(hedge).gain, fitted, atol=1e-4)


def test_squares_help_the_long_hedge():
    note = basket()
    left = {}
    for form in ("log", "square"):
        first = classical.fit_hedge(note, 1, 3, 48, form)
        longer = classical.refit_hedge(note, first, 2, chunks=4)
        left[form] = classical.regression_hedge(note, N_PATHS, 9, longer).var()
    assert left["square"] < 0.95 * left["log"]


def test_one_pass_over_the_paths_fits_the_hedge_with_and_without_squares():
    note = basket()
    first = {f: classical.fit_hedge(note, 1, 3, 8, f) for f in ("log", "square")}
    equations = classical.normal_equations(note, first["square"], 2, chunks=2)
    for hedge in first.values():
        alone = classical.refit_hedge(note, hedge, 2, chunks=2)
        shared = classical.solve_hedge(hedge, *equations)
        np.testing.assert_allclose(shared.exposure, alone.exposure, rtol=1e-6)


@pytest.mark.parametrize("form", ["log", "square"])
def test_numpy_runs_the_network_that_was_trained(form):
    pytest.importorskip("torch")
    from train_network import fit_network

    note = basket(3)
    hedge, report = fit_network(note, [1, 3], 3, (8, 8), 150, form)
    variance = classical.regression_hedge(note, N_PATHS, 9, hedge).var()
    assert variance == pytest.approx(report["losses"][-1], rel=0.1)
    assert variance < classical.terminal_control(note, N_PATHS, 9).var() / 1.5
