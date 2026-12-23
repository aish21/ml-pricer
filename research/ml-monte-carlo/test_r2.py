"""Checks on the network hedge. The training test needs PyTorch and skips without."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
from network_hedge import NetworkHedge, load, n_ramps, save  # noqa: E402
from phoenix_grid import PhoenixGrid, hedge_schedule  # noqa: E402
from test_r1 import CASES, basket_of, golden_contract_and_market  # noqa: E402
from worst_of import sample_note  # noqa: E402
from src.final.fast_engine import build_path_plan  # noqa: E402

N_PATHS = 65_536


def random_network(note, seed=0):
    """An untrained network with weights of ordinary size."""
    rng = np.random.default_rng(seed)
    steps = classical.split_periods(note, 3)
    ramps, d = n_ramps(note.n_assets), note.n_assets
    sizes = [ramps * d + 3, 8, 8, max(ramps, 1)]
    layers = tuple(
        rng.normal(0, 0.4, (len(steps), b, a + 1)).astype(np.float32)
        for a, b in zip(sizes[:-1], sizes[1:])
    )
    assets = rng.normal(0, 1, (len(steps), ramps, d)).astype(np.float32)
    return NetworkHedge(steps, layers, assets if ramps else None)


def z_score(samples, price, price_error=0.0):
    error = np.hypot(samples.std(ddof=1) / np.sqrt(samples.size), price_error)
    return (samples.mean() - price) / error


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case_id"])
def test_an_untrained_network_does_not_bias_the_price(case):
    """The central claim: a bad network costs speed and nothing else."""
    plan = build_path_plan(*golden_contract_and_market(case))
    price, _, _ = PhoenixGrid(plan).solve(hedge_schedule(plan, 1))
    note = basket_of(case)
    samples = classical.regression_hedge(note, N_PATHS, 3, random_network(note))
    assert abs(z_score(samples, price)) < 4
    assert samples.var() > classical.terminal_control(note, N_PATHS, 3).var()


def test_an_untrained_network_does_not_bias_a_basket():
    note = sample_note(np.random.default_rng(7))(4)
    base = classical.terminal_control(note, 4 * N_PATHS, 4)
    samples = classical.regression_hedge(note, N_PATHS, 5, random_network(note))
    base_error = base.std(ddof=1) / np.sqrt(base.size)
    assert abs(z_score(samples, base.mean(), base_error)) < 4


def test_a_saved_network_hedges_the_same(tmp_path):
    note = sample_note(np.random.default_rng(7))(4)
    hedge = random_network(note)
    save(tmp_path / "hedge.npz", hedge)
    again = load(tmp_path / "hedge.npz")
    one, two = (classical.regression_hedge(note, 2_048, 1, h) for h in (hedge, again))
    np.testing.assert_array_equal(one, two)


def test_refitting_on_more_paths_removes_more_variance():
    note = sample_note(np.random.default_rng(7))(3)
    first = classical.fit_hedge(note, 1, 3, 48)
    longer = classical.refit_hedge(note, first, 2, chunks=4)
    before = classical.regression_hedge(note, N_PATHS, 9, first).var()
    assert classical.regression_hedge(note, N_PATHS, 9, longer).var() < before


@pytest.mark.parametrize("n_assets", [1, 3])
def test_numpy_runs_the_network_that_was_trained(n_assets):
    """The loss reached in training is the variance the NumPy version gives."""
    pytest.importorskip("torch")
    from train_network import fit_network

    note = sample_note(np.random.default_rng(7))(n_assets)
    hedge, report = fit_network(note, [1, n_assets], 3, (8, 8), 150)
    variance = classical.regression_hedge(note, N_PATHS, 9, hedge).var()
    assert variance == pytest.approx(report["losses"][-1], rel=0.1)
    assert variance < classical.terminal_control(note, N_PATHS, 9).var() / 1.5


def test_each_note_starts_from_its_own_random_weights():
    """One shared start would let a bad draw spoil every note at once."""
    pytest.importorskip("torch")
    from train_network import fit_network

    note = sample_note(np.random.default_rng(7))(1)
    one, two = (fit_network(note, [1, key], 3, (8, 8), 10)[0] for key in (0, 1))
    assert np.abs(one.layers[0] - two.layers[0]).mean() > 0.1
