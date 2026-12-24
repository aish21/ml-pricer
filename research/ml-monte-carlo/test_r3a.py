"""Checks on the split of the leftover variance. Run with pytest from the root."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
import run_r3a  # noqa: E402
from hedged_kernel import simulate_hedged  # noqa: E402
from phoenix_grid import PhoenixGrid, hedge_schedule  # noqa: E402
from test_r1 import CASES, basket_of, golden_contract_and_market  # noqa: E402
from worst_of import sample_note, simulate  # noqa: E402
from src.final.fast_engine import build_path_plan  # noqa: E402

PARTS = 3


def test_paths_share_their_past_and_then_separate():
    note = sample_note(np.random.default_rng(7))(3)
    source = run_r3a.BranchingSource(note, groups=5, copies=4, seed=1, split=10)
    x = np.zeros((3, 20))
    moves = np.stack([source.increment(step, x) for step in range(12)])
    by_copy = moves.reshape(12, 3, 4, 5)
    assert np.all(by_copy[:10] == by_copy[:10, :, :1])
    assert np.all(by_copy[10:, :, 1] != by_copy[10:, :, 0])


def test_the_source_reports_the_returns_of_its_interval():
    note = sample_note(np.random.default_rng(7))(3)
    end = len(note.dt)
    source = run_r3a.BranchingSource(note, 50, 2, 1, split=0, end=end)
    run = simulate(note, source, 100)
    np.testing.assert_allclose(source.returns(), run.terminal, atol=1e-12)


def test_known_covariance_matches_simulated_returns():
    note = sample_note(np.random.default_rng(7))(3)
    source = run_r3a.BranchingSource(note, 200_000, 1, 1, split=0, end=60)
    simulate(note, source, 200_000)
    exact = run_r3a.return_covariance(note, 0, 60)
    np.testing.assert_allclose(np.cov(source.returns()), exact, rtol=0.03)


def test_floor_is_what_the_exact_grid_hedge_leaves():
    """A deliberately coarse hedge: its fitting error must be found and removed."""
    case = CASES[1]
    plan = build_path_plan(*golden_contract_and_market(case))
    _, table, _ = PhoenixGrid(plan).solve(hedge_schedule(plan, PARTS), table=True)
    rng = np.random.default_rng(3)
    n = 400_000
    payoffs, gain = simulate_hedged(plan, lambda _: rng.standard_normal(n), n, table)
    perfect = (payoffs - gain).var()

    note = basket_of(case)
    coarse = classical.fit_hedge(note, 11, PARTS, n_bins=4)
    split = run_r3a.split_variance(note, coarse, [9], rounds=24, blocks=2)
    assert split["fitting_error"] > 0.2 * perfect
    assert abs(split["floor"] / perfect - 1) < 0.05


def test_interval_shares_add_up_to_the_whole():
    """With every interval ending on an observation, their shares are everything."""
    note = basket_of(CASES[1])
    hedge = classical.fit_hedge(note, 11, 1, n_bins=16)
    split = run_r3a.split_variance(note, hedge, [9], rounds=4, blocks=4)
    assert abs(split["at_observations"] / split["leftover"] - 1) < 0.03
