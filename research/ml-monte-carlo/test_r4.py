"""Checks on stage R4. Run with pytest from the root."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
from test_r2 import N_PATHS, z_score  # noqa: E402
from test_r3 import basket, random_squares  # noqa: E402
from worst_of import RandomSource, WorstOfNote, simulate  # noqa: E402


def with_autocall(note, level):
    barriers = (level,) * len(note.contract.autocall_barrier_fracs)
    return WorstOfNote(
        replace(note.contract, autocall_barrier_fracs=barriers),
        note.performance,
        note.rate,
        note.dividends,
        note.vols,
        note.correlation,
    )


def run(note, hedge=None, drop_called=False, n_paths=N_PATHS, seed=1):
    source = RandomSource(note, n_paths, classical.mirrored(classical.generator(seed)))
    return simulate(note, source, n_paths, hedge, drop_called=drop_called)


@pytest.mark.parametrize("hedged", [False, True])
def test_dropping_called_paths_changes_nothing_if_none_is_called(hedged):
    note = with_autocall(basket(), 2.0)
    hedge = random_squares(note) if hedged else None
    kept, dropped = run(note, hedge), run(note, hedge, drop_called=True)
    np.testing.assert_array_equal(kept.payoffs, dropped.payoffs)
    np.testing.assert_array_equal(kept.terminal, dropped.terminal)
    if hedged:
        np.testing.assert_array_equal(kept.gain, dropped.gain)


@pytest.mark.parametrize("hedged", [False, True])
def test_dropping_called_paths_does_not_bias_the_price(hedged):
    note = with_autocall(basket(), 0.95)
    base = classical.terminal_control(note, 8 * N_PATHS, 4)
    base_error = base.std(ddof=1) / np.sqrt(base.size)
    if hedged:
        samples = classical.regression_hedge(
            note, 2 * N_PATHS, 5, random_squares(note), drop_called=True
        )
    else:
        samples = classical.terminal_control(note, 8 * N_PATHS, 5, drop_called=True)
    assert abs(z_score(samples, base.mean(), base_error)) < 4


def test_controls_and_gains_keep_a_mean_of_zero_when_paths_are_dropped():
    note = with_autocall(basket(), 0.95)
    result = run(note, random_squares(note), True, 4 * N_PATHS)
    for values in (*result.terminal, result.gain):
        pairs = classical.pair_means(values)
        assert abs(pairs.mean()) < 4 * pairs.std() / np.sqrt(pairs.size)


def test_dropped_paths_are_no_longer_drawn():
    note, sizes = with_autocall(basket(), 0.95), []
    draw = classical.mirrored(classical.generator(1))

    def counted(n_assets, n_paths):
        sizes.append(n_paths)
        return draw(n_assets, n_paths)

    simulate(note, RandomSource(note, N_PATHS, counted), N_PATHS, drop_called=True)
    assert sizes[0] == N_PATHS and sizes[-1] < 0.8 * N_PATHS
    assert sizes == sorted(sizes, reverse=True)
