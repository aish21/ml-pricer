"""Checks on the split of the leftover variance. Run with pytest from the root."""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
import run_r3a  # noqa: E402
from phoenix_grid import (
    TABLE_STEP,
    HedgeTable,
    PhoenixGrid,
    hedge_schedule,
)  # noqa: E402
from test_r1 import CASES, basket_of, golden_contract_and_market  # noqa: E402
from hedged_kernel import simulate_hedged  # noqa: E402
from worst_of import RandomSource, sample_note, simulate  # noqa: E402
from src.final.fast_engine import build_path_plan  # noqa: E402


@dataclass(frozen=True)
class GridHedge:
    """The exact grid's hedge. Its table is in prices, the simulator in performance."""

    note: object
    table: HedgeTable
    fitted: bool = True

    @property
    def steps(self):
        return self.table.steps

    def observe(self, x, worst, knocked_in, missed):
        states, points = self.table.values.shape[1:]
        log_price = x[0] + np.log(self.note.contract.reference_level)
        cell = (
            ((log_price - self.table.low) / TABLE_STEP)
            .astype(np.int64)
            .clip(0, points - 1)
        )
        missed = np.minimum(missed, states // 2 - 1)
        return np.stack(
            [cell + points * (missed + states // 2 * knocked_in), log_price]
        )

    def money(self, trade, state):
        units = self.table.values[trade].ravel().take(state[0].astype(np.int64))
        carry = self.note.rate - self.note.dividends[0]
        return (units * np.exp(state[1] - carry * self.note.times[self.steps[trade]]))[
            None
        ]


def grid_hedge(case, parts):
    plan = build_path_plan(*golden_contract_and_market(case))
    _, table, _ = PhoenixGrid(plan).solve(hedge_schedule(plan, parts), table=True)
    note = basket_of(case)
    return note, GridHedge(note, table)


def test_pairs_share_their_past_and_then_separate():
    note = sample_note(np.random.default_rng(7))(3)
    source = run_r3a.BranchingSource(note, groups=5, copies=4, seed=1, split=10)
    moves = np.stack([source.increment(step, None) for step in range(12)])
    np.testing.assert_array_equal(moves[..., :20], -moves[..., 20:])
    by_copy = moves[..., :20].reshape(12, 3, 4, 5)
    assert np.all(by_copy[:10] == by_copy[:10, :, :1])
    assert np.all(by_copy[10:, :, 1] != by_copy[10:, :, 0])


def test_curved_terms_are_uncorrelated_with_unit_variance():
    z = np.random.default_rng(1).standard_normal((3, 400_000))
    terms = np.concatenate([z, run_r3a.curved_terms(z)])
    assert len(terms) == 3 + 6
    np.testing.assert_allclose(np.cov(terms), np.eye(9), atol=0.02)


def test_explained_variance_is_right_on_a_known_function():
    """Noise is ten times the signal, and must not be counted."""
    rng = np.random.default_rng(2)
    pasts, futures = 400, 512
    z = rng.standard_normal((2, pasts * futures))
    left = 0.3 * z[0] + 0.2 * z[0] * z[1] + rng.standard_normal(pasts * futures)
    assert run_r3a.explained(left, z, pasts) == pytest.approx(0.09, abs=0.005)
    curved = run_r3a.explained(left, run_r3a.curved_terms(z), pasts)
    assert curved == pytest.approx(0.04, abs=0.005)


def test_the_grid_hedge_leaves_the_variance_the_engine_measures():
    """Guards the change of units that the next test depends on."""
    note, perfect = grid_hedge(CASES[1], 13)
    plan = build_path_plan(*golden_contract_and_market(CASES[1]))
    z = np.random.default_rng(3).standard_normal((len(note.dt), 40_000))
    payoffs, gain = simulate_hedged(plan, lambda step: z[step], 40_000, perfect.table)
    draws = iter(z[:, None])
    source = RandomSource(note, 40_000, lambda assets, paths: next(draws))
    run = simulate(note, source, 40_000, perfect)
    np.testing.assert_allclose(run.payoffs - run.gain, payoffs - gain, atol=1e-9)


def test_basket_terms_span_the_squares_and_products_of_the_baskets():
    rng = np.random.default_rng(3)
    baskets, z = rng.standard_normal((2, 3, 8)), rng.standard_normal((8, 2_000))
    moves = baskets @ z  # (half, basket, draw)
    curved = run_r3a.curved_terms(z)
    for products, count in ((False, 6), (True, 12)):
        span = run_r3a.basket_terms(baskets, products)
        np.testing.assert_allclose(span.T @ span, np.eye(count), atol=1e-12)
        pairs = [(k, l) for k in range(3) for l in range(3) if products or k == l]
        for half, (k, l) in ((h, pair) for h in range(2) for pair in pairs):
            known = (
                moves[half, k] * moves[half, l] - baskets[half, k] @ baskets[half, l]
            )
            fitted = span @ np.linalg.lstsq(curved.T @ span, known, rcond=None)[0]
            np.testing.assert_allclose(curved.T @ fitted, known, atol=1e-9)


def test_a_perfect_hedge_leaves_no_linear_part():
    note, perfect = grid_hedge(CASES[1], 13)
    split = run_r3a.split_variance(note, perfect, [9], rounds=4, blocks=4)
    assert abs(split["linear"]) < 0.03 * split["leftover"]

    coarse = classical.fit_hedge(note, 11, 13, n_bins=4)
    split = run_r3a.split_variance(note, coarse, [9], rounds=4, blocks=4)
    assert split["linear"] > 0.1 * split["leftover"]


def test_an_equal_holding_cancels_in_the_pair_if_no_path_is_called():
    """A called path stops trading, so the two would no longer be equal."""
    note = basket_of(CASES[1])
    barriers = (3.0,) * len(note.contract.autocall_barrier_fracs)
    contract = replace(note.contract, autocall_barrier_fracs=barriers)
    note = replace(note, contract=contract)
    hedge = classical.fit_hedge(note, 11, 13, n_bins=16)
    shifted = replace(hedge, exposure=hedge.exposure + 0.5)
    plain, moved = (
        run_r3a.split_variance(note, h, [9], rounds=4, blocks=4)
        for h in (hedge, shifted)
    )
    assert moved["linear"] == pytest.approx(plain["linear"], rel=0.03)
    assert moved["curved"] != pytest.approx(plain["curved"], rel=0.03)


def test_the_parts_of_observation_intervals_add_up_to_the_whole():
    """With one interval per observation, the shares must be everything."""
    note = basket_of(CASES[1])
    hedge = classical.fit_hedge(note, 11, 1, n_bins=16)
    split = run_r3a.split_variance(note, hedge, [9], rounds=4, blocks=4)
    assert abs(split["other"]) < 0.03 * split["leftover"]
