"""Checks on the network that hedges slopes. Run with pytest.

Tests that train need PyTorch, and are skipped without it.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import greeks  # noqa: E402
import report  # noqa: E402
import run_g1  # noqa: E402
import run_g2  # noqa: E402
import slope_hedge  # noqa: E402
from general_hedge import hedge_steps as grid_steps  # noqa: E402
from path_feed import Feed, Paths, thinned  # noqa: E402
from slopes import SlopeEngine  # noqa: E402
from test_g1 import N_PATHS, basket, distance, pairs  # noqa: E402
from test_r1 import CASES, basket_of  # noqa: E402

UNITS = 8


def wild(note, dates=12, seed=1):
    """A network with random weights: a useless hedge, but a legal one."""
    steps = slope_hedge.steps_of(note, dates)
    rng = np.random.default_rng(seed)
    parts = {
        name: rng.normal(0, 0.5, shape).astype(np.float32)
        for name, shape in slope_hedge.shapes(dates, UNITS).items()
    }
    return slope_hedge.SlopeHedge(note, steps, parts)


def hedged(note, hedge, normals):
    engine = SlopeEngine(note)
    engine.traders = [slope_hedge.Trader(note, hedge)]
    price, slopes = engine.values(normals)
    return price, slopes, engine.traders[0].gain


@pytest.mark.parametrize("number", [0, 1, 2])
@pytest.mark.parametrize("dates", [12, 24])
def test_hedge_dates_include_every_observation(number, dates):
    note = run_g1.note_of(number, 3)
    steps = slope_hedge.steps_of(note, dates)
    assert len(steps) == dates and steps[0] == 0
    assert set(note.observation_steps[:-1]) <= set(steps)


def test_a_hedge_leaves_the_price_and_slopes_alone():
    note = basket(3)
    normals = list(greeks.normals_of(note, 256, [1]))
    price, slopes, gain = hedged(note, wild(note), normals)
    alone = SlopeEngine(note).values(normals)
    np.testing.assert_array_equal(price, alone[0])
    np.testing.assert_array_equal(slopes, alone[1])
    assert gain.shape == (6, 256) and np.abs(gain).max() > 0


@pytest.mark.parametrize("number", [0, 1])
def test_holdings_use_only_the_past(number):
    note = run_g1.note_of(number, 3)
    steps = slope_hedge.steps_of(note, 12)
    first, second = (list(greeks.normals_of(note, 256, [s])) for s in (2, 3))
    for trade in (1, 5, 11):
        cut = steps[trade]
        records, done = [], []
        for later in (first, second):
            engine = SlopeEngine(note)
            engine.traders = [slope_hedge.Trader(note, steps=steps)]
            engine.values(first[:cut] + later[cut:])
            records.append(engine.traders[0].records)
            past = sum(step <= cut for step in note.observation_steps)
            done.append(engine.traders[0].tangents[: past + 1])
        for early, late in zip(records[0][: trade + 1], records[1][: trade + 1]):
            for name in slope_hedge.STATE:
                np.testing.assert_array_equal(early[name], late[name])
        for early, late in zip(*done):
            np.testing.assert_array_equal(early, late)
        assert not np.array_equal(records[0][trade]["move"], records[1][trade]["move"])


@pytest.mark.parametrize("number", [0, 1])
def test_what_a_stock_did_to_a_path_matches_a_tiny_bump(number):
    note, tiny = run_g1.note_of(number, 3), 1e-5
    normals = list(greeks.normals_of(note, 2_048, [12]))
    steps = slope_hedge.steps_of(note, 12)
    engine = SlopeEngine(note)
    engine.traders = [trader := slope_hedge.Trader(note, steps=steps)]
    engine.values(normals)
    for asset in range(3):
        ends = []
        for side in (-1, 1):
            change = 1 + side * tiny * (np.arange(3) == asset)
            moved = SlopeEngine(replace(note, performance=note.performance * change))
            moved.values(normals)
            ends.append(moved.dates)
        for period in range(1, len(note.observation_steps)):
            down, up = (dates[period] for dates in ends)
            alive = engine.dates[period]["put_weight"] > 1e-3
            for row, name in enumerate(("weight", "moved", "put_weight", "put_moved")):
                bumped = ((up[name] - down[name]) / (2 * tiny))[alive]
                found = trader.tangents[period][row, asset][alive]
                off = np.abs(found - bumped) > 0.02 * (1 + np.abs(bumped))
                # A bump can change which stock is the worst, on very few paths.
                assert off.mean() < 0.01, (period, name)


@pytest.mark.parametrize("n_assets, seed", [(1, 7), (3, 7), (3, 8), (10, 9)])
def test_every_gain_averages_zero_for_any_weights(n_assets, seed):
    note = basket(n_assets, seed)
    hedge = wild(note, seed=seed)
    gains = [
        hedged(note, hedge, greeks.normals_of(note, N_PATHS, [4, seed, block]))[2]
        for block in range(8)
    ]
    samples = pairs(np.concatenate(gains, axis=1))
    far = [distance(row) for row in samples]
    assert np.abs(far).max() < 4 and abs(np.mean(far)) < 2.5


def test_a_saved_hedge_is_the_same_hedge(tmp_path):
    note = basket(3)
    hedge = wild(note)
    hedge.save(tmp_path / "hedge.npz")
    again = slope_hedge.SlopeHedge.load(tmp_path / "hedge.npz", note)
    assert again.steps == hedge.steps
    for name, part in hedge.parts.items():
        np.testing.assert_array_equal(part, again.parts[name])


def check_against_the_grid(note, hedge):
    cell = run_g2.measure(note, [10], {"hedged": hedge}, blocks=8)
    steps = grid_steps(note)
    exact = [greeks.exact_solution(note, steps)[0]]
    for bump in report.bumps_of(1):
        down, up = (greeks.exact_solution(m, steps)[0] for m in bump.markets(note))
        exact.append((up - down) / (2 * bump.size))
    for method in ("slopes", "hedged"):
        mean, error = run_g2.estimate(cell, method)
        assert (np.abs(mean - exact) < 4 * error).all(), method
    return cell


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case_id"])
def test_one_stock_agrees_with_the_exact_grid(case):
    note = basket_of(case)
    check_against_the_grid(note, wild(note))


def test_one_stock_with_a_trained_hedge_agrees_with_the_exact_grid():
    pytest.importorskip("torch")
    import train_g2

    note, setting = basket_of(CASES[0]), (12, UNITS)
    hedges, _ = train_g2.train(note, [7], [setting], np.inf, blocks=150, workers=2)
    cell = check_against_the_grid(note, hedges[setting])
    before, after = (np.array(cell[m]["variance"]) for m in ("slopes", "hedged"))
    assert (after[1:3] < 0.7 * before[1:3]).all()


def test_the_best_split_beats_every_other_split():
    main, fix = np.array([4.0, 1.0]), np.array([0.1, 0.4])
    share, work = run_g2.best_split(main, fix, seconds=1.0, fix_seconds=2.0)
    for other in np.linspace(0.01, 2, 500):
        assert work <= np.max(main + fix / other) * (1 + 2 * other) * (1 + 1e-3)
    # One Greek has a formula: (sqrt(V1 C1) + sqrt(V0 C0))^2.
    share, work = run_g2.best_split(main[:1], fix[:1], 1.0, 2.0)
    assert work == pytest.approx((2 + np.sqrt(0.2)) ** 2, rel=1e-3)


def test_a_pass_needs_the_average_and_the_lower_end():
    steady, uneven = np.full(9, np.log(1.6)), np.log([1.0] * 4 + [2.6] * 5)
    steady = steady + np.linspace(-0.01, 0.01, 9)
    slow = np.log(np.linspace(1.3, 1.4, 9))
    assert run_g2.passes(steady)
    assert np.exp(uneven.mean()) > 1.5 and not run_g2.passes(uneven)
    assert not run_g2.passes(slow)


def test_a_block_with_extreme_noise_is_noticed():
    rng = np.random.default_rng(1)
    calm = rng.normal(size=(2, 16, 1_000))
    assert run_g2.tail(calm.reshape(2, -1), 16) < 3
    calm[1, 3, 0] = 500
    assert run_g2.tail(calm.reshape(2, -1), 16) > 3


def test_what_perfect_holdings_explain_is_recovered():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(3, 40, 2_048))  # Move, state, path.
    signal = 0.3 * z[0] - 0.4 * z[1] + 0.5 * z[0] * z[2] + 0.2 * (z[1] ** 2 - 1)
    samples = np.stack(
        [signal + rng.normal(size=signal.shape), rng.normal(size=signal.shape)]
    )
    explained = run_g2.explained_by(z, samples)
    np.testing.assert_allclose(explained, [0.25 + 0.25 + 0.08, 0], atol=0.02)


def test_training_and_serving_earn_the_same_gain():
    torch = pytest.importorskip("torch")
    import train_g2

    note = basket(5)
    hedge = wild(note, dates=24)
    block = Paths(note, hedge.steps, limits=np.inf).block([6], 512)
    model = train_g2.Model.of(hedge)
    tensors = {name: torch.from_numpy(part) for name, part in block.items()}
    with torch.no_grad():
        trained = model.gain(tensors).numpy()
    served = hedged(note, hedge, greeks.normals_of(note, 512, [6]))[2]
    np.testing.assert_allclose(trained, served, atol=1e-3, rtol=1e-3)


def test_coarser_dates_see_the_same_path():
    note = basket(3)
    fine, coarse = (slope_hedge.steps_of(note, dates) for dates in (24, 12))
    block, wanted = (
        Paths(note, steps, limits=np.inf).block([6], 512) for steps in (fine, coarse)
    )
    for name, part in thinned(block, slope_hedge.roots_of(note, fine)).items():
        np.testing.assert_allclose(part, wanted[name], atol=2e-6)


def test_a_feed_hands_over_every_block_it_was_asked_for():
    note = basket(3)
    steps = slope_hedge.steps_of(note, 12)
    limits = np.full((6, 1), 0.5)
    alone = Paths(note, steps, limits)
    wanted = [alone.block([9, k], 512) for k in range(5)]
    found = []
    with Feed(note, steps, limits, seed=[9], blocks=5, workers=2, paths=512) as feed:
        for block in feed:
            found.append({name: part.copy() for name, part in block.items()})
    assert len(found) == 5
    assert max(np.abs(block["slopes"]).max() for block in found) == 0.5
    key = lambda block: float(block["move"][0, 0, 0])  # noqa: E731
    for one, other in zip(sorted(found, key=key), sorted(wanted, key=key)):
        for name in other:
            np.testing.assert_array_equal(one[name], other[name])


def test_training_removes_noise():
    pytest.importorskip("torch")
    import train_g2

    note = basket(3)
    settings = [(12, UNITS), (24, UNITS)]
    hedges, _ = train_g2.train(note, [7], settings, np.inf, blocks=200, workers=2)
    cell = run_g2.measure(note, [8], hedges, blocks=4)
    noise = {m: np.array(cell[m]["variance"][4:7]).max() for m in ("slopes", *hedges)}
    assert noise[24, UNITS] < noise[12, UNITS] < 0.75 * noise["slopes"]
