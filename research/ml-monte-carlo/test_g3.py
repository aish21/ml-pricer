"""Checks on stage G3. Run with pytest. Most need PyTorch, and are skipped without it."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import chooser  # noqa: E402
import choosing  # noqa: E402
import general_slopes  # noqa: E402
import greeks  # noqa: E402
import run_g2  # noqa: E402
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


def test_chances_have_the_share_asked_for_and_a_floor():
    size = np.random.default_rng(1).pareto(2.0, 50_000)
    for share in (0.02, 0.1):
        chance = choosing.chances(size, share)
        assert chance.max() <= 1 and chance.mean() <= share * (1 + 1e-9)
        assert chance.mean() > 0.9 * share
        # No path counts more than 20 times as much as an average one.
        assert share / chance.min() < 20


@pytest.mark.parametrize("n_assets", [1, 3])
def test_a_chosen_correction_agrees_with_an_even_one(n_assets):
    note = basket(n_assets)
    methods = run_g2.capped(note, list(greeks.normals_of(note, N_PATHS, [1])))
    gaps = []
    for block in range(12):
        normals = list(greeks.normals_of(note, 8_192, [2, block]))
        slopes = methods.capped_slopes(normals)
        chance = choosing.chances(choosing.trouble(methods.slopes), 0.2)
        picked = choosing.pick(chance, [3, block])
        found = choosing.correction(methods, normals, slopes, chance, picked)
        even = methods.greeks_of(methods.engines["smooth"].payoffs(normals)) - slopes
        whole = np.zeros_like(even)
        whole[:, picked] = found
        gaps.append(run_g2.classical.pair_means(whole - even))
    far = [distance(row) for row in np.concatenate(gaps, axis=1)[1:]]
    assert np.abs(far).max() < 4


def test_kept_normals_give_the_same_correction():
    note = basket(3)
    methods = run_g2.capped(note, list(greeks.normals_of(note, 2_048, [1])))
    normals, kept = (
        list(greeks.normals_of(note, 2_048, [2])),
        choosing.Kept(note, 2_048),
    )
    slopes = methods.capped_slopes(kept.through(normals))
    chance, picked = np.full(2_048, 0.1), np.arange(0, 2_048, 9)
    one, other = (
        choosing.correction(methods, source, slopes, chance, picked)
        for source in (normals, kept.normals)
    )
    np.testing.assert_allclose(one, other, atol=2e-3)


def test_the_noise_of_choosing_is_worked_out_right():
    rng = np.random.default_rng(4)
    size = rng.exponential(size=4_096)
    fix = size * rng.normal(size=(2, 4_096))
    chance = choosing.chances(size, 0.2)
    draws = []
    for seed in range(4_000):
        picked = choosing.pick(chance, [seed])
        draws.append((fix[:, picked] / chance[picked]).sum(axis=1) / 4_096)
    # The mean of 2,048 pairs, over many choices of the same paths.
    expected = choosing.added_noise(fix, chance) / 2_048
    np.testing.assert_allclose(np.var(draws, axis=0), expected, rtol=0.1)


def test_the_guess_of_trouble_finds_the_noisy_paths():
    note = run_g2.note_of(0, 5)
    normals = list(greeks.normals_of(note, 16_384, [5]))
    methods = run_g2.capped(note, normals)
    slopes = methods.capped_slopes(normals)
    fix = methods.greeks_of(methods.engines["smooth"].payoffs(normals)) - slopes
    even = choosing.added_noise(fix, np.full(16_384, 0.1))[1:11].max()
    guess = choosing.trouble(methods.slopes)
    aimed = choosing.added_noise(fix, choosing.chances(guess, 0.1))[1:11].max()
    assert aimed < 0.6 * even


def seen_by_the_chooser(note, normals):
    engine = SlopeEngine(note)
    engine.traders = [runner := chooser.RunnerUp()]
    _, slopes = engine.values(normals)
    return chooser.features(engine, runner, slopes[: 2 * note.n_assets])


@pytest.mark.parametrize("n_assets", [1, 3, 10])
def test_what_the_chooser_sees_is_finite(n_assets):
    note = basket(n_assets)
    seen = seen_by_the_chooser(note, greeks.normals_of(note, 1_024, [1]))
    assert seen.shape == (chooser.N_PATH + chooser.N_NOTE, 1_024)
    assert np.isfinite(seen).all() and np.abs(seen).max() < 20


def test_the_order_of_the_stocks_does_not_change_what_the_chooser_sees():
    from test_r4 import in_order

    note, order = basket(4), np.array([2, 0, 3, 1])
    # The same price paths, with the stocks in another order.
    moves = [
        root * (note.cholesky @ z)
        for root, z in zip(np.sqrt(note.dt), greeks.normals_of(note, 512, [2]))
    ]
    seen = []
    for assets in (np.arange(4), order):
        one = in_order(note, assets)
        engine = SlopeEngine(one)
        engine.traders = [runner := chooser.RunnerUp()]
        _, slopes = engine.values_of_moves(move[assets] for move in moves)
        seen.append(chooser.features(engine, runner, slopes[:8]))
    np.testing.assert_allclose(*seen, atol=2e-3)


def test_a_trained_chooser_wastes_less_and_is_saved_whole(tmp_path):
    pytest.importorskip("torch")
    import train_chooser

    seen, square = train_chooser.examples(7, 24, workers=2)
    trained, report = train_chooser.train(seen, square, (16, 16), 1, 300)
    assert report["less_noise_on_training_notes"] > 1.5
    trained.save(tmp_path / "chooser.npz")
    again = chooser.Chooser.load(tmp_path / "chooser.npz")
    np.testing.assert_array_equal(trained.size(seen[0]), again.size(seen[0]))
    # The loss that training used is the noise that pricing gets.
    chance = choosing.chances(again.size(seen[0]), 1e-3) / 1e-3
    import torch

    logs = torch.tensor(np.log(again.size(seen[0])))[None]
    loss = train_chooser.waste(logs, torch.tensor(square[:1])).item()
    served = np.log((square[0] / chance).mean() / square[0].mean())
    assert loss == pytest.approx(served, abs=1e-4)


def test_the_share_that_reaches_a_noise_is_found_between_the_grid_points():
    from run_chooser import share_for

    # Noise 1 + 0.1 / share for one Greek, and a quieter one that never decides.
    added = [[0.1 / share, 0.0] for share in run_g3.PICKED]
    cell = {"blocks": [{"whole": {"m": [1.0, 0.5]}, "added": {"g": added}}] * 2}
    assert share_for(cell, "m", "g", 1 + 0.1 / 0.0777) == pytest.approx(
        0.0777, rel=5e-3
    )
    assert share_for(cell, "m", "g", 99.0) == pytest.approx(run_g3.PICKED[0])


def test_a_chooser_that_wastes_half_as_much_is_credited_with_its_own_time():
    from run_chooser import judge

    def cell(number):
        rule = [[0.1 / share] for share in run_g3.PICKED]
        net = [[0.05 / share] for share in run_g3.PICKED]
        added = {run_g3.RULE: rule, "net, paths": net}
        block = {"whole": {run_g3.NAME: [1.0]}, "added": added}
        return {
            "note": number,
            "assets": 10,
            "blocks": [block] * 3,
            "picking_distance": [0.1],
        }

    taken = {"24x8": 1.0, "24x8, picking": 1.0, "24x8, net": 1.05}
    taken |= {f"fix {share}": 10 * share for share in run_g3.FIX_SHARES}
    timing = [{"note": n, "assets": 10, **taken} for n in range(3)]
    found = judge([cell(n) for n in range(3)], timing, ["net"])["settings"]["net"]
    # The best share is near sqrt(0.1 * 1 / 10) = 0.1, so 1 s of corrections becomes 0.5.
    assert found["rows"][0]["shares"][0] == pytest.approx(0.1, rel=0.1)
    assert found["less_paths, 10 stocks"][0] == pytest.approx(2, rel=0.02)
    assert found["less_correction, 10 stocks"][0] == pytest.approx(1 / 0.55, rel=0.02)
    assert found["reaches_mark"]


def wild_general(units=8, seed=3):
    """A general hedge that is far from zero, for notes of every kind."""
    weights = general_slopes.blank_weights(units, seed)
    rng = np.random.default_rng(seed)
    for name in ("shared", "own"):
        shape = weights[f"{name}_weight_3"].shape
        weights[f"{name}_weight_3"] = rng.normal(0, 0.02, shape).astype(np.float32)
    return general_slopes.GeneralHedge(weights)


def test_one_set_of_weights_hedges_any_number_of_stocks_in_any_order(tmp_path):
    from slope_hedge import Trader
    from test_r4 import in_order

    wild_general().save(tmp_path / "general.npz")
    general = general_slopes.GeneralHedge.load(tmp_path / "general.npz")
    for n in (1, 2, 5, 10):
        note, order = basket(n), np.random.default_rng(n).permutation(n)
        moves = [
            root * (note.cholesky @ z)
            for root, z in zip(np.sqrt(note.dt), greeks.normals_of(note, 512, [n]))
        ]
        gains = []
        for assets in (np.arange(n), order):
            one = in_order(note, assets)
            engine = SlopeEngine(one)
            engine.traders = [trader := Trader(one, general.hedge_for(one))]
            engine.values_of_moves(move[assets] for move in moves)
            gains.append(trader.gain)
        both = np.concatenate([order, n + order])
        size = np.abs(gains[0]).max()
        assert size > 1e-3
        np.testing.assert_allclose(gains[0][both], gains[1], atol=2e-3 * size)


def test_a_batch_of_notes_trains_on_what_pricing_earns():
    pytest.importorskip("torch")
    import torch

    import train_g3
    from slope_hedge import Trader
    from worst_of import WIDE

    general = wild_general()
    weights = {name: torch.tensor(part) for name, part in general.weights.items()}
    plan = train_g3.Plan((5,), 2, stocks=(3,), within=WIDE, notes=3, paths=512)
    seen = 0
    for step, (block, fixed) in enumerate(train_g3.batches(plan, 2, 0, "cpu")):
        earned = train_g3.gains_of(weights, block, fixed, plan.notes).numpy()
        for k in range(plan.notes):
            number = step * plan.notes + k
            note = train_g3.note_for(plan, number)
            engine = SlopeEngine(note)
            engine.traders = [trader := Trader(note, general.hedge_for(note))]
            normals = greeks.normals_of(note, plan.paths, [*plan.seed, 3, number])
            _, slopes = engine.values(normals)
            size = np.abs(trader.gain).max()
            np.testing.assert_allclose(earned[k], trader.gain, atol=2e-3 * size)
            capped = block["slopes"][k].numpy()
            assert (np.abs(capped) <= np.abs(slopes[:6]) + 1e-5).all()
            seen += 1
    assert seen == 6


def test_a_stopped_general_training_ends_the_same(tmp_path):
    pytest.importorskip("torch")
    import train_g3

    plan = train_g3.Plan((6,), 20, stocks=(2,), notes=2, paths=256, again=3)
    whole, report = train_g3.train(plan, 1)
    saved = tmp_path / "state.pt"
    real = train_g3.torch.save

    def stop_after_three(state, path):
        real(state, path)
        if len(state["losses"]) == 4:
            raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train_g3.torch, "save", stop_after_three)
        with pytest.raises(KeyboardInterrupt):
            train_g3.train(plan, 1, saved)
    again, _ = train_g3.train(plan, 1, saved)
    assert len(report["loss"]) == 20 and saved.exists()
    for name, value in whole.weights.items():
        np.testing.assert_allclose(value, again.weights[name], atol=1e-4)


def test_the_new_notes_come_from_the_wide_range_and_share_a_contract():
    from worst_of import WIDE, sample_note

    three, ten = run_g2.note_of(100, 3), run_g2.note_of(100, 10)
    drawn = sample_note(np.random.default_rng([113, 0]), within=WIDE)(3)
    assert three.contract == ten.contract == drawn.contract
    np.testing.assert_array_equal(three.vols, drawn.vols)
    assert run_g2.note_of(101, 3).contract != three.contract


def test_the_rival_is_checked_against_plain_bumping():
    from run_general import rival_cell

    cell = rival_cell(0, 2, blocks=2)
    far = np.abs(cell["distance"])
    assert far.shape == (6,) and 0 < far.max() < 4.5


def test_a_gain_that_is_always_zero_is_no_distance_from_zero():
    np.testing.assert_array_equal(run_g3.distances(np.zeros((2, 8))), 0)


def test_the_last_exam_opens_only_if_every_number_of_stocks_is_fast_enough():
    from run_general import judge_new

    def cell(number, assets, rest):
        added = {run_g3.RULE: [[0.0] for _ in run_g3.PICKED]}
        main = {"slopes": [1.0], "general": [rest]}
        both = {name: list(value) for name, value in main.items()}
        block = {"main": main, "whole": both, "even": [0.0]}
        block["added"] = added
        return {
            "note": number,
            "assets": assets,
            "blocks": [block] * 3,
            "picking_distance": [0.1 * (-1) ** number],
            "gain_distance": {"general": [0.1 * (-1) ** number]},
        }

    names = "slopes", "slopes, picking", "general", "general, picking", "correction"
    taken = dict.fromkeys(names, 1.0) | {"generator": 0.0}
    taken |= {f"fix {share}": 1e-9 * share for share in run_g3.FIX_SHARES}
    for slowest, opens in ((0.40, True), (0.50, False)):
        rests = {3: 0.40, 5: 0.40, 10: slowest}
        cells = [
            cell(n, k, r * (1 + 0.01 * n)) for k, r in rests.items() for n in (0, 1, 2)
        ]
        timing = [{"note": c["note"], "assets": c["assets"], **taken} for c in cells]
        found = judge_new(cells, timing)
        assert found["opens_g4"] is opens and found["sound"]
        assert found["speed"]["general, 3 stocks"][0] == pytest.approx(2.5, rel=0.02)


def test_a_repeat_averages_the_noise_of_more_paths_into_the_same_16_blocks():
    from run_general import average

    blocks = [{"whole": {"a": [1.0, 2.0]}, "even": [n]} for n in (0.0, 4.0)]
    found = average(blocks)
    np.testing.assert_array_equal(found["whole"]["a"], [1, 2])
    np.testing.assert_array_equal(found["even"], [2])

    once = run_g3.choice_cell(0, 2, 7)
    twice = run_g3.choice_cell(0, 2, 7, times=2)
    assert len(once["blocks"]) == 16 and len(twice["blocks"]) == 32
    for key, value in once["blocks"][15]["whole"].items():
        np.testing.assert_array_equal(value, twice["blocks"][15]["whole"][key])


def test_the_error_of_picking_is_known_even_when_large_paths_are_rare():
    rng = np.random.default_rng(5)
    fix = np.exp(3 * rng.standard_normal((1, 2_000)))  # A few paths make most of it.
    chance = np.full(2_000, 0.05)
    found = [
        choosing.missed(fix, chance, choosing.pick(chance, [seed, 9]))
        for seed in range(2_000)
    ]
    total, variance = (np.array(part)[:, 0] for part in zip(*found))
    assert abs(total.mean()) < 4 * total.std() / 2_000**0.5
    assert np.ptp(variance) == 0
    assert total.var() == pytest.approx(variance[0], rel=0.15)
