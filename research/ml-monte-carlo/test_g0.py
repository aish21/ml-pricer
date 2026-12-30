"""Checks on the Greeks and on the split of their noise. Run with pytest."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import classical  # noqa: E402
import greeks  # noqa: E402
import run_g0  # noqa: E402
from general_hedge import Generator, hedge_steps  # noqa: E402
from greeks import Bump  # noqa: E402
from test_r1 import CASES, basket_of  # noqa: E402
from worst_of import RandomSource, sample_note, simulate  # noqa: E402

NETWORK = Generator.load(HERE / "models" / "general.npz")
DELTA, VEGA = Bump("delta", 0), Bump("vega", 0)
NO_HEDGE = (None, None)
N_PATHS = 8_192
by_case = pytest.mark.parametrize("case", CASES, ids=lambda case: case["case_id"])


def basket(n_assets=3):
    return sample_note(np.random.default_rng(7))(n_assets)


def draws(note, seed=1, n_paths=N_PATHS):
    return list(greeks.normals_of(note, n_paths, seed))


def test_a_bump_moves_one_input_and_nothing_else():
    note = basket()
    spot = DELTA.applied(note, 1)
    np.testing.assert_allclose(spot.performance, [1.01, 1, 1])
    vol = Bump("vega", 2).applied(note, -1)
    np.testing.assert_allclose(vol.vols - note.vols, [0, 0, -0.01], atol=1e-15)
    rho = Bump("correlation").applied(note, 1)
    moved = (rho.correlation - note.correlation)[0]
    np.testing.assert_allclose(moved, [0, 0.01, 0.01], atol=1e-15)
    assert Bump("rate").applied(note, 1).rate - note.rate == pytest.approx(0.001)
    assert spot.rate == note.rate and np.all(spot.vols == note.vols)
    # Arrays worked out from the inputs must follow them.
    assert np.any(vol.log_drift != note.log_drift)
    assert np.any(rho.cholesky != note.cholesky)


def test_a_replayed_path_with_its_own_decisions_is_the_same_path():
    note = basket()
    z = draws(note)
    twin = iter(z)
    plain = simulate(
        note, RandomSource(note, N_PATHS, lambda d, n: next(twin)), N_PATHS
    )
    seen = greeks.worst_path(note, z)
    replayed = simulate(note, greeks.DecidedSource(note, z, seen, seen, seen), N_PATHS)
    np.testing.assert_array_equal(replayed.payoffs, plain.payoffs)


def test_each_decision_follows_its_own_path():
    """A path told that it was called, or knocked in, is paid accordingly."""
    note = basket()
    z = draws(note)
    seen = greeks.worst_path(note, z)
    high, low = np.full_like(seen, 1.0), np.full_like(seen, -5.0)

    def paid(called, coupon, knock_in):
        source = greeks.DecidedSource(note, z, called, coupon, knock_in)
        return simulate(note, source, N_PATHS).payoffs

    first_call = note.discounts[0] * (1 + note.contract.coupon_rate)
    np.testing.assert_allclose(paid(high, seen, seen), first_call)
    # Never called, never a coupon, never knocked in: the principal comes back.
    np.testing.assert_allclose(paid(low, low, high), note.discounts[-1])
    worst = np.exp(np.minimum(seen[-1], 0))
    np.testing.assert_allclose(paid(low, low, low), note.discounts[-1] * worst)


def test_shapley_parts_add_up_and_credit_a_lone_cause():
    values = np.random.default_rng(1).standard_normal((2, 2, 2, 2, 50))
    parts = greeks.shapley(values)
    np.testing.assert_allclose(parts.sum(0), values[1, 1, 1, 1] - values[0, 0, 0, 0])
    alone = np.zeros((2, 2, 2, 2, 1))
    alone[:, :, 1] = 3.0  # Only the third switch matters.
    np.testing.assert_allclose(greeks.shapley(alone)[:, 0], [0, 0, 3, 0], atol=1e-15)


@pytest.mark.parametrize("bump", [DELTA, VEGA, Bump("correlation"), Bump("rate")])
def test_split_adds_up_to_the_greek_on_every_path(bump):
    note = basket()
    z = draws(note)
    markets = bump.markets(note)
    hedges = [NETWORK.hedge_for(market) for market in markets]
    plain, hedged = greeks.split(note, bump, z, hedges)
    down, up = (greeks.price_paths(m, z, h) for m, h in zip(markets, hedges))
    slope = (up.payoffs - down.payoffs) / (2 * bump.size)
    gain = (up.gain - down.gain) / (2 * bump.size)
    np.testing.assert_allclose(plain.sum(0), slope, atol=1e-9)
    np.testing.assert_allclose(hedged.sum(0), slope - gain, atol=1e-9)


@by_case
def test_greeks_agree_with_the_exact_grid(case):
    note = basket_of(case)
    steps = hedge_steps(note)
    pilot, z = draws(note, 1, 65_536), draws(note, 2, 131_072)
    for bump in (DELTA, VEGA):
        down, up = (greeks.exact_solution(m, steps) for m in bump.markets(note))
        truth = (up[0] - down[0]) / (2 * bump.size)
        for hedges in (NO_HEDGE, (down[1], up[1])):
            beta = greeks.coefficients(*greeks.greek_samples(note, bump, pilot, hedges))
            samples, controls = greeks.greek_samples(note, bump, z, hedges)
            samples = samples - beta @ controls
            error = samples.std(ddof=1) / np.sqrt(samples.size)
            assert abs(samples.mean() - truth) < 4 * error, bump


def test_helpers_have_mean_zero_and_remove_noise():
    note = basket()
    blocks = [
        greeks.greek_samples(note, VEGA, draws(note, seed), NO_HEDGE)
        for seed in range(9)
    ]
    beta = greeks.coefficients(*blocks[0])
    samples = np.concatenate([s for s, _ in blocks[1:]])
    controls = np.concatenate([c for _, c in blocks[1:]], axis=1)
    error = controls.std(axis=1) / np.sqrt(controls.shape[1])
    assert np.all(np.abs(controls.mean(axis=1)) < 4 * error)
    assert np.var(samples - beta @ controls) < np.var(samples)


def test_price_samples_match_the_existing_estimator():
    """Same draws and helpers. Only the coefficients' source differs."""
    note = basket()
    z = draws(note)
    hedge = NETWORK.hedge_for(note)
    samples, controls = greeks.price_samples(note, z, hedge)
    ours = classical.remove_controls(samples, controls)
    existing = classical.regression_hedge(note, N_PATHS, 1, hedge)
    np.testing.assert_allclose(ours, existing, atol=1e-12)


def ratios(delta, vega):
    """Twelve notes whose Greek speed-ups are these multiples of the price's."""
    spread = np.linspace(-0.1, 0.1, 12)
    return {"delta": np.log(delta) + spread, "vega": np.log(vega) + spread}


@pytest.mark.parametrize(
    "delta, vega, verdict",
    [
        (2, 2, "holds"),
        (2, 0.9, "refuted"),
        (0.3, 0.3, "refuted"),
        (2, 1.01, "undecided"),
    ],
)
def test_c5_verdict(delta, vega, verdict):
    assert run_g0.judge_c5(ratios(delta, vega)) == verdict


@pytest.mark.parametrize(
    "delta, vega, verdict",
    [
        ((0.3, 0.1, 0.1, 0.5), (0.4, 0.1, 0.1, 0.4), "holds"),
        ((0.3, 0.1, 0.1, 0.5), (0.4, 0.4, 0.1, 0.1), "holds in part"),
        ((0.3, 0.1, 0.1, 0.5), (0.6, 0.1, 0.1, 0.2), "refuted"),
    ],
)
def test_c6_verdict(delta, vega, verdict):
    assert run_g0.judge_c6({"delta": delta, "vega": vega}) == verdict


def test_a_cell_reports_shares_that_add_up_and_a_price():
    rows = run_g0.split_cell(2, 3, blocks=1)
    kinds = [(row["kind"], row["asset"]) for row in rows]
    assert kinds == [
        ("price", 0),
        *(("delta", i) for i in range(3)),
        *(("vega", i) for i in range(3)),
        ("correlation", 0),
        ("rate", 0),
    ]
    for row in rows[1:]:
        for method in ("engine", "network"):
            assert sum(row[method]["share"].values()) == pytest.approx(1)
    assert all(row["network"]["variance"] < row["engine"]["variance"] for row in rows)


def test_speed_up_multiplies_variance_and_time():
    split = [
        {
            "note": 0,
            "assets": 3,
            "kind": "delta",
            "asset": 1,
            "engine": {"variance": 6.0},
            "network": {"variance": 2.0},
        }
    ]
    timing = [{"note": 0, "assets": 3, "kind": "delta", "engine": 0.2, "network": 0.3}]
    (row,) = run_g0.speed_ups(split, timing)
    assert row["speed_up"] == pytest.approx(2)
