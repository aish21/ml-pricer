"""The worst-of engine, its hedge network, and the promise that ML adds no bias."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.final.fast_engine import PricingCancelledError, price_phoenix_fast
from src.final.worst_of import engine
from src.final.worst_of.engine import mirrored, price_worst_of, simulate
from src.final.worst_of.network import (
    NETWORK_SHA256,
    HedgeNetworkError,
    load_hedge_network,
)
from src.final.worst_of.note import WorstOfNote
from unittests.helpers import make_contract, make_market

GOLDEN = json.loads(
    (Path(__file__).parent / "golden" / "worst-of-network-v1.json").read_text("utf-8")
)
NETWORK = load_hedge_network()


def make_note(stocks=3, **changes):
    values = {
        "observations": 4,
        "autocall_barrier": 1.0,
        "coupon_barrier": 0.7,
        "coupon_rate": 0.02,
        "knock_in": 0.6,
        "memory_coupon": True,
        "rate": 0.04,
        "correlation": 0.5,
        "vols": np.linspace(0.2, 0.4, stocks),
        "dividends": np.full(stocks, 0.01),
        **changes,
    }
    return WorstOfNote(**values)


def price(note=None, **options):
    options = {"seed": 5, "half_width": None, "deadline_ms": None, **options}
    return price_worst_of(note or make_note(), **options)


def apart(first, second):
    """The distance between two independent prices, in standard errors."""
    error = np.hypot(first["standard_error"], second["standard_error"])
    return abs(first["price"] - second["price"]) / error


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: str(c["seed"]))
def test_matches_the_audited_research_network_on_the_same_draws(case):
    terms = {**case["note"]}
    for name in ("vols", "dividends"):
        terms[name] = np.array(terms[name])
    note = WorstOfNote(**terms)
    rng = np.random.Generator(np.random.PCG64(case["seed"]))

    payoffs, terminal, gains = simulate(
        note, mirrored(rng), GOLDEN["paths"], NETWORK.hedge_for(note)
    )

    shown = len(case["payoffs"])
    hedged = payoffs - gains
    half = len(hedged) // 2
    pairs = (hedged[:half] + hedged[half:]) / 2
    # The network runs in float32, whose rounding depends on the processor.
    assert payoffs[:shown] == pytest.approx(case["payoffs"], abs=1e-12)
    assert terminal[:, 0] == pytest.approx(case["terminal"], abs=1e-12)
    assert gains[:shown] == pytest.approx(case["gains"], abs=2e-6)
    assert payoffs.mean() == pytest.approx(case["payoff_mean"], abs=1e-12)
    assert hedged.mean() == pytest.approx(case["hedged_mean"], abs=1e-7)
    assert pairs.std(ddof=1) == pytest.approx(case["hedged_std"], rel=1e-5)


def test_one_stock_agrees_with_the_one_stock_engine():
    note = make_note(1, vols=np.array([0.3]), dividends=np.array([0.02]))
    contract = make_contract(
        observation_times_years=(0.25, 0.5, 0.75, 1.0),
        autocall_barrier_fracs=(1.0,) * 4,
        coupon_barrier_frac=0.7,
        coupon_rate=0.02,
        knock_in_frac=0.6,
        memory_coupon=True,
    )
    market = make_market(rate=0.04, dividend=0.02, volatility=0.3)

    ours = price(note, max_paths=524_288)
    theirs = price_phoenix_fast(
        contract, market, seed=6, half_width=None, deadline_ms=None, max_paths=524_288
    )

    assert apart(ours, theirs) < 3


@pytest.mark.parametrize(
    "note",
    [
        make_note(2, observations=2, memory_coupon=False, correlation=0.0),
        make_note(5, observations=12, autocall_barrier=1.05),
        make_note(10, observations=6, correlation=0.8),
    ],
    ids=["2 stocks", "5 stocks", "10 stocks"],
)
def test_ml_changes_the_error_bar_and_not_the_price(note):
    plain = price(note, seed=1, max_paths=524_288)
    ml = price(note, seed=2, max_paths=131_072, network=NETWORK)

    assert apart(plain, ml) < 3
    # A quarter of the paths, and still the tighter price.
    assert ml["standard_error"] < plain["standard_error"]


def test_a_wrong_network_costs_accuracy_and_not_truth():
    rng = np.random.default_rng(0)
    scrambled = replace(
        NETWORK,
        weights={
            k: rng.permutation(w.ravel()).reshape(w.shape)
            for k, w in NETWORK.weights.items()
        },
    )
    note = make_note(3)

    plain = price(note, seed=1, max_paths=524_288)
    wrong = price(note, seed=2, max_paths=524_288, network=scrambled)

    assert apart(plain, wrong) < 3
    assert wrong["standard_error"] > plain["standard_error"]


def test_reports_the_paths_the_plain_engine_would_need():
    note = make_note(5)
    ml = price(note, half_width=0.001, network=NETWORK)

    needed = price(note, half_width=ml["achieved_half_width"], seed=9)

    assert ml["plain_paths"] == pytest.approx(needed["n_paths"], rel=0.15)
    assert ml["plain_paths"] > 5 * ml["n_paths"]


def test_without_ml_there_is_no_saving_to_report():
    assert price(max_paths=16_384)["plain_paths"] is None


def test_target_stop_is_deterministic_and_honest():
    first, second = (price(half_width=0.001, network=NETWORK) for _ in range(2))

    first.pop("elapsed_ms")
    second.pop("elapsed_ms")
    assert first == second
    assert first["stopped_by"] == "target"
    assert first["target_met"] is True
    assert first["achieved_half_width"] <= 0.001


def test_the_target_needs_two_batches():
    result = price(half_width=0.05)
    assert result["batches"] == 2
    assert result["n_paths"] == 2 * engine.BATCH_PATHS


def test_stops_before_a_batch_that_would_overrun_the_deadline():
    times = iter(np.arange(0, 100, 0.03))
    result = price(half_width=1e-6, deadline_ms=100, clock=lambda: next(times))

    assert result["stopped_by"] == "deadline"
    assert result["target_met"] is False


def test_the_first_batch_runs_even_past_the_deadline():
    times = iter(np.arange(0, 100, 10.0))
    result = price(half_width=0.001, deadline_ms=50, clock=lambda: next(times))

    assert result["batches"] == 1
    assert result["price"] > 0


def test_cancellation_stops_within_one_time_step():
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls == 10

    with pytest.raises(PricingCancelledError):
        price(cancelled=cancelled, max_paths=8192)
    assert calls == 10


def test_the_error_bar_covers_the_truth_with_ml(monkeypatch):
    note = make_note(3)
    truth = price(note, seed=10**6, max_paths=1_000_000, network=NETWORK)
    # Small batches are the harder case: fewer samples behind each decision to stop.
    # A pilot on seeds 20,000 to 20,039 chose the target by batch counts alone: 35
    # runs took 4 batches and 5 took 3.
    monkeypatch.setattr(engine, "BATCH_PATHS", 1024)
    runs = [price(note, seed=s, half_width=0.0009, network=NETWORK) for s in range(400)]

    covered = sum(
        abs(run["price"] - truth["price"]) <= run["achieved_half_width"] for run in runs
    )
    assert {run["stopped_by"] for run in runs} == {"target"}
    assert len({run["batches"] for run in runs}) > 1
    # The same bar as the one-stock engine's test: 92% of 400 runs.
    assert covered >= 368


def test_a_note_that_cannot_lose_or_vary_has_a_finite_price():
    note = make_note(
        2,
        autocall_barrier=0.9,
        coupon_barrier=0.5,
        knock_in=0.4,
        vols=np.array([0.1, 0.1]),
        correlation=0.9,
    )
    result = price(note, half_width=0.001, network=NETWORK)

    assert np.isfinite([result["price"], result["standard_error"]]).all()


def test_a_changed_weights_file_is_refused(tmp_path):
    damaged = tmp_path / "network.npz"
    damaged.write_bytes(b"not the audited network")

    with pytest.raises(HedgeNetworkError, match="audited"):
        load_hedge_network(damaged)
    with pytest.raises(HedgeNetworkError, match="read"):
        load_hedge_network(tmp_path / "missing.npz")
    assert len(NETWORK_SHA256) == 64
