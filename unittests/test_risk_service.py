from datetime import datetime, timezone

import numpy as np
import pytest

from app.services.risk_service import (
    InvalidRiskInputError,
    apply_term_structure_shock,
    calculate_phoenix_risk,
    normalize_risk_bumps,
    normalize_term_structure_shock,
    run_phoenix_scenario,
)
from src.final.market import EquityMarketSegment, EquityMarketTermStructure
from src.final.payoffs import CASHFLOW_COMPONENTS
from src.final.phoenix_contract import PhoenixSingleV3Contract


def make_contract(**overrides) -> PhoenixSingleV3Contract:
    values = {
        "reference_level": 100.0,
        "maturity_years": 1.0,
        "observation_times_years": (0.25, 0.5, 0.75, 1.0),
        "autocall_barrier_fracs": (1.05,) * 4,
        "coupon_barrier_frac": 0.7,
        "coupon_rate": 0.08,
        "knock_in_frac": 0.6,
        "prior_knock_in_breached": False,
        "memory_coupon": False,
    }
    values.update(overrides)
    return PhoenixSingleV3Contract(**values)


def ledger_of(values: np.ndarray) -> dict[str, np.ndarray]:
    """A ledger whose discounted payoff is ``values``."""
    ledger = {name: np.zeros_like(values) for name in CASHFLOW_COMPONENTS}
    ledger["coupon_pv"] = values
    return ledger


def make_market() -> EquityMarketTermStructure:
    valuation_time = datetime(2026, 7, 15, 12, 0, 2, tzinfo=timezone.utc)
    return EquityMarketTermStructure(
        symbol="SPY",
        underlier_type="etf",
        currency="USD",
        valuation_time=valuation_time,
        market_data_time=datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc),
        spot=100.0,
        segments=(
            EquityMarketSegment(0.5, 0.03, 0.01, 0.20),
            EquityMarketSegment(1.0, 0.04, 0.012, 0.25),
        ),
        calendar="XNYS",
        day_count="ACT/365F",
        source="risk-test",
    )


def test_term_structure_shock_combines_parallel_and_segment_changes():
    market = make_market()
    shocked, normalized = apply_term_structure_shock(
        market,
        {
            "spot_pct": -10,
            "rate_parallel_bps": 25,
            "volatility_parallel_abs": 0.01,
            "segment_shocks": [
                {
                    "segment_index": 1,
                    "rate_bps": 10,
                    "dividend_bps": -5,
                    "volatility_abs": 0.02,
                }
            ],
        },
    )

    assert market.spot == 100.0
    assert shocked.spot == pytest.approx(90.0)
    assert shocked.segments[0].risk_free_rate == pytest.approx(0.0325)
    assert shocked.segments[1].risk_free_rate == pytest.approx(0.0435)
    assert shocked.segments[1].dividend_yield == pytest.approx(0.0115)
    assert shocked.segments[1].volatility == pytest.approx(0.28)
    assert normalized["segment_shocks"][0]["segment_index"] == 1
    assert shocked.term_structure_id != market.term_structure_id


@pytest.mark.parametrize(
    "shock, message",
    [
        ({}, "at least one"),
        ({"spot_pct": 0}, "at least one"),
        (
            {
                "segment_shocks": [
                    {"segment_index": 0, "rate_bps": 1},
                    {"segment_index": 0, "rate_bps": 2},
                ]
            },
            "duplicate",
        ),
        (
            {"segment_shocks": [{"segment_index": 2, "rate_bps": 1}]},
            "outside",
        ),
        ({"volatility_parallel_abs": -0.2}, "invalid"),
    ],
)
def test_term_structure_shock_rejects_invalid_requests(shock, message):
    with pytest.raises(InvalidRiskInputError, match=message):
        apply_term_structure_shock(make_market(), shock)


def test_shock_normalization_rejects_unknown_fields_and_zero_bucket():
    with pytest.raises(InvalidRiskInputError, match="unknown shock"):
        normalize_term_structure_shock({"credit_spread_bps": 100})
    with pytest.raises(InvalidRiskInputError, match="non-zero"):
        normalize_term_structure_shock(
            {"segment_shocks": [{"segment_index": 0, "rate_bps": 0}]}
        )


def test_scenario_freezes_contract_reference_spot_and_is_reproducible(monkeypatch):
    calls = []

    def fake_ledger(contract, market, time_grid, shocks):
        calls.append((contract.reference_level, market.spot))
        return ledger_of(
            np.full(shocks.shape[0], market.spot / contract.reference_level)
        )

    monkeypatch.setattr("app.services.risk_service.phoenix_ledger", fake_ledger)
    first = run_phoenix_scenario(
        market=make_market(),
        contract=make_contract(),
        shock={"spot_pct": 10},
        n_paths=8,
        seed=7,
        market_calibration={"calibration_id": "sha256:test"},
    )
    second = run_phoenix_scenario(
        market=make_market(),
        contract=make_contract(),
        shock={"spot_pct": 10},
        n_paths=8,
        seed=7,
        market_calibration={"calibration_id": "sha256:test"},
    )

    assert [reference for reference, _ in calls] == [100.0] * 4
    assert [spot for _, spot in calls] == pytest.approx([100.0, 110.0] * 2)
    assert first["pnl"]["value"] == pytest.approx(0.1)
    assert first["pnl"]["standard_error"] == 0.0
    assert first["scenario_id"] == second["scenario_id"]
    assert first["provenance"]["market_calibration_id"] == "sha256:test"
    assert first["provenance"]["common_random_numbers"] is True


def test_risk_finite_differences_have_explicit_units_and_paired_noise(monkeypatch):
    def analytical_ledger(contract, market, time_grid, shocks):
        segment = market.segments[0]
        deterministic = (
            market.spot**2
            + 3.0 * segment.volatility
            + 5.0 * segment.risk_free_rate
            + 7.0 * segment.dividend_yield
        )
        return ledger_of(deterministic + shocks[:, 0] * 0.1)

    monkeypatch.setattr("app.services.risk_service.phoenix_ledger", analytical_ledger)
    result = calculate_phoenix_risk(
        market=make_market(), contract=make_contract(), n_paths=32, seed=11
    )

    sensitivities = result["sensitivities"]
    assert sensitivities["delta"]["value"] == pytest.approx(200.0)
    assert sensitivities["gamma"]["value"] == pytest.approx(2.0)
    assert sensitivities["vega"]["value"] == pytest.approx(0.03)
    assert sensitivities["rho"]["value"] == pytest.approx(0.05)
    assert sensitivities["dividend_rho"]["value"] == pytest.approx(0.07)
    assert all(item["standard_error"] < 1e-12 for item in sensitivities.values())
    assert sensitivities["vega"]["units"] == "price change per 1 volatility point"
    assert result["provenance"]["common_random_numbers"] is True
    assert len(result["bump_valuations"]) == 8


def test_risk_rejects_bump_that_makes_market_invalid():
    with pytest.raises(InvalidRiskInputError, match="invalid"):
        calculate_phoenix_risk(
            market=make_market(),
            contract=make_contract(),
            n_paths=8,
            bumps={"volatility_absolute": 0.2},
        )


def test_risk_bump_normalization_is_bounded_and_uses_defaults():
    assert normalize_risk_bumps(None)["spot_relative"] == 0.01
    with pytest.raises(InvalidRiskInputError, match="between"):
        normalize_risk_bumps({"spot_relative": 0.0})


def test_scenario_and_risk_value_the_seasoned_contract_state():
    market = make_market()
    protected = make_contract(reference_level=110.0)
    breached = make_contract(reference_level=110.0, prior_knock_in_breached=True)
    kwargs = {"market": market, "n_paths": 400, "seed": 3}

    protected_scenario = run_phoenix_scenario(
        contract=protected, shock={"spot_pct": -10}, **kwargs
    )
    breached_scenario = run_phoenix_scenario(
        contract=breached, shock={"spot_pct": -10}, **kwargs
    )
    protected_risk = calculate_phoenix_risk(contract=protected, **kwargs)
    breached_risk = calculate_phoenix_risk(contract=breached, **kwargs)

    # A knock-in already breached exposes the holder to the full downside, so
    # the same market and paths value the note lower and more spot-sensitive.
    assert (
        breached_scenario["base_valuation"]["price"]
        < protected_scenario["base_valuation"]["price"]
    )
    assert breached_scenario["contract"]["prior_knock_in_breached"] is True
    assert (
        breached_risk["base_valuation"]["price"]
        < protected_risk["base_valuation"]["price"]
    )
    assert (
        breached_risk["sensitivities"]["delta"]["value"]
        > protected_risk["sensitivities"]["delta"]["value"]
    )
    assert breached_risk["provenance"]["contract_id"] == breached.contract_id
