from datetime import datetime, timezone

import pytest

from src.final.market import EquityMarketSegment, EquityMarketTermStructure
from src.final.phoenix_contract import PhoenixSingleV3Contract
from app.services.pricing_service import (
    InvalidPricingInputError,
    price_phoenix,
    validate_reference_path_count,
)


def make_term_structure(segments=None, spot=100.0):
    timestamp = datetime(2026, 7, 13, 12, 0, tzinfo=timezone.utc)
    return EquityMarketTermStructure(
        symbol="SPY",
        underlier_type="etf",
        currency="USD",
        valuation_time=timestamp,
        market_data_time=timestamp,
        spot=spot,
        segments=tuple(
            segments
            or [
                EquityMarketSegment(
                    end_time_years=1.0,
                    risk_free_rate=0.03,
                    dividend_yield=0.0,
                    volatility=0.2,
                )
            ]
        ),
        calendar="XNYS",
        day_count="ACT/365F",
        source="test-fixture",
    )


def make_contract(**overrides):
    values = {
        "reference_level": 100.0,
        "maturity_years": 1.0,
        "observation_times_years": (0.2, 0.45, 0.7, 1.0),
        "autocall_barrier_fracs": (1.05,) * 4,
        "coupon_barrier_frac": 1.0,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.7,
        "prior_knock_in_breached": False,
        "memory_coupon": False,
    }
    values.update(overrides)
    return PhoenixSingleV3Contract(**values)


def test_pricing_returns_a_versioned_attributable_reference_price():
    contract = make_contract()
    result = price_phoenix(make_term_structure(), contract, n_paths=100)

    assert result["product_key"] == "phoenix"
    assert result["contract_version"] == "phoenix-single-v3"
    assert result["model_version"] == "equity-gbm-piecewise-v1"
    assert result["pricing_method"] == "monte_carlo_reference"
    assert isinstance(result["price"], float)
    assert result["standard_error"] >= 0
    assert len(result["confidence_interval"]) == 2
    assert result["latency_ms"] >= 0
    assert result["contract"]["contract_id"] == contract.contract_id
    assert result["market_term_structure"]["term_structure_id"].startswith("sha256:")
    assert result["underlier"] == {"symbol": "SPY", "type": "etf", "currency": "USD"}


def test_pricing_is_deterministic_for_a_seed():
    market, contract = make_term_structure(), make_contract()
    first = price_phoenix(market, contract, n_paths=100, seed=5)
    second = price_phoenix(market, contract, n_paths=100, seed=5)
    other_seed = price_phoenix(market, contract, n_paths=100, seed=6)

    assert first["price"] == second["price"]
    assert first["confidence_interval"] == second["confidence_interval"]
    assert first["seed"] == 5
    assert other_seed["price"] != first["price"]


@pytest.mark.parametrize("n_paths", [0, 20_001, "many"])
def test_pricing_rejects_invalid_path_counts(n_paths):
    with pytest.raises(InvalidPricingInputError, match="path count"):
        validate_reference_path_count(n_paths)


def test_pricing_rejects_inputs_of_the_wrong_type():
    with pytest.raises(InvalidPricingInputError, match="market"):
        price_phoenix({"spot": 100.0}, make_contract(), n_paths=5)
    with pytest.raises(InvalidPricingInputError, match="contract"):
        price_phoenix(make_term_structure(), {"reference_level": 100.0}, n_paths=5)


def test_pricing_separates_live_spot_from_contract_reference_level():
    market = make_term_structure(spot=82.0)
    contract = make_contract(reference_level=100.0)

    result = price_phoenix(market, contract, n_paths=100)

    assert result["market_term_structure"]["spot"] == 82.0
    assert result["contract"]["reference_level"] == 100.0


def test_pricing_carries_prior_knock_in_into_the_remaining_value():
    market = make_term_structure(
        segments=[
            EquityMarketSegment(
                end_time_years=1.0,
                risk_free_rate=0.0,
                dividend_yield=0.0,
                volatility=0.000001,
            )
        ],
        spot=80.0,
    )
    terms = {
        "observation_times_years": (1.0,),
        "autocall_barrier_fracs": (2.0,),
        "coupon_barrier_frac": 2.0,
    }
    protected = make_contract(**terms, prior_knock_in_breached=False)
    breached = make_contract(**terms, prior_knock_in_breached=True)

    protected_result = price_phoenix(market, protected, n_paths=100)
    breached_result = price_phoenix(market, breached, n_paths=100)

    assert protected_result["price"] == pytest.approx(1.0)
    assert breached_result["price"] == pytest.approx(0.8, rel=1e-5)


def test_pricing_uses_dividend_yield():
    contract = make_contract()
    no_dividend = price_phoenix(make_term_structure(), contract, n_paths=500)
    with_dividend = price_phoenix(
        make_term_structure([EquityMarketSegment(1.0, 0.03, 0.05, 0.2)]),
        contract,
        n_paths=500,
    )

    assert with_dividend["price"] != no_dividend["price"]


def test_pricing_uses_curve_and_volatility_shape():
    shaped_market = make_term_structure(
        [
            EquityMarketSegment(0.5, 0.01, 0.0, 0.1),
            EquityMarketSegment(1.0, 0.05, 0.02, 0.3),
        ]
    )
    contract = make_contract()

    flat = price_phoenix(make_term_structure(), contract, n_paths=500)
    shaped = price_phoenix(shaped_market, contract, n_paths=500)

    assert shaped["price"] != flat["price"]


def test_pricing_rejects_insufficient_coverage():
    short_market = make_term_structure([EquityMarketSegment(0.5, 0.03, 0.0, 0.2)])

    with pytest.raises(InvalidPricingInputError, match="does not cover"):
        price_phoenix(short_market, make_contract(), n_paths=5)
