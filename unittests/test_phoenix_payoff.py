import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from src.final.market import EquityMarketSegment, EquityMarketTermStructure
from src.final.payoffs import (
    CASHFLOW_COMPONENTS,
    discounted_payoffs,
    phoenix_cashflow_ledger,
)
from src.final.phoenix_contract import PhoenixSingleV3Contract
from src.final.reference_pricer import price_phoenix_reference

VALUATION_TIME = datetime(2026, 1, 2, tzinfo=timezone.utc)


def make_contract(autocall=1.10, **overrides):
    values = {
        "reference_level": 100.0,
        "maturity_years": 1.0,
        "observation_times_years": (0.5, 1.0),
        "coupon_barrier_frac": 1.00,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.70,
        "prior_knock_in_breached": False,
        "memory_coupon": False,
    }
    values.update(overrides)
    values.setdefault(
        "autocall_barrier_fracs", (autocall,) * len(values["observation_times_years"])
    )
    return PhoenixSingleV3Contract(**values)


def make_market(spot=100.0, rate=0.0, dividend=0.0, volatility=0.2):
    return EquityMarketTermStructure(
        symbol="SPY",
        underlier_type="etf",
        currency="USD",
        valuation_time=VALUATION_TIME,
        market_data_time=VALUATION_TIME,
        spot=spot,
        segments=(
            EquityMarketSegment(
                end_time_years=1.0,
                risk_free_rate=rate,
                dividend_yield=dividend,
                volatility=volatility,
            ),
        ),
        calendar="XNYS",
        day_count="ACT/365F",
        source="test-fixture",
    )


def ledger(paths, contract, path_times=(0.0, 0.5, 1.0)):
    return phoenix_cashflow_ledger(
        np.asarray(paths, dtype=float),
        np.asarray(path_times, dtype=float),
        contract,
        lambda _time: 1.0,
    )


def value(paths, contract, path_times=(0.0, 0.5, 1.0)):
    return discounted_payoffs(ledger(paths, contract, path_times))


def test_periodic_non_memory_coupons_are_paid_while_note_is_active():
    assert value([[100.0, 100.0, 100.0]], make_contract())[0] == pytest.approx(1.04)


def test_autocall_pays_current_coupon_and_stops_future_cashflows():
    paths = [[100.0, 106.0, 150.0]]

    assert value(paths, make_contract(autocall=1.05))[0] == pytest.approx(1.02)


def test_coupon_barrier_changes_coupon_cashflows():
    paths = [[100.0, 95.0, 95.0]]

    low = value(paths, make_contract(coupon_barrier_frac=0.90))
    high = value(paths, make_contract(coupon_barrier_frac=1.00))

    assert low[0] == pytest.approx(1.04)
    assert high[0] == pytest.approx(1.00)


def test_knock_in_causes_loss_only_when_final_level_is_below_reference():
    paths = [
        [100.0, 60.0, 80.0],
        [100.0, 60.0, 110.0],
    ]

    values = value(paths, make_contract(autocall=2.0, coupon_barrier_frac=2.0))

    assert values[0] == pytest.approx(0.80)
    assert values[1] == pytest.approx(1.00)


def test_cashflow_ledger_reconciles_components_and_sequential_events():
    paths = [
        [100.0, 110.0, 120.0],
        [100.0, 90.0, 104.0],
        [100.0, 60.0, 80.0],
    ]

    events = ledger(paths, make_contract(autocall=1.05))

    assert sum(events[name] for name in CASHFLOW_COMPONENTS) == pytest.approx(
        discounted_payoffs(events)
    )
    assert events["autocall_probability"].tolist() == [1.0, 0.0, 0.0]
    assert events["downside_probability"].tolist() == [0.0, 0.0, 1.0]
    assert events["first_autocall_event"].tolist() == [
        [1.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ]
    assert events["coupon_event"].tolist() == [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 0.0],
    ]
    assert events["survival_after_observation"].tolist() == [
        [0.0, 0.0],
        [1.0, 1.0],
        [1.0, 1.0],
    ]
    assert events["protected_maturity_event"].tolist() == [0.0, 1.0, 0.0]
    assert events["downside_maturity_event"].tolist() == [0.0, 0.0, 1.0]
    assert events["downside_recovery_ratio"].tolist() == [0.0, 0.0, 0.8]


def test_observations_use_the_contractual_event_time():
    path_times = (0.0, 0.25, 0.4, 0.75, 1.0)
    paths = [[80.0, 80.0, 110.0, 80.0, 80.0]]
    contract = make_contract(autocall=1.05, observation_times_years=(0.4, 1.0))

    assert value(paths, contract, path_times)[0] == pytest.approx(1.02)


def test_historical_knock_in_state_is_carried_forward():
    path_times = (0.0, 0.4, 1.0)
    paths = [[80.0, 80.0, 80.0]]
    terms = {
        "autocall": 2.0,
        "coupon_barrier_frac": 2.0,
        "observation_times_years": (0.4, 1.0),
    }

    protected = value(paths, make_contract(**terms), path_times)
    knocked_in = value(
        paths, make_contract(prior_knock_in_breached=True, **terms), path_times
    )

    assert protected[0] == pytest.approx(1.0)
    assert knocked_in[0] == pytest.approx(0.8)


def test_memory_coupons_recover_carried_and_newly_missed_coupons():
    contract = make_contract(
        autocall_barrier_fracs=(1.2, 1.1),
        memory_coupon=True,
        unpaid_coupon_count=1,
    )

    events = ledger([[100.0, 90.0, 100.0]], contract)

    assert discounted_payoffs(events)[0] == pytest.approx(1.06)
    assert events["coupon_amount_event"].tolist() == [[0.0, 0.06]]
    assert events["coupon_memory_balance"].tolist() == [0.0]


def test_each_observation_uses_its_own_stepdown_barrier():
    contract = make_contract(autocall_barrier_fracs=(1.1, 1.03))

    events = ledger([[100.0, 104.0, 104.0]], contract)

    assert events["first_autocall_event"].tolist() == [[0.0, 1.0]]
    assert events["autocall_principal_pv"].tolist() == [1.0]


def test_payoff_is_invariant_to_underlier_price_scale():
    paths = np.array([[100.0, 95.0, 80.0], [100.0, 106.0, 120.0]])

    base = value(paths, make_contract(autocall=1.05))
    scaled = value(paths * 2.5, make_contract(autocall=1.05, reference_level=250.0))

    assert scaled == pytest.approx(base)


def test_reference_pricing_is_seeded_and_reports_uncertainty():
    contract = make_contract(
        observation_times_years=tuple(index / 6 for index in range(1, 7))
    )

    first = price_phoenix_reference(contract, make_market(), n_paths=500, seed=123)
    second = price_phoenix_reference(contract, make_market(), n_paths=500, seed=123)

    assert first["price"] == second["price"]
    assert first["standard_error"] == second["standard_error"]
    assert first["confidence_interval"][0] <= first["price"]
    assert first["confidence_interval"][1] >= first["price"]


def test_reference_pricing_matches_frozen_golden_case():
    fixture_path = Path(__file__).parent / "golden" / "phoenix-single-v3.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    case = fixture["cases"][0]
    contract_values = case["contract"]
    contract = PhoenixSingleV3Contract(
        **{
            **contract_values,
            "observation_times_years": tuple(
                contract_values["observation_times_years"]
            ),
            "autocall_barrier_fracs": tuple(contract_values["autocall_barrier_fracs"]),
        }
    )
    (segment,) = case["market"]["segments"]
    market = make_market(
        spot=case["market"]["spot"],
        rate=segment["risk_free_rate"],
        dividend=segment["dividend_yield"],
        volatility=segment["volatility"],
    )

    result = price_phoenix_reference(
        contract,
        market,
        n_paths=case["n_paths"],
        seed=case["seed"],
        n_steps=case["n_steps"],
    )

    assert contract.contract_version == fixture["contract_version"]
    assert result["price"] == pytest.approx(case["expected"]["price"], abs=1e-12)
    assert result["payoff_std"] == pytest.approx(
        case["expected"]["payoff_std"], abs=1e-12
    )
    assert result["standard_error"] == pytest.approx(
        case["expected"]["standard_error"], abs=1e-12
    )
