import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

import src.final.expanded_surrogate_phase2 as phase2
from src.final.audit_ledger import AuditReuseError, read_ledger
from src.final.expanded_surrogate_phase2 import (
    EXPANDED_MARKET_DOMAIN,
    TERM_STRUCTURE_FEATURE_ORDER,
    ExpandedSurrogatePhase2Error,
    Phase2Config,
    _allocate_regimes,
    build_dataset,
    _flat_phoenix_features,
    curve_feature_order_for,
    run_phase2_experiment,
    term_structure_feature_values,
)
from src.final.market import EquityMarketSegment, EquityMarketTermStructure
from src.final.phoenix_contract import PhoenixSingleV3Contract


def _phoenix_contract() -> PhoenixSingleV3Contract:
    return PhoenixSingleV3Contract(
        reference_level=100.0,
        maturity_years=1.0,
        observation_times_years=(0.25, 0.50, 0.75, 1.0),
        autocall_barrier_fracs=(1.10, 1.05, 1.00, 0.95),
        coupon_barrier_frac=0.80,
        coupon_rate=0.02,
        knock_in_frac=0.60,
        prior_knock_in_breached=False,
        memory_coupon=True,
        unpaid_coupon_count=1,
    )


def _market(
    *,
    rates: tuple[float, ...],
    dividends: tuple[float, ...],
    volatilities: tuple[float, ...],
) -> EquityMarketTermStructure:
    timestamp = datetime(2026, 7, 26, 12, 0, tzinfo=timezone.utc)
    return EquityMarketTermStructure(
        symbol="TEST",
        underlier_type="equity",
        currency="USD",
        valuation_time=timestamp,
        market_data_time=timestamp,
        spot=100.0,
        segments=tuple(
            EquityMarketSegment(
                end_time_years=0.25 * index,
                risk_free_rate=rate,
                dividend_yield=dividend,
                volatility=volatility,
            )
            for index, (rate, dividend, volatility) in enumerate(
                zip(rates, dividends, volatilities),
                start=1,
            )
        ),
        calendar="WEEKDAYS",
        day_count="ACT/365F",
        source="phase2-test",
    )


def test_phase2_configuration_keeps_the_phase1_teacher_contract():
    with pytest.raises(
        ExpandedSurrogatePhase2Error,
        match="production_steps",
    ):
        Phase2Config(production_steps=64)

    with pytest.raises(
        ExpandedSurrogatePhase2Error,
        match="power of two",
    ):
        Phase2Config(paths_per_replication=100)


def test_phase2_regime_allocation_is_exact_and_reproducible():
    first = _allocate_regimes(
        100,
        extended_fraction=0.40,
        random=np.random.default_rng(123),
    )
    second = _allocate_regimes(
        100,
        extended_fraction=0.40,
        random=np.random.default_rng(123),
    )

    assert first == second
    assert first.count("core") == 60
    assert first.count("high_volatility") == 16
    assert first.count("high_dividend") == 10
    assert first.count("joint_high_volatility_dividend") == 10
    assert first.count("rate_tail_low_volatility") == 4


def test_curve_features_preserve_information_hidden_by_flat_averages():
    contract = _phoenix_contract()
    flat_market = _market(
        rates=(0.03, 0.03, 0.03, 0.03),
        dividends=(0.01, 0.01, 0.01, 0.01),
        volatilities=(0.20, 0.20, 0.20, 0.20),
    )
    shaped_market = _market(
        rates=(0.00, 0.02, 0.04, 0.06),
        dividends=(0.01, 0.01, 0.01, 0.01),
        volatilities=(
            0.10,
            0.10,
            math.sqrt(0.07),
            math.sqrt(0.07),
        ),
    )

    np.testing.assert_allclose(
        _flat_phoenix_features(flat_market, contract),
        _flat_phoenix_features(shaped_market, contract),
        atol=1e-12,
    )
    flat_curve = term_structure_feature_values(flat_market, contract)
    shaped_curve = term_structure_feature_values(shaped_market, contract)
    assert len(flat_curve) == len(TERM_STRUCTURE_FEATURE_ORDER)
    assert not np.allclose(flat_curve, shaped_curve)
    assert shaped_curve[12] == pytest.approx(0.06)
    assert shaped_curve[15] == pytest.approx(0.00)
    assert shaped_curve[17] == pytest.approx(0.10)
    assert shaped_curve[18] == pytest.approx(-0.00375)
    assert shaped_curve[19] == pytest.approx(0.05)
    assert shaped_curve[20] == pytest.approx(1.0)


def test_phase2_dataset_is_reproducible_and_stratified():
    config = Phase2Config(
        development_samples=12,
        validation_samples=8,
        evaluation_samples=8,
        paths_per_replication=8,
        evaluation_paths_per_replication=8,
        label_replications=2,
        trees=5,
    )
    first = build_dataset(
        "phoenix_v3",
        role="development",
        samples=12,
        paths_per_replication=8,
        extended_fraction=0.50,
        config=config,
        dataset_seed=101,
        label_seed=202,
    )
    second = build_dataset(
        "phoenix_v3",
        role="development",
        samples=12,
        paths_per_replication=8,
        extended_fraction=0.50,
        config=config,
        dataset_seed=101,
        label_seed=202,
    )

    assert first.dataset_id == second.dataset_id
    np.testing.assert_array_equal(first.flat_features, second.flat_features)
    np.testing.assert_array_equal(first.curve_features, second.curve_features)
    np.testing.assert_array_equal(first.labels, second.labels)
    assert first.market_regimes.count("core") == 6
    assert first.curve_features.shape == (
        12,
        len(curve_feature_order_for("phoenix_v3")),
    )
    assert first.replication_means.shape == (12, 2)
    assert all(
        bool(in_domain)
        for regime, in_domain in zip(
            first.market_regimes,
            first.incumbent_market_domain,
        )
        if regime == "core"
    )
    for payload in first.market_payloads:
        for segment in json.loads(payload)["segments"]:
            for name, bounds in EXPANDED_MARKET_DOMAIN.items():
                assert bounds[0] <= segment[name] <= bounds[1]


def test_phase2_experiment_is_repeatable_and_research_only(
    tmp_path,
    monkeypatch,
):
    config = Phase2Config(
        development_samples=16,
        validation_samples=12,
        evaluation_samples=12,
        audit_samples=12,
        paths_per_replication=8,
        evaluation_paths_per_replication=16,
        audit_paths_per_replication=16,
        label_replications=2,
        trees=5,
        development_extended_fraction=0.50,
        compare_incumbent=False,
    )
    output = tmp_path / "phase2"
    ledger = tmp_path / "audit_ledger.jsonl"
    report = run_phase2_experiment(
        config=config,
        output_root=output,
        audit_ledger_path=ledger,
    )

    assert report["status"] == "research_only"
    assert report["runtime_policy_changed"] is False
    assert report["runtime_artifact_created"] is False
    assert {product["product_key"] for product in report["products"]} == {
        "phoenix_v3",
        "barrier_reverse_convertible",
    }
    for product in report["products"]:
        assert product["runtime_approved"] is False
        assert product["learner"]["algorithm_changed_from_phase1"] is False
        assert product["learner"]["label_weighting"] == "none"
        assert product["validation_selection"]["audit_used_for_selection"] is False
        assert product["sealed_audit"]["opened_after_validation_selection"] is True
        assert product["sealed_audit"]["promotion_decision"] == "not_performed"
        selected = product["validation_selection"]["selected_candidate"]
        assert product["sealed_audit"]["opened_for_candidates"] == [selected]
        for name, comparison in product["comparisons"].items():
            assert ("audit" in comparison) is (name == selected)
        intervals = product["sealed_audit"]["confidence_intervals"]
        mae = intervals["mae"]
        assert mae["low"] <= mae["estimate"] <= mae["high"]
        assert product["sealed_audit"]["ledger"]["first_opening"] is True
        assert "incumbent_v2_extrapolation" not in product["comparisons"]
        assert {
            "phase2_flat_control",
            "phase2_curve_aware",
        }.issubset(product["comparisons"])
        assert Path(product["learner"]["curve_aware_model_path"]).is_relative_to(output)

    repeated = run_phase2_experiment(
        config=config,
        output_root=tmp_path / "phase2-copy",
        audit_ledger_path=ledger,
    )
    assert repeated["experiment_id"] == report["experiment_id"]
    assert all(
        product["sealed_audit"]["ledger"]["first_opening"] is False
        for product in repeated["products"]
    )
    assert len(read_ledger(ledger)) == len(report["products"])
    assert [product["candidate_id"] for product in repeated["products"]] == [
        product["candidate_id"] for product in report["products"]
    ]

    def unexpected_repricing(**_kwargs):
        raise AssertionError("compatible cached labels should be reused")

    monkeypatch.setattr(
        phase2,
        "replicated_price_label",
        unexpected_repricing,
    )
    cached = run_phase2_experiment(
        config=config,
        output_root=output,
        audit_ledger_path=ledger,
    )
    assert cached["experiment_id"] == report["experiment_id"]

    # A different candidate (more trees) must not see the same sealed audit.
    monkeypatch.undo()
    with pytest.raises(AuditReuseError):
        run_phase2_experiment(
            config=replace(config, trees=6),
            output_root=tmp_path / "phase2-other",
            audit_ledger_path=ledger,
        )
