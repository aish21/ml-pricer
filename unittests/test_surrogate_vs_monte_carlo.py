import json
import xml.etree.ElementTree as ElementTree
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from lightgbm import LGBMRegressor

from src.final.expanded_surrogate_phase2 import curve_feature_order_for, sample_case
from src.final.expanded_surrogate_phase3 import export_serving_model
from src.final.surrogate_vs_monte_carlo import (
    METHODS,
    PRODUCTION_DEFAULT_PATHS,
    ComparisonConfig,
    SurrogateVsMonteCarloError,
    matched_budget,
    monte_carlo_price,
    monte_carlo_seed,
    run_comparison,
)
from src.final.surrogate_vs_monte_carlo_chart import render

PRODUCT = "barrier_reverse_convertible"
TINY = ComparisonConfig(
    evaluation_samples=16,
    reference_paths_per_replication=8,
    reference_replications=2,
    pseudo_random_budgets=(500, PRODUCTION_DEFAULT_PATHS),
    quasi_monte_carlo_budgets=(8, 16),
    timing_cases=5,
    batch_repeats=1,
    bootstrap_resamples=100,
)


@pytest.mark.parametrize(
    "overrides",
    [
        {"pseudo_random_budgets": (500, 1_000)},
        {"pseudo_random_budgets": (PRODUCTION_DEFAULT_PATHS, 500)},
        {"quasi_monte_carlo_budgets": (8, 12)},
        {"quasi_monte_carlo_budgets": ()},
        {"timing_cases": 4},
        {"timing_cases": 17},
        {"batch_repeats": 0},
        {"reference_replications": 1},
    ],
)
def test_config_rejects_unusable_designs(overrides):
    # Reference settings are validated by Phase 2, whose errors are ValueErrors too.
    with pytest.raises(ValueError):
        replace(TINY, **overrides)


def _row(paths: int, low: float) -> dict:
    return {"paths": paths, "paired_mae_difference": {"low": low}}


def test_matched_budget_is_the_cheapest_not_shown_worse():
    rows = [_row(128, 0.01), _row(256, 0.002), _row(512, 0.0), _row(1_024, -0.01)]

    assert matched_budget(rows)["paths"] == 512
    assert matched_budget(rows[:2]) is None


def test_every_monte_carlo_price_has_its_own_seed():
    seeds = {
        monte_carlo_seed(product, method, case, paths)
        for product in ("phoenix_v3", PRODUCT)
        for method in METHODS
        for case in range(20)
        for paths in (128, 256, 2_000)
    }

    assert len(seeds) == 2 * len(METHODS) * 20 * 3


@pytest.mark.parametrize("product_key", ["phoenix_v3", PRODUCT])
def test_both_estimators_price_the_same_contract(product_key):
    case = sample_case(
        product_key,
        np.random.default_rng(3),
        case_index=0,
        market_regime="core",
        barrier_focus_probability=0.6,
    )
    pseudo = monte_carlo_price(case, "pseudo_random", 16_000, seed=1)
    quasi = monte_carlo_price(case, "quasi_monte_carlo", 16_384, seed=2)

    assert abs(pseudo - quasi) < 0.02


@pytest.fixture
def phase3_report(tmp_path):
    """A stand-in for the Phase 3 report, pointing at a small saved model."""
    random = np.random.default_rng(0)
    features = random.normal(size=(64, len(curve_feature_order_for(PRODUCT))))
    model = LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=2, verbose=-1)
    model.fit(features, random.normal(size=64))
    path = tmp_path / "model.txt"
    model.booster_.save_model(str(path))
    _, tree_bytes = export_serving_model(model.booster_, PRODUCT)
    report = {
        "products": {
            PRODUCT: {
                "model": {"path": str(path)},
                "selected": {
                    "model_checksum": f"sha256:{sha256(tree_bytes).hexdigest()}"
                },
                "audit": {"candidate_id": "sha256:test"},
            }
        }
    }
    report_path = tmp_path / "phase3.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return report_path


def test_comparison_reports_every_budget_and_the_production_default(
    tmp_path, phase3_report
):
    report_path = tmp_path / "report.json"
    report = run_comparison(
        TINY,
        products=(PRODUCT,),
        output_root=tmp_path / "data",
        report_path=report_path,
        phase3_report_path=phase3_report,
    )

    result = report["products"][PRODUCT]
    for method, budgets in TINY.budgets().items():
        rows = result["monte_carlo"][method]["budgets"]
        assert [row["paths"] for row in rows] == list(budgets)
        matched = result["monte_carlo"][method]["matched_budget"]
        assert matched is None or matched["paths"] in budgets
    assert set(result["surrogate"]["time_ms"]) == {
        "serving_path",
        "native_single_row",
        "native_batch",
    }
    assert result["c1_production_default"]["paths"] == PRODUCTION_DEFAULT_PATHS
    assert result["c1_production_default"]["reading"] in {
        "surrogate_more_accurate",
        "monte_carlo_more_accurate",
        "not_distinguishable",
    }
    assert json.loads(report_path.read_text(encoding="utf-8"))["products"]

    figure = ElementTree.fromstring(render(report))
    lines = figure.findall("{http://www.w3.org/2000/svg}polyline")
    assert len(lines) == len(TINY.budgets())


def test_a_model_that_was_not_audited_is_refused_before_labelling(
    tmp_path, phase3_report
):
    report = json.loads(phase3_report.read_text(encoding="utf-8"))
    report["products"][PRODUCT]["selected"]["model_checksum"] = "sha256:other"
    phase3_report.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(SurrogateVsMonteCarloError, match="audited trees"):
        run_comparison(
            TINY,
            products=(PRODUCT,),
            output_root=tmp_path / "data",
            report_path=tmp_path / "report.json",
            phase3_report_path=phase3_report,
        )
    assert not (tmp_path / "data").exists()
