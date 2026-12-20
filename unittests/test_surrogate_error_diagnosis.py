import json

import numpy as np
import pytest

from src.final.surrogate_error_diagnosis import (
    DiagnosisConfig,
    SurrogateDiagnosisError,
    _power_law,
    budget_splits,
    run_diagnosis,
)

TINY = DiagnosisConfig(
    pool_chunks=2,
    chunk_samples=16,
    test_samples=12,
    pool_paths_per_replication=8,
    test_paths_per_replication=8,
    label_replications=2,
    learning_curve_sizes=(8, 16, 32),
    reference_cases=8,
    repeats=2,
    trees=5,
    capacity_variants=((7, 5),),
    bootstrap_resamples=100,
)


def test_budget_splits_spend_the_same_paths():
    splits = budget_splits(DiagnosisConfig())

    assert splits == [(4_000, 8), (8_000, 4), (16_000, 2), (32_000, 1)]
    assert len({cases * replications for cases, replications in splits}) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"learning_curve_sizes": (16, 8, 32)},
        {"learning_curve_sizes": (8, 16, 64)},
        {"reference_cases": 12},
        {"reference_cases": 32},
        {"label_replications": 3},
        {"repeats": 0},
    ],
)
def test_config_rejects_unusable_designs(overrides):
    with pytest.raises(SurrogateDiagnosisError):
        DiagnosisConfig(**{**TINY.__dict__, **overrides})


def test_power_law_recovers_a_known_curve():
    sizes = [1_000, 2_000, 4_000, 8_000, 16_000, 32_000]
    maes = [0.4 * n**-0.5 + 0.01 for n in sizes]

    fit = _power_law(sizes, maes)

    assert fit["b"] == pytest.approx(0.5, rel=1e-3)
    assert fit["c"] == pytest.approx(0.01, rel=1e-3)
    assert _power_law(sizes[:3], maes[:3]) is None


def test_tiny_study_reports_every_experiment_and_reuses_labels(tmp_path):
    kwargs = {
        "products": ("phoenix_v3",),
        "output_root": tmp_path / "data",
        "report_path": tmp_path / "report.json",
    }

    first = run_diagnosis(TINY, **kwargs)
    second = run_diagnosis(TINY, **kwargs)

    assert json.loads(kwargs["report_path"].read_text())["schema_version"] == (
        first["schema_version"]
    )
    assert first["research_only"] is True
    assert first["sealed_audits_opened"] == 0
    result = first["products"]["phoenix_v3"]
    assert result["data"] == second["products"]["phoenix_v3"]["data"]
    assert result["data"]["pool_cases"] == 32
    assert len(set(result["data"]["pool_dataset_ids"])) == TINY.pool_chunks
    assert [p["curve"]["cases"] for p in result["learning_curve"]["by_size"]] == [
        8,
        16,
        32,
    ]
    assert [r["paths_per_label"] for r in result["fixed_budget"]] == [16, 8]
    assert [r["num_leaves"] for r in result["capacity"]] == [31, 7]
    decisions = result["decisions"]
    assert decisions["H2_more_cases_beat_more_paths"]["outcome"] in {
        "supported",
        "rejected",
        "inconclusive",
    }
    for name in ("H1_data_limited", "H3_capacity_limited", "H4_flat_features_floor"):
        assert isinstance(decisions[name]["supported"], bool)
    assert np.isfinite(result["learning_curve"]["by_size"][-1]["curve"]["mae_mean"])
