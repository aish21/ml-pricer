"""Bootstrap intervals and uncertainty-aware gates."""

import numpy as np
import pytest

from src.final.evaluation_stats import (
    absolute_error_intervals,
    bootstrap_interval,
    gate_with_uncertainty,
    mean_statistic,
)


def test_iid_interval_brackets_the_estimate_and_is_reproducible():
    values = np.random.default_rng(1).exponential(0.01, size=400)
    first = bootstrap_interval(values, mean_statistic, seed=7)
    second = bootstrap_interval(values, mean_statistic, seed=7)

    assert first == second
    assert first["method"] == "iid_percentile_bootstrap"
    assert first["independent_units"] == 400
    assert first["low"] < first["estimate"] < first["high"]


def test_cluster_bootstrap_widens_the_interval_for_correlated_rows():
    rng = np.random.default_rng(2)
    cluster_levels = rng.normal(0.0, 1.0, size=20)
    # 20 clusters of 50 nearly identical rows: 20 effective observations.
    values = np.repeat(cluster_levels, 50) + rng.normal(0.0, 0.01, size=1000)
    clusters = np.repeat(np.arange(20), 50)

    naive = bootstrap_interval(values, mean_statistic, resamples=500)
    clustered = bootstrap_interval(
        values, mean_statistic, clusters=clusters, resamples=500
    )

    assert clustered["method"] == "cluster_percentile_bootstrap"
    assert clustered["independent_units"] == 20
    naive_width = naive["high"] - naive["low"]
    clustered_width = clustered["high"] - clustered["low"]
    assert clustered_width > 4 * naive_width


def test_single_cluster_has_no_interval_and_cannot_pass_a_gate():
    interval = bootstrap_interval(
        [0.001, 0.002, 0.003], mean_statistic, clusters=["a", "a", "a"]
    )
    assert interval["low"] is None and interval["high"] is None

    gate = gate_with_uncertainty(interval, threshold=0.01)
    assert gate["passed"] is False
    assert gate["ambiguous"] is True


@pytest.mark.parametrize(
    "values,kwargs",
    [
        ([], {}),
        ([1.0, float("nan")], {}),
        ([1.0, 2.0], {"clusters": ["a"]}),
        ([1.0, 2.0], {"resamples": 10}),
        ([1.0, 2.0], {"confidence": 1.0}),
    ],
)
def test_bootstrap_rejects_bad_inputs(values, kwargs):
    with pytest.raises(ValueError):
        bootstrap_interval(values, mean_statistic, **kwargs)


def test_gate_uses_the_upper_bound():
    passing = gate_with_uncertainty({"estimate": 0.004, "high": 0.006}, 0.0075)
    straddling = gate_with_uncertainty({"estimate": 0.007, "high": 0.009}, 0.0075)
    failing = gate_with_uncertainty({"estimate": 0.008, "high": 0.009}, 0.0075)

    assert passing["passed"] and not passing["ambiguous"]
    assert not straddling["passed"] and straddling["ambiguous"]
    assert not failing["passed"] and not failing["ambiguous"]


def test_absolute_error_intervals_report_mae_and_p95():
    errors = np.abs(np.random.default_rng(3).normal(0.0, 0.01, size=300))
    intervals = absolute_error_intervals(errors, resamples=200)

    assert set(intervals) == {"mae", "p95_absolute_error"}
    assert intervals["mae"]["estimate"] == pytest.approx(errors.mean())
    assert intervals["p95_absolute_error"]["estimate"] > intervals["mae"]["estimate"]
