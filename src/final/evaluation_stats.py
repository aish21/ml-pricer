"""Uncertainty for model-evaluation metrics.

Point estimates of MAE or P95 error on a few hundred cases are noisy enough to
flip a gate decision, so every gate should see an interval as well. When
observations are correlated (the shadow campaign prices the same templates on
the same symbols every day) the bootstrap resamples whole clusters, so the
interval reflects the effective rather than the nominal sample size.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

DEFAULT_RESAMPLES = 2_000
DEFAULT_CONFIDENCE = 0.95


def wilson_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Unlike the normal approximation it stays inside [0, 1] and keeps a sensible
    width when the share is near 0 or 1, as a coverage share near 0.95 is.
    """
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("need trials >= 1 and 0 <= successes <= trials")
    share = successes / trials
    z_squared = z * z
    denominator = 1.0 + z_squared / trials
    centre = (share + z_squared / (2 * trials)) / denominator
    half_width = (
        z
        * math.sqrt(share * (1 - share) / trials + z_squared / (4 * trials * trials))
        / denominator
    )
    # Clamp the rounding noise at the ends, where the exact bound is 0 or 1.
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def _validated_values(values: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) == 0 or not np.all(np.isfinite(array)):
        raise ValueError("bootstrap values must be a non-empty finite vector")
    return array


def bootstrap_interval(
    values: Sequence[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    clusters: Sequence[Any] | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> dict[str, Any]:
    """Percentile bootstrap interval, resampling clusters when given.

    The seed is fixed by default so a report is reproducible from its inputs.
    """
    array = _validated_values(values)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if resamples < 100:
        raise ValueError("use at least 100 bootstrap resamples")
    rng = np.random.default_rng(seed)

    if clusters is None:
        groups = range(len(array))
        method = "iid_percentile_bootstrap"
    else:
        labels = np.asarray(list(clusters), dtype=object)
        if len(labels) != len(array):
            raise ValueError("clusters must align with values")
        unique = list(dict.fromkeys(labels.tolist()))
        groups = [np.flatnonzero(labels == label) for label in unique]
        method = "cluster_percentile_bootstrap"

    estimate = float(statistic(array))
    group_count = len(groups)
    if group_count < 2:
        return {
            "estimate": estimate,
            "low": None,
            "high": None,
            "confidence": confidence,
            "method": method,
            "resamples": 0,
            "observations": int(len(array)),
            "independent_units": group_count,
            "reason": "fewer than two independent units",
        }

    draws = np.empty(resamples, dtype=np.float64)
    for draw in range(resamples):
        chosen = rng.integers(0, group_count, size=group_count)
        if clusters is None:
            sample = chosen
        else:
            sample = np.concatenate([groups[index] for index in chosen])
        draws[draw] = statistic(array[sample])
    tail = (1.0 - confidence) / 2.0
    return {
        "estimate": estimate,
        "low": float(np.quantile(draws, tail)),
        "high": float(np.quantile(draws, 1.0 - tail)),
        "confidence": confidence,
        "method": method,
        "resamples": int(resamples),
        "observations": int(len(array)),
        "independent_units": group_count,
    }


def mean_statistic(values: np.ndarray) -> float:
    return float(np.mean(values))


def p95_statistic(values: np.ndarray) -> float:
    return float(np.quantile(values, 0.95))


def absolute_error_intervals(
    absolute_errors: Sequence[float] | np.ndarray,
    *,
    clusters: Sequence[Any] | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Intervals for the two error statistics the promotion gates use."""
    return {
        "mae": bootstrap_interval(
            absolute_errors,
            mean_statistic,
            clusters=clusters,
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        ),
        "p95_absolute_error": bootstrap_interval(
            absolute_errors,
            p95_statistic,
            clusters=clusters,
            resamples=resamples,
            confidence=confidence,
            seed=seed + 1,
        ),
    }


def gate_with_uncertainty(
    interval: Mapping[str, Any], threshold: float
) -> dict[str, Any]:
    """Classify a lower-is-better metric against a maximum.

    ``passed`` requires the upper bound to clear the threshold. ``ambiguous``
    flags a point estimate that passes while the interval still straddles the
    threshold, which is exactly the case a point-estimate gate gets wrong.
    """
    estimate = float(interval["estimate"])
    high = interval.get("high")
    if high is None or not math.isfinite(float(high)):
        return {
            "threshold": threshold,
            "estimate": estimate,
            "upper_bound": None,
            "passed": False,
            "ambiguous": estimate <= threshold,
            "reason": "interval unavailable",
        }
    upper = float(high)
    return {
        "threshold": threshold,
        "estimate": estimate,
        "upper_bound": upper,
        "passed": upper <= threshold,
        "ambiguous": estimate <= threshold < upper,
    }
