"""Monte Carlo path simulation on contractual time grids."""

import math

import numpy as np

from .market import EquityMarketTermStructure, MarketDataValidationError


def build_simulation_time_grid(
    T: float,
    n_steps: int,
    required_times_years: tuple[float, ...] | list[float] = (),
) -> np.ndarray:
    """Build a monitoring grid that contains every contractual event time."""
    if isinstance(T, bool):
        raise MarketDataValidationError("T must be numeric")
    try:
        maturity = float(T)
    except (TypeError, ValueError) as exc:
        raise MarketDataValidationError("T must be numeric") from exc
    if not math.isfinite(maturity) or maturity <= 0.0:
        raise MarketDataValidationError("T must be finite and > 0")
    if not isinstance(n_steps, int) or isinstance(n_steps, bool) or n_steps < 1:
        raise MarketDataValidationError("n_steps must be a positive integer")

    base_grid = np.linspace(0.0, maturity, n_steps + 1, dtype=np.float64)
    required: list[float] = []
    for raw_time in required_times_years:
        if isinstance(raw_time, bool):
            raise MarketDataValidationError("required times must be numeric")
        try:
            event_time = float(raw_time)
        except (TypeError, ValueError) as exc:
            raise MarketDataValidationError("required times must be numeric") from exc
        if not math.isfinite(event_time) or event_time <= 0.0 or event_time > maturity:
            raise MarketDataValidationError("required times must satisfy 0 < time <= T")
        required.append(event_time)

    grid = base_grid.tolist()
    for event_time in required:
        matching_index = next(
            (
                index
                for index, grid_time in enumerate(grid)
                if math.isclose(grid_time, event_time, rel_tol=0.0, abs_tol=1e-12)
            ),
            None,
        )
        if matching_index is None:
            grid.append(event_time)
        else:
            grid[matching_index] = event_time
    normalized = np.asarray(sorted(grid), dtype=np.float64)
    if np.any(np.diff(normalized) <= 0.0):
        raise MarketDataValidationError(
            "simulation time grid must be strictly increasing"
        )
    return normalized


def standard_normal_shocks(seed: int, n_paths: int, n_steps: int) -> np.ndarray:
    """Reproducible standard normal draws, shape ``(n_paths, n_steps)``.

    Valuing several markets with the same draws (common random numbers) makes
    their price differences far less noisy than independent simulations.
    """
    return np.random.RandomState(seed).randn(n_paths, n_steps)


def interval_log_moments(
    market: EquityMarketTermStructure, time_grid_years: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-interval log drift and integrated variance of the piecewise GBM.

    The drift is ``integral(r) - integral(q) - 0.5 * integral(sigma^2)`` over
    each interval; the second array is ``integral(sigma^2)``.
    """
    if not isinstance(market, EquityMarketTermStructure):
        raise MarketDataValidationError("invalid equity market term structure")
    times = np.asarray(time_grid_years, dtype=np.float64)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.all(np.isfinite(times))
        or not math.isclose(float(times[0]), 0.0, abs_tol=1e-12)
        or np.any(np.diff(times) <= 0.0)
    ):
        raise MarketDataValidationError(
            "time_grid_years must be finite, strictly increasing and start at zero"
        )
    if float(times[-1]) > market.max_time_years + 1e-12:
        raise MarketDataValidationError(
            "term structure does not cover the product maturity"
        )

    intervals = list(zip(times[:-1], times[1:]))
    integrated_rates = np.array(
        [market.integrated_risk_free_rate(start, end) for start, end in intervals]
    )
    integrated_dividends = np.array(
        [market.integrated_dividend_yield(start, end) for start, end in intervals]
    )
    integrated_variances = np.array(
        [market.integrated_variance(start, end) for start, end in intervals]
    )
    drift = integrated_rates - integrated_dividends - 0.5 * integrated_variances
    return drift, integrated_variances


def simulate_piecewise_gbm_paths(
    market: EquityMarketTermStructure,
    time_grid_years: np.ndarray,
    shocks: np.ndarray,
) -> np.ndarray:
    """Simulate GBM using exactly integrated piecewise carry and variance.

    Returns levels of shape ``(n_paths, len(time_grid_years))``; ``shocks``
    supplies one standard normal draw per path and grid interval.
    """
    drift, integrated_variances = interval_log_moments(market, time_grid_years)
    times = np.asarray(time_grid_years, dtype=np.float64)
    draws = np.asarray(shocks, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] < 1 or draws.shape[1] != len(times) - 1:
        raise MarketDataValidationError(
            "shocks must have shape (n_paths, len(time_grid_years) - 1)"
        )
    if not np.all(np.isfinite(draws)):
        raise MarketDataValidationError("shocks must contain only finite values")

    increments = drift + np.sqrt(integrated_variances) * draws

    log_paths = np.zeros((draws.shape[0], len(times)), dtype=np.float64)
    log_paths[:, 0] = np.log(market.spot)
    log_paths[:, 1:] = np.log(market.spot) + np.cumsum(increments, axis=1)
    return np.exp(log_paths)
