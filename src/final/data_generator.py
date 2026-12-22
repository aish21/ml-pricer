"""Monte Carlo path simulation, its random shocks and contractual time grids."""

import math
from typing import Optional

import numpy as np

from .market import EquityMarketTermStructure, MarketDataValidationError


def simulate_gbm_paths(
    s0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Optional[int] = None,
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """Simulate log-GBM paths with a continuous flat dividend yield."""
    if seed is not None:
        rng = np.random.RandomState(seed)
        Z = rng.randn(n_paths, n_steps)
    else:
        Z = np.random.randn(n_paths, n_steps)

    dt = T / n_steps
    drift = (r - dividend_yield - 0.5 * sigma**2) * dt
    diffusion = sigma * math.sqrt(dt)
    increments = drift + diffusion * Z

    log_paths = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    log_paths[:, 0] = np.log(s0)
    log_paths[:, 1:] = np.log(s0) + np.cumsum(increments, axis=1)
    paths = np.exp(log_paths)
    return paths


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


def simulate_piecewise_gbm_paths(
    market: EquityMarketTermStructure,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Optional[int] = None,
    standard_normal_shocks: Optional[np.ndarray] = None,
    time_grid_years: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Simulate GBM using exactly integrated piecewise carry and variance."""
    if not isinstance(market, EquityMarketTermStructure):
        raise MarketDataValidationError("invalid equity market term structure")
    if isinstance(T, bool):
        raise MarketDataValidationError("T must be numeric")
    try:
        maturity = float(T)
    except (TypeError, ValueError) as exc:
        raise MarketDataValidationError("T must be numeric") from exc
    if not math.isfinite(maturity) or maturity <= 0:
        raise MarketDataValidationError("T must be finite and > 0")
    if maturity > market.max_time_years + 1e-12:
        raise MarketDataValidationError(
            "term structure does not cover the product maturity"
        )
    if not isinstance(n_steps, int) or isinstance(n_steps, bool) or n_steps < 1:
        raise MarketDataValidationError("n_steps must be a positive integer")
    if not isinstance(n_paths, int) or isinstance(n_paths, bool) or n_paths < 1:
        raise MarketDataValidationError("n_paths must be a positive integer")

    if time_grid_years is None:
        times = np.linspace(0.0, maturity, n_steps + 1)
    else:
        times = np.asarray(time_grid_years, dtype=np.float64)
        if (
            times.ndim != 1
            or len(times) != n_steps + 1
            or not np.all(np.isfinite(times))
            or not math.isclose(float(times[0]), 0.0, abs_tol=1e-12)
            or not math.isclose(float(times[-1]), maturity, abs_tol=1e-12)
            or np.any(np.diff(times) <= 0.0)
        ):
            raise MarketDataValidationError(
                "time_grid_years must be finite, strictly increasing, start "
                "at zero, end at T, and contain n_steps + 1 entries"
            )

    if standard_normal_shocks is not None:
        shocks = np.asarray(standard_normal_shocks, dtype=np.float64)
        if shocks.shape != (n_paths, n_steps):
            raise MarketDataValidationError(
                "standard_normal_shocks must have shape (n_paths, n_steps)"
            )
        if not np.all(np.isfinite(shocks)):
            raise MarketDataValidationError(
                "standard_normal_shocks must contain only finite values"
            )
    elif seed is not None:
        rng = np.random.RandomState(seed)
        shocks = rng.randn(n_paths, n_steps)
    else:
        shocks = np.random.randn(n_paths, n_steps)

    integrated_rates = np.array(
        [
            market.integrated_risk_free_rate(start, end)
            for start, end in zip(times[:-1], times[1:])
        ]
    )
    integrated_dividends = np.array(
        [
            market.integrated_dividend_yield(start, end)
            for start, end in zip(times[:-1], times[1:])
        ]
    )
    integrated_variances = np.array(
        [
            market.integrated_variance(start, end)
            for start, end in zip(times[:-1], times[1:])
        ]
    )
    drift = integrated_rates - integrated_dividends - 0.5 * integrated_variances
    increments = drift + np.sqrt(integrated_variances) * shocks

    log_paths = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    log_paths[:, 0] = np.log(market.spot)
    log_paths[:, 1:] = np.log(market.spot) + np.cumsum(increments, axis=1)
    return np.exp(log_paths)


def standard_normal_shocks(
    *,
    method: str,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> np.ndarray:
    """Generate reproducible standard normal shocks, shape ``(n_paths, n_steps)``.

    ``antithetic`` pairs each pseudo-random draw with its negation.  ``sobol``
    is one scrambled Sobol sequence, so ``n_paths`` must be a power of two.
    """
    if method == "antithetic":
        rng = np.random.RandomState(seed)
        half = rng.standard_normal((n_paths // 2, n_steps))
        return np.vstack([half, -half])

    from scipy.stats import norm, qmc

    sampler = qmc.Sobol(d=n_steps, scramble=True, seed=seed)
    uniforms = sampler.random_base2(m=int(math.log2(n_paths)))
    epsilon = np.finfo(np.float64).eps
    return norm.ppf(np.clip(uniforms, epsilon, 1.0 - epsilon))
