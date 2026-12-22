"""Monte Carlo reference pricing for the Phoenix contract."""

import time
from typing import Any

import numpy as np

from .market import EquityMarketTermStructure
from .payoffs import discounted_payoffs, phoenix_cashflow_ledger
from .phoenix_contract import PhoenixSingleV3Contract
from .simulation import (
    build_simulation_time_grid,
    simulate_piecewise_gbm_paths,
    standard_normal_shocks,
)

DEFAULT_REFERENCE_SEED = 42
# Daily monitoring for a one-year note; contractual dates are added to the grid.
DEFAULT_REFERENCE_STEPS = 252


def phoenix_time_grid(
    contract: PhoenixSingleV3Contract, n_steps: int = DEFAULT_REFERENCE_STEPS
) -> np.ndarray:
    """An even monitoring grid with every observation date inserted exactly."""
    return build_simulation_time_grid(
        contract.maturity_years, n_steps, contract.observation_times_years
    )


def phoenix_ledger(
    contract: PhoenixSingleV3Contract,
    market: EquityMarketTermStructure,
    time_grid: np.ndarray,
    shocks: np.ndarray,
) -> dict[str, np.ndarray]:
    """Simulate paths from ``shocks`` and return their cashflow ledger.

    Passing the same shocks for two markets values both on common random
    numbers, which is what scenario P&L, Greeks and diagnostics rely on.
    """
    paths = simulate_piecewise_gbm_paths(market, time_grid, shocks)
    return phoenix_cashflow_ledger(paths, time_grid, contract, market.discount_factor)


def price_phoenix_reference(
    contract: PhoenixSingleV3Contract,
    market: EquityMarketTermStructure,
    n_paths: int,
    seed: int = DEFAULT_REFERENCE_SEED,
    n_steps: int = DEFAULT_REFERENCE_STEPS,
) -> dict[str, Any]:
    """Price one contract with seeded Monte Carlo and report its uncertainty."""
    started = time.perf_counter()
    time_grid = phoenix_time_grid(contract, n_steps)
    effective_steps = len(time_grid) - 1
    shocks = standard_normal_shocks(seed, n_paths, effective_steps)
    values = discounted_payoffs(phoenix_ledger(contract, market, time_grid, shocks))
    elapsed = time.perf_counter() - started

    price = float(np.mean(values))
    payoff_std = float(np.std(values, ddof=1)) if n_paths > 1 else 0.0
    standard_error = payoff_std / float(np.sqrt(n_paths))
    half_width = 1.96 * standard_error
    return {
        "price": price,
        "payoff_std": payoff_std,
        "standard_error": standard_error,
        "confidence_level": 0.95,
        "confidence_interval": [price - half_width, price + half_width],
        "n_paths": n_paths,
        "n_steps": effective_steps,
        "seed": seed,
        "term_structure_id": market.term_structure_id,
        "contract_id": contract.contract_id,
        "base_monitoring_steps": n_steps,
        "contract_event_times_inserted": effective_steps - n_steps,
        "time_s": elapsed,
    }
