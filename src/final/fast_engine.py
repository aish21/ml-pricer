"""Streaming Monte Carlo for the Phoenix contract, without a path matrix.

The engine prices the same model and payoff as the reference engine, but steps
a batch through time and settles each observation as it is reached, so memory
grows with the number of paths and not with the number of time steps.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .market import EquityMarketTermStructure
from .phoenix_contract import PhoenixSingleV3Contract
from .reference_pricer import DEFAULT_REFERENCE_STEPS, phoenix_time_grid
from .simulation import interval_log_moments
from .time_grid import locate_event_indices


@dataclass(frozen=True, eq=False)
class PhoenixPathPlan:
    """Everything the streaming kernel needs, computed once per request."""

    time_grid: np.ndarray
    spot: float
    drift: np.ndarray
    std: np.ndarray
    observation_steps: tuple[int, ...]
    observation_discounts: np.ndarray
    autocall_barriers: np.ndarray
    coupon_barrier: float
    coupon_rate: float
    knock_in_barrier: float
    reference_level: float
    memory_coupon: bool
    unpaid_coupon_count: int
    prior_knock_in_breached: bool
    maturity_discount: float
    control_expectation: float


def build_path_plan(
    contract: PhoenixSingleV3Contract,
    market: EquityMarketTermStructure,
    n_steps: int = DEFAULT_REFERENCE_STEPS,
) -> PhoenixPathPlan:
    """Precompute the grid, step moments, observation dates and barriers."""
    time_grid = phoenix_time_grid(contract, n_steps)
    drift, variances = interval_log_moments(market, time_grid)
    observations = np.asarray(contract.observation_times_years, dtype=np.float64)
    reference_level = float(contract.reference_level)
    maturity = float(time_grid[-1])
    return PhoenixPathPlan(
        time_grid=time_grid,
        spot=float(market.spot),
        drift=drift,
        std=np.sqrt(variances),
        observation_steps=tuple(
            locate_event_indices(time_grid, observations, label="observation")
        ),
        observation_discounts=np.array(
            [market.discount_factor(float(time)) for time in observations]
        ),
        autocall_barriers=reference_level
        * np.asarray(contract.autocall_barrier_fracs, dtype=np.float64),
        coupon_barrier=reference_level * float(contract.coupon_barrier_frac),
        coupon_rate=float(contract.coupon_rate),
        knock_in_barrier=reference_level * float(contract.knock_in_frac),
        reference_level=reference_level,
        memory_coupon=bool(contract.memory_coupon),
        unpaid_coupon_count=int(contract.unpaid_coupon_count),
        prior_knock_in_breached=bool(contract.prior_knock_in_breached),
        maturity_discount=float(market.discount_factor(maturity)),
        control_expectation=float(
            market.spot * np.exp(-market.integrated_dividend_yield(0.0, maturity))
        ),
    )


def simulate_payoffs(
    plan: PhoenixPathPlan,
    normals: Callable[[int], np.ndarray],
    n_paths: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Discounted payoff and discounted terminal level for each path.

    ``normals(k)`` returns the ``(n_paths,)`` standard normal draws for grid
    interval ``k``. Only per-path vectors are kept, never a path matrix. The
    settlement rules and their order match ``phoenix_cashflow_ledger``.
    """
    observation_at_step = {
        step: number for number, step in enumerate(plan.observation_steps)
    }
    log_move = np.zeros(n_paths, dtype=np.float64)
    log_spot = np.log(plan.spot)
    level = np.full(n_paths, plan.spot, dtype=np.float64)
    # The ledger's knock-in test includes the t=0 column.
    running_min = level.copy()

    coupon_pv = np.zeros(n_paths, dtype=np.float64)
    autocall_pv = np.zeros(n_paths, dtype=np.float64)
    active = np.ones(n_paths, dtype=bool)
    memory_balance = np.full(n_paths, plan.unpaid_coupon_count, dtype=np.int64)

    for step in range(len(plan.drift)):
        log_move += plan.drift[step] + plan.std[step] * normals(step)
        level = np.exp(log_spot + log_move)
        np.minimum(running_min, level, out=running_min)

        number = observation_at_step.get(step + 1)
        if number is None:
            continue
        discount = plan.observation_discounts[number]
        coupon_due = active & (level >= plan.coupon_barrier)
        if plan.memory_coupon:
            amount = plan.coupon_rate * (memory_balance + 1)
            coupon_pv[coupon_due] += amount[coupon_due] * discount
            memory_balance[coupon_due] = 0
            memory_balance[active & ~coupon_due] += 1
        else:
            coupon_pv[coupon_due] += plan.coupon_rate * discount
        called = active & (level >= plan.autocall_barriers[number])
        autocall_pv[called] = discount
        active[called] = False

    final_level = level
    if plan.prior_knock_in_breached:
        knocked_in = np.ones(n_paths, dtype=bool)
    else:
        knocked_in = running_min <= plan.knock_in_barrier
    capital_loss = active & knocked_in & (final_level < plan.reference_level)
    protected = active & ~capital_loss
    maturity_protected = np.where(protected, plan.maturity_discount, 0.0)
    maturity_downside = np.where(
        capital_loss,
        (final_level / plan.reference_level) * plan.maturity_discount,
        0.0,
    )
    payoffs = coupon_pv + autocall_pv + maturity_protected + maturity_downside
    return payoffs, plan.maturity_discount * final_level
