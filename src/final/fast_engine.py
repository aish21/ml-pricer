"""Streaming Monte Carlo for the Phoenix contract, without a path matrix.

The engine prices the same model and payoff as the reference engine, but steps
a batch through time and settles each observation as it is reached, so memory
grows with the number of paths and not with the number of time steps. The
adaptive pricer runs growing batches until a target 95% half-width, a deadline
or a path cap stops it.
"""

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .market import EquityMarketTermStructure
from .phoenix_contract import PhoenixSingleV3Contract
from .reference_pricer import DEFAULT_REFERENCE_STEPS, phoenix_time_grid
from .simulation import interval_log_moments
from .time_grid import locate_event_indices

FAST_ENGINE_VERSION = "phoenix-fast-mc-v1"
FIRST_BATCH_PATHS = 4096
MAX_BATCH_PATHS = 262_144
MAX_FAST_PATHS = 2_000_000
# The target may stop a run only once this many batches have run, so a lucky
# small first sample cannot end it with too narrow an interval.
MIN_TARGET_BATCHES = 2
CONFIDENCE_Z = 1.96


class PricingCancelledError(Exception):
    """The caller no longer wants this price."""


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


def _batch_samples(
    plan: PhoenixPathPlan,
    rng: np.random.Generator,
    n_paths: int,
    antithetic: bool,
    cancelled: Callable[[], bool] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent samples of discounted payoff and control for one batch.

    With antithetics the batch's second half replays the first half's draws
    negated, and each sample is the mean of a pair. The kernel asks for draws
    once per time step, so checking ``cancelled`` there stops a batch midway.
    """

    def draw(size: int) -> np.ndarray:
        if cancelled is not None and cancelled():
            raise PricingCancelledError
        return rng.standard_normal(size)

    if not antithetic:
        return simulate_payoffs(plan, lambda _: draw(n_paths), n_paths)

    half = n_paths // 2

    def mirrored_normals(_: int) -> np.ndarray:
        draws = draw(half)
        return np.concatenate([draws, -draws])

    payoffs, controls = simulate_payoffs(plan, mirrored_normals, n_paths)
    return (
        (payoffs[:half] + payoffs[half:]) / 2,
        (controls[:half] + controls[half:]) / 2,
    )


def _control_coefficient(payoffs: np.ndarray, controls: np.ndarray) -> float:
    """``cov(Y, C) / var(C)``, or 0 when the control does not vary."""
    # Test constancy exactly: centring on a rounded mean leaves noise that a
    # variance check would divide by.
    if np.ptp(controls) == 0.0:
        return 0.0
    centred_controls = controls - controls.mean()
    return float(centred_controls @ (payoffs - payoffs.mean())) / float(
        centred_controls @ centred_controls
    )


def price_phoenix_fast(
    contract: PhoenixSingleV3Contract,
    market: EquityMarketTermStructure,
    *,
    seed: int,
    half_width: float | None,
    deadline_ms: float | None,
    max_paths: int = MAX_FAST_PATHS,
    antithetic: bool = True,
    control_variate: bool = True,
    min_target_batches: int = MIN_TARGET_BATCHES,
    clock: Callable[[], float] = time.perf_counter,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Price until the 95% half-width meets ``half_width``, or time or paths run out.

    Batches start at ``FIRST_BATCH_PATHS`` and double up to ``MAX_BATCH_PATHS``.
    After each batch the run stops on the target (from ``min_target_batches``
    on) or on ``max_paths``; before the next one it stops if that batch is
    predicted to overrun ``deadline_ms``. The first batch always runs.
    ``half_width=None`` never stops on target and ``deadline_ms=None`` sets no
    deadline. ``cancelled`` is called at every time step; once it returns true
    the run raises ``PricingCancelledError``.
    """
    if max_paths < 4 or max_paths % 2:
        raise ValueError("max_paths must be an even number of at least 4")
    started = clock()
    plan = build_path_plan(contract, market)
    rng = np.random.Generator(np.random.PCG64(seed))

    beta = None
    count, mean, m2 = 0, 0.0, 0.0
    paths_run, batches = 0, 0
    batch_paths = min(FIRST_BATCH_PATHS, max_paths)
    while True:
        payoffs, controls = _batch_samples(
            plan, rng, batch_paths, antithetic, cancelled
        )
        if control_variate:
            if beta is None:
                beta = _control_coefficient(payoffs, controls)
            samples = payoffs - beta * (controls - plan.control_expectation)
        else:
            samples = payoffs
        paths_run += batch_paths
        batches += 1

        # Chan et al.'s parallel update of the running mean and squared deviations.
        batch_count = samples.size
        batch_mean = float(samples.mean())
        batch_m2 = float(np.sum((samples - batch_mean) ** 2))
        total = count + batch_count
        delta = batch_mean - mean
        mean += delta * batch_count / total
        m2 += batch_m2 + delta * delta * count * batch_count / total
        count = total

        standard_error = float(np.sqrt(m2 / (count - 1) / count))
        achieved_half_width = CONFIDENCE_Z * standard_error
        if (
            half_width is not None
            and batches >= min_target_batches
            and achieved_half_width <= half_width
        ):
            stopped_by = "target"
            break
        if paths_run >= max_paths:
            stopped_by = "path_cap"
            break
        batch_paths = min(2 * batch_paths, MAX_BATCH_PATHS, max_paths - paths_run)
        if deadline_ms is not None:
            elapsed_ms = (clock() - started) * 1000.0
            predicted_ms = elapsed_ms + batch_paths * elapsed_ms / paths_run
            if predicted_ms > deadline_ms:
                stopped_by = "deadline"
                break

    return {
        "price": mean,
        "standard_error": standard_error,
        "confidence_interval": [
            mean - achieved_half_width,
            mean + achieved_half_width,
        ],
        "achieved_half_width": achieved_half_width,
        "target_half_width": half_width,
        "target_met": stopped_by == "target",
        "stopped_by": stopped_by,
        "n_paths": paths_run,
        "batches": batches,
        "deadline_ms": deadline_ms,
        "elapsed_ms": (clock() - started) * 1000.0,
        "seed": seed,
        "n_steps": len(plan.time_grid) - 1,
        "engine_version": FAST_ENGINE_VERSION,
        "control_variate_beta": beta,
    }
