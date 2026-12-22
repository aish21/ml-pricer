"""Phoenix autocallable cashflows on simulated paths."""

import math
from typing import Callable

import numpy as np

from .phoenix_contract import PhoenixSingleV3Contract
from .time_grid import locate_event_indices

# The four discounted cashflows a Phoenix can pay; together they are its value.
CASHFLOW_COMPONENTS = (
    "coupon_pv",
    "autocall_principal_pv",
    "maturity_protected_pv",
    "maturity_downside_pv",
)


def phoenix_cashflow_ledger(
    paths: np.ndarray,
    path_times_years: np.ndarray,
    contract: PhoenixSingleV3Contract,
    discount_factor: Callable[[float], float],
) -> dict[str, np.ndarray]:
    """Return each path's discounted cashflows and the events behind them.

    At every observation an active note pays its coupon, plus any remembered
    unpaid coupons, if the level is at or above the coupon barrier; it then
    redeems at par if the level is at or above that observation's autocall
    barrier. A note that survives to maturity repays par, unless the knock-in
    was breached (before valuation or on the path) and the final level is
    below the reference, in which case it repays ``final / reference``.
    """
    path_array = np.asarray(paths, dtype=np.float64)
    path_times = np.asarray(path_times_years, dtype=np.float64)
    observations = np.asarray(contract.observation_times_years, dtype=np.float64)
    if path_array.ndim != 2 or path_array.shape[1] < 2:
        raise ValueError("paths must be a two-dimensional path matrix")
    if not np.all(np.isfinite(path_array)) or np.any(path_array <= 0.0):
        raise ValueError("paths must contain finite positive levels")
    if (
        path_times.ndim != 1
        or len(path_times) != path_array.shape[1]
        or not np.all(np.isfinite(path_times))
        or not math.isclose(float(path_times[0]), 0.0, abs_tol=1e-12)
        or np.any(np.diff(path_times) <= 0.0)
    ):
        raise ValueError(
            "path_times_years must align with paths and be strictly increasing"
        )
    if observations[-1] > path_times[-1] + 1e-12:
        raise ValueError("observation times must be covered by the path grid")

    observation_indices = locate_event_indices(
        path_times, observations, label="observation"
    )
    n_paths = path_array.shape[0]
    obs_count = len(observation_indices)
    reference_level = float(contract.reference_level)
    autocall_barrier_schedule = np.asarray(
        contract.autocall_barrier_fracs, dtype=np.float64
    )
    coupon_barrier = reference_level * float(contract.coupon_barrier_frac)
    coupon_rate = float(contract.coupon_rate)
    knock_in_barrier = reference_level * float(contract.knock_in_frac)

    coupon_pv = np.zeros(n_paths, dtype=np.float64)
    autocall_principal_pv = np.zeros(n_paths, dtype=np.float64)
    maturity_protected_pv = np.zeros(n_paths, dtype=np.float64)
    maturity_downside_pv = np.zeros(n_paths, dtype=np.float64)
    autocalled = np.zeros(n_paths, dtype=bool)
    downside_redemption = np.zeros(n_paths, dtype=bool)
    coupon_event = np.zeros((n_paths, obs_count), dtype=np.float64)
    coupon_amount_event = np.zeros((n_paths, obs_count), dtype=np.float64)
    first_autocall_event = np.zeros((n_paths, obs_count), dtype=np.float64)
    survival_after_observation = np.zeros((n_paths, obs_count), dtype=np.float64)
    observation_discounts = np.zeros(obs_count, dtype=np.float64)
    active = np.ones(n_paths, dtype=bool)
    coupon_memory_balance = np.full(
        n_paths, contract.unpaid_coupon_count, dtype=np.int64
    )

    for observation_index, (time_years, path_index) in enumerate(
        zip(observations, observation_indices)
    ):
        observation_discount = float(discount_factor(float(time_years)))
        levels = path_array[:, path_index]
        observation_discounts[observation_index] = observation_discount

        coupon_due = active & (levels >= coupon_barrier)
        if contract.memory_coupon:
            coupon_amount = coupon_rate * (coupon_memory_balance + 1)
            coupon_pv[coupon_due] += coupon_amount[coupon_due] * observation_discount
            coupon_amount_event[coupon_due, observation_index] = coupon_amount[
                coupon_due
            ]
            coupon_memory_balance[coupon_due] = 0
            coupon_missed = active & ~coupon_due
            coupon_memory_balance[coupon_missed] += 1
        else:
            coupon_pv[coupon_due] += coupon_rate * observation_discount
            coupon_amount_event[coupon_due, observation_index] = coupon_rate
        coupon_event[:, observation_index] = coupon_due

        autocall_barrier = (
            reference_level * autocall_barrier_schedule[observation_index]
        )
        called = active & (levels >= autocall_barrier)
        autocall_principal_pv[called] = observation_discount
        autocalled[called] = True
        first_autocall_event[:, observation_index] = called
        active[called] = False
        survival_after_observation[:, observation_index] = active

    protected = np.zeros(n_paths, dtype=bool)
    downside_recovery_ratio = np.zeros(n_paths, dtype=np.float64)
    if np.any(active):
        final_levels = path_array[:, -1]
        knocked_in = np.any(path_array <= knock_in_barrier, axis=1)
        if contract.prior_knock_in_breached:
            knocked_in = np.ones(n_paths, dtype=bool)
        capital_loss = active & knocked_in & (final_levels < reference_level)
        protected = active & ~capital_loss
        maturity_discount = float(discount_factor(float(path_times[-1])))
        maturity_protected_pv[protected] = maturity_discount
        maturity_downside_pv[capital_loss] = (
            final_levels[capital_loss] / reference_level
        ) * maturity_discount
        downside_redemption[capital_loss] = True
        downside_recovery_ratio[capital_loss] = (
            final_levels[capital_loss] / reference_level
        )

    return {
        "coupon_pv": coupon_pv,
        "autocall_principal_pv": autocall_principal_pv,
        "maturity_protected_pv": maturity_protected_pv,
        "maturity_downside_pv": maturity_downside_pv,
        "autocall_probability": autocalled.astype(np.float64),
        "downside_probability": downside_redemption.astype(np.float64),
        "coupon_event": coupon_event,
        "coupon_amount_event": coupon_amount_event,
        "coupon_memory_balance": coupon_memory_balance.astype(np.float64),
        "first_autocall_event": first_autocall_event,
        "survival_after_observation": survival_after_observation,
        "protected_maturity_event": protected.astype(np.float64),
        "downside_maturity_event": downside_redemption.astype(np.float64),
        "downside_recovery_ratio": downside_recovery_ratio,
        "observation_times": observations.copy(),
        "observation_discounts": observation_discounts,
        "autocall_barrier_fracs": autocall_barrier_schedule.copy(),
    }


def discounted_payoffs(ledger: dict[str, np.ndarray]) -> np.ndarray:
    """Each path's present value: the sum of its four discounted cashflows."""
    return (
        ledger["coupon_pv"]
        + ledger["autocall_principal_pv"]
        + ledger["maturity_protected_pv"]
        + ledger["maturity_downside_pv"]
    )
