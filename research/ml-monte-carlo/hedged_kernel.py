"""The fast engine's kernel with a hedge traded on a few dates."""

from typing import Callable

import numpy as np

from src.final.fast_engine import PhoenixPathPlan

from phoenix_grid import TABLE_STEP, HedgeTable


def simulate_hedged(
    plan: PhoenixPathPlan,
    normals: Callable[[int], np.ndarray],
    n_paths: int,
    hedge: HedgeTable,
) -> tuple[np.ndarray, np.ndarray]:
    """Discounted payoff and hedge gain for each path. The gain has mean zero.

    The settlement code repeats ``simulate_payoffs``, which does not expose the
    state a hedge needs; a test holds the two equal path by path.
    """
    observation_at_step = {
        step: number for number, step in enumerate(plan.observation_steps)
    }
    hedge_at_step = {step: number for number, step in enumerate(hedge.steps)}
    log_scale = -np.concatenate([[0.0], np.cumsum(plan.drift + plan.std**2 / 2)])
    n_points = hedge.values.shape[2]
    coupon_states = hedge.values.shape[1] // 2

    log_move = np.zeros(n_paths)
    log_spot = np.log(plan.spot)
    level = np.full(n_paths, plan.spot)
    running_min = level.copy()
    coupon_pv = np.zeros(n_paths)
    autocall_pv = np.zeros(n_paths)
    active = np.ones(n_paths, dtype=bool)
    memory_balance = np.full(n_paths, plan.unpaid_coupon_count, dtype=np.int64)
    gain = np.zeros(n_paths)
    units = np.zeros(n_paths)
    traded = np.zeros(n_paths)

    def rebalance(number: int) -> np.ndarray:
        cell = ((log_spot + log_move - hedge.low) / TABLE_STEP).astype(np.int64)
        np.clip(cell, 0, n_points - 1, out=cell)
        if coupon_states > 1:
            cell += memory_balance * n_points
        if plan.prior_knock_in_breached:
            cell += coupon_states * n_points
        else:
            knocked_in = running_min <= plan.knock_in_barrier
            cell += knocked_in * (coupon_states * n_points)
        return hedge.values[number].ravel().take(cell) * active

    for step in range(len(plan.drift) + 1):
        if step:
            log_move += plan.drift[step - 1] + plan.std[step - 1] * normals(step - 1)
            level = np.exp(log_spot + log_move)
            np.minimum(running_min, level, out=running_min)

        number = observation_at_step.get(step)
        if number is not None:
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

        date = hedge_at_step.get(step)
        if date is not None or step == len(plan.drift):
            asset = level * np.exp(log_scale[step])
            gain += units * (asset - traded)
            if date is not None:
                units, traded = rebalance(date), asset

    if plan.prior_knock_in_breached:
        knocked_in = np.ones(n_paths, dtype=bool)
    else:
        knocked_in = running_min <= plan.knock_in_barrier
    capital_loss = active & knocked_in & (level < plan.reference_level)
    principal = np.where(capital_loss, level / plan.reference_level, 1.0)
    payoffs = coupon_pv + autocall_pv + active * principal * plan.maturity_discount
    return payoffs, gain
