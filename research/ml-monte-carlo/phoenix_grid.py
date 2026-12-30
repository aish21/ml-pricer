"""Exact prices and ideal hedges for the one-asset Phoenix, without simulation.

Backward induction over the engine's own monitoring dates. The state is the log
price, whether the note has knocked in, and the number of missed coupons.
Values are discounted to time zero throughout. ``X`` is the discounted asset
with dividends reinvested, which is a martingale.
"""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from src.final.fast_engine import PhoenixPathPlan

TAIL_STDS = 7.5
PANEL_STDS = 2.0
PANEL_NODES = 8
TABLE_STEP = 0.001


@dataclass(frozen=True)
class HedgeTable:
    """The hedge on each date, for (knocked in, missed coupons, log price)."""

    steps: tuple[int, ...]
    low: float
    values: np.ndarray  # (date, 2 * coupon states, log price)


@dataclass(frozen=True)
class GridHedge:
    """The table as a hedge for the worst-of simulator, which works in performance."""

    note: object
    table: HedgeTable
    fitted: bool = True

    @property
    def steps(self):
        return self.table.steps

    def observe(self, x, worst, knocked_in, missed):
        states, points = self.table.values.shape[1:]
        log_price = x[0] + np.log(self.note.contract.reference_level)
        cell = (
            ((log_price - self.table.low) / TABLE_STEP)
            .astype(np.int64)
            .clip(0, points - 1)
        )
        missed = np.minimum(missed, states // 2 - 1)
        return np.stack(
            [cell + points * (missed + states // 2 * knocked_in), log_price]
        )

    def money(self, trade, state):
        units = self.table.values[trade].ravel().take(state[0].astype(np.int64))
        carry = self.note.rate - self.note.dividends[0]
        return (units * np.exp(state[1] - carry * self.note.times[self.steps[trade]]))[
            None
        ]


class PhoenixGrid:
    """Gauss-Legendre panels in log price, broken at every barrier."""

    def __init__(self, plan: PhoenixPathPlan, panel_stds: float = PANEL_STDS) -> None:
        self.plan = plan
        self.n_steps = len(plan.drift)
        self.log_spot = float(np.log(plan.spot))
        self.log_knock_in = float(np.log(plan.knock_in_barrier))
        self.observation_at = {s: i for i, s in enumerate(plan.observation_steps)}
        self.coupon_states = (
            plan.unpaid_coupon_count + len(plan.observation_steps) + 1
            if plan.memory_coupon
            else 1
        )
        # log of X / S at each step.
        self.log_scale = -np.concatenate(
            [[0.0], np.cumsum(plan.drift + plan.std**2 / 2)]
        )

        reach = TAIL_STDS * float(np.sqrt(np.sum(plan.std**2)))
        reach += float(np.max(np.abs(np.cumsum(plan.drift))))
        self.low, self.high = self.log_spot - reach, self.log_spot + reach
        levels = [
            plan.knock_in_barrier,
            plan.coupon_barrier,
            plan.reference_level,
            *plan.autocall_barriers,
        ]
        inside = [x for x in np.log(levels) if self.low < x < self.high]
        breaks = np.unique([self.low, *inside, self.high])
        width = panel_stds * float(plan.std.min())
        edges = np.concatenate(
            [
                np.linspace(a, b, int(np.ceil((b - a) / width)) + 1)[:-1]
                for a, b in zip(breaks[:-1], breaks[1:])
            ]
            + [[self.high]]
        )
        nodes, weights = np.polynomial.legendre.leggauss(PANEL_NODES)
        half = np.diff(edges)[:, None] / 2
        self.x = ((edges[:-1, None] + edges[1:, None]) / 2 + half * nodes).ravel()
        self.weights = (half * weights).ravel()
        self.level = np.exp(self.x)
        self.alive = self.x > self.log_knock_in
        # The engine's knock-in test includes today's level.
        self.knocked_in = (
            plan.prior_knock_in_breached or plan.spot <= plan.knock_in_barrier
        )
        self._kernels: dict[tuple[float, float], np.ndarray] = {}

    def _step_key(self, step: int) -> tuple[float, float]:
        # Equal grid intervals differ by rounding only.
        return round(self.plan.drift[step], 14), round(self.plan.std[step], 14)

    def transition(self, points: np.ndarray, drift: float, std: float) -> np.ndarray:
        """Probability of moving from each point to each node's share of the grid."""
        z = (self.x - points[:, None] - drift) / std
        return np.exp(-z * z / 2) * self.weights / (std * np.sqrt(2 * np.pi))

    def _kernel(self, key: tuple[float, float]) -> np.ndarray:
        if key not in self._kernels:
            self._kernels[key] = self.transition(self.x, *key)
        return self._kernels[key]

    def _settle(self, value: np.ndarray, step: int) -> np.ndarray:
        """Value on arriving at ``step``, given the value just after settlement."""
        number = self.observation_at.get(step)
        if number is None:
            return value
        plan = self.plan
        discount = plan.observation_discounts[number]
        due = self.level >= plan.coupon_barrier
        called = self.level >= plan.autocall_barriers[number]
        settled = np.empty_like(value)
        for missed in range(self.coupon_states):
            if_missed = min(missed + 1, self.coupon_states - 1)
            coupon = plan.coupon_rate * discount * (missed + 1)
            settled[:, missed] = np.where(
                called,
                discount + coupon,
                np.where(due, coupon + value[:, 0], value[:, if_missed]),
            )
        return settled

    def _monitor(self, value: np.ndarray) -> np.ndarray:
        """Arrival value once the knock-in test has been applied."""
        monitored = value.copy()
        monitored[0] = np.where(self.alive, value[0], value[1])
        return monitored

    def _maturity(self) -> np.ndarray:
        plan = self.plan
        value = np.full(
            (2, self.coupon_states, self.x.size), plan.maturity_discount, dtype=float
        )
        value[1] *= np.minimum(self.level / plan.reference_level, 1.0)
        return value

    def solve(
        self, hedge_steps: tuple[int, ...], table: bool = False
    ) -> tuple[float, HedgeTable | None, list[np.ndarray]]:
        """The price, the ideal hedge table, and arrival values on each later date.

        ``hedge_steps`` starts at 0 and must include every observation date
        before maturity.
        """
        stops = [*hedge_steps, self.n_steps]
        if hedge_steps[0] != 0 or not set(self.plan.observation_steps) <= set(stops):
            raise ValueError("hedge dates must include 0 and every observation date")
        points = np.arange(self.low, self.high, TABLE_STEP) + TABLE_STEP / 2
        point_kernels: dict[tuple[float, float], np.ndarray] = {}
        rows, arrivals = [], []
        value = self._maturity()
        for start, end in zip(stops[-2::-1], stops[:0:-1]):
            arrival = self._settle(value, end)
            arrivals.append(arrival)
            traded = arrival * np.exp(self.x + self.log_scale[end])
            both = np.concatenate([arrival, traded], axis=1)
            for step in range(end - 1, start, -1):
                both = self._monitor(both) @ self._kernel(self._step_key(step)).T
            both = self._monitor(both)
            if table:
                key = self._step_key(start)
                if key not in point_kernels:
                    point_kernels[key] = self.transition(points, *key)
                mean, cross = np.split(both @ point_kernels[key].T, 2, axis=1)
                x_now = np.exp(points + self.log_scale[start])
                variance = np.expm1(np.sum(self.plan.std[start:end] ** 2))
                rows.append((cross / x_now - mean) / (x_now * variance))
            last = both
            value = (both @ self._kernel(self._step_key(start)).T)[
                :, : self.coupon_states
            ]

        first = self.transition(np.array([self.log_spot]), *self._step_key(0))[0]
        price = float(last[int(self.knocked_in), self.plan.unpaid_coupon_count] @ first)
        hedge = None
        if table:
            values = np.array(rows[::-1]).reshape(len(rows), -1, points.size)
            hedge = HedgeTable(tuple(hedge_steps), self.low, values)
        return price, hedge, arrivals[::-1]

    def value_function_variance(
        self, hedge_steps: tuple[int, ...], arrivals: list[np.ndarray]
    ) -> float:
        """Variance left by a value function that sees prices on these dates only.

        Between two dates it cannot tell whether the path knocked in. If the
        chance it survived, given both ends, is ``p``, that leaves
        ``p (1 - p) (value alive - value knocked in)^2``.
        """
        if self.knocked_in:
            return 0.0
        stops = [*hedge_steps, self.n_steps]
        alive = self.alive
        mass, points = np.ones(1), np.array([self.log_spot])
        variance = 0.0
        for start, end, arrival in zip(stops[:-1], stops[1:], arrivals):
            keys = [self._step_key(step) for step in range(start, end)]
            survive = self.transition(points, *keys[0])[:, alive]
            for key, run in groupby(range(start + 1, end), key=self._step_key):
                killed = self._kernel(key)[np.ix_(alive, alive)]
                survive = survive @ np.linalg.matrix_power(killed, len(list(run)))
            reach = self.transition(
                points,
                float(np.sum(self.plan.drift[start:end])),
                float(np.sqrt(np.sum(self.plan.std[start:end] ** 2))),
            )[:, alive]
            chance = np.divide(
                survive, reach, out=np.zeros_like(reach), where=reach > 0
            )
            chance = np.clip(chance, 0.0, 1.0)
            gap = (arrival[0, 0] - arrival[1, 0])[alive]
            variance += float(mass @ (reach * chance * (1 - chance)) @ gap**2)

            mass = mass @ survive
            number = self.observation_at.get(end)
            if number is not None:
                mass = mass * (self.level[alive] < self.plan.autocall_barriers[number])
            points = self.x[alive]
        return variance


def hedge_schedule(plan: PhoenixPathPlan, parts: int | None) -> tuple[int, ...]:
    """Dates that split each observation period into ``parts``; None is every step."""
    if parts is None:
        return tuple(range(len(plan.drift)))
    stops = [0, *plan.observation_steps]
    dates = {
        int(round(step))
        for start, end in zip(stops[:-1], stops[1:])
        for step in np.linspace(start, end, parts + 1)
    }
    return tuple(sorted(dates - {len(plan.drift)}))
