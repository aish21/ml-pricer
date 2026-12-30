"""The worst-of note and its market.

It follows the one-stock Phoenix's rules, applied to the worst performance among
the stocks. It is a new issue lasting one year. Each stock follows geometric
Brownian motion, and every pair has the same correlation.
"""

from dataclasses import dataclass

import numpy as np

STEPS = 252  # Daily monitoring. Every allowed observation count divides it.
OBSERVATIONS = (2, 4, 6, 12)
MAX_STOCKS = 10

# What the network was trained and audited on, as (lowest, highest).
TRAINED_RANGES = {
    "autocall_barrier": (0.9, 1.1),
    "coupon_barrier": (0.5, 1.0),
    "coupon_rate": (0.005, 0.05),
    "knock_in": (0.4, 0.8),
    "rate": (0.0, 0.06),
    "dividend": (0.0, 0.05),
    "vol": (0.1, 0.8),
    "correlation": (0.0, 0.9),
}


@dataclass(frozen=True, eq=False)
class WorstOfNote:
    """Contract terms, a flat market, and the arrays every simulation needs.

    Levels are fractions of each stock's starting price, and ``coupon_rate`` is
    paid per observation.
    """

    observations: int
    autocall_barrier: float
    coupon_barrier: float
    coupon_rate: float
    knock_in: float
    memory_coupon: bool
    rate: float
    correlation: float
    vols: np.ndarray
    dividends: np.ndarray

    def __post_init__(self) -> None:
        n, rho = self.n_stocks, self.correlation
        times = np.linspace(0.0, 1.0, STEPS + 1)
        steps = tuple(
            STEPS * i // self.observations for i in range(1, self.observations + 1)
        )
        derived = {
            "times": times,
            "dt": np.diff(times),
            "observation_steps": steps,
            "discounts": np.exp(-self.rate * times[list(steps)]),
            "log_drift": self.rate - self.dividends - self.vols**2 / 2,
            "cholesky": np.linalg.cholesky(
                np.full((n, n), rho) + (1 - rho) * np.eye(n)
            ),
            "log_autocall": float(np.log(self.autocall_barrier)),
            "log_coupon": float(np.log(self.coupon_barrier)),
            "log_knock_in": float(np.log(self.knock_in)),
        }
        for name, value in derived.items():
            object.__setattr__(self, name, value)

    @property
    def n_stocks(self) -> int:
        return len(self.vols)
