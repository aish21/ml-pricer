"""Risk numbers by bumping, and what makes their noise. See stages/g0-greek-noise.md.

A Greek is ``(V_up - V_down) / 2h`` on the same normals. A hedge is worked out again
for each bumped market, so its gain has mean zero in both.
"""

from dataclasses import dataclass, replace
from itertools import chain, product
from typing import Iterable, Iterator

import numpy as np

import classical
from phoenix_grid import GridHedge, PhoenixGrid
from src.final.fast_engine import PhoenixPathPlan
from worst_of import Hedge, RandomSource, Simulation, WorstOfNote, simulate

SIZES = {"delta": 0.01, "vega": 0.01, "correlation": 0.01, "rate": 0.001}
# What can differ between the two markets, in the order of ``split``'s parts.
PARTS = ("smooth", "autocall", "coupon", "knock_in")

Hedges = tuple[Hedge | None, Hedge | None]  # Market moved down, then up.


@dataclass(frozen=True)
class Bump:
    """Delta's move is a share of today's price. The others are absolute."""

    kind: str
    asset: int = 0

    @property
    def size(self) -> float:
        return SIZES[self.kind]

    def applied(self, note: WorstOfNote, side: int) -> WorstOfNote:
        move = side * self.size
        one = np.arange(note.n_assets) == self.asset
        if self.kind == "delta":
            return replace(note, performance=note.performance * (1 + move * one))
        if self.kind == "vega":
            return replace(note, vols=note.vols + move * one)
        if self.kind == "correlation":
            others = 1 - np.eye(note.n_assets)
            return replace(note, correlation=note.correlation + move * others)
        return replace(note, rate=note.rate + move)

    def markets(self, note: WorstOfNote) -> tuple[WorstOfNote, WorstOfNote]:
        return self.applied(note, -1), self.applied(note, 1)


def normals_of(note: WorstOfNote, n_paths: int, seed) -> Iterator[np.ndarray]:
    """Mirrored normals for every step. Keep them in a list to use them again."""
    draw = classical.mirrored(classical.generator(seed))
    return (draw(note.n_assets, n_paths) for _ in note.dt)


class ReplayedSource(RandomSource):
    """Given normals. Remembers the worst performance on every step."""

    def __init__(self, note: WorstOfNote, normals: Iterable[np.ndarray]) -> None:
        steps = iter(normals)
        super().__init__(note, 0, lambda *_: next(steps))
        self.worst: list[np.ndarray] = []

    def knocks_in(self, step: int, worst: np.ndarray) -> np.ndarray:
        self.worst.append(worst)
        return super().knocks_in(step, worst)


class DecidedSource(RandomSource):
    """Given normals, with each kind of decision made by another path's worst."""

    def __init__(self, note, normals, called, coupon, knock_in) -> None:
        steps = iter(normals)
        super().__init__(note, 0, lambda *_: next(steps))
        self.called, self.coupon, self.knock_in = called, coupon, knock_in

    def called_share(self, number: int, worst: np.ndarray) -> np.ndarray:
        step = self.note.observation_steps[number]
        return super().called_share(number, self.called[step])

    def coupon_due(self, number: int, worst: np.ndarray) -> np.ndarray:
        step = self.note.observation_steps[number]
        return super().coupon_due(number, self.coupon[step])

    def knocks_in(self, step: int, worst: np.ndarray) -> np.ndarray:
        return super().knocks_in(step, self.knock_in[step])


def price_paths(note, normals: Iterable[np.ndarray], hedge: Hedge | None):
    normals = iter(normals)
    first = next(normals)
    steps, n_paths = chain([first], normals), first.shape[1]
    source = RandomSource(note, n_paths, lambda *_: next(steps))
    return simulate(note, source, n_paths, hedge)


def hedged_values(run: Simulation) -> np.ndarray:
    return run.payoffs if run.gain is None else run.payoffs - run.gain


def price_samples(note, normals, hedge: Hedge | None):
    """Pair means of the price, and of controls whose mean is zero."""
    run = price_paths(note, normals, hedge)
    return classical.pair_means(hedged_values(run)), classical.pair_means(run.terminal)


def greek_samples(note, bump: Bump, normals: list[np.ndarray], hedges: Hedges):
    """The same for a Greek. Its controls are final prices and their own slopes."""
    down, up = (
        price_paths(market, normals, hedge)
        for market, hedge in zip(bump.markets(note), hedges)
    )
    slope = (hedged_values(up) - hedged_values(down)) / (2 * bump.size)
    return classical.pair_means(slope), slope_controls(bump, down, up)


def slope_controls(bump: Bump, down: Simulation, up: Simulation) -> np.ndarray:
    level = (up.terminal + down.terminal) / 2
    slope = (up.terminal - down.terminal) / (2 * bump.size)
    slope = slope[slope.std(axis=1) > 1e-9]  # Most bumps leave some assets alone.
    return classical.pair_means(np.concatenate([level, slope]))


def coefficients(samples: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Fitted on one block and used on others; fitting on the same one is biased."""
    centred = controls - controls.mean(axis=1, keepdims=True)
    return np.linalg.solve(centred @ centred.T, centred @ samples)


def worst_path(note: WorstOfNote, normals: list[np.ndarray]) -> np.ndarray:
    """The worst performance on every step, shaped (step, path)."""
    source = ReplayedSource(note, normals)
    simulate(note, source, normals[0].shape[1])
    return np.array(source.worst)


def shapley(values: np.ndarray) -> np.ndarray:
    """Each switch's effect, averaged over every order of moving them from 0 to 1.

    ``values`` has one axis of length 2 for each switch, then any others.
    """
    n = len(PARTS)
    # Weight of a switch's effect when s of the others have already moved.
    weights = np.array([1 / 4, 1 / 12, 1 / 12, 1 / 4])
    moved = np.sum(np.indices((2,) * (n - 1)), axis=0)
    effects = [np.diff(values, axis=axis).squeeze(axis) for axis in range(n)]
    return np.stack([np.tensordot(weights[moved], e, n - 1) for e in effects])


def split(note, bump: Bump, normals: list[np.ndarray], hedges: Hedges):
    """Each path's Greek in parts, shaped (part, path): without the hedge and with it.

    Prices come from one market and each kind of decision from either.
    """
    n_paths = normals[0].shape[1]
    markets = bump.markets(note)
    worst = [worst_path(market, normals) for market in markets]
    payoffs = np.empty((2, 2, 2, 2, n_paths))
    gains = np.empty_like(payoffs)
    for switches in product((0, 1), repeat=len(PARTS)):
        prices, *decisions = switches
        market = markets[prices]
        source = DecidedSource(market, normals, *(worst[side] for side in decisions))
        run = simulate(market, source, n_paths, hedges[prices])
        payoffs[switches], gains[switches] = run.payoffs, run.gain
    width = 2 * bump.size
    return shapley(payoffs) / width, shapley(payoffs - gains) / width


def exact_solution(note: WorstOfNote, steps: tuple[int, ...]):
    """The price and the ideal hedge of a one-asset note, from the grid."""
    contract = note.contract
    level = contract.reference_level
    maturity = note.times[-1]
    spot = level * note.performance[0]
    plan = PhoenixPathPlan(
        time_grid=note.times,
        spot=spot,
        drift=note.log_drift[0] * note.dt,
        std=note.vols[0] * np.sqrt(note.dt),
        observation_steps=note.observation_steps,
        observation_discounts=note.discounts,
        autocall_barriers=level * np.exp(note.log_autocall),
        coupon_barrier=level * contract.coupon_barrier_frac,
        coupon_rate=contract.coupon_rate,
        knock_in_barrier=level * contract.knock_in_frac,
        reference_level=level,
        memory_coupon=contract.memory_coupon,
        unpaid_coupon_count=contract.unpaid_coupon_count,
        prior_knock_in_breached=contract.prior_knock_in_breached,
        maturity_discount=float(note.discounts[-1]),
        control_expectation=spot * float(np.exp(-note.dividends[0] * maturity)),
    )
    price, table, _ = PhoenixGrid(plan).solve(steps, table=True)
    return price, GridHedge(note, table)
