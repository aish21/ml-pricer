"""The learned hedge: one network, trained once, for any note in its range.

A generator reads the note's terms once and writes the weights of a small
network. The small network then runs on every path, on about 96 dates, and says
how much of each stock to hold. The trading gain has mean zero whatever the
network says, so subtracting it from the payoff removes noise and adds no bias.

This is the network that passed the sealed audit in ``research/ml-monte-carlo``,
rewritten for pricing only. A test holds the two to the same numbers.
"""

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .note import WorstOfNote

NETWORK_FILE = Path(__file__).with_name("hedge_network.npz")
NETWORK_SHA256 = "c58f8c41eaf928c8a4f660fad2a2c673bb413a035c9eaa5d5e0d0a436c212f48"

HEDGE_DATES = 96
# How far above the worst stock another one still matters, in log price.
REACHES = (0.03, 0.1, 0.3)
PRICE_SCALE = 0.2
# The small network has two hidden layers of 8 units. Its inputs are each stock's
# ramps, then the worst log price, knocked in, missed coupons and an offset. Its
# outputs are a holding and a square for each reach.
OTHER_INPUTS = 4
FIRST_UNITS = 8
SHARED_SHAPES = (
    (FIRST_UNITS, OTHER_INPUTS),
    (8, FIRST_UNITS + 1),
    (2 * len(REACHES), 8 + 1),
)


class HedgeNetworkError(Exception):
    """The network's weights are missing, or are not the audited ones."""


@dataclass(frozen=True)
class Hedge:
    """The small network for one note: a holding in each stock on each hedge date.

    With reach k's ramp falling from 1 for the worst stock to 0 at distance k, the
    basket of reach k moves by ``m_k = sum_i a_ki ramp_k(gap_i) move_i``, where
    ``move`` is a log return less its drift. The gain is the sum over k of
    ``c_k m_k + g_k (m_k^2 - E[m_k^2])``. The network supplies c and g.
    """

    steps: tuple[int, ...]
    layers: tuple[np.ndarray, ...]  # (date, outputs, inputs + 1), offset last
    scales: np.ndarray  # a, as (date, reach, stock)
    deviations: np.ndarray  # of each stock's move to the next date: (date, stock)
    correlation: float

    def observe(self, x, worst, knocked_in, missed) -> np.ndarray:
        """The network's inputs, one row each. Keeps no view of its arguments."""
        n = len(x)
        ramps = len(REACHES) * n
        state = np.empty((ramps + 3, x.shape[1]), dtype=np.float32)
        gap = (x - worst).astype(np.float32)
        for k, reach in enumerate(REACHES):
            ramp = state[k * n : (k + 1) * n]
            np.multiply(gap, np.float32(-1 / reach), out=ramp)
            ramp += 1
            np.maximum(ramp, 0, out=ramp)
        state[ramps] = worst
        state[ramps] /= PRICE_SCALE
        state[ramps + 1] = knocked_in
        state[ramps + 2] = missed
        return state

    def gain(self, trade: int, state: np.ndarray, move: np.ndarray) -> np.ndarray:
        """What each path earns between hedge date ``trade`` and the next one."""
        value = state
        for number, by_date in enumerate(self.layers):
            if number:
                np.maximum(value, 0, out=value)
            matrix = by_date[trade]
            value = matrix[:, :-1] @ value
            value += matrix[:, -1:]

        scales = self.scales[trade]
        ramps = state[: scales.size].reshape(*scales.shape, -1)
        move = move.astype(np.float32)
        deviation = self.deviations[trade][:, None].astype(np.float32)
        total = np.zeros(move.shape[1])
        for k, (scale, ramp) in enumerate(zip(scales, ramps)):
            weight = scale[:, None] * ramp
            basket = np.einsum("in,in->n", weight, move)
            total += value[k] * basket
            weight *= deviation
            mean = (1 - self.correlation) * np.einsum("in,in->n", weight, weight)
            mean += self.correlation * weight.sum(axis=0) ** 2
            total += value[len(REACHES) + k] * (basket**2 - mean)
        return total


@dataclass(frozen=True)
class HedgeNetwork:
    """The generator, and all that has to be stored."""

    weights: dict[str, np.ndarray]

    def hedge_for(self, note: WorstOfNote) -> Hedge:
        """The hedge for one note of two stocks or more. Takes about a millisecond."""
        steps = _hedge_steps(note)
        shared, own = _features(note, steps)
        dates, stocks = len(steps), note.n_stocks

        numbers = self.weights["shared_base"] + self._run("shared", shared)
        layers, start = [], 0
        for rows, columns in SHARED_SHAPES:
            stop = start + rows * columns
            layers.append(numbers[:, start:stop].reshape(dates, rows, columns))
            start = stop

        # Each stock's columns of the first layer, then its scales.
        of_stock = self.weights["own_base"] + self._run("own", own)
        of_stock = of_stock.reshape(dates, stocks, FIRST_UNITS + 1, len(REACHES))
        of_stock = of_stock.transpose(0, 2, 3, 1)  # date, row, reach, stock
        ramps = of_stock[:, :-1].reshape(dates, FIRST_UNITS, len(REACHES) * stocks)
        layers[0] = np.concatenate([ramps, layers[0]], axis=2)

        ends = note.times[[*steps[1:], len(note.dt)]]
        spans = ends - note.times[list(steps)]
        deviations = np.sqrt(spans)[:, None] * note.vols
        # Training measured squares in units of a typical move.
        layers[-1] = layers[-1].copy()
        layers[-1][:, len(REACHES) :] /= deviations.mean(axis=1)[:, None, None]
        return Hedge(
            steps,
            tuple(np.ascontiguousarray(w, dtype=np.float32) for w in layers),
            np.ascontiguousarray(of_stock[:, -1], dtype=np.float32),
            deviations,
            note.correlation,
        )

    def _run(self, name: str, value: np.ndarray) -> np.ndarray:
        for layer in (1, 2):
            value = value @ self.weights[f"{name}_weight_{layer}"]
            value = np.maximum(value + self.weights[f"{name}_offset_{layer}"], 0)
        return value @ self.weights[f"{name}_weight_3"]


def load_hedge_network(path: Path = NETWORK_FILE) -> HedgeNetwork:
    """Read the weights, and refuse any file but the audited one."""
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise HedgeNetworkError("the hedge network could not be read") from exc
    if hashlib.sha256(content).hexdigest() != NETWORK_SHA256:
        raise HedgeNetworkError("the hedge network is not the audited one")
    with np.load(io.BytesIO(content)) as stored:
        return HedgeNetwork({k: stored[k] for k in stored.files if k != "version"})


def _hedge_steps(note: WorstOfNote) -> tuple[int, ...]:
    """Today, and the dates that split each observation period evenly."""
    parts = round(HEDGE_DATES / note.observations)
    stops = (0, *note.observation_steps)
    dates = {
        int(round(step))
        for start, end in zip(stops[:-1], stops[1:])
        for step in np.linspace(start, end, parts + 1)
    }
    return tuple(sorted(dates - {len(note.dt)}))


def _features(note: WorstOfNote, steps) -> tuple[np.ndarray, np.ndarray]:
    """What the generator reads: (date, term) for the note, and (date, stock, term),
    which adds each stock's own terms. All are scaled to sizes near 1."""
    vols = note.vols
    now = note.times[list(steps)]
    observations = note.times[list(note.observation_steps)]
    left = note.times[-1] - now
    wait = observations[np.searchsorted(observations, now + 1e-9)] - now
    share = wait * note.observations
    terms = [
        note.log_autocall * 10,
        note.log_coupon * 3 + 1,
        note.log_knock_in * 3 + 1.5,
        note.coupon_rate * 50 - 1,
        float(note.memory_coupon),
        note.rate * 40 - 1,
        note.correlation * 3 - 1.5,
        np.log(note.observations / 6),
        np.log(note.n_stocks / 5),
        vols.mean() * 10 - 3,
        vols.max() * 10 - 3,
        vols.min() * 10 - 3,
        note.dividends.mean() * 60 - 1,
    ]
    dates = [left, np.sqrt(left), share, share**2, np.sqrt(share), np.sqrt(wait) * 4]
    shared = np.stack([*(np.full_like(now, t) for t in terms), *dates], axis=1)
    own = np.stack(
        [vols * 10 - 3, vols / vols.mean() * 3 - 3, note.dividends * 60 - 1], axis=1
    )
    by_stock = np.concatenate(
        [
            np.repeat(shared[:, None], note.n_stocks, axis=1),
            np.repeat(own[None], len(now), axis=0),
        ],
        axis=2,
    )
    return shared.astype(np.float32), by_stock.astype(np.float32)
