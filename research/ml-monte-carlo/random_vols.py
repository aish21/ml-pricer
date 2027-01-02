"""The worst-of note when volatility moves by itself: M2. See
stages/m2-random-volatility.md.

    volatility = schedule(day) x F,   log F = swing x Y - swing^2 x var(Y)

Y starts at 0 and is pulled back to it. Its daily shock follows the stock's own move
(the tie), and what is left of it is partly shared by all stocks (the link). F's
average square is 1, before it is kept within limits. F is known when a day starts,
which is all that the hedges of ``markets`` need to gain nothing on average.
"""

from dataclasses import dataclass, fields

import numpy as np
from scipy.optimize import least_squares

import classical
import markets
from markets import RicherNote
from worst_of import RandomSource

FACTORS = (0.25, 4.0)
# The fit that each one uses, the speed of return (a year), and the link.
MARKETS = {
    "matched": ("matched", 2.0, 0.8),
    "real-separate": ("real", 2.0, 0.0),
    "real-together": ("real", 2.0, 0.8),
    "real-fast": ("real-fast", 6.0, 0.8),
}
STRIKES = (0.7, 0.9, 1.0)  # Fitted to options at these, of today's price.
FIT_PATHS, FIT_SEED = 65_536, 1085
SWINGS, TIES = (0.0, 4.0), (-0.98, 0.98)
STREAM = 7  # Random numbers for volatility.


@dataclass(frozen=True, eq=False)
class RandomNote(RicherNote):
    """``skew`` is what a hedge is told. It does not move volatility here."""

    swings: np.ndarray = None  # by stock
    ties: np.ndarray = None  # by stock
    speed: float = 2.0
    link: float = 0.0

    def moving_factor(self, source: RandomSource) -> "RandomFactor":
        return RandomFactor(self, source)


def randomised(note: RicherNote, swings, ties, speed, link) -> RandomNote:
    terms = {field.name: getattr(note, field.name) for field in fields(note)}
    return RandomNote(**terms, swings=swings, ties=ties, speed=speed, link=link)


def daily(speed: float, dt) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What is left of Y after each day, the size of the day's shock, and the variance
    of Y at the day's end."""
    left = np.exp(-speed * dt)
    size = np.sqrt((1 - left**2) / (2 * speed))
    return left, size, (1 - np.exp(-2 * speed * np.cumsum(dt))) / (2 * speed)


class RandomFactor:
    def __init__(self, note: RandomNote, source: RandomSource) -> None:
        # In single precision, which is enough here and takes less time.
        self.source, self.link = source, note.link
        left, size, variance = daily(note.speed, note.dt)
        swings, ties = note.swings[:, None], note.ties[:, None]
        own = np.sqrt(1 - ties**2) * swings
        by_day = {  # (stock, day)
            "tied": ties * swings * size / np.sqrt(note.dt),
            "shared": own * np.sqrt(note.link) * size,
            "apart": own * np.sqrt(1 - note.link) * size,
            "middle": swings**2 * variance,
        }
        self.by_day = {k: v.astype(np.float32) for k, v in by_day.items()}
        self.left = left.astype(np.float32)
        self.log = np.zeros((note.n_assets, source.n_paths), np.float32)  # swing x Y
        self.value = np.ones_like(self.log)

    def after(self, step: int, shock: np.ndarray, x: np.ndarray | None) -> None:
        """``markets.SkewFactor.after``, but the price itself does not matter."""
        log = self.log
        tied, shared, apart, middle = (v[:, step, None] for v in self.by_day.values())
        log *= self.left[step]
        log += tied * shock.astype(np.float32)
        log += apart * self.source.second(*log.shape).astype(np.float32)
        if self.link:
            log += shared * self.source.second(1, log.shape[1]).astype(np.float32)
        np.exp(log - middle, out=self.value)
        np.maximum(self.value, FACTORS[0], out=self.value)
        np.minimum(self.value, FACTORS[1], out=self.value)


class Options:
    """One-year puts on one stock. Given the path of its volatility, the final price
    is lognormal, so only that path is random. Today's price is 1."""

    def __init__(self, shape, speed, rate, dividend, seed, paths=FIT_PATHS) -> None:
        self.shape, self.rate, self.dividend = np.asarray(shape), rate, dividend
        dt = np.full(len(self.shape), 1 / len(self.shape))
        left, size, self.variance = daily(speed, dt)
        draw = classical.mirrored(classical.generator(seed))
        self.shocks = draw(len(dt), paths).astype(np.float32)
        self.states = np.zeros_like(self.shocks)  # Y when each day starts.
        for day in range(len(dt) - 1):
            self.states[day + 1] = left[day] * self.states[day]
            self.states[day + 1] += size[day] * self.shocks[day]
        self.known: dict[float, tuple] = {}

    def sums(self, swing: float) -> tuple[np.ndarray, np.ndarray]:
        """Each path's total variance, and what its volatility's shocks add up to,
        for a level of 1."""
        if swing not in self.known:
            start = np.concatenate([[0], self.variance[:-1]]).astype(np.float32)
            factor = np.exp(swing * self.states - swing**2 * start[:, None])
            vols = np.clip(factor, *FACTORS) * self.shape[:, None].astype(np.float32)
            days = len(self.shape)
            self.known = {
                swing: (
                    np.einsum("dn,dn->n", vols, vols, dtype=float) / days,
                    np.einsum("dn,dn->n", vols, self.shocks, dtype=float)
                    / np.sqrt(days),
                )
            }
        return self.known[swing]

    def puts(self, level, swing, tie, strikes) -> np.ndarray:
        """(strike, pair of paths). Their averages are the prices."""
        variance, moved = self.sums(swing)
        spot = np.exp(tie * level * moved - (tie * level) ** 2 * variance / 2)
        vol = level * np.sqrt((1 - tie**2) * variance)
        values = np.stack(
            [
                markets.put_value(spot, strike, self.rate, self.dividend, vol)
                for strike in strikes
            ]
        )
        control = classical.pair_means(spot - 1)  # Its average is exactly 0.
        values = classical.pair_means(values)
        centred = control - control.mean()
        beta = values @ centred / max(centred @ centred, 1e-300)
        return values - beta[:, None] * control

    def vols(self, level, swing, tie, strikes) -> np.ndarray:
        prices = self.puts(level, swing, tie, strikes).mean(axis=1)
        return np.array(
            [
                markets.implied_volatility(price, strike, self.rate, self.dividend)
                for price, strike in zip(prices, strikes)
            ]
        )


def fitted(shape, wanted, speed, rate, dividend) -> dict:
    """The level, swing and tie whose options at ``STRIKES`` come closest to these
    volatilities. ``miss`` is the largest difference left."""
    options = Options(shape, speed, rate, dividend, FIT_SEED)

    def gaps(guess) -> np.ndarray:
        return options.vols(*guess, STRIKES) - wanted

    found = least_squares(
        gaps,
        (wanted[-1], 1.0, -0.5),
        bounds=([0.02, SWINGS[0], TIES[0]], [3.0, SWINGS[1], TIES[1]]),
        x_scale=(0.1, 1.0, 0.5),
        diff_step=1e-3,
        xtol=1e-6,
        ftol=1e-10,
    )
    level, swing, tie = map(float, found.x)
    miss = float(np.abs(found.fun).max())
    return {"level": level, "swing": swing, "tie": tie, "miss": miss}
