"""A small network that takes hedging gains off every delta and vega.
See stages/g2-does-ml-add.md, The design and Amendment 2.

It decides from a path's past only. Its gains are earned on the moves as first drawn,
less their known averages, so they average zero for any weights.

A Greek adds up what a stock has already done to the path, times what the note is still
worth. The first part is known by a hedge date, so it is worked out and not learned.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

import classical
from slopes import density, directions_of
from worst_of import WorstOfNote, log_moves

# What a path has shown by a hedge date. ``low_stock`` made the easiest knock-in since
# the last observation, and ``low_vol`` is how that level depends on its volatility.
STATE = ("common", "gap", "held", "turned", "low_stock", "low_vol")
WEIGHT, ALIVE, PUT_WEIGHT, N_COMMON = 0, 1, 2, 9
TERMS = 4  # Learned sums over all stocks' moves.
SUMS = TERMS + 1  # With the move along the shift, which the smoothing averages out.
PER_GREEK = 2 + SUMS  # A stock's own move, its square, and the sums.
PER_STOCK = TERMS + 2 * PER_GREEK
# What else a stock changes: a path's weight and shift, the same for the path that has
# not knocked in, its easiest knock-in, and the direction of the shift.
CARRIED = 4
CHANGES = CARRIED + 2
PER_PATH = CHANGES * (SUMS + TERMS)
LEVEL, FAR = 0.2, 3.0  # Scale of a log price, and where a level stops mattering.
LARGEST = 20.0  # For what a stock has done to a path.
CHUNK = 1_024  # Paths at a time, so that the work stays in the processor's cache.


def steps_of(note: WorstOfNote, dates: int) -> tuple[int, ...]:
    parts, rest = divmod(dates, len(note.observation_steps))
    if rest:
        raise ValueError("Every observation date must be a hedge date.")
    return classical.split_periods(note, parts)


def shapes(dates: int, units: int) -> dict[str, tuple[int, ...]]:
    """Weights by date. All stocks share them."""
    return {
        "common": (dates, units, N_COMMON),
        "gap": (dates, units),
        "vol": (dates, units),
        "bias": (dates, units),
        "second": (dates, units, units),
        "second_bias": (dates, units),
        "stock": (dates, PER_STOCK, units),
        "stock_bias": (dates, PER_STOCK),
        "path": (dates, PER_PATH, units),
        "path_bias": (dates, PER_PATH),
    }


def blank_parts(dates: int, units: int, rng) -> dict[str, np.ndarray]:
    """All dates alike. Holdings start at zero, but not what they multiply."""
    sizes = {
        "common": np.sqrt(2 / (N_COMMON + 2)),
        "gap": 1.0,
        "vol": 1.0,
        "bias": 1.0,
        "second": np.sqrt(2 / units),
        "second_bias": 0.3,
    }
    parts = {
        name: np.repeat(
            rng.normal(0, 1, shape[1:])[None] * sizes.get(name, 0.0), dates, axis=0
        )
        for name, shape in shapes(dates, units).items()
    }
    parts["stock"][:, :TERMS] = rng.normal(0, units**-0.5, (TERMS, units))
    return {name: part.astype(np.float32) for name, part in parts.items()}


def roots_of(note: WorstOfNote, steps: tuple[int, ...]) -> np.ndarray:
    """The root of the time from each hedge date to the next."""
    return np.sqrt(np.diff(note.times[[*steps, len(note.dt)]])).astype(np.float32)


def shift_move(note: WorstOfNote) -> tuple[np.ndarray, np.ndarray]:
    """Weights for the move along the shift, and its covariance with every move."""
    along = directions_of(note, note.vols, note.correlation, note.cholesky)[1]
    along = along / np.sqrt(along @ note.correlation @ along)
    return along.astype(np.float32), (note.correlation @ along).astype(np.float32)


@dataclass(frozen=True, eq=False)
class SlopeHedge:
    note: WorstOfNote
    steps: tuple[int, ...]
    parts: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        offsets = self.parts["vol"][..., None] * self.note.vols.astype(np.float32)
        offsets = offsets + self.parts.get("own", 0)  # Each stock's: general_slopes.
        derived = {
            "roots": roots_of(self.note, self.steps),
            "rho": np.float32(log_moves(self.note, self.steps)[1]),
            "along": shift_move(self.note),
            "offsets": offsets + self.parts["bias"][..., None],
            "memory": {},
        }
        for name, value in derived.items():
            object.__setattr__(self, name, value)

    def save(self, path) -> None:
        np.savez(path, steps=self.steps, **self.parts)

    @classmethod
    def load(cls, path, note: WorstOfNote) -> "SlopeHedge":
        with np.load(path) as saved:
            parts = {name: saved[name] for name in saved.files}
        return cls(note, tuple(int(s) for s in parts.pop("steps")), parts)

    def earn(self, trade: int, state: dict, move, total, carried) -> None:
        """Adds one date's gains to ``total``, each delta then each vega. Gains that
        still need multiplying by what a stock did to the path go to ``carried``."""
        for first in range(0, move.shape[1], CHUNK):
            part = slice(first, first + CHUNK)
            seen = {name: value[..., part] for name, value in state.items()}
            self.earn_some(trade, seen, move[:, part], total[:, part], carried[:, part])

    def scratch(self, name: str, *shape: int) -> np.ndarray:
        """Memory that is used again. Asking for new memory costs more than the sums."""
        if (name, shape) not in self.memory:
            self.memory[name, shape] = np.empty(shape, dtype=np.float32)
        return self.memory[name, shape]

    def outputs(self, trade: int, common, gap) -> tuple[np.ndarray, np.ndarray]:
        """The network: (output, stock, path) and (change, sum, path)."""
        parts = {name: value[trade] for name, value in self.parts.items()}
        units, (n, n_paths) = len(parts["gap"]), gap.shape
        first = self.scratch("first", units, n, n_paths)
        np.multiply(parts["gap"][:, None, None], gap, out=first)
        first += self.offsets[trade][..., None]
        first += (parts["common"] @ common)[:, None]
        np.maximum(first, 0, out=first)
        second = self.scratch("second", units, n * n_paths)
        np.matmul(parts["second"], first.reshape(units, -1), out=second)
        second += parts["second_bias"][:, None]
        np.maximum(second, 0, out=second)
        by_stock = self.scratch("stock", PER_STOCK, n * n_paths)
        np.matmul(parts["stock"], second, out=by_stock)
        by_stock += parts["stock_bias"][:, None]
        by_path = parts["path"] @ second.reshape(units, n, n_paths).mean(axis=1)
        by_path += parts["path_bias"][:, None]
        return (
            by_stock.reshape(PER_STOCK, n, n_paths),
            by_path.reshape(CHANGES, SUMS + TERMS, n_paths),
        )

    def earn_some(self, trade, state, move, total, carried) -> None:
        (n, n_paths), rho, root = move.shape, self.rho, self.roots[trade]
        common, (along, along_with) = state["common"], self.along
        by_stock, by_path = self.outputs(trade, common, state["gap"])
        amounts = by_stock[:TERMS]
        delta, vega = by_stock[TERMS:].reshape(2, PER_GREEK, n, n_paths)
        sums = np.empty((SUMS + TERMS, n_paths), dtype=np.float32)
        np.einsum("rip,ip->rp", amounts, move, out=sums[:TERMS])
        sums[TERMS] = along @ move
        held_in_all = amounts.sum(axis=1)
        spread = (1 - rho) * np.einsum("rip,rip->rp", amounts, amounts)
        sums[SUMS:] = sums[:TERMS] ** 2 - rho * held_in_all**2 - spread

        def linear(greek):
            earned = np.einsum("rip,rp->ip", greek[2:], sums[:SUMS])
            earned += greek[0] * move
            return earned

        square = move * move - 1
        size = root * (common[WEIGHT] + common[ALIVE])
        of_delta = linear(delta)
        # A vega holds its stock's delta times the stock's own noise so far, and that
        # noise grows with this move too. The product's average is known.
        together = rho * held_in_all[:, None] + (1 - rho) * amounts
        average = np.einsum("rip,rip->ip", delta[2:-1], together)
        average += delta[-1] * along_with[:, None] + delta[0]
        of_vega = root * (move * of_delta - average)
        of_vega += linear(vega) + vega[1] * square
        of_delta += delta[1] * square
        of_delta *= size
        of_vega *= size
        of_vega += state["held"] * of_delta

        changes = np.einsum("csp,sp->cp", by_path, sums)
        changes *= root
        changes[1::4] *= common[WEIGHT]
        changes[3:5] *= common[PUT_WEIGHT]
        carried += changes[:CARRIED]
        of_vega += state["turned"] * changes[5]
        if "own" in self.parts:
            # With no easy knock-in yet, the stock is only a default. G2 lacks this rule.
            changes[4] *= state["low_vol"] != 0
        low, paths = state["low_stock"].astype(int), np.arange(n_paths)
        of_delta[low, paths] += changes[4]
        of_vega[low, paths] += changes[4] * state["low_vol"]
        total[:n] += of_delta
        total[n:] += of_vega


class Trader:
    """Follows ``SlopeEngine``'s forward pass. With a hedge it adds up ``gain``.
    Without one it keeps ``records``, what the hedge would see and the next move, and
    ``tangents``, what each stock has done to a path by each observation."""

    def __init__(self, note: WorstOfNote, hedge: SlopeHedge | None = None, steps=()):
        self.note, self.hedge = note, hedge
        self.steps = hedge.steps if hedge else steps
        self.roots = roots_of(note, self.steps)

    def visit(self, engine, step, number, x, worst, brownian, gathered, reach) -> None:
        if step == 0:
            self.begin(x.shape)
        if step != self.next_step:
            return
        if step:
            move = (brownian - self.before) / self.roots[self.trade]
            self.close(move.astype(np.float32))
        if number > self.period or self.trade == len(self.steps):
            self.settle(engine)
        if self.trade == len(self.steps):
            return
        self.next_step = (*self.steps, len(self.note.dt))[self.trade + 1]
        self.before = brownian.copy()
        self.state = self.observe(
            engine, step, number, x, worst, brownian, gathered, reach
        )

    def begin(self, shape: tuple[int, int]) -> None:
        n, n_paths = shape
        self.trade, self.period, self.next_step = 0, 0, 0
        self.records, self.tangents = [], []
        self.gain = np.zeros((2 * n, n_paths), dtype=np.float32)
        self.carried = np.zeros((CARRIED, n_paths), dtype=np.float32)
        self.tangent = np.zeros((CARRIED, 2 * n, n_paths), dtype=np.float32)

    def close(self, move: np.ndarray) -> None:
        if self.hedge:
            self.hedge.earn(self.trade, self.state, move, self.gain, self.carried)
        else:
            self.records.append({**self.state, "move": move})
        self.trade += 1

    def settle(self, engine) -> None:
        """At an observation date: gains of the period, then what it did to a path."""
        if self.hedge and self.period:
            for change, done in zip(self.carried, self.tangent):
                self.gain += change * done
        self.carried[:] = 0
        self.tangents.append(self.tangent)
        if self.trade < len(self.steps):
            self.tangent = tangent_after(engine, engine.dates[-1], self.tangent)
        self.period += 1

    def observe(self, engine, step, number, x, worst, brownian, gathered, reach):
        note, vols = self.note, self.note.vols[:, None]
        n_paths, shift = len(worst), engine.gather @ gathered
        common = np.empty((N_COMMON, n_paths), dtype=np.float32)
        common[WEIGHT], common[ALIVE] = engine.weight, engine.alive
        common[PUT_WEIGHT], common[3], common[4] = (
            engine.put_weight,
            shift,
            engine.owed / 4,
        )
        levels = (
            worst + engine.moved - note.log_autocall[number],
            worst + engine.put_moved - note.log_knock_in,
            worst - note.log_coupon,
        )
        for row, level in enumerate(levels, 5):
            np.clip(level / LEVEL, -FAR, FAR, out=common[row])
        common[8] = ndtr(shift + reach.room / engine.width)
        low = reach.spot(engine, slice(None))
        return {
            "common": common,
            "gap": ((x - worst) / vols).astype(np.float32),
            "held": (brownian - vols * note.times[step]).astype(np.float32),
            "turned": (engine.gather_slopes[: len(x)] @ gathered).astype(np.float32),
            "low_stock": low.asset.astype(np.float32),
            "low_vol": low.by_vol.astype(np.float32),
        }


def tangent_after(engine, date: dict, before: np.ndarray) -> np.ndarray:
    """What each stock's price and volatility have done to a path once an observation
    is past: its weight and shift, then the same if it has not knocked in.

    The chain rule run forward. It leaves out how a volatility turns the shift, which
    costs a little speed. It cannot bias a gain, since all of it is known by then.
    """
    n = engine.note.n_assets
    ahead = engine.width * engine.profiles[date["number"]][1][-1]
    weight, moved, put_weight, put_moved = before

    def times(size: np.ndarray, slopes: np.ndarray, spot) -> np.ndarray:
        """``size`` times the slopes of a level: ``slopes`` and one stock's own."""
        size = size.astype(np.float32)
        result, columns = slopes * size, np.arange(len(size))
        result[spot.asset, columns] += size
        result[n + spot.asset, columns] += (size * spot.by_vol).astype(np.float32)
        return result

    def ratio(top, steered) -> np.ndarray:
        return (top / np.maximum(density(steered), 1e-30)).astype(np.float32)

    after, spot = np.empty_like(before), date["spot"]
    below = times(-density(date["call"]) / ahead, moved, spot)
    np.multiply(weight, date["below"].astype(np.float32), out=after[0])
    after[0] += date["weight"].astype(np.float32) * below
    below *= ratio(ahead * date["rank"], date["steered"])
    np.add(moved, below, out=after[1])

    open_ = date["chance"] > 0
    chance = times(-density(date["put_call"]) / ahead * open_, put_moved, spot)
    reach = date["reach"]
    size = -density(date["low"]) / (reach.by_day * engine.width)
    floor = times(size, put_moved, reach.spot(engine, slice(None)))
    chance -= floor * open_
    np.multiply(floor, ratio(ahead, date["put_steered"]), out=after[3])
    after[3] += put_moved
    np.multiply(put_weight, date["chance"].astype(np.float32), out=after[2])
    after[2] += date["put_weight"].astype(np.float32) * chance
    chance *= ratio(ahead * date["rank"], date["put_steered"])
    after[3] += chance
    return np.clip(after, -LARGEST, LARGEST, out=after)
