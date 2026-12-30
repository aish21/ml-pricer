"""Fresh paths for training, made by other processes and handed over in shared memory."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import RawArray
from typing import Iterator

import numpy as np

import greeks
from slope_hedge import CARRIED, N_COMMON, STATE, Trader
from slopes import SlopeEngine
from worst_of import WorstOfNote

Block = dict[str, np.ndarray]
AHEAD = 3  # Blocks waiting, for each worker.


class Paths:
    """What a hedge sees on each date, the next move, and every path's capped slopes."""

    def __init__(self, note: WorstOfNote, steps: tuple[int, ...], limits) -> None:
        self.note, self.steps, self.limits = note, steps, limits
        self.engine, self.trader = SlopeEngine(note), Trader(note, steps=steps)
        self.engine.traders = [self.trader]

    def shapes(self, n_paths: int) -> dict[str, tuple[int, ...]]:
        n, dates = self.note.n_assets, len(self.steps)
        periods = len(self.note.observation_steps)
        by_stock, by_path = ("gap", "held", "turned", "move"), ("low_stock", "low_vol")
        return {
            "common": (dates, N_COMMON, n_paths),
            **{name: (dates, n, n_paths) for name in by_stock},
            **{name: (dates, n_paths) for name in by_path},
            "tangent": (periods, CARRIED, 2 * n, n_paths),
            "price": (1, n_paths),
            "slopes": (2 * n, n_paths),
            "controls": (3 * n - 1, n_paths),
        }

    def block(
        self, seed: list[int], n_paths: int, into: Block | None = None, through=iter
    ) -> Block:
        block = into or {
            name: np.empty(shape, dtype=np.float32)
            for name, shape in self.shapes(n_paths).items()
        }
        normals = greeks.normals_of(self.note, n_paths, seed)
        block["price"][:], slopes = self.engine.values(through(normals))
        slopes = slopes[: 2 * self.note.n_assets]
        block["slopes"][:] = np.clip(slopes, -self.limits, self.limits)
        block["controls"][:] = self.engine.controls()
        for date, record in enumerate(self.trader.records):
            for name, value in record.items():
                block[name][date] = value
        for period, tangent in enumerate(self.trader.tangents):
            block["tangent"][period] = tangent
        return block


def thinned(block: Block, roots) -> Block:
    """The same paths for a hedge that acts on every second date. ``roots`` is
    ``roots_of`` the full dates, in the same kind of array as the block."""
    moves, roots = block["move"], roots[:, None, None]
    joined = roots[::2] * moves[::2] + roots[1::2] * moves[1::2]
    joined = joined / (roots[::2] ** 2 + roots[1::2] ** 2) ** 0.5
    return {**block, **{name: block[name][::2] for name in STATE}, "move": joined}


class Feed:
    """Blocks 0, 1, ... in order. A block's memory is used again after the next one."""

    def __init__(self, note, steps, limits, seed, blocks, workers, paths) -> None:
        self.seed, self.blocks, self.paths = seed, blocks, paths
        shapes = Paths(note, steps, limits).shapes(paths)
        size = sum(int(np.prod(shape)) for shape in shapes.values())
        memory = [RawArray("f", size) for _ in range(AHEAD * workers)]
        self.slots = [views(raw, shapes) for raw in memory]
        self.pool = ProcessPoolExecutor(
            workers, initializer=begin, initargs=(note, steps, limits, memory, shapes)
        )

    def __enter__(self) -> "Feed":
        return self

    def __exit__(self, *_) -> None:
        self.pool.shutdown(cancel_futures=True)

    def __iter__(self) -> Iterator[Block]:
        waiting = deque()
        for number in range(self.blocks + len(self.slots)):
            slot = number % len(self.slots)
            if number >= len(self.slots):
                waiting.popleft().result()
                yield self.slots[slot]
            if number < self.blocks:
                task = slot, [*self.seed, number], self.paths
                waiting.append(self.pool.submit(fill, *task))


def views(raw, shapes) -> Block:
    flat, block, start = np.frombuffer(raw, dtype=np.float32), {}, 0
    for name, shape in shapes.items():
        end = start + int(np.prod(shape))
        block[name], start = flat[start:end].reshape(shape), end
    return block


def begin(note, steps, limits, memory, shapes) -> None:
    global worker
    worker = Paths(note, steps, limits), [views(raw, shapes) for raw in memory]


def fill(slot: int, seed: list[int], n_paths: int) -> None:
    paths, slots = worker
    paths.block(seed, n_paths, slots[slot])
