"""Sobol points for the moves between observation dates. See stages/g1-best-without-ml.md.

The points place each stock's total move over an interval, the last date first. The rest
of a day's move is random.
"""

from typing import Iterator

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from worst_of import WorstOfNote


def bridge_order(count: int) -> list[int]:
    """The last date, then the middle of each gap that is left."""
    order, gaps = [count - 1], [(-1, count - 1)]
    for start, end in gaps:
        middle = (start + end) // 2
        if middle not in (start, end):
            order.append(middle)
            gaps += [(start, middle), (middle, end)]
    return order


class DatePoints:
    def __init__(self, note: WorstOfNote) -> None:
        self.note = note
        times = note.times[list(note.observation_steps)]
        order = bridge_order(len(times))
        levels = np.zeros((len(times), len(times)))
        covariance = np.minimum.outer(times, times)[np.ix_(order, order)]
        levels[order] = np.linalg.cholesky(covariance)
        lengths = np.diff(times, prepend=0.0)
        # From the points' normals to a standard normal for each interval.
        self.turn = np.diff(levels, axis=0, prepend=0.0) / np.sqrt(lengths)[:, None]

    def normals(self, n_paths: int, seed) -> Iterator[np.ndarray]:
        """Normals for every step, from one scramble of the points."""
        note, n = self.note, self.note.n_assets
        generator = np.random.default_rng(seed)
        dates = len(self.turn)
        points = qmc.Sobol(n * dates, seed=generator).random(n_paths)
        placed = ndtri(np.clip(points, 1e-12, 1 - 1e-12)).T.reshape(dates, n, n_paths)
        totals = np.tensordot(self.turn, placed, 1)
        stops = (0, *note.observation_steps)
        for total, start, end in zip(totals, stops[:-1], stops[1:]):
            share = np.sqrt(note.dt[start:end] / note.dt[start:end].sum())
            days = generator.standard_normal((end - start, n, n_paths))
            days += share[:, None, None] * (total - np.tensordot(share, days, 1))
            yield from days
