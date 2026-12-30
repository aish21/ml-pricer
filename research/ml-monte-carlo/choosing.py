"""Which paths get the expensive correction from slopes to bumps.
See stages/g3-one-network.md, step 2.

Every path has a chance of being picked, and counts as one over that chance. So the
average is right for any chances above zero. A good guess of where the correction is
large only makes it less noisy.
"""

import numpy as np
from scipy.special import ndtr

import classical
from greeks import SIZES
from slopes import EVERY, density

FLOOR = 0.25  # Part of every path's chance that does not depend on the guess.
BUMP = SIZES["delta"]


class Kept:
    """Hands on each step's normals and keeps a copy, for the paths picked later. The
    memory is used again for every block, because asking for new memory is slow."""

    def __init__(self, note, n_paths: int) -> None:
        shape = len(note.dt), note.n_assets, n_paths
        self.normals = np.zeros(shape, dtype=np.float32)

    def through(self, normals):
        for own, z in zip(self.normals, normals):
            own[:] = z
            yield z


def chances(size: np.ndarray, share: float) -> np.ndarray:
    """In proportion to ``size`` above a floor. About ``share`` of all paths."""
    chance = share * (size / size.mean() + FLOOR) / (1 + FLOOR)
    return np.minimum(chance, 1)


def pick(chance: np.ndarray, seed) -> np.ndarray:
    return np.flatnonzero(np.random.default_rng(seed).random(len(chance)) < chance)


def correction(methods, normals, slopes, chance, picked) -> np.ndarray:
    """Bumped Greeks less capped slopes on the picked paths, over their chances."""
    chosen = [z[:, picked] for z in normals]
    bumped = methods.greeks_of(methods.engines["smooth"].payoffs(chosen))
    return (bumped - slopes[:, picked]) / chance[picked]


def missed(fix: np.ndarray, chance: np.ndarray, picked: np.ndarray):
    """The picked paths' total less the total of all, and its exact variance. An error
    estimated from the picked paths is too small whenever a rare large one is missed."""
    total = (fix[:, picked] / chance[picked]).sum(axis=1) - fix.sum(axis=1)
    return total, (fix**2 * (1 / chance - 1)).sum(axis=1)


def added_noise(fix: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """What picking adds to the variance of a pair's mean, if ``fix`` is known for
    every path."""
    return (fix**2 * (1 / chance - 1)).mean(axis=1) / 2


def added_noise_by_pairs(fix: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """The same if mirrored paths are picked together. ``chance`` is one for each pair."""
    return (classical.pair_means(fix) ** 2 * (1 / chance - 1)).mean(axis=1)


def gap(level: np.ndarray, width, move) -> np.ndarray:
    """How far a bump's answer is from the slope, for a chance ``ndtr(level)`` whose
    level moves by ``move / width`` for a bump."""
    reach = move / width
    bumped = (ndtr(level + reach) - ndtr(level - reach)) / 2
    return np.abs(bumped - density(level) * reach) / BUMP


def trouble(engine) -> np.ndarray:
    """A guess of each path's correction, from what the slopes have already worked out:
    the gap at every barrier, times what crossing it is roughly worth."""
    note, total = engine.note, 0.0
    fall = 1 - np.exp(note.log_knock_in)
    coupon = note.contract.coupon_rate
    for date in engine.dates:
        ahead = engine.width * engine.profiles[date["number"]][1][-1]
        reach = date["reach"]
        move = BUMP * np.maximum(1, np.abs(reach.spot(engine, EVERY).by_vol))
        by_floor = gap(date["low"], engine.width * reach.by_day, move)
        total = total + fall * date["put_weight"] * by_floor
        move = BUMP * np.maximum(1, np.abs(date["spot"].by_vol))
        total = total + coupon * date["weight"] * gap(date["call"], ahead, move)
    return total


def guesses(engine, slopes: np.ndarray, units: np.ndarray) -> dict[str, np.ndarray]:
    """Guesses that need no training. ``slopes`` has no cap, and ``units`` is the
    accuracy that each one needs."""
    steep = np.sqrt(((slopes / units) ** 2).mean(axis=0))
    gaps = trouble(engine)
    both = steep / steep.mean() + gaps / gaps.mean()
    return {"slopes": steep, "gaps": gaps, "both": both}
