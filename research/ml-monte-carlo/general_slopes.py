"""One network that hedges the deltas and vegas of any note, with any number of stocks.
See stages/g3-one-network.md, step 3.

A generator reads a note's terms once and writes the weights of the small network in
``slope_hedge``, which then runs on every path. ``parts_of`` works on NumPy arrays and
on PyTorch tensors, so pricing and training share it.
"""

from dataclasses import dataclass

import numpy as np

from general_hedge import N_OWN, N_SHARED, WIDTH, features, written
from slope_hedge import SlopeHedge, blank_parts, shapes, steps_of
from worst_of import WorstOfNote

HEDGE_DATES = 24


def blank_weights(units: int, seed) -> dict[str, np.ndarray]:
    """A generator that gives every note the same random network and no hedge."""
    rng = np.random.default_rng(seed)
    base = [part.ravel() for part in blank_parts(1, units, rng).values()]
    weights = {"shared_base": np.concatenate(base), "own_base": np.zeros(units)}
    for name, inputs in (("shared", N_SHARED), ("own", N_OWN)):
        for layer in (1, 2):
            scale = np.sqrt(2 / inputs)
            weights[f"{name}_weight_{layer}"] = rng.normal(0, scale, (inputs, WIDTH))
            weights[f"{name}_offset_{layer}"] = rng.uniform(-1, 1, WIDTH)
            inputs = WIDTH
        weights[f"{name}_weight_3"] = np.zeros((WIDTH, weights[f"{name}_base"].size))
    return {key: value.astype(np.float32) for key, value in weights.items()}


def parts_of(weights, shared, own) -> dict:
    """The small network's weights for every date, from ``general_hedge.features``."""
    units = len(weights["own_base"])
    numbers = weights["shared_base"] + written(weights, "shared", shared)
    parts, start = {}, 0
    for name, (dates, *shape) in shapes(len(shared), units).items():
        end = start + int(np.prod(shape))
        parts[name], start = numbers[:, start:end].reshape(dates, *shape), end
    parts["own"] = (weights["own_base"] + written(weights, "own", own)).swapaxes(1, 2)
    return parts


@dataclass(frozen=True)
class GeneralHedge:
    weights: dict[str, np.ndarray]

    def hedge_for(self, note: WorstOfNote) -> SlopeHedge:
        steps = steps_of(note, HEDGE_DATES)
        parts = parts_of(self.weights, *features(note, steps))
        parts = {
            name: np.ascontiguousarray(part, dtype=np.float32)
            for name, part in parts.items()
        }
        return SlopeHedge(note, steps, parts)

    def save(self, path) -> None:
        np.savez(path, **self.weights)

    @classmethod
    def load(cls, path) -> "GeneralHedge":
        with np.load(path) as saved:
            return cls({name: saved[name] for name in saved.files})
