"""A small network that supplies the hedge. Runs in plain NumPy.

Its layers change with the date. Each date's weights are worked out once, when
training ends, so the date costs nothing when pricing.
"""

from dataclasses import dataclass

import numpy as np

from worst_of import WorstOfNote

PRICE_SCALE = 0.2
# How far above the worst asset another one still matters, in log price.
REACHES = (0.03, 0.1, 0.3)


def n_ramps(n_assets: int) -> int:
    return len(REACHES) if n_assets > 1 else 0


@dataclass(frozen=True)
class NetworkHedge:
    """Holding of asset i = sum over reaches k of c_k(state) a_ki ramp_k(gap_i).

    The network gives ``c`` once per path. ``ramp_k`` falls from 1 for the worst
    asset to 0 at reach k. ``assets`` holds ``a`` for each date. With one asset
    there are no gaps, and the network gives the holding itself.

    ``layers[l][date]`` is a layer's matrix; its last column is the bias.
    """

    steps: tuple[int, ...]
    layers: tuple[np.ndarray, ...] | None = None  # (date, outputs, inputs + 1)
    assets: np.ndarray | None = None  # (date, reach, asset)

    @property
    def fitted(self) -> bool:
        return self.layers is not None

    def observe(self, x, worst, knocked_in, missed) -> np.ndarray:
        """Ramps for every reach and asset, then worst, knocked in, missed."""
        ramps = n_ramps(len(x)) * len(x)
        state = np.empty((ramps + 3, len(worst)), dtype=np.float32)
        if ramps:
            gap = (x - worst).astype(np.float32)
            for k, reach in enumerate(REACHES):
                ramp = state[k * len(x) : (k + 1) * len(x)]
                np.multiply(gap, np.float32(-1 / reach), out=ramp)
                ramp += 1
                np.maximum(ramp, 0, out=ramp)
        state[ramps] = worst
        state[ramps] /= PRICE_SCALE
        state[ramps + 1] = knocked_in
        state[ramps + 2] = missed
        return state

    def money(self, trade: int, state: np.ndarray) -> np.ndarray:
        value = state
        for number, by_date in enumerate(self.layers):
            matrix = by_date[trade]
            if number:
                np.maximum(value, 0, out=value)
            value = matrix[:, :-1] @ value
            value += matrix[:, -1:]
        if self.assets is None:
            return value
        scale = self.assets[trade]
        ramps = state[: scale.size].reshape(*scale.shape, -1)
        return sum(c * (a[:, None] * ramp) for c, a, ramp in zip(value, scale, ramps))


def date_basis(note: WorstOfNote, steps: tuple[int, ...]) -> np.ndarray:
    """Smooth functions of the time to maturity and to the next observation."""
    now = note.times[list(steps)]
    observations = note.times[list(note.observation_steps)]
    upcoming = observations[np.searchsorted(observations, now + 1e-9)]
    left = note.times[-1] - now
    wait = (upcoming - now) * len(observations)
    columns = [np.ones_like(now), left, left**2, wait, wait**2, np.sqrt(wait)]
    basis, _ = np.linalg.qr(np.stack(columns, axis=1))
    return basis * np.sqrt(len(steps)) * np.sign(basis[0, 0])


def save(path, hedge: NetworkHedge) -> None:
    arrays = {f"layer_{i}": layer for i, layer in enumerate(hedge.layers)}
    if hedge.assets is not None:
        arrays["assets"] = hedge.assets
    np.savez(path, steps=np.array(hedge.steps), **arrays)


def load(path) -> NetworkHedge:
    with np.load(path) as stored:
        names = sorted(name for name in stored.files if name.startswith("layer_"))
        return NetworkHedge(
            tuple(int(step) for step in stored["steps"]),
            tuple(stored[name] for name in names),
            stored["assets"] if "assets" in stored.files else None,
        )
