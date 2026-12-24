"""One network for many notes. A generator reads a note's terms once and writes the
weights of the small network in ``network_hedge``, which then runs on every path.

``generate`` works on NumPy arrays and on PyTorch tensors, so pricing and training
share one set of formulas.
"""

from dataclasses import dataclass

import numpy as np

import classical
from network_hedge import REACHES, LogHedge, NetworkHedge, in_logs
from worst_of import WorstOfNote

HEDGE_DATES = 96
WIDTH = 128  # Units in each of the generator's two hidden layers.
# The small network's hidden layers, and whether the generator writes all of its
# weights or only the first layer's offsets.
VERSIONS = {
    "full": ((8, 8), True),
    "full-16": ((16, 16), True),
    "offsets": ((8, 8), False),
    "linear": ((), True),
}
OUTPUTS = 2 * len(REACHES)  # A holding and a square for each reach.
OTHER_INPUTS = 4  # Worst, knocked in, missed, and the offset.
N_SHARED, N_OWN = 19, 22


def hedge_steps(note: WorstOfNote) -> tuple[int, ...]:
    parts = max(1, round(HEDGE_DATES / len(note.observation_steps)))
    return classical.split_periods(note, parts)


def features(note: WorstOfNote, steps) -> tuple[np.ndarray, np.ndarray]:
    """What the generator reads: (date, term) for the note, and (date, asset, term),
    which adds each asset's own terms. All are scaled to sizes near 1."""
    contract, vols = note.contract, note.vols
    now = note.times[list(steps)]
    observations = note.times[list(note.observation_steps)]
    left = note.times[-1] - now
    wait = observations[np.searchsorted(observations, now + 1e-9)] - now
    share = wait * len(observations)
    terms = [
        note.log_autocall[0] * 10,
        note.log_coupon * 3 + 1,
        note.log_knock_in * 3 + 1.5,
        contract.coupon_rate * 50 - 1,
        float(contract.memory_coupon),
        note.rate * 40 - 1,
        note.correlation[0, -1] * 3 - 1.5,
        np.log(len(observations) / 6),
        np.log(note.n_assets / 5),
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
    by_asset = np.concatenate(
        [
            np.repeat(shared[:, None], note.n_assets, axis=1),
            np.repeat(own[None], len(now), axis=0),
        ],
        axis=2,
    )
    return shared.astype(np.float32), by_asset.astype(np.float32)


def shapes(version: str) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    """The matrices written once per date, and the one written per asset as well.

    The asset's holds its columns of the first layer, then its scales.
    """
    sizes = [*VERSIONS[version][0], OUTPUTS]
    later = [(after, before + 1) for before, after in zip(sizes[:-1], sizes[1:])]
    return [(sizes[0], OTHER_INPUTS), *later], (sizes[0] + 1, len(REACHES))


def blank_weights(version: str, seed) -> dict[str, np.ndarray]:
    """A generator that gives every note the same random network and no hedge."""
    rng = np.random.default_rng(seed)
    hidden, _ = VERSIONS[version]
    matrices, own = shapes(version)
    base = [np.zeros(shape) for shape in matrices]
    own_base = np.zeros(own)
    if hidden:
        own_base = rng.normal(0, np.sqrt(2 / 12), own)
    own_base[-1] = 1
    for matrix in base[:-1]:
        matrix[:] = rng.normal(0, np.sqrt(2 / matrix.shape[1]), matrix.shape)
        matrix[:, -1] = rng.uniform(-1, 1, len(matrix))
    weights = {
        "shared_base": np.concatenate([matrix.ravel() for matrix in base]),
        "own_base": own_base.ravel(),
    }
    for name, inputs in (("shared", N_SHARED), ("own", N_OWN)):
        for layer in (1, 2):
            scale = np.sqrt(2 / inputs)
            weights[f"{name}_weight_{layer}"] = rng.normal(0, scale, (inputs, WIDTH))
            weights[f"{name}_offset_{layer}"] = rng.uniform(-1, 1, WIDTH)
            inputs = WIDTH
        outputs = weights[f"{name}_base"].size
        weights[f"{name}_weight_3"] = np.zeros((WIDTH, outputs))
    return {key: value.astype(np.float32) for key, value in weights.items()}


def written(weights, name: str, value):
    """The generator's own network, for the note's or the assets' numbers."""
    for layer in (1, 2):
        value = value @ weights[f"{name}_weight_{layer}"]
        value = value + weights[f"{name}_offset_{layer}"]
        value = value * (value > 0)
    return value @ weights[f"{name}_weight_3"]


def generate(weights, version: str, shared, own, join):
    """The small network's layers (date, outputs, inputs + 1) and its asset scales
    (date, reach, asset). ``join`` is ``np.concatenate`` or ``torch.cat``."""
    matrices, (first, reaches) = shapes(version)
    changes = written(weights, "shared", shared)
    numbers = weights["shared_base"] + changes
    of_asset = weights["own_base"] + written(weights, "own", own)
    if not VERSIONS[version][1]:
        numbers = weights["shared_base"] + 0 * changes
        of_asset = weights["own_base"] + 0 * of_asset
    dates, assets = own.shape[0], own.shape[1]
    of_asset = of_asset.reshape(dates, assets, first, reaches)
    of_asset = of_asset.swapaxes(1, 2).swapaxes(2, 3)  # date, row, reach, asset
    layers, start = [], 0
    for rows, columns in matrices:
        layer = numbers[:, start : start + rows * columns]
        layers.append(layer.reshape(dates, rows, columns))
        start += rows * columns
    if not VERSIONS[version][1]:
        moved = changes[:, : matrices[0][0]].reshape(dates, -1, 1)
        layers[0] = join((layers[0][:, :, :-1], layers[0][:, :, -1:] + moved), 2)
    ramps = of_asset[:, :-1].reshape(dates, first - 1, reaches * assets)
    layers[0] = join((ramps, layers[0]), 2)
    return layers, of_asset[:, -1]


@dataclass(frozen=True)
class Generator:
    version: str
    weights: dict[str, np.ndarray]

    def hedge_for(self, note: WorstOfNote) -> LogHedge:
        steps = hedge_steps(note)
        blank = in_logs(note, NetworkHedge(steps))
        layers, scale = generate(
            self.weights, self.version, *features(note, steps), np.concatenate
        )
        # Training puts squares on the scale of moves; see train_network.
        unit = blank.deviations.mean(axis=1)[:, None, None]
        layers[-1] = layers[-1].copy()
        layers[-1][:, len(REACHES) :] /= unit
        layers = tuple(np.ascontiguousarray(w, dtype=np.float32) for w in layers)
        scale = np.ascontiguousarray(scale, dtype=np.float32)
        return in_logs(note, NetworkHedge(steps, layers, scale))

    def save(self, path) -> None:
        np.savez(path, version=self.version, **self.weights)

    @classmethod
    def load(cls, path) -> "Generator":
        with np.load(path) as stored:
            weights = {name: stored[name] for name in stored.files}
        return cls(str(weights.pop("version")), weights)
