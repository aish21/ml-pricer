"""M1: the site's network, told about skew and about each pair's correlation, and the
random markets it is trained in. See stages/m1-retrain-for-skew.md.

Only the generator reads more. The small network that runs on every path, and how its
gain is worked out, are those of ``markets``.
"""

import numpy as np

import general_hedge
import markets
from general_hedge import Generator, hedge_steps
from markets import KnownSquares, RicherNetworkHedge, RicherNote
from network_hedge import REACHES, NetworkHedge, in_logs
from worst_of import WIDE, WorstOfNote, sample_note

NEW_SHARED, NEW_OWN = 3, 2
MOST_STRENGTH, MOST_SKEW = 0.5, 2.5
FIRST_MONTH = (0.7, 1.3)  # Its volatility over the year's.


def features(note: RicherNote, steps) -> tuple[np.ndarray, np.ndarray]:
    """``markets.told``, then the note's new terms, and for each stock its own."""
    shared, own = markets.told(note, steps)
    n = note.n_assets
    skew = np.zeros(n) if note.skew is None else note.skew
    strength = skew * note.vols * 4 - 1  # How fast volatility rises in a fall.
    average = (note.correlation.sum(axis=1) - 1) / max(n - 1, 1)
    spread = note.correlation[np.triu_indices(n, 1)].std()
    of_note = np.array([strength.mean(), strength.max(), spread * 5 - 0.5])
    of_stock = np.stack([strength, (average - average.mean()) * 5], axis=1)
    dates = len(shared)
    by_date = np.repeat(of_note[None], dates, axis=0)
    by_stock = np.concatenate([np.repeat(of_note[None], n, axis=0), of_stock], axis=1)
    return (
        np.concatenate([shared, by_date], axis=1).astype(np.float32),
        np.concatenate([own, np.repeat(by_stock[None], dates, axis=0)], axis=2).astype(
            np.float32
        ),
    )


def start_from(network: Generator, told: bool) -> Generator:
    """The same network. If it is told more, the new inputs have no effect yet."""
    weights = dict(network.weights)
    if told:
        for name, new in (("shared", NEW_SHARED), ("own", NEW_SHARED + NEW_OWN)):
            old = weights[f"{name}_weight_1"]
            blank = np.zeros((new, old.shape[1]), dtype=old.dtype)
            weights[f"{name}_weight_1"] = np.concatenate([old, blank])
    return Generator(network.version, weights)


def inputs_for(network_is_told: bool, note: RicherNote, steps):
    return (features if network_is_told else markets.told)(note, steps)


def square_unit(note: RicherNote, steps) -> np.ndarray:
    """A typical move after each date. It puts squares on the scale of moves."""
    spans = np.diff(note.times[[*steps, len(note.dt)]])
    return np.sqrt(spans) * markets.remaining_vols(note, steps).mean(axis=1)


def hedge_for(network: Generator, note: WorstOfNote) -> NetworkHedge:
    """``run_m0.network_for``, for a network that may have been told more."""
    steps, plain = hedge_steps(note), not isinstance(note, RicherNote)
    market = markets.richer(note, note.correlation) if plain else note
    told = len(network.weights["shared_weight_1"]) > general_hedge.N_SHARED
    layers, scale = general_hedge.generate(
        network.weights,
        network.version,
        *inputs_for(told, market, steps),
        np.concatenate,
    )
    layers[-1] = layers[-1].copy()
    layers[-1][:, len(REACHES) :] /= square_unit(market, steps)[:, None, None]
    layers = tuple(np.ascontiguousarray(w, dtype=np.float32) for w in layers)
    scale = np.ascontiguousarray(scale, dtype=np.float32)
    if plain:
        return in_logs(note, NetworkHedge(steps, layers, scale))
    return RicherNetworkHedge(steps, layers, scale, KnownSquares.of(note, steps))


def sample_market(rng: np.random.Generator, n_assets: int) -> RicherNote:
    """A new issue from R4's wide range, in a random market with skew."""
    note = sample_note(rng, within=WIDE)(n_assets)
    factors = rng.standard_normal((n_assets, n_assets + 2))
    pairs = factors @ factors.T
    size = np.sqrt(np.diag(pairs))
    mixed = rng.uniform()
    correlation = (1 - mixed) * note.correlation + mixed * pairs / np.outer(size, size)
    skew = np.minimum(rng.uniform(0, MOST_STRENGTH, n_assets) / note.vols, MOST_SKEW)
    # A straight line through the year, whose mean square is 1.
    first = rng.uniform(*FIRST_MONTH, n_assets)
    last = (np.sqrt(12 - 3 * first**2) - first) / 2
    shape = np.linspace(first, last, len(note.dt))
    shape /= np.sqrt(np.mean(shape**2, axis=0))
    return markets.richer(note, correlation, shape * note.vols, skew)
