"""A small network that guesses which paths need the correction from slopes to bumps.
See stages/g3-one-network.md, Amendment 3. It cannot bias an answer; see choosing.py.
"""

from dataclasses import dataclass

import numpy as np

from choosing import BUMP, gap
from slopes import EVERY, density

N_PATH, N_NOTE = 11, 5
LEAST = 1e-6


class RunnerUp:
    """Follows the paths, and notes on every observation date how far the second worst
    stock is above the worst."""

    def visit(self, engine, step, number, x, worst, *_) -> None:
        if step == 0:
            self.above = []
        elif step == engine.note.observation_steps[len(self.above)]:
            self.above.append(second(x) - worst)


def second(x: np.ndarray) -> np.ndarray:
    return np.partition(x, 1, axis=0)[1] if len(x) > 1 else np.full(x.shape[1], np.inf)


def features(engine, runner: RunnerUp, slopes: np.ndarray) -> np.ndarray:
    """(number, path). ``slopes`` are every delta and vega in units of their accuracy."""
    note, contract = engine.note, engine.note.contract
    start = np.log(note.performance)[:, None]
    vols, drift = note.vols[:, None], note.log_drift[:, None]
    floor, call, coupon, swap_floor, swap_date = (0.0 for _ in range(5))
    for date, above in zip(engine.dates, runner.above):
        reach, spot = date["reach"], date["spot"]
        easiest = reach.spot(engine, EVERY)
        move = BUMP * np.maximum(1, np.abs(easiest.by_vol))
        width = engine.width * reach.by_day
        floor = floor + date["put_weight"] * gap(date["low"], width, move)
        x = vols * reach.brownian + (start + drift * easiest.time)
        close = np.maximum(0, 1 - (second(x) - x.min(axis=0)) / move)
        steep = date["put_weight"] * density(date["low"]) / width
        swap_floor = swap_floor + steep * close
        move = BUMP * np.maximum(1, np.abs(spot.by_vol))
        ahead = engine.width * engine.profiles[date["number"]][1][-1]
        call = call + date["weight"] * gap(date["call"], ahead, move)
        close = np.maximum(0, 1 - above / move)
        swap_date = swap_date + date["weight"] * density(date["call"]) / ahead * close
    for number, _, spot, _, _, due_at, *_, alive in engine.around:
        move = BUMP * np.maximum(1, np.abs(spot.by_vol))
        coupon = coupon + alive * gap(
            due_at, engine.width * engine.windows[number][3], move
        )
    last = engine.dates[-1]
    kink = last["put_weight"] * density(last["put_par"]) + last["weight"] * density(
        last["par"]
    )
    rows = [
        np.sqrt((slopes**2).mean(axis=0)),
        np.abs(slopes).max(axis=0),
        floor,
        call,
        coupon * contract.coupon_rate,
        swap_floor,
        swap_date,
        kink,
        last["weight"],
        last["put_weight"],
        last["weight"] * close,
    ]
    terms = [
        np.log(engine.width),
        np.log(note.n_assets / 5),
        np.log(len(engine.dates) / 6),
        note.vols.mean() * 5 - 1.5,
        contract.coupon_rate * 50 - 1,
    ]
    result = np.empty((N_PATH + N_NOTE, slopes.shape[1]), dtype=np.float32)
    for row, value in enumerate(rows):
        np.log(value + LEAST, out=result[row], casting="unsafe")
    result[:N_PATH] /= 3  # Logs run from about -14 to 6.
    result[N_PATH:] = np.array(terms)[:, None]
    return result


@dataclass(frozen=True)
class Chooser:
    """Layers of (weights, offsets). The answer is the log of a path's size."""

    layers: tuple[tuple[np.ndarray, np.ndarray], ...]

    def size(self, seen: np.ndarray) -> np.ndarray:
        for number, (weights, offsets) in enumerate(self.layers):
            if number:
                seen = np.maximum(seen, 0)
            seen = weights @ seen + offsets[:, None]
        # Only ratios matter, and this keeps the largest at one.
        return np.exp((seen[0] - seen[0].max()).astype(float))

    def save(self, path) -> None:
        names = {}
        for number, (weights, offsets) in enumerate(self.layers):
            names |= {f"weights_{number}": weights, f"offsets_{number}": offsets}
        np.savez(path, **names)

    @classmethod
    def load(cls, path) -> "Chooser":
        with np.load(path) as saved:
            pairs = [
                (saved[f"weights_{number}"], saved[f"offsets_{number}"])
                for number in range(len(saved.files) // 2)
            ]
        return cls(tuple(pairs))
