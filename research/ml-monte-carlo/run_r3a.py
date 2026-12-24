"""Stage R3a, part 1: where is the variance a hedge leaves? See stages/.

Run from the repository root. Uses the hedges R2 trained and trains nothing.

    python research/ml-monte-carlo/run_r3a.py --share 0 --models <folder> --out <file>
"""

import argparse
import json
import time
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np

import classical
from run_r2 import cells_of, load_one, model_path
from worst_of import Hedge, WorstOfNote, simulate

SEED = 505
METHODS = ("net-8-96-longer", "long-48-96-longer")
PASTS, FUTURES = 32, 256
ROUNDS, BLOCKS = 8, 4  # Each block is 4,096 pairs of paths.


class BranchingSource:
    """Groups of paths with one past up to ``split`` and separate futures after.

    Copy ``c`` of group ``g`` is path ``g + groups * c``. It also adds up each
    asset's return from ``split`` to ``end``.
    """

    def __init__(
        self, note: WorstOfNote, groups: int, copies: int, seed, split: int, end=None
    ) -> None:
        self.note, self.groups, self.copies = note, groups, copies
        self.rng = classical.generator(seed)
        self.split, self.end = split, end
        self.moved = np.zeros((note.n_assets, groups * copies))

    def increment(self, step: int, x: np.ndarray) -> np.ndarray:
        # Every path is always drawn, so two splits share most of their draws.
        z = self.rng.standard_normal((self.note.n_assets, self.groups * self.copies))
        if step < self.split:
            z = np.tile(z[:, : self.groups], self.copies)
        move = np.sqrt(self.note.dt[step]) * (self.note.cholesky @ z)
        if self.end is not None and self.split <= step < self.end:
            self.moved += move
        return move

    def called_share(self, number: int, worst: np.ndarray) -> np.ndarray:
        return worst >= self.note.log_autocall[number]

    def returns(self) -> np.ndarray:
        span = self.note.times[self.end] - self.note.times[self.split]
        vols = self.note.vols[:, None]
        return np.expm1(vols * self.moved - vols**2 * span / 2)


def return_covariance(note: WorstOfNote, start: int, end: int) -> np.ndarray:
    span = note.times[end] - note.times[start]
    return np.expm1(note.correlation * np.outer(note.vols, note.vols) * span)


def fitting_error(note: WorstOfNote, hedge: Hedge, seed, start: int, end: int) -> float:
    """Variance lost on one date because the holding is not the best one."""
    source = BranchingSource(note, PASTS, FUTURES, seed, start, end)
    run = simulate(note, source, PASTS * FUTURES, hedge)
    left = (run.payoffs - run.gain).reshape(2, FUTURES // 2, PASTS)
    moves = source.returns().reshape(note.n_assets, 2, FUTURES // 2, PASTS)
    left = left - left.mean(axis=1, keepdims=True)
    first, second = np.einsum("hcg,ahcg->hag", left, moves) / (FUTURES // 2 - 1)
    inverse = np.linalg.inv(return_covariance(note, start, end))
    return float(np.einsum("ag,ab,bg->", first, inverse, second) / PASTS)


def settled_variance(note: WorstOfNote, hedge: Hedge, seeds, split: int):
    """Leftover variance already decided by ``split``, and all of it."""
    known, whole = [], []
    for seed in seeds:
        source = BranchingSource(note, run_r1.BLOCK_PATHS // 2, 2, seed, split)
        run = simulate(note, source, run_r1.BLOCK_PATHS, hedge)
        left = run.payoffs - run.gain
        one, two = (left - left.mean()).reshape(2, -1)
        known.append(np.mean(one * two))
        whole.append(left.var())
    return float(np.mean(known)), float(np.mean(whole))


def split_variance(
    note: WorstOfNote, hedge: Hedge, seed, rounds: int = ROUNDS, blocks: int = BLOCKS
) -> dict:
    """The leftover variance of single paths, split as in the stage's plan."""
    last = len(note.dt)
    intervals = list(zip(hedge.steps, (*hedge.steps[1:], last)))
    names = ("leftover", "fitting_error", "at_observations", "fitting_at_observations")
    values = {name: [] for name in names}
    for number in range(rounds):
        fits = {
            (start, end): fitting_error(
                note, hedge, [*seed, number, 0, start], start, end
            )
            for start, end in intervals
        }
        seeds = [[*seed, number, 1, block] for block in range(blocks)]
        settled, whole = 0.0, []
        for start, end in intervals:
            if end in note.observation_steps:
                before, total = settled_variance(note, hedge, seeds, start)
                after = total
                if end < last:
                    after, _ = settled_variance(note, hedge, seeds, end)
                settled += after - before
                whole.append(total)
        values["leftover"].append(np.mean(whole))
        values["fitting_error"].append(sum(fits.values()))
        values["at_observations"].append(settled)
        values["fitting_at_observations"].append(
            sum(fit for (_, end), fit in fits.items() if end in note.observation_steps)
        )
    values["floor"] = np.subtract(values["leftover"], values["fitting_error"])
    values["floor_at_observations"] = np.subtract(
        values["at_observations"], values["fitting_at_observations"]
    )
    report = {name: float(np.mean(v)) for name, v in values.items()}
    report["standard_errors"] = {
        name: float(np.std(v, ddof=1) / np.sqrt(rounds)) for name, v in values.items()
    }
    report["dates"] = len(hedge.steps)
    report["observations"] = len(note.observation_steps)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--share", type=int, choices=[0, 1], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    rows = []
    # Each share takes one method, with its own draws, so the two are independent.
    name = METHODS[args.share]
    for key, note in cells_of("tune"):
        hedge = load_one(name, model_path(args.models, "tune", name, key))
        row = {"note": key[0], "assets": key[1], "method": name}
        row |= split_variance(note, hedge, [SEED, *key, args.share])
        plain = [SEED, *key, args.share, 2]
        pairs = classical.regression_hedge(note, 262_144, plain, hedge)
        row["pair_factor"] = float(2 * pairs.var() / row["leftover"])
        source = BranchingSource(note, 262_144, 1, plain, 0)
        row["payoff_variance"] = float(simulate(note, source, 262_144).payoffs.var())
        rows.append(row)
        print(json.dumps(row), f"{time.perf_counter() - started:.0f} s", flush=True)
    report = {"rows": rows, "run_seconds": time.perf_counter() - started}
    args.out.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
