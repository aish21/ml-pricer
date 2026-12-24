"""Stage R3a, part 1: where is the variance a hedge leaves? See stages/.

Run from the repository root. Uses the hedges R2 trained and trains nothing.
All variances are of antithetic pair means after the final-price controls.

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
PASTS, FUTURES = 8, 512
ROUNDS, BLOCKS = 4, 8  # Each block is 2,048 pairs of runs.
PILOT_PAIRS = 65_536
PARTS = ("linear", "curved", "jumps", "other")


class BranchingSource:
    """Mirrored pairs in groups with one past up to ``split`` and separate futures.

    Copy ``c`` of group ``g`` is pair ``g + groups * c``. ``normals`` is each
    pair's total move from ``split`` to ``end``, as independent unit normals.
    """

    def __init__(
        self, note: WorstOfNote, groups: int, copies: int, seed, split: int, end=0
    ) -> None:
        self.note, self.groups, self.copies = note, groups, copies
        self.rng = classical.generator(seed)
        self.split, self.end = split, end
        self.normals = np.zeros((note.n_assets, groups * copies))

    def increment(self, step: int, x: np.ndarray) -> np.ndarray:
        # Every pair is always drawn, so two splits share most of their draws.
        z = self.rng.standard_normal((self.note.n_assets, self.groups * self.copies))
        if step < self.split:
            z = np.tile(z[:, : self.groups], self.copies)
        elif step < self.end:
            span = self.note.times[self.end] - self.note.times[self.split]
            self.normals += np.sqrt(self.note.dt[step] / span) * z
        move = np.sqrt(self.note.dt[step]) * (self.note.cholesky @ z)
        return np.concatenate([move, -move], axis=1)

    def called_share(self, number: int, worst: np.ndarray) -> np.ndarray:
        return worst >= self.note.log_autocall[number]


def pair_leftover(note: WorstOfNote, hedge: Hedge, source, controls) -> np.ndarray:
    run = simulate(note, source, 2 * source.groups * source.copies, hedge)
    return classical.pair_means(run.payoffs - run.gain - controls @ run.terminal)


def fit_controls(note: WorstOfNote, hedge: Hedge, seed) -> np.ndarray:
    """The engine's final-price coefficients, on paths used for nothing else."""
    run = simulate(
        note, BranchingSource(note, PILOT_PAIRS, 1, seed, 0), 2 * PILOT_PAIRS, hedge
    )
    left = classical.pair_means(run.payoffs - run.gain)
    terminal = classical.pair_means(run.terminal)
    centred = terminal - terminal.mean(axis=1, keepdims=True)
    return np.linalg.solve(centred @ centred.T, centred @ left)


def curved_terms(z: np.ndarray) -> np.ndarray:
    """Every product of two normals, scaled to be uncorrelated with variance 1."""
    rows, columns = np.triu_indices(len(z))
    products = z[rows] * z[columns]
    squares = rows == columns
    products[squares] = (products[squares] - 1) / np.sqrt(2)
    return products


def explained(left: np.ndarray, terms: np.ndarray, pasts: int) -> float:
    """Average variance of ``left`` that ``terms`` explain, given the past.

    ``terms`` are uncorrelated with variance 1. Two halves of the futures are
    multiplied, so noise in the estimated coefficients does not add to it.
    """
    half = left.size // pasts // 2
    left = left.reshape(2, half, pasts)
    left = left - left.mean(axis=1, keepdims=True)
    terms = terms.reshape(len(terms), 2, half, pasts)
    first, second = np.einsum("hcg,ahcg->hag", left, terms) / (half - 1)
    return float((first * second).sum() / pasts)


def settled_variance(note, hedge, controls, seeds, split: int):
    """Leftover variance already decided by ``split``, and all of it."""
    known, whole = [], []
    for seed in seeds:
        source = BranchingSource(note, run_r1.BLOCK_PATHS // 4, 2, seed, split)
        left = pair_leftover(note, hedge, source, controls)
        one, two = (left - left.mean()).reshape(2, -1)
        known.append(np.mean(one * two))
        whole.append(left.var())
    return float(np.mean(known)), float(np.mean(whole))


def one_round(note, hedge, controls, seed, blocks: int) -> dict:
    """One independent estimate of every part of the leftover variance."""
    last = len(note.dt)
    linear, curved, smooth_at_observations = 0.0, 0.0, 0.0
    at_observations, whole = 0.0, []
    for start, end in zip(hedge.steps, (*hedge.steps[1:], last)):
        source = BranchingSource(note, PASTS, FUTURES, [*seed, 0, start], start, end)
        left = pair_leftover(note, hedge, source, controls)
        one = explained(left, source.normals, PASTS)
        two = explained(left, curved_terms(source.normals), PASTS)
        linear, curved = linear + one, curved + two
        if end in note.observation_steps:
            smooth_at_observations += one + two
            seeds = [[*seed, 1, block] for block in range(blocks)]
            before, total = settled_variance(note, hedge, controls, seeds, start)
            after = total
            if end < last:
                after, _ = settled_variance(note, hedge, controls, seeds, end)
            at_observations += after - before
            whole.append(total)
    leftover, jumps = np.mean(whole), at_observations - smooth_at_observations
    return {
        "leftover": leftover,
        "linear": linear,
        "curved": curved,
        "jumps": jumps,
        "other": leftover - linear - curved - jumps,
    }


def split_variance(note, hedge, seed, rounds: int = ROUNDS, blocks: int = BLOCKS):
    controls = fit_controls(note, hedge, [*seed, rounds])
    runs = [
        one_round(note, hedge, controls, [*seed, number], blocks)
        for number in range(rounds)
    ]
    report = {name: float(np.mean([r[name] for r in runs])) for name in runs[0]}
    report["standard_errors"] = {
        name: float(np.std([r[name] for r in runs], ddof=1) / np.sqrt(rounds))
        for name in runs[0]
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--share", type=int, choices=[0, 1], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    rows = []
    name = METHODS[args.share]
    for key, note in cells_of("tune"):
        hedge = load_one(name, model_path(args.models, "tune", name, key))
        row = {"note": key[0], "assets": key[1], "method": name}
        row |= split_variance(note, hedge, [SEED, *key, args.share])
        rows.append(row)
        shares = " ".join(f"{p} {row[p] / row['leftover']:.0%}" for p in PARTS)
        print(key, name, shares, f"{time.perf_counter() - started:.0f} s", flush=True)
    report = {"rows": rows, "run_seconds": time.perf_counter() - started}
    args.out.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
