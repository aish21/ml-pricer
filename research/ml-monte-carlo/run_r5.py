"""The sealed audit of the network that serves many notes: step 3 of
stages/r4-one-network.md. The ``sealed`` notes are for one run only.

Run from the repository root. ``time`` should run alone.

    python research/ml-monte-carlo/run_r5.py price sealed --workers 5 --out <prices>
    python research/ml-monte-carlo/run_r5.py time sealed --out <timings>
    python research/ml-monte-carlo/run_r5.py verdict <timings> <prices> --out <file>
"""

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np
from scipy.stats import norm

import classical
import run_r2
import run_r4
from general_hedge import Generator
from worst_of import WIDE, sample_note

MODEL = run_r1.HERE / "models" / "general.npz"
SEEDS = {"practice": run_r4.RANGE_SEED, "sealed": 909}
SIZES, GATED_SIZES = (2, 3, 5, 10), (3, 5, 10)
SEALED_NOTES = 30
TARGETS = (0.001, 0.0005)  # 95% half-widths.
Z = 1.96
BLOCK = run_r1.BLOCK_PATHS

# (what it trades, hedge dates, paths it is fitted on)
QUICK_HEDGES = {
    f"quick-{form}-{dates}-{paths}": (form, dates, paths)
    for form in ("log", "square")
    for dates in (12, 48)
    for paths in (8_192, 32_768)
}
QUICK_BINS, FIT_REPEATS = 8, 3

REFERENCE_PATHS, NETWORK_PATHS = 2**23, 2**21
COVERAGE_NOTES, COVERAGE_RUNS, COVERAGE_TARGET = 25, 4, 0.001
FIT, REFERENCE, NETWORK, COVERAGE = range(1, 5)  # Random streams.

MIN_SPEED_UP, MIN_COVERAGE, MAX_LOSERS_SHARE = 2.0, 0.92, 0.05


def cells_of(group: str, count: int):
    rng = np.random.default_rng(SEEDS[group])
    builders = [sample_note(rng, within=WIDE) for _ in range(count)]
    return [((i, n), make(n)) for i, make in enumerate(builders) for n in SIZES]


def fit_quick(note, seed, form: str, dates: int, paths: int):
    """A hedge fitted when the request arrives. Squares need a second pass."""
    parts = run_r2.parts_for(note, dates)
    hedge = classical.fit_hedge(note, seed, parts, QUICK_BINS, form, paths)
    if form == "square":
        hedge = classical.refit_hedge(note, hedge, [*seed, 1], 2, paths)
    return hedge


def timed(action, repeats: int):
    """The last result and the median seconds."""
    seconds = []
    for number in range(repeats):
        started = time.perf_counter()
        result = action(number)
        seconds.append(time.perf_counter() - started)
    return result, float(np.median(seconds))


def time_case(network: Generator, group: str, key, note, rounds: int) -> list[dict]:
    """Variance, seconds for each block, and one-off seconds, for every method."""
    seed = [SEEDS[group], *key]
    hedges = {"network": timed(lambda _: network.hedge_for(note), 2 * FIT_REPEATS)}
    for name, settings in QUICK_HEDGES.items():
        hedges[name] = timed(
            lambda i, s=settings: fit_quick(note, [*seed, FIT, i], *s), FIT_REPEATS
        )
    methods = {"terminal": lambda s: classical.terminal_control(note, BLOCK, s)}
    for name, (hedge, _) in hedges.items():
        methods[name] = lambda s, h=hedge: classical.regression_hedge(note, BLOCK, s, h)
    methods = {name: run_r1.in_blocks(method) for name, method in methods.items()}
    rows = run_r1.measure([(key, note)], lambda *_: methods, rounds, SEEDS[group])
    for row in rows:
        row["seconds"] *= BLOCK / run_r1.N_PATHS
        row["setup"] = hedges.get(row["method"], (None, 0.0))[1]
    return rows


def time_methods(group: str, count: int, rounds: int) -> list[dict]:
    network, rows = Generator.load(MODEL), []
    for key, note in cells_of(group, count):
        rows += time_case(network, group, key, note, rounds)
        print(*key, flush=True)
    return rows


def sampled(estimate, seed, paths: int) -> tuple[float, float]:
    """Mean and standard error over blocks of paths."""
    values = np.concatenate([estimate([*seed, i]) for i in range(paths // BLOCK)])
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size))


def priced_to_target(estimate, seed) -> tuple[float, float]:
    """Stops when its own error bar is small enough, as the app does."""
    blocks = [estimate([*seed, 0])]
    while True:
        blocks.append(estimate([*seed, len(blocks)]))
        values = np.concatenate(blocks)
        half_width = Z * values.std(ddof=1) / np.sqrt(values.size)
        if half_width <= COVERAGE_TARGET:
            return float(values.mean()), float(half_width)


def price_case(group: str, key, note) -> dict:
    """A long engine run, a separate network run, and runs that test the error bar."""
    seed = [SEEDS[group], *key]
    hedge = Generator.load(MODEL).hedge_for(note)

    def network(s):
        return classical.regression_hedge(note, BLOCK, s, hedge)

    price, price_error = sampled(
        lambda s: classical.terminal_control(note, BLOCK, s),
        [*seed, REFERENCE],
        REFERENCE_PATHS,
    )
    mean, error = sampled(network, [*seed, NETWORK], NETWORK_PATHS)
    covered = []
    for run in range(COVERAGE_RUNS if key[0] < COVERAGE_NOTES else 0):
        found, half_width = priced_to_target(network, [*seed, COVERAGE, run])
        covered.append(bool(abs(found - price) <= half_width))
    return {
        "note": key[0],
        "assets": key[1],
        "price": price,
        "price_error": price_error,
        "network": mean,
        "network_error": error,
        "covered": covered,
    }


def price_cases(group: str, count: int, workers: int) -> list[dict]:
    cells = sorted(cells_of(group, count), key=lambda cell: -cell[0][1])
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(price_case, group, *cell) for cell in cells]
        return [job.result() for job in jobs]


def seconds_to(row: dict, target: float) -> float:
    paths = row["path_variance"] * (Z / target) ** 2
    return row["setup"] + max(1, math.ceil(paths / BLOCK)) * row["seconds"]


def ratios_to_rival(rows, target: float, assets: int, rivals=None) -> np.ndarray:
    """For each note, the fastest rival's time over the network's."""
    times: dict[int, dict[str, float]] = {}
    for row in rows:
        if row["assets"] == assets:
            of_note = times.setdefault(row["note"], {})
            of_note[row["method"]] = seconds_to(row, target)
    return np.array(
        [
            min(
                t
                for name, t in of.items()
                if name in (rivals or of.keys() - {"network"})
            )
            / of["network"]
            for of in times.values()
        ]
    )


def mean_and_interval(ratios: np.ndarray) -> dict:
    """The geometric mean, and its 95% bootstrap interval over notes."""
    logs, rng = np.log(ratios), np.random.default_rng(0)
    picks = rng.integers(0, len(logs), (10_000, len(logs)))
    low, high = np.exp(np.percentile(logs[picks].mean(axis=1), [2.5, 97.5]))
    return {"ratio": float(np.exp(logs.mean())), "interval": [float(low), float(high)]}


def verdict(timings: list[dict], prices: list[dict]) -> dict:
    """Rules 1 to 4. Rule 5 needs the app's code, which does not exist yet."""
    cases = {(p["note"], p["assets"]) for p in prices}
    if cases != {(r["note"], r["assets"]) for r in timings} or len(cases) != len(
        prices
    ):
        raise ValueError("The timings and the prices are not of the same cases.")

    def compared(rivals=None):
        return {
            f"{n} stocks, {target}": mean_and_interval(
                ratios_to_rival(timings, target, n, rivals)
            )
            for target in TARGETS
            for n in SIZES
        }

    speed = compared()
    gated = [f"{n} stocks, {target}" for target in TARGETS for n in GATED_SIZES]
    engine_ratios = np.array(
        [
            np.concatenate(
                [ratios_to_rival(timings, t, n, ("terminal",)) for n in SIZES]
            )
            for t in TARGETS
        ]
    )
    losers = int((engine_ratios.min(axis=0) < 1).sum())
    distances = [
        abs(p["network"] - p["price"])
        / math.hypot(p["network_error"], p["price_error"])
        for p in prices
    ]
    limit = float(norm.ppf(1 - 0.05 / 2 / len(prices)))
    covered = [run for p in prices for run in p["covered"]]
    rules = {
        "speed": all(speed[name]["interval"][0] >= MIN_SPEED_UP for name in gated),
        "no_bias": max(distances) <= limit,
        "honest_error_bars": float(np.mean(covered)) >= MIN_COVERAGE,
        "few_losers": losers <= MAX_LOSERS_SHARE * len(prices),
    }
    return {
        "passed": all(rules.values()),
        "rules": rules,
        "speed_up_over_rival": speed,
        "speed_up_over_engine": compared(("terminal",)),
        "largest_distance": max(distances),
        "distance_limit": limit,
        "coverage": float(np.mean(covered)),
        "coverage_runs": len(covered),
        "slower_than_engine": losers,
        "cases": len(prices),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("price", "time"):
        action = actions.add_parser(name)
        action.add_argument("group", choices=sorted(SEEDS))
        action.add_argument("--notes", type=int, default=SEALED_NOTES)
        action.add_argument("--workers", type=int, default=1)
        action.add_argument("--rounds", type=int, default=8)
    decide = actions.add_parser("verdict")
    decide.add_argument("timings", type=Path)
    decide.add_argument("prices", type=Path)
    for action in actions.choices.values():
        action.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.action == "verdict":
        files = (args.timings, args.prices)
        report = verdict(
            *(json.loads(f.read_text(encoding="utf-8"))["rows"] for f in files)
        )
        print(json.dumps(report, indent=1))
    else:
        if args.action == "time":
            rows = time_methods(args.group, args.notes, args.rounds)
        else:
            rows = price_cases(args.group, args.notes, args.workers)
        report = {
            "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            "run_seconds": time.perf_counter() - started,
            "rows": rows,
        }
    text = json.dumps(report, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
