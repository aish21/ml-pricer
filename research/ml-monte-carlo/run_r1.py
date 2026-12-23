"""Stage R1: classical methods on the worst-of note. See stages/r1-baselines.md.

Run from the repository root:

    python research/ml-monte-carlo/run_r1.py tune --out <file>
    python research/ml-monte-carlo/run_r1.py reference --half 0 --out <file>
    python research/ml-monte-carlo/run_r1.py compare --reference <file> <file> --out <file>
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

import classical  # noqa: E402
from worst_of import sample_note  # noqa: E402

N_PATHS = 16_384
# Larger blocks fall out of the processor's cache with 10 assets.
BLOCK_PATHS = 8_192
REFERENCE_PATHS = 1_048_576
TUNING_SEED, COMPARISON_SEED = 101, 202
CONFIRMATION_SEED = 303  # Notes for R2's follow-up; nothing is tuned on them.
FIT_STREAM, REFERENCE_STREAM = 1, 2
HEDGES = {
    "first": [(dates, bins) for dates in (12, 24, 48) for bins in (16, 48)],
    "wider": [(48, 8), (48, 16), (96, 8), (96, 16)],
}
SOBOL_PARTS = (1, 3)
# Chosen by the tuning run; see stages/r1-baselines.md.
BEST_HEDGE = (48, 16)
BEST_SOBOL = 1


def notes(seed: int, count: int, sizes: tuple[int, ...]):
    rng = np.random.default_rng(seed)
    builders = [sample_note(rng) for _ in range(count)]
    return [((i, n), build(n)) for i, build in enumerate(builders) for n in sizes]


def comparison_notes():
    return notes(COMPARISON_SEED, 6, (1, 2, 3, 5, 10))


def confirmation_notes():
    return notes(CONFIRMATION_SEED, 6, (2, 3, 5, 10))


def fit(note, seed, dates: int, bins: int):
    parts = max(1, round(dates / len(note.observation_steps)))
    started = time.perf_counter()
    hedge = classical.fit_hedge(note, seed, parts, bins)
    return hedge, time.perf_counter() - started


def measure(cells, methods_for, rounds: int, seed: int):
    """Means, per-path variances and times, methods alternating in each round.

    Sobol runs give a few replicate means each, so variances are pooled over all
    of a method's samples and never taken within one run.
    """
    prepared = [(key, methods_for(key, note)) for key, note in cells]
    samples = {key: {name: [] for name in methods} for key, methods in prepared}
    seconds = {key: {name: [] for name in methods} for key, methods in prepared}
    for round_number in range(rounds):
        for key, methods in prepared:
            names = list(methods)
            shift = round_number % len(names)
            for name in names[shift:] + names[:shift]:
                started = time.perf_counter()
                values = methods[name]([seed, *key, round_number, names.index(name)])
                seconds[key][name].append(time.perf_counter() - started)
                samples[key][name].append(values)
    rows = []
    for key, methods in prepared:
        for name in methods:
            values = np.concatenate(samples[key][name])
            rows.append(
                {
                    "note": key[0],
                    "assets": key[1],
                    "method": name,
                    "mean": float(values.mean()),
                    "standard_error": float(values.std(ddof=1) / np.sqrt(values.size)),
                    "path_variance": float(
                        values.var(ddof=1) * rounds * N_PATHS / values.size
                    ),
                    "seconds": float(np.median(seconds[key][name])),
                }
            )
    base = {
        (r["note"], r["assets"]): r["path_variance"] * r["seconds"]
        for r in rows
        if r["method"] == "terminal"
    }
    for r in rows:
        work = r["path_variance"] * r["seconds"]
        r["speed_up"] = base[r["note"], r["assets"]] / work
    return rows


def geometric_means(rows, by):
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in by), []).append(row["speed_up"])
    return {
        " ".join(map(str, key)): float(np.exp(np.mean(np.log(values))))
        for key, values in groups.items()
    }


def tune(grid: str):
    def methods_for(key, note):
        methods = {"terminal": lambda s: classical.terminal_control(note, N_PATHS, s)}
        for dates, bins in HEDGES[grid]:
            hedge, _ = fit(note, [TUNING_SEED, *key, FIT_STREAM], dates, bins)
            methods[f"hedge-{dates}-{bins}"] = (
                lambda s, h=hedge: classical.regression_hedge(note, N_PATHS, s, h)
            )
        for parts in SOBOL_PARTS:
            methods[f"sobol-{parts}"] = lambda s, p=parts: classical.sobol(
                note, N_PATHS, s, p, replicates=8
            )
        return methods

    rows = measure(notes(TUNING_SEED, 3, (1, 3, 10)), methods_for, 6, TUNING_SEED)
    return {
        "speed_up": geometric_means(rows, ["method"]),
        "by_assets": geometric_means(rows, ["method", "assets"]),
        "rows": rows,
    }


def reference(half: int, cells, seed: int):
    """Half of the paths' cases each, so two processes can share the work."""
    prices = []
    for i, (key, note) in enumerate(cells):
        if i % 2 != half:
            continue
        parts = [
            classical.terminal_control(
                note, 65_536, [seed, *key, chunk, 0, REFERENCE_STREAM]
            )
            for chunk in range(REFERENCE_PATHS // 65_536)
        ]
        values = np.concatenate(parts)
        prices.append(
            {
                "note": key[0],
                "assets": key[1],
                "price": float(values.mean()),
                "standard_error": float(values.std(ddof=1) / np.sqrt(values.size)),
            }
        )
    return {"prices": prices}


def in_blocks(estimate):
    """The same work in blocks, so every method gets the same use of the cache."""

    def run(seed):
        blocks = range(N_PATHS // BLOCK_PATHS)
        return np.concatenate([estimate([*seed, block]) for block in blocks])

    return run


def intervals_over_notes(rows):
    """95% bootstrap interval of each geometric mean, resampling notes."""
    rng = np.random.default_rng(COMPARISON_SEED)
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(f"{row['assets']} {row['method']}", []).append(
            np.log(row["speed_up"])
        )
    result = {}
    for name, values in groups.items():
        picks = rng.integers(0, len(values), (10_000, len(values)))
        means = np.exp(np.array(values)[picks].mean(axis=1))
        result[name] = [float(v) for v in np.percentile(means, [2.5, 97.5])]
    return result


def bias_report(rows, reference_files: list[Path]) -> dict:
    """Each method's distance from the reference price, corrected for the count."""
    truth = {
        (p["note"], p["assets"]): p
        for path in reference_files
        for p in json.loads(path.read_text(encoding="utf-8"))["prices"]
    }
    for r in rows:
        p = truth[r["note"], r["assets"]]
        error = np.hypot(r["standard_error"], p["standard_error"])
        r["z"] = (r["mean"] - p["price"]) / error
    limit = float(norm.ppf(1 - 0.05 / 2 / len(rows)))
    worst = max(abs(r["z"]) for r in rows)
    return {
        "largest_z": worst,
        "z_limit": limit,
        "unbiased": bool(worst <= limit),
    }


def compare(reference_files: list[Path], rounds: int = 24):
    fit_seconds = {}

    def methods_for(key, note):
        seed = [COMPARISON_SEED, *key, FIT_STREAM]
        hedge, fit_seconds[key] = fit(note, seed, *BEST_HEDGE)
        methods = {
            "terminal": lambda s: classical.terminal_control(note, BLOCK_PATHS, s),
            "hedge": lambda s: classical.regression_hedge(note, BLOCK_PATHS, s, hedge),
            "sobol": lambda s: classical.sobol(
                note, BLOCK_PATHS, s, BEST_SOBOL, replicates=1
            ),
        }
        return {name: in_blocks(estimate) for name, estimate in methods.items()}

    cells = comparison_notes()
    rows = measure(cells, methods_for, rounds, COMPARISON_SEED + 1)
    return {
        "speed_up": geometric_means(rows, ["assets", "method"]),
        "speed_up_interval": intervals_over_notes(rows),
        **bias_report(rows, reference_files),
        "fit_seconds": [
            {"note": k[0], "assets": k[1], "seconds": v} for k, v in fit_seconds.items()
        ],
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["tune", "reference", "compare"])
    parser.add_argument("--grid", choices=sorted(HEDGES), default="first")
    parser.add_argument("--half", type=int, choices=[0, 1])
    parser.add_argument("--new-notes", action="store_true")
    parser.add_argument("--reference", type=Path, nargs=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.mode == "tune":
        report = tune(args.grid)
    elif args.mode == "reference":
        cells, seed = comparison_notes(), COMPARISON_SEED
        if args.new_notes:
            cells, seed = confirmation_notes(), CONFIRMATION_SEED
        report = reference(args.half, cells, seed)
    else:
        report = compare(args.reference)
    report["run_seconds"] = time.perf_counter() - started
    text = json.dumps(report, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
