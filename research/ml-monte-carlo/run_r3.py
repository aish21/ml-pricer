"""Stage R3a, part 2: do learned squares beat R2's network, and the same squares
fitted by regression? See stages/r3a-value-function.md.

Run from the repository root. ``fit`` needs PyTorch and skips fits already in the
folder. ``score`` is timed, needs only NumPy, and should run alone.

    python research/ml-monte-carlo/run_r3.py fit tune --family network --workers 4 --models <folder>
    python research/ml-monte-carlo/run_r3.py score tune --models <folder> --out <file>
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np

import classical
import run_r2
from network_hedge import in_logs, load, save

HIDDEN, STEPS = (8, 8), 3_600
# What it trades and its hedge dates.
NETWORKS = {
    "net-log": ("log", 96),
    "net-square": ("square", 96),
    "net-square-48": ("square", 48),
}
LONG_HEDGES = {"long-log": "log", "long-square": "square"}
LONG_DATES, LONG_BINS, _ = run_r2.LONG_HEDGES["long-48-96-longer"]
# 16.8 million paths. Tuning used 64 chunks, which was too few; see the plan.
LONG_CHUNKS = 256
R2_NETWORK, R2_LONG = run_r2.CHOSEN["confirm"]
SEEDS = {"tune": run_r1.TUNING_SEED, "confirm": 606}
# The network the tuning run chose; see stages/r3a-value-function.md.
CHOSEN = "net-square"
REFERENCE_PATHS = 8 * run_r1.REFERENCE_PATHS


def cells_of(mode: str):
    if mode == "tune":
        return run_r1.notes(SEEDS[mode], 3, (3, 10))
    return run_r1.notes(SEEDS[mode], 6, (3, 5, 10))


def methods_of(mode: str) -> dict[str, list[str]]:
    if mode == "tune":  # R2's two were fitted on these notes in R2.
        networks, long_hedges = [*NETWORKS, R2_NETWORK], [*LONG_HEDGES, R2_LONG]
    else:
        networks, long_hedges = [CHOSEN, R2_NETWORK], [*LONG_HEDGES]
    return {"network": networks, "long": long_hedges}


def fit_one(name: str, mode: str, key, note, path: Path) -> str:
    seed = [SEEDS[mode], *key]
    if name in NETWORKS:
        from train_network import fit_network

        form, dates = NETWORKS[name]
        parts = run_r2.parts_for(note, dates)
        # R2's seed, so that networks see the same paths and start alike.
        seed = [*seed, run_r2.NETWORK_STREAM]
        hedge, report = fit_network(note, seed, parts, HIDDEN, STEPS, form)
        save(path, hedge)
    elif name == "long-square":  # Fits long-log from the same pass.
        started = time.perf_counter()
        seed = [*seed, run_r2.LONG_STREAM]
        parts = run_r2.parts_for(note, LONG_DATES)
        first = classical.fit_hedge(note, seed, parts, LONG_BINS, "square")
        equations = classical.normal_equations(note, first, [*seed, 1], LONG_CHUNKS)
        for other, form in LONG_HEDGES.items():
            blank = classical.blank_hedge(note, parts, LONG_BINS, form)
            fitted = classical.solve_hedge(blank, *equations)
            np.savez(
                run_r2.model_path(path.parent, mode, other, key),
                exposure=fitted.exposure,
            )
        report = {"seconds": time.perf_counter() - started}
    else:
        report = run_r2.fit_one(name, note, key, SEEDS[mode], path)
    path.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")
    return f"{path.stem} {report['seconds']:.0f} s"


def load_one(name: str, note, path: Path):
    if name in run_r2.NETWORKS or name in run_r2.LONG_HEDGES:
        return run_r2.load_one(name, path)
    if name in NETWORKS:
        return in_logs(note, load(path))
    parts = run_r2.parts_for(note, LONG_DATES)
    blank = classical.blank_hedge(note, parts, LONG_BINS, LONG_HEDGES[name])
    with np.load(path) as stored:
        return replace(blank, exposure=stored["exposure"])


def fit(mode: str, folder: Path, family: str, workers: int) -> None:
    """Independent fits, one thread each, longest first."""
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [
        (name, mode, key, note, path)
        for key, note in sorted(cells_of(mode), key=lambda cell: -cell[0][1])
        for name in methods_of(mode)[family]
        if name != "long-log"
        and not (path := run_r2.model_path(folder, mode, name, key)).exists()
    ]
    with ProcessPoolExecutor(workers) as pool:
        for done in as_completed([pool.submit(fit_one, *job) for job in jobs]):
            print(done.result(), flush=True)


def references(mode: str, workers: int) -> dict:
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(run_r1.reference_price, *cell, SEEDS[mode], REFERENCE_PATHS)
            for cell in cells_of(mode)
        ]
        return {"prices": [job.result() for job in jobs]}


def score(mode: str, folder: Path, reference: Path | None, rounds: int) -> dict:
    block, names = run_r1.BLOCK_PATHS, sum(methods_of(mode).values(), [])

    def methods_for(key, note):
        methods = {"terminal": lambda s: classical.terminal_control(note, block, s)}
        for name in names:
            hedge = load_one(name, note, run_r2.model_path(folder, mode, name, key))
            methods[name] = lambda s, h=hedge: classical.regression_hedge(
                note, block, s, h
            )
        return {name: run_r1.in_blocks(estimate) for name, estimate in methods.items()}

    rows = run_r1.measure(
        cells_of(mode), methods_for, rounds, SEEDS[mode] + run_r2.PATH_STREAM
    )
    report = {
        "speed_up": run_r1.geometric_means(rows, ["method", "assets"]),
        "overall": run_r1.geometric_means(rows, ["method"]),
        "fits": {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(folder.glob(f"{mode}-*.json"))
        },
        "rows": rows,
    }
    if mode == "confirm":
        rivals = methods_of(mode)["long"]
        report["against_r2_network"] = run_r2.ratio_intervals(
            rows, CHOSEN, [R2_NETWORK]
        )
        report["against_best_classical"] = run_r2.ratio_intervals(rows, CHOSEN, rivals)
        report |= run_r1.bias_report(rows, [reference])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["fit", "reference", "score"])
    parser.add_argument("mode", choices=sorted(SEEDS))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--family", choices=["network", "long"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.action == "fit":
        fit(args.mode, args.models, args.family, args.workers)
        print(f"{time.perf_counter() - started:.0f} s in all", flush=True)
        return
    if args.action == "reference":
        report = references(args.mode, args.workers)
    else:
        report = score(args.mode, args.models, args.reference, args.rounds)
    report["run_seconds"] = time.perf_counter() - started
    text = json.dumps(report, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    shown = {k: v for k, v in report.items() if k not in ("rows", "fits")}
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
