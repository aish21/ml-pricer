"""Stage R2: does a learned hedge beat the best classical one? See stages/.

Run from the repository root. ``fit`` needs PyTorch and stops starting new fits
after ``--minutes``; run it again to carry on. ``score`` is timed, needs only
NumPy, and should run alone.

    python research/ml-monte-carlo/run_r2.py fit tune --share 0 --models <folder>
    python research/ml-monte-carlo/run_r2.py score tune --models <folder> --out <file>
"""

import argparse
import json
import time
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np

import classical
from network_hedge import load, save
from worst_of import BinnedHedge

# Hidden units, hedge dates, training steps.
NETWORKS = {
    "net-8-48": ((8, 8), 48, 1_200),
    "net-16-48": ((16, 16), 48, 1_200),
    "net-8-96": ((8, 8), 96, 1_200),
    "net-8-96-longer": ((8, 8), 96, 3_600),
    "net-8-192": ((8, 8), 192, 1_200),
    "net-8-192-longer": ((8, 8), 192, 2_400),
}
# Hedge dates, bins, chunks of 65,536 paths.
LONG_HEDGES = {
    "long-16-48": (48, 16, 32),
    "long-48-48": (48, 48, 32),
    "long-48-96": (96, 48, 32),
    "long-48-48-longer": (48, 48, 64),
    "long-48-96-longer": (96, 48, 64),
}
# The network and long hedge each tuning run chose; see stages/r2-learned-hedge.md.
CHOSEN = {
    "compare": ("net-8-96", "long-48-48"),
    "confirm": ("net-8-96-longer", "long-48-96-longer"),
}
SEEDS = {
    "tune": run_r1.TUNING_SEED,
    "compare": run_r1.COMPARISON_SEED,
    "confirm": run_r1.CONFIRMATION_SEED,
}
NETWORK_STREAM, LONG_STREAM, PATH_STREAM = 3, 4, 5


def cells_of(mode: str):
    if mode == "tune":
        return run_r1.notes(run_r1.TUNING_SEED, 3, (1, 3, 10))
    if mode == "compare":
        return run_r1.comparison_notes()
    return run_r1.confirmation_notes()


def candidates(mode: str) -> tuple[str, ...]:
    if mode == "tune":
        return (*NETWORKS, *LONG_HEDGES)
    return CHOSEN[mode]


def parts_for(note, dates: int) -> int:
    return max(1, round(dates / len(note.observation_steps)))


def fit_one(name: str, note, key, note_seed: int, path: Path) -> dict:
    if name in NETWORKS:
        from train_network import fit_network

        hidden, dates, steps = NETWORKS[name]
        seed = [note_seed, *key, NETWORK_STREAM]
        parts = parts_for(note, dates)
        hedge, report = fit_network(note, seed, parts, hidden, steps)
        save(path, hedge)
        return report
    started = time.perf_counter()
    dates, bins, chunks = LONG_HEDGES[name]
    seed = [note_seed, *key, LONG_STREAM]
    first = classical.fit_hedge(note, seed, parts_for(note, dates), bins)
    hedge = classical.refit_hedge(note, first, [*seed, 1], chunks)
    np.savez(
        path,
        steps=np.array(hedge.steps),
        exposure=hedge.exposure,
        grid=np.array([hedge.low, hedge.width]),
    )
    return {"seconds": time.perf_counter() - started}


def load_one(name: str, path: Path):
    if name in NETWORKS:
        return load(path)
    with np.load(path) as stored:
        low, width = map(float, stored["grid"])
        steps = tuple(int(step) for step in stored["steps"])
        bins = LONG_HEDGES[name][1]
        return BinnedHedge(steps, low, width, bins, stored["exposure"])


def model_path(folder: Path, mode: str, name: str, key) -> Path:
    return folder / f"{mode}-{name}-{key[0]}-{key[1]}.npz"


def fit(mode: str, folder: Path, share: int, minutes: float) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    started, left = time.perf_counter(), 0
    # Sorted by size and name, so the two shares get similar work.
    jobs = [(n, key, note) for key, note in cells_of(mode) for n in candidates(mode)]
    jobs.sort(key=lambda job: (-job[2].n_assets, job[0]))
    for name, key, note in jobs[share::2]:
        path = model_path(folder, mode, name, key)
        if path.exists():
            continue
        if time.perf_counter() - started > 60 * minutes:
            left += 1
            continue
        report = fit_one(name, note, key, SEEDS[mode], path)
        path.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")
        print(path.stem, f"{report['seconds']:.0f} s", flush=True)
    print(f"share {share}: {left} fits left", flush=True)


def ratio_intervals(rows, method: str, rivals: list[str]) -> dict:
    """Speed-up of ``method`` over the best rival at each basket size.

    The best rival is the one with the higher geometric mean at that size. The
    interval is a 95% bootstrap over notes of the paired ratios.
    """
    rng = np.random.default_rng(run_r1.COMPARISON_SEED)
    logs = {(r["method"], r["assets"], r["note"]): np.log(r["speed_up"]) for r in rows}
    result = {}
    for assets in sorted({r["assets"] for r in rows}):
        numbers = sorted({r["note"] for r in rows})

        def of(name, assets=assets, numbers=numbers):
            return np.array([logs[name, assets, i] for i in numbers])

        rival = max(rivals, key=lambda name: of(name).mean())
        gaps = of(method) - of(rival)
        picks = rng.integers(0, len(gaps), (10_000, len(gaps)))
        low, high = np.exp(np.percentile(gaps[picks].mean(axis=1), [2.5, 97.5]))
        result[str(assets)] = {
            "rival": rival,
            "ratio": float(np.exp(gaps.mean())),
            "interval": [float(low), float(high)],
        }
    return result


def score(mode: str, folder: Path, references: list[Path], rounds: int) -> dict:
    block = run_r1.BLOCK_PATHS
    names = candidates(mode)

    def methods_for(key, note):
        seed = [SEEDS[mode], *key, run_r1.FIT_STREAM]
        hedges = {"hedge": run_r1.fit(note, seed, *run_r1.BEST_HEDGE)[0]}
        for name in names:
            hedges[name] = load_one(name, model_path(folder, mode, name, key))
        methods = {"terminal": lambda s: classical.terminal_control(note, block, s)}
        for name, hedge in hedges.items():
            methods[name] = lambda s, h=hedge: classical.regression_hedge(
                note, block, s, h
            )
        return {name: run_r1.in_blocks(estimate) for name, estimate in methods.items()}

    rows = run_r1.measure(
        cells_of(mode), methods_for, rounds, SEEDS[mode] + PATH_STREAM
    )
    fits = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(folder.glob(f"{mode}-*.json"))
    }
    report = {
        "speed_up": run_r1.geometric_means(rows, ["method", "assets"]),
        "overall": run_r1.geometric_means(rows, ["method"]),
        "fits": fits,
        "rows": rows,
    }
    if mode != "tune":
        network, long_hedge = CHOSEN[mode]
        report["speed_up_interval"] = run_r1.intervals_over_notes(rows)
        report["against_best_classical"] = ratio_intervals(
            rows, network, ["hedge", long_hedge]
        )
        report |= run_r1.bias_report(rows, references)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["fit", "score"])
    parser.add_argument("mode", choices=sorted(SEEDS))
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--share", type=int, choices=[0, 1], default=0)
    parser.add_argument("--minutes", type=float, default=6.0)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--reference", type=Path, nargs=2, default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.mode, args.models, args.share, args.minutes)
        return
    started = time.perf_counter()
    report = score(args.mode, args.models, args.reference, args.rounds)
    report["run_seconds"] = time.perf_counter() - started
    text = json.dumps(report, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    shown = {k: v for k, v in report.items() if k not in ("rows", "fits")}
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
