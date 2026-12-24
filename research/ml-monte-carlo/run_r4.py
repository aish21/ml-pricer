"""Stage R4: one network for many notes. See stages/r4-one-network.md.

Run from the repository root. ``train`` needs PyTorch. ``score`` is timed, needs only
NumPy, and should run alone.

    python research/ml-monte-carlo/run_r4.py train full --models <folder>
    python research/ml-monte-carlo/run_r4.py score --models <folder> --per-note <R3a's folder> --out <file>
"""

import argparse
import json
import time
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np

import classical
import run_r2
import run_r3
from general_hedge import VERSIONS, Generator

SEED = 808
PATH_STREAM = 40  # Keeps this stage's paths apart from R3a's on the same notes.
CHECK_SIZES, CHECK_STEPS = (3,), 25_000


def train(version: str, folder: Path) -> None:
    from train_general import train as fit

    folder.mkdir(parents=True, exist_ok=True)
    generator, report = fit(version, [SEED], CHECK_STEPS, CHECK_SIZES)
    generator.save(folder / f"{version}.npz")
    text = json.dumps(report)
    (folder / f"{version}.json").write_text(text, encoding="utf-8")


def score(folder: Path, per_note: Path, rounds: int) -> dict:
    """The generator runs once for each 16,384 paths and its time is counted."""
    block = run_r1.BLOCK_PATHS
    generators = {name: Generator.load(folder / f"{name}.npz") for name in VERSIONS}
    writing = {name: [] for name in VERSIONS}

    def methods_for(key, note):
        path = run_r2.model_path(per_note, "tune", run_r3.CHOSEN, key)
        own = run_r3.load_one(run_r3.CHOSEN, note, path)

        def hedged(hedge):
            return run_r1.in_blocks(
                lambda s: classical.regression_hedge(note, block, s, hedge)
            )

        def general(name):
            def estimate(seed):
                started = time.perf_counter()
                hedge = generators[name].hedge_for(note)
                writing[name].append(time.perf_counter() - started)
                return hedged(hedge)(seed)

            return estimate

        engine = run_r1.in_blocks(lambda s: classical.terminal_control(note, block, s))
        return {
            "terminal": engine,
            "per-note": hedged(own),
            **{name: general(name) for name in VERSIONS},
        }

    cells = [cell for cell in run_r3.cells_of("tune") if cell[0][1] in CHECK_SIZES]
    seed = run_r3.SEEDS["tune"] + PATH_STREAM
    rows = run_r1.measure(cells, methods_for, rounds, seed)
    speed_up = run_r1.geometric_means(rows, ["method"])
    return {
        "speed_up": speed_up,
        "share_kept": {
            name: speed_up[name] / speed_up["per-note"] for name in VERSIONS
        },
        "generator_ms": {n: 1e3 * float(np.median(t)) for n, t in writing.items()},
        "training": {
            name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
            for name in VERSIONS
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    training = actions.add_parser("train")
    training.add_argument("version", choices=list(VERSIONS))
    scoring = actions.add_parser("score")
    scoring.add_argument("--per-note", type=Path, required=True)
    scoring.add_argument("--rounds", type=int, default=24)
    scoring.add_argument("--out", type=Path, required=True)
    for action in (training, scoring):
        action.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        train(args.version, args.models)
        return
    started = time.perf_counter()
    report = score(args.models, args.per_note, args.rounds)
    report["run_seconds"] = time.perf_counter() - started
    text = json.dumps(report, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    shown = {k: v for k, v in report.items() if k not in ("rows", "training")}
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
