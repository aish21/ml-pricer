"""Stage R4: one network for many notes. See stages/r4-one-network.md.

Run from the repository root. Every action here is timed and should run alone.

    python research/ml-monte-carlo/run_r4.py engine --models <R3a's folder> --out <file>
"""

import argparse
import json
import time
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1

import classical
import run_r2
import run_r3

PATH_STREAM = 40  # Keeps this stage's paths apart from R3a's on the same notes.


def engine(folder: Path, rounds: int) -> dict:
    """Step 0: what does it save to stop simulating paths that have been called?"""
    block = run_r1.BLOCK_PATHS

    def methods_for(key, note):
        path = run_r2.model_path(folder, "tune", run_r3.CHOSEN, key)
        hedge = run_r3.load_one(run_r3.CHOSEN, note, path)
        methods = {}
        for end, drop in (("", False), ("-drop", True)):
            methods["terminal" + end] = lambda s, d=drop: classical.terminal_control(
                note, block, s, d
            )
            methods["network" + end] = lambda s, d=drop: classical.regression_hedge(
                note, block, s, hedge, d
            )
        return {name: run_r1.in_blocks(estimate) for name, estimate in methods.items()}

    seed = run_r3.SEEDS["tune"] + PATH_STREAM
    rows = run_r1.measure(run_r3.cells_of("tune"), methods_for, rounds, seed)
    return {
        "speed_up": run_r1.geometric_means(rows, ["method", "assets"]),
        "overall": run_r1.geometric_means(rows, ["method"]),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["engine"])
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    report = engine(args.models, args.rounds)
    report["run_seconds"] = time.perf_counter() - started
    text = json.dumps(report, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
