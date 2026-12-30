"""Stage G3, step 2b: a trained choice of the paths that get the correction.
See stages/g3-one-network.md, Amendment 3. Run from the repository root.

    python research/ml-monte-carlo/run_chooser.py train --choosers <folder> --workers 6 --out <file>
    python research/ml-monte-carlo/run_chooser.py noise tune --choosers <folder> --models <folder> --workers 6 --out <noise>
    python research/ml-monte-carlo/run_chooser.py time tune --choosers <folder> --models <folder> --out <time>
    python research/ml-monte-carlo/run_chooser.py verdict <noise> <time> --out <file>

Then ``noise`` and ``time`` again with ``test --settings <name>``. ``time`` should run alone.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1  # noqa: F401
import numpy as np

from chooser import Chooser
from run_g0 import interval
from run_g2 import agree
from run_g3 import (
    FIX_SHARES,
    NAME,
    PICKED,
    RULE,
    RULE_SEED,
    TEST_CASES,
    choice_cell,
    noise_of,
    report_work,
    rule_time_cell,
)

SETTINGS = {"no layer": (), "two of 16": (16, 16), "two of 32": (32, 32)}
TRAIN_SEED, TEST_SEED = 1045, 1046
NOTES, STEPS, LEAST = 2_000, 6_000, 1.5


def share_for(cell: dict, method: str, guess: str, noise: float) -> float:
    """The share of paths at which ``guess`` brings a report down to ``noise``."""
    reached = noise_of(cell, "whole", method) + noise_of(cell, "added", guess)
    logs = np.log(reached.max(axis=1))
    # Noise falls as the share grows, and interp needs a rising grid.
    return float(np.exp(np.interp(-np.log(noise), -logs, np.log(PICKED))))


def judge(cells: list[dict], timing: list[dict], settings: list[str]) -> dict:
    times = {(row["note"], row["assets"]): row for row in timing}
    sizes = sorted({cell["assets"] for cell in cells})
    result = {}
    for name in settings:
        guess, rows = name + ", paths", []
        for cell in cells:
            taken = times[cell["note"], cell["assets"]]
            fixes = [taken[f"fix {s}"] for s in FIX_SHARES]
            each, start = np.polyfit(FIX_SHARES, fixes, 1)
            by_rule = taken[NAME + ", picking"] + max(start, 0)
            by_net = taken[f"{NAME}, {name}"] + max(start, 0)
            share, old = report_work(cell, NAME, by_rule, each, RULE)
            noise = old / (by_rule + share * each)
            less = share_for(cell, NAME, guess, noise)
            best, new = report_work(cell, NAME, by_net, each, guess)
            correcting = [
                seconds - taken[NAME] + part * each
                for seconds, part in ((by_rule, share), (by_net, less))
            ]
            blocks = [
                np.add(b["whole"][NAME], b["added"][guess][list(PICKED).index(best)])
                for b in cell["blocks"]
            ]
            rows.append(
                {
                    "note": cell["note"],
                    "assets": cell["assets"],
                    "shares": [share, less],
                    "seconds": correcting,
                    "less_correction": correcting[0] / correcting[1],
                    "less_paths": share / less,
                    "faster_report": old / new,
                    "tail": float((np.max(blocks, 0) / np.median(blocks, 0)).max()),
                }
            )
        kinds = ("less_correction", "less_paths", "faster_report")
        averages = {
            f"{kind}, {k} stocks": np.exp(
                interval(np.log([r[kind] for r in rows if r["assets"] == k]))
            ).tolist()
            for kind in kinds
            for k in sizes
        }
        good = all(averages[f"less_correction, {k} stocks"][0] >= LEAST for k in sizes)
        result[name] = {"reaches_mark": good, **averages, "rows": rows}
    check = agree([np.array(cell["picking_distance"]) for cell in cells])
    return {"check": check, "settings": result}


def train(folder: Path, workers: int) -> dict:
    from train_chooser import examples, train

    started = time.perf_counter()
    seen, square = examples(TRAIN_SEED, NOTES, workers)
    result = {"making_examples": time.perf_counter() - started}
    folder.mkdir(exist_ok=True)
    for name, units in SETTINGS.items():
        chooser, result[name] = train(seen, square, units, TRAIN_SEED, STEPS)
        chooser.save(folder / f"{name}.npz")
        print(name, json.dumps(result[name]), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["train", "noise", "time", "verdict"])
    parser.add_argument("inputs", nargs="*")
    parser.add_argument("--choosers", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train":
        result = train(args.choosers, args.workers)
    elif args.mode == "verdict":
        inputs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.inputs]
        result = judge(*inputs, args.settings)
        print(json.dumps(result, indent=1))
    else:
        tuning = args.inputs == ["tune"]
        cases = [(n, 10) for n in range(3)] if tuning else TEST_CASES
        seed = RULE_SEED if tuning else TEST_SEED
        choosers = {n: Chooser.load(args.choosers / f"{n}.npz") for n in args.settings}
        # One fresh process each, so that no case slows the next.
        with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
            if args.mode == "time":
                jobs = [
                    pool.submit(rule_time_cell, *case, args.models, choosers)
                    for case in cases
                ]
            else:
                checked = args.settings[-1] + ", paths"
                jobs = [
                    pool.submit(
                        choice_cell, *case, seed, args.models, choosers, checked
                    )
                    for case in cases
                ]
            result = [job.result() for job in jobs]
    text = json.dumps(result, indent=1, default=np.ndarray.tolist)
    args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
