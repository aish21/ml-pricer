"""Stage G3, steps 3 and 4: one network for every note's risk report.
See stages/g3-one-network.md. Run from the repository root.

    python research/ml-monte-carlo/run_general.py train --general <network> --steps 30000 --workers 6 --out <file>
    python research/ml-monte-carlo/run_general.py noise --general <network> --models <folder> --assets 5 --workers 6 --out <noise>
    python research/ml-monte-carlo/run_general.py time --general <network> --models <folder> --assets 5 --out <time>
    python research/ml-monte-carlo/run_general.py verdict <noise> <time> --keep 0.5 --out <file>

The 12 new notes of step 4, with 3, 5 and 10 stocks. ``rival`` needs no network and comes
first. Then ``noise``, ``time`` and ``verdict`` as above, with ``--new`` and no ``--keep``.

    python research/ml-monte-carlo/run_general.py rival --workers 6 --out <file>

``noise --repeat`` uses new paths, eight times as many (Amendment 7).

``train`` carries on from the ``.pt`` file beside the network. ``time`` should run alone.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1  # noqa: F401
import numpy as np

import greeks
from run_g0 import BLOCK, NEW, interval, note_of
from run_g1 import Methods
from run_g2 import agree
from run_g3 import (
    NAME,
    PICKED,
    RULE,
    TEST_CASES,
    choice_cell,
    distances,
    reports,
    rule_time_cell,
)

TRAIN_SEED, SCORE_SEED, REPEAT_SEED, TIMES = 1050, 1051, 1053, 8
METHODS = "slopes", NAME, "general"
NEW_CASES = [(NEW + n, k) for k in (10, 5, 3) for n in range(12)]
RIVAL_RULES, RIVAL_BLOCKS, LEAST_TO_OPEN = ("smooth", "plain"), 64, 2.1


def rival_cell(number: int, assets: int, blocks: int = RIVAL_BLOCKS) -> dict:
    """Corrected slopes average what the smooth bump does. Does a plain bump agree?"""
    note, gaps = note_of(number, assets), []
    methods = Methods(note)
    for block in range(blocks):
        seed = [SCORE_SEED, number, assets, 1, block]
        normals = list(greeks.normals_of(note, BLOCK, seed))
        smooth, plain = (methods.samples(rule, normals)[0] for rule in RIVAL_RULES)
        gaps.append(smooth[1:] - plain[1:])
    return {
        "note": number,
        "assets": assets,
        "distance": distances(np.concatenate(gaps, axis=1)),
    }


def average(blocks: list):
    """The average block, with every number averaged where it stands."""
    if isinstance(blocks[0], dict):
        return {key: average([block[key] for block in blocks]) for key in blocks[0]}
    return np.mean(blocks, axis=0)


def noise_cell(number: int, assets: int, repeat: bool, **given) -> dict:
    """A repeat's blocks are averaged in eights, so that there are 16 again."""
    if not repeat:
        return choice_cell(number, assets, SCORE_SEED, **given)
    cell = choice_cell(number, assets, REPEAT_SEED, times=TIMES, **given)
    blocks = cell["blocks"]
    starts = range(0, len(blocks), TIMES)
    return cell | {"blocks": [average(blocks[at : at + TIMES]) for at in starts]}


def compare(cells: list[dict], timing: list[dict], methods) -> dict:
    """The speed of every method over the rival, which is the first of them."""
    times, rows = {(row["note"], row["assets"]): row for row in timing}, []
    for cell in cells:
        taken = times[cell["note"], cell["assets"]]
        row = reports(cell, taken, methods)
        row["general, picking"] += taken["generator"]
        nearest = np.abs(np.array(PICKED) - row["general share"]).argmin()
        blocks = [
            np.add(b["whole"]["general"], b["added"][RULE][nearest])
            for b in cell["blocks"]
        ]
        row["tail"] = float((np.max(blocks, 0) / np.median(blocks, 0)).max())
        rows.append(row)
    speed = {}
    for assets in sorted({row["assets"] for row in rows}):
        for name in methods[1:]:
            logs = [
                np.log(row["slopes, picking"] / row[f"{name}, picking"])
                for row in rows
                if row["assets"] == assets
            ]
            speed[f"{name}, {assets} stocks"] = np.exp(
                interval(np.array(logs))
            ).tolist()
    gains = [np.array(cell["gain_distance"]["general"]) for cell in cells]
    picking = [np.array(cell["picking_distance"]) for cell in cells]
    checks = {"gains": agree(gains), "picking": agree(picking)}
    sound = all(check["passes"] for check in checks.values())
    return {
        "speed": speed,
        "checks": checks,
        "sound": sound and max(row["tail"] for row in rows) <= 3,
        "rows": rows,
    }


def judge(cells: list[dict], timing: list[dict], keep: float) -> dict:
    """Does the general network keep the share ``keep`` of what G2's networks gain
    above 1? All sides pick the paths of the correction by the same rule."""
    result = compare(cells, timing, METHODS)
    speed = result["speed"]
    ours, theirs = (speed[f"{name}, 5 stocks"][0] for name in ("general", NAME))
    kept = (ours - 1) / (theirs - 1)
    ten = speed.get("general, 10 stocks", [np.inf])[0]
    return {"reaches_mark": bool(kept >= keep and ten > 1), "kept": kept, **result}


def judge_new(cells: list[dict], timing: list[dict]) -> dict:
    """The 12 new notes. Is the method fast enough at every size to open G4?"""
    result = compare(cells, timing, ("slopes", "general"))
    least = min(average for average, _, _ in result["speed"].values())
    return {"opens_g4": bool(least >= LEAST_TO_OPEN and result["sound"]), **result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["train", "rival", "noise", "time", "verdict"])
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument("--general", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--assets", type=int, nargs="+", default=[5])
    parser.add_argument("--new", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--units", type=int, default=8)
    parser.add_argument("--notes", type=int, default=4)
    parser.add_argument("--again", type=int, default=8)
    parser.add_argument("--trial", type=int, nargs="*", default=[])
    parser.add_argument("--keep", type=float)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train":
        from train_g3 import Plan, train
        from worst_of import NARROW, WIDE

        plan = Plan(
            (TRAIN_SEED, *args.trial),
            args.steps,
            stocks=tuple(args.assets),
            within=WIDE if args.wide else NARROW,
            units=args.units,
            notes=args.notes,
            paths=8_192 // args.notes,
            rate=args.rate,
            again=args.again,
        )
        general, result = train(plan, args.workers, args.general.with_suffix(".pt"))
        general.save(args.general)
        print(json.dumps(result), flush=True)
    elif args.mode == "verdict":
        inputs = [json.loads(p.read_text(encoding="utf-8")) for p in args.inputs]
        result = judge_new(*inputs) if args.new else judge(*inputs, args.keep)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    else:
        cases = [case for case in TEST_CASES if case[1] in args.assets]
        cases = NEW_CASES if args.new or args.mode == "rival" else cases
        given = {"folder": args.models, "general": args.general}
        # One fresh process each, so that no case slows the next.
        with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
            if args.mode == "rival":
                jobs = [pool.submit(rival_cell, *case) for case in cases]
            elif args.mode == "time":
                jobs = [pool.submit(rule_time_cell, *case, **given) for case in cases]
            else:
                jobs = [
                    pool.submit(noise_cell, *case, args.repeat, **given)
                    for case in cases
                ]
            result = [job.result() for job in jobs]
        if args.mode == "rival":
            found = agree([cell["distance"] for cell in result])
            print(json.dumps(found, indent=1))
            result = {"check": found, "cells": result}
    text = json.dumps(result, indent=1, default=np.ndarray.tolist)
    args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
