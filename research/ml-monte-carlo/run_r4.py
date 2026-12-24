"""Stage R4: one network for many notes. See stages/r4-one-network.md.

Run from the repository root. ``train`` needs PyTorch, and carries on if it was stopped.
``score`` is timed, needs only NumPy, and should run alone.

    python research/ml-monte-carlo/run_r4.py train wide full --models <folder>
    python research/ml-monte-carlo/run_r4.py score wide range --models <folder> --out <file>
    python research/ml-monte-carlo/run_r4.py score wide confirm --models <folder> \\
        --per-note <R3a's folder> --reference <file> --out <file>
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np

import classical
import run_r2
import run_r3
from general_hedge import Generator
from worst_of import NARROW, WIDE, NoteRange, sample_note

PATH_STREAM = 40  # Keeps this stage's paths apart from R3a's on the same notes.
RANGE_SEED, RANGE_NOTES = 111, 12  # Wide-range notes that choose the network.


@dataclass(frozen=True)
class Plan:
    """One training of the stage. ``sizes`` are numbers of stocks."""

    versions: tuple[str, ...]
    seed: list[int]
    steps: int
    sizes: tuple[int, ...]
    within: NoteRange


PLANS = {
    "check": Plan(("full", "offsets", "linear"), [808], 25_000, (3,), NARROW),
    "wide": Plan(("full", "full-16"), [808, 2], 100_000, tuple(range(2, 11)), WIDE),
}


def train(plan: str, version: str, folder: Path) -> None:
    from train_general import train as fit

    folder.mkdir(parents=True, exist_ok=True)
    path, chosen = folder / f"{version}.npz", PLANS[plan]
    generator, report = fit(
        version,
        chosen.seed,
        chosen.steps,
        chosen.sizes,
        chosen.within,
        path.with_suffix(".pt"),
    )
    generator.save(path)
    path.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")


def cells_of(plan: str, group: str):
    """R3a's notes, which have networks of their own, or notes from the wide range."""
    if group != "range":
        return [
            cell for cell in run_r3.cells_of(group) if cell[0][1] in PLANS[plan].sizes
        ], run_r3.SEEDS[group]
    rng = np.random.default_rng(RANGE_SEED)
    builders = [sample_note(rng, within=WIDE) for _ in range(RANGE_NOTES)]
    cells = [((i, n), make(n)) for i, make in enumerate(builders) for n in (3, 5, 10)]
    return cells, RANGE_SEED


def score(
    plan: str,
    group: str,
    folder: Path,
    per_note: Path | None,
    reference: Path | None,
    rounds: int,
) -> dict:
    """The generator runs once for each 16,384 paths and its time is counted."""
    block, versions = run_r1.BLOCK_PATHS, PLANS[plan].versions
    generators = {name: Generator.load(folder / f"{name}.npz") for name in versions}
    writing = {name: [] for name in versions}

    def methods_for(key, note):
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
        methods = {"terminal": engine, **{name: general(name) for name in versions}}
        if per_note:
            path = run_r2.model_path(per_note, group, run_r3.CHOSEN, key)
            methods["per-note"] = hedged(run_r3.load_one(run_r3.CHOSEN, note, path))
        return methods

    cells, seed = cells_of(plan, group)
    rows = run_r1.measure(cells, methods_for, rounds, seed + PATH_STREAM)
    speed_up = run_r1.geometric_means(rows, ["assets", "method"])
    report = {
        "speed_up": run_r1.geometric_means(rows, ["method"]),
        "speed_up_by_assets": speed_up,
        "speed_up_interval": run_r1.intervals_over_notes(rows),
        "generator_ms": {n: 1e3 * float(np.median(t)) for n, t in writing.items()},
        "training": {
            name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
            for name in versions
        },
        "rows": rows,
    }
    if per_note:
        report["share_kept"] = {
            f"{n} {name}": speed_up[f"{n} {name}"] / speed_up[f"{n} per-note"]
            for n in sorted({key[1] for key, _ in cells})
            for name in versions
        }
    if reference:
        report |= run_r1.bias_report(rows, [reference])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    training = actions.add_parser("train")
    training.add_argument("plan", choices=list(PLANS))
    training.add_argument("version")
    scoring = actions.add_parser("score")
    scoring.add_argument("plan", choices=list(PLANS))
    scoring.add_argument("group", choices=["tune", "range", "confirm"])
    scoring.add_argument("--per-note", type=Path)
    scoring.add_argument("--reference", type=Path)
    scoring.add_argument("--rounds", type=int, default=24)
    scoring.add_argument("--out", type=Path, required=True)
    for action in (training, scoring):
        action.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        train(args.plan, args.version, args.models)
        return
    started = time.perf_counter()
    report = score(
        args.plan, args.group, args.models, args.per_note, args.reference, args.rounds
    )
    report["run_seconds"] = time.perf_counter() - started
    text = json.dumps(report, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    shown = {k: v for k, v in report.items() if k not in ("rows", "training")}
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
