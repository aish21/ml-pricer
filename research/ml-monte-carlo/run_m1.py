"""Stage M1: retrain the network for a market with skew. See
stages/m1-retrain-for-skew.md. Run from the repository root. Training needs PyTorch.

    python research/ml-monte-carlo/run_m1.py train told-fast --steps 10000 --models <folder>
    python research/ml-monte-carlo/run_m1.py noise <markets> --models <folder> --out <noise>
    python research/ml-monte-carlo/run_m1.py trial <noise> --out <file>

``noise`` scores every network in the folder, and today's, on M0's 24 notes.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_m0
import numpy as np

import skew_hedge
from general_hedge import Generator
from run_g0 import interval
from run_r5 import MODEL

TRAIN_SEED = 1070
RATES = {"fast": 2e-3, "slow": 5e-4}
NETWORKS = [f"{version}-{rate}" for version in ("told", "untold") for rate in RATES]
LEAST_CUT, LEAST_TOLD = 1.15, 1.1


def train(name: str, steps: int, folder: Path, workers: int) -> None:
    import train_m1

    version, rate = name.split("-")
    told = version == "told"
    plan = train_m1.Plan((TRAIN_SEED,), steps, told, RATES[rate])
    start = skew_hedge.start_from(Generator.load(MODEL), told)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.npz"
    network, report = train_m1.train(plan, start, workers, path.with_suffix(".pt"))
    network.save(path)
    path.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")


def noise_cell(
    data: dict, networks: dict[str, str], number: int, assets: int, market="all"
) -> dict:
    """Each network's variance for a path, on the paths that M0 used."""
    note = run_m0.note_of(data, number, assets, market)
    key = [run_m0.NOISE_SEED, number, assets]
    variance = {}
    for name, path in networks.items():
        hedge = skew_hedge.hedge_for(Generator.load(path), note)
        estimate = run_m0.estimator(note, [*key, run_m0.FIRST], hedge)
        blocks = range(run_m0.NOISE_BLOCKS)
        every = np.array([estimate([*key, run_m0.ENGINE, b]) for b in blocks])
        variance[name] = float(2 * every.var(ddof=1))  # A pair is two paths.
    return {"note": number, "assets": assets, "variance": variance}


def judge_trial(rows: list[dict]) -> dict:
    """Step 2: does training help, and does telling it about the market?"""

    def less(name: str, than: str) -> list[float]:
        """How many times less noise, averaged over the sizes and then the notes."""
        logs: dict[int, list[float]] = {}
        for row in rows:
            ratio = row["variance"][than] / row["variance"][name]
            logs.setdefault(row["note"], []).append(np.log(ratio))
        by_note = np.array([np.mean(values) for values in logs.values()])
        return run_m0.exp(interval(by_note))

    cut = {name: less(name, "today") for name in NETWORKS}
    best = {
        version: max(
            (f"{version}-{rate}" for rate in RATES), key=lambda name: cut[name][0]
        )
        for version in ("told", "untold")
    }
    gained = less(best["told"], best["untold"])
    if gained[0] < LEAST_TOLD:
        verdict = "refuted"
    else:
        verdict = "holds" if gained[1] > 1 else "undecided"
    chosen = best["told" if verdict == "holds" else "untold"]
    helps = max(cut[name][0] for name in best.values()) >= LEAST_CUT
    return {
        "cut": cut,
        "best": best,
        "told_over_untold": gained,
        "C12": verdict,
        "goes_on": chosen if helps else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    action = actions.add_parser("train")
    action.add_argument("name", choices=NETWORKS)
    action.add_argument("--steps", type=int, required=True)
    action.add_argument("--models", type=Path, required=True)
    action.add_argument("--workers", type=int, default=6)
    action = actions.add_parser("noise")
    action.add_argument("market", type=Path)
    action.add_argument("--models", type=Path, required=True)
    action.add_argument("--workers", type=int, default=6)
    action.add_argument("--out", type=Path, required=True)
    action = actions.add_parser("trial")
    action.add_argument("noise", type=Path)
    action.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        train(args.name, args.steps, args.models, args.workers)
        return
    if args.action == "noise":
        started = time.perf_counter()
        data = json.loads(args.market.read_text(encoding="utf-8"))
        networks = {path.stem: str(path) for path in sorted(args.models.glob("*.npz"))}
        networks["today"] = str(MODEL)
        cases = [(number, size) for _, number, size in run_m0.cases_of(["all"])]
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(noise_cell, data, networks, *case) for case in cases]
            rows = [job.result() for job in jobs]
        report = {"run_seconds": time.perf_counter() - started, "rows": rows}
    else:
        rows = json.loads(args.noise.read_text(encoding="utf-8"))["rows"]
        report = judge_trial(rows)
        print(json.dumps(report, indent=1))
    text = json.dumps(report, indent=1) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
