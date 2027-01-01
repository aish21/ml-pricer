"""Stage M1: retrain the network for a market with skew. See
stages/m1-retrain-for-skew.md. Run from the repository root. Training needs PyTorch.

    python research/ml-monte-carlo/run_m1.py train told-fast --steps 10000 --models <folder>
    python research/ml-monte-carlo/run_m1.py noise <markets> --models <folder> --out <noise>
    python research/ml-monte-carlo/run_m1.py trial <noise> --out <file>

    python research/ml-monte-carlo/run_m1.py exam prices <markets> --network <file> --out <prices>
    python research/ml-monte-carlo/run_m1.py exam noise <markets> --network <file> --out <noise>
    python research/ml-monte-carlo/run_m1.py exam times <markets> --network <file> --out <times>
    python research/ml-monte-carlo/run_m1.py exam bars <markets> --network <file> --out <bars>
    python research/ml-monte-carlo/run_m1.py verdict <prices> <noise> <times> <bars> --out <file>

``noise`` scores every network in the folder, and today's, on M0's 24 notes. ``exam``
opens the 30 sealed ones. Its ``times`` should run alone.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_m0
import numpy as np

import skew_hedge
from general_hedge import Generator
from run_g0 import interval
from run_r5 import MODEL, TARGETS, priced_to_target, seconds_to

TRAIN_SEED = 1070
RATES = {"fast": 2e-3, "slow": 5e-4}
NETWORKS = [f"{version}-{rate}" for version in ("told", "untold") for rate in RATES]
LEAST_CUT, LEAST_TOLD = 1.15, 1.1

EXAM_NOTES = 30
NOTE_SEED, PRICE_SEED, NOISE_SEED, TIME_SEED, BAR_SEED, REPEAT_SEED = range(1071, 1077)
MARKETS = "all", "simple"
BAR_RUNS, BIAS_TESTS = 5, 4
LEAST_SPEED, LEAST_GAIN, LEAST_COVERED = 2, 1.2, 0.92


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


def hedge_from(path: str, note):
    return skew_hedge.hedge_for(run_m0.load(path), note)


def bar_cell(data, market, number, assets, hedge_for, seed=NOTE_SEED) -> dict:
    """Prices that stop when their own error bar is small enough, as the app does."""
    note, key = run_m0.note_of(data, number, assets, market, seed), [number, assets]
    hedge, runs = hedge_for(note), []
    for run in range(BAR_RUNS):
        own = [BAR_SEED, *key, run]
        estimate = run_m0.estimator(note, [*own, run_m0.FIRST], hedge)
        runs.append(priced_to_target(estimate, [*own, run_m0.NETWORK]))
    return {"market": market, "note": number, "assets": assets, "runs": runs}


def exam(part: str, data: dict, network: str, workers: int, repeat: bool) -> list[dict]:
    """``network`` is the new one. Today's runs beside it, and is not a rival."""
    ours = partial(hedge_from, network)
    both = {"networks": {"network": ours, "today": run_m0.network_for}}
    times = run_m0.TIMES if repeat else 1
    action, given = {
        "prices": (
            run_m0.price_cell,
            {
                "hedge_for": ours,
                "blocks": times * run_m0.PRICE_BLOCKS,
                "base": REPEAT_SEED if repeat else PRICE_SEED,
            },
        ),
        "noise": (
            run_m0.noise_cell,
            {
                **both,
                "blocks": times * run_m0.NOISE_BLOCKS,
                "base": REPEAT_SEED if repeat else NOISE_SEED,
            },
        ),
        "times": (run_m0.time_cell, {**both, "base": TIME_SEED}),
        "bars": (bar_cell, {"hedge_for": ours}),
    }[part]
    alone = part == "times"
    return run_m0.run_cells(
        action,
        data,
        MARKETS[:1] if part == "bars" else MARKETS,
        1 if alone else workers,
        alone,
        notes=EXAM_NOTES,
        seed=NOTE_SEED,
        **given,
    )


def seconds_needed(noise: list[dict], times: list[dict]) -> dict[tuple, dict]:
    """By market, note, size and target: each method's seconds."""

    def key(row):
        return row["market"], row["note"], row["assets"]

    taken = {key(row): row for row in times}
    if len(taken) != len(noise) or taken.keys() != {key(row) for row in noise}:
        raise ValueError("The noise and the times are not of the same cases.")
    found = {}
    for row in noise:
        block = taken[key(row)]
        for target in TARGETS:
            found[*key(row), target] = {
                name: seconds_to(
                    {
                        "path_variance": variance,
                        "seconds": block["seconds"][name],
                        "setup": block["setup"][name],
                    },
                    target,
                )
                for name, variance in row["variance"].items()
            }
    return found


def over_notes(ratios: dict[tuple, float]) -> list[float]:
    """``ratios`` by note and anything else. Averaged within a note first."""
    logs: dict[int, list[float]] = {}
    for (number, *_), ratio in ratios.items():
        logs.setdefault(number, []).append(np.log(ratio))
    return run_m0.exp(interval(np.array([np.mean(v) for v in logs.values()])))


def judge_exam(prices, noise, times, bars) -> dict:
    """Step 4's rules, and which network to propose."""
    needed = seconds_needed(noise, times)

    def compared(market: str, ours: str, rivals) -> dict[tuple, float]:
        """How many times faster ``ours`` is than the fastest of ``rivals``."""
        found = {}
        for (name, number, assets, target), seconds in needed.items():
            if name == market:
                best = min(seconds[rival] for rival in rivals)
                found[number, assets, target] = best / seconds[ours]
        return found

    def by_cell(ratios: dict[tuple, float]) -> dict[str, list[float]]:
        return {
            f"{size} stocks, {target}": over_notes(
                {k: v for k, v in ratios.items() if k[1:] == (size, target)}
            )
            for size in run_m0.SIZES
            for target in TARGETS
        }

    others = ["engine", *run_m0.QUICK]
    speed = by_cell(compared("all", "network", others))
    gained = over_notes(compared("all", "network", ["today"]))
    simple = compared("simple", "today", others)
    kept = {
        name: over_notes(
            {k: v / simple[k] for k, v in compared("all", name, others).items()}
        )
        for name in ("network", "today")
    }
    engine = compared("all", "network", ["engine"])
    losers = {key[:2] for key, ratio in engine.items() if ratio < 1}
    cases = {key[:2] for key in engine}
    checks = run_m0.bias_checks(prices, BIAS_TESTS)
    truth = {
        (c["note"], c["assets"]): c["network"][0]
        for c in prices
        if c["market"] == "all"
    }
    held = [
        abs(mean - truth[row["note"], row["assets"]]) <= half_width
        for row in bars
        for mean, half_width in row["runs"]
    ]
    rules = {
        "speed": all(min(mean, low) >= LEAST_SPEED for mean, low, _ in speed.values()),
        "no_bias": all(check["passes"] for check in checks.values()),
        "honest_bars": bool(np.mean(held) >= LEAST_COVERED),
        "few_losers": len(losers) <= run_m0.MOST_LOSERS * len(cases),
    }
    sound = rules["no_bias"] and rules["honest_bars"] and rules["few_losers"]
    better = gained[1] > 1 and all(low > 1 for _, low, _ in speed.values())
    if not rules["no_bias"]:
        proposed = None
    else:
        proposed = "new" if sound and (rules["speed"] or better) else "today"
    if gained[0] < LEAST_GAIN:
        verdict = "refuted"
    else:
        verdict = "holds" if gained[1] >= LEAST_GAIN else "undecided"
    return {
        "passes": all(rules.values()),
        "rules": rules,
        "C11": verdict,
        "proposed": proposed,
        "speed": speed,
        "over_today": gained,
        "over_today_by_cell": by_cell(compared("all", "network", ["today"])),
        "over_today_simple": over_notes(compared("simple", "network", ["today"])),
        "kept_of_todays_simple_speed": kept,
        "over_engine": by_cell(engine),
        "slower_than_engine": len(losers),
        "covered": float(np.mean(held)),
        "runs": len(held),
        "checks": checks,
        "long_tails": {
            f"{row['market']}, {row['note']}, {row['assets']}, {name}": tail
            for row in noise
            for name, tail in row["tail"].items()
            if tail > run_m0.TAIL_LIMIT
        },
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
    action.add_argument("--scored-in", choices=MARKETS, default="all")
    action.add_argument("--workers", type=int, default=6)
    action.add_argument("--out", type=Path, required=True)
    action = actions.add_parser("trial")
    action.add_argument("noise", type=Path)
    action.add_argument("--out", type=Path, required=True)
    action = actions.add_parser("exam")
    action.add_argument("part", choices=["prices", "noise", "times", "bars"])
    action.add_argument("market", type=Path)
    action.add_argument("--network", type=Path, required=True)
    action.add_argument("--workers", type=int, default=6)
    action.add_argument("--repeat", action="store_true")
    action.add_argument("--out", type=Path, required=True)
    action = actions.add_parser("verdict")
    action.add_argument("files", type=Path, nargs=4)
    action.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.action == "train":
        train(args.name, args.steps, args.models, args.workers)
        return
    if args.action == "noise":
        data = json.loads(args.market.read_text(encoding="utf-8"))
        networks = {path.stem: str(path) for path in sorted(args.models.glob("*.npz"))}
        networks["today"] = str(MODEL)
        cases = [
            (number, size, market)
            for market, number, size in run_m0.cases_of([args.scored_in])
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(noise_cell, data, networks, *case) for case in cases]
            rows = [job.result() for job in jobs]
        report = {"run_seconds": time.perf_counter() - started, "rows": rows}
    elif args.action == "exam":
        data = json.loads(args.market.read_text(encoding="utf-8"))
        rows = exam(args.part, data, str(args.network), args.workers, args.repeat)
        report = {"run_seconds": time.perf_counter() - started, "rows": rows}
    elif args.action == "verdict":
        files = [json.loads(path.read_text(encoding="utf-8")) for path in args.files]
        report = judge_exam(*(file["rows"] for file in files))
        print(json.dumps(report, indent=1))
    else:
        rows = json.loads(args.noise.read_text(encoding="utf-8"))["rows"]
        report = judge_trial(rows)
        print(json.dumps(report, indent=1))
    text = json.dumps(report, indent=1) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
