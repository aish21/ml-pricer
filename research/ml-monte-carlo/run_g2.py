"""Stage G2: does a network speed up the fastest risk report? See stages/g2-does-ml-add.md.

Run from the repository root. ``train`` needs PyTorch. ``time`` should run alone.

    python research/ml-monte-carlo/run_g2.py train 1 --models <folder> --workers 6 --out <train>
    python research/ml-monte-carlo/run_g2.py variance 1 --models <folder> --workers 6 --out <variance>
    python research/ml-monte-carlo/run_g2.py time 1 --models <folder> --out <time>
    python research/ml-monte-carlo/run_g2.py ceiling 1 --models <folder> --workers 6 --out <ceiling>
    python research/ml-monte-carlo/run_g2.py verdict 1 <variance> <time> --out <file>
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np
from scipy.stats import norm

import classical
import greeks
from path_feed import Paths
from report import bumps_of
from run_g0 import BLOCK, interval, note_of
from run_g1 import PAIRS, ROUNDS, Methods, summary, widths
from slope_hedge import SlopeHedge, Trader, steps_of

BLOCKS = 16
TRAIN_SEED, VARIANCE_SEED, TIME_SEED, CHOICE_SEED = 1030, 1031, 1032, 1033
CEILING_SEED, STATES, CEILING_BLOCKS = 1034, 8, 16
SETTINGS = ((12, 8), (12, 16), (24, 8), (24, 16))  # Hedge dates, units in a layer.
# Notes, numbers of stocks, and the seed for variances.
STEPS = {
    "1": (range(3), (10,), CHOICE_SEED),
    "2": (range(3, 12), (5, 10), VARIANCE_SEED),
}
GO_ON, PASS, LOWER_END, TAIL_LIMIT = 1.25, 1.5, 1.2, 3.0
REFERENCE = run_r1.HERE / "results" / "028-reference.json"
SHARES = np.geomspace(0.002, 5, 4_000)


def tail(samples: np.ndarray, blocks: int) -> float:
    """The largest variance of a block over the median one, for the worst row."""
    noise = samples.reshape(len(samples), blocks, -1).var(axis=2, ddof=1)
    return float((noise.max(axis=1) / np.median(noise, axis=1)).max())


def capped(note, normals) -> Methods:
    methods = Methods(note)
    methods.cap(normals)
    return methods


def hedged_samples(methods: Methods, normals, hedges: list[SlopeHedge]):
    """Pair means of the rival's values, of each hedge's gains, and of the controls."""
    methods.slopes.traders = [Trader(methods.note, hedge) for hedge in hedges]
    values, controls = methods.samples("slopes", normals)
    gains = []
    for trader in methods.slopes.traders:
        gain = np.zeros((len(values), BLOCK))
        gain[1 : 1 + len(trader.gain)] = trader.gain
        gains.append(classical.pair_means(gain))
    return values, gains, controls


def measure(note, seed: list[int], hedges: dict[str, SlopeHedge], blocks=BLOCKS):
    """The rival and each hedge on the same paths, and the correction both need."""

    def draw(block):
        return list(greeks.normals_of(note, BLOCK, [*seed, block]))

    methods = capped(note, draw(0))
    names = ["slopes", *hedges]
    kept, coefficients = {name: [] for name in names}, {}
    earned = {name: [] for name in hedges}
    for block in range(blocks + 1):
        values, gains, controls = hedged_samples(
            methods, draw(block), list(hedges.values())
        )
        for name, gain in zip(names, [0.0, *gains]):
            samples = values - gain
            if block == 0:
                fitted = greeks.coefficients(samples.T, controls)
                coefficients[name] = fitted.T
                continue
            kept[name].append(samples - coefficients[name] @ controls)
            if name in hedges:
                earned[name].append(gain[1:-2] if note.n_assets > 1 else gain[1:-1])
    kept["correction"] = [
        methods.correction(draw(blocks + 1 + block)) for block in range(blocks)
    ]
    cell = {}
    for name, parts in kept.items():
        samples = np.concatenate(parts, axis=1)
        cell[name] = {**summary(samples), "tail": tail(samples[1:], blocks)}
    for name, parts in earned.items():
        gain = np.concatenate(parts, axis=1)
        error = gain.std(axis=1, ddof=1) / np.sqrt(gain.shape[1])
        cell[name]["gain_distance"] = (gain.mean(axis=1) / error).tolist()
    return cell


def estimate(cell: dict, method: str) -> tuple[np.ndarray, np.ndarray]:
    mean, error = (
        np.array([cell[name][key] for name in (method, "correction")])
        for key in ("mean", "standard_error")
    )
    return mean.sum(axis=0), np.hypot(*error)


def best_split(main, fix, seconds: float, fix_seconds: float) -> tuple[float, float]:
    """The correction's paths for each main path, and the least work: noise times time.

    Noise is in units of each Greek's accuracy, and the worst Greek decides.
    """
    noise = np.max(main[:, None] + fix[:, None] / SHARES, axis=0)
    work = noise * (seconds + SHARES * fix_seconds)
    best = int(np.argmin(work))
    return float(SHARES[best]), float(work[best])


def score(cell: dict, taken: dict) -> dict[str, dict]:
    kinds = [bump.kind for bump in bumps_of(cell["assets"])]
    fix = np.array(cell["correction"]["variance"])[1:] / widths(kinds) ** 2
    result = {}
    for name in taken:
        if name == "correction":
            continue
        main = np.array(cell[name]["variance"])[1:] / widths(kinds) ** 2
        share, work = best_split(main, fix, taken[name], taken["correction"])
        result[name] = {
            "share": share,
            "report": 1.96**2 * work / PAIRS,
            "decided_by": kinds[int(np.argmax(main + fix / share))],
        }
    return result


def name_of(setting) -> str:
    return "{}x{}".format(*setting)


def load(folder: Path, note, number: int, names: list[str]) -> dict[str, SlopeHedge]:
    stem = f"{number}-{note.n_assets}"
    return {n: SlopeHedge.load(folder / f"{stem}-{n}.npz", note) for n in names}


def variance_cell(number, assets, seed, folder, names) -> dict:
    note = note_of(number, assets)
    cell = measure(note, [seed, number, assets], load(folder, note, number, names))
    return {"note": number, "assets": assets, **cell}


def time_cell(number, assets, seed, folder, names) -> dict:
    """Seconds for one block of the rival, of each hedge, and of the correction."""
    note = note_of(number, assets)
    hedges = load(folder, note, number, names)
    pilot = list(greeks.normals_of(note, BLOCK, [TIME_SEED, number, ROUNDS]))
    methods = capped(note, pilot)
    fitted = np.zeros((len(methods.limits), 3 * assets - 1))

    def one_run(chosen):
        def run(seed):
            normals = greeks.normals_of(note, BLOCK, seed)
            values, gains, controls = hedged_samples(methods, normals, chosen)
            (values - sum(gains) - fitted @ controls).mean(axis=1)

        return run

    actions = {
        "slopes": one_run([]),
        **{name: one_run([hedge]) for name, hedge in hedges.items()},
        "correction": lambda seed: methods.correction(
            list(greeks.normals_of(note, BLOCK, seed))
        ),
    }
    seconds, order = {name: [] for name in actions}, list(actions)
    for round_number in range(ROUNDS):
        shift = round_number % len(order)
        for name in order[shift:] + order[:shift]:
            started = time.perf_counter()
            actions[name]([TIME_SEED, number, round_number])
            seconds[name].append(time.perf_counter() - started)
    taken = {name: float(np.median(values)) for name, values in seconds.items()}
    return {"note": number, "assets": assets, **taken}


def explained_by(moves: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """The variance of each sample that independent normal moves, their squares and
    their products explain, on average over states.

    ``moves`` is (move, state, path) and ``samples`` (sample, state, path). The average
    of a sample times each function is what the best holding would be. Its own noise is
    taken off its square.
    """
    n_paths = moves.shape[-1]
    samples = samples - samples.mean(axis=2, keepdims=True)
    first, second = np.triu_indices(len(moves))
    curved = moves[first] * moves[second]
    curved[first == second] = (curved[first == second] - 1) / np.sqrt(2)
    functions = np.concatenate([moves, curved])
    best = np.einsum("gsp,fsp->gfs", samples, functions, optimize=True) / n_paths
    noise = samples.var(axis=2, ddof=1)[:, None] / n_paths
    return (best**2 - noise).sum(axis=1).mean(axis=1)


def ceiling_cell(number: int, assets: int, dates: int, folder, names) -> dict:
    """The share of each Greek's noise that perfect holdings explain, and that each
    hedge explains, on single paths.

    From every hedge date, many paths are started again from the same few states.
    """
    note, seed = note_of(number, assets), [CEILING_SEED, number, assets]
    pilot = list(greeks.normals_of(note, BLOCK, [*seed, 0]))
    methods, greeks_of = capped(note, pilot), slice(1, 1 + 2 * assets)
    limits, steps = methods.limits[greeks_of], steps_of(note, dates)
    paths, inner = Paths(note, steps, limits), BLOCK // STATES
    perfect = np.zeros((CEILING_BLOCKS, 2 * assets))
    for trade, step in enumerate(steps):
        for block in range(CEILING_BLOCKS):
            rng = np.random.default_rng([*seed, 2, trade, block])
            past = rng.normal(size=(step, assets, STATES)).repeat(inner, axis=2)
            later = rng.normal(size=(len(note.dt) - step, assets, BLOCK))
            _, slopes = paths.engine.values([*past, *later])
            slopes = np.clip(slopes[: 2 * assets], -limits, limits)
            move = np.linalg.solve(note.cholesky, paths.trader.records[trade]["move"])
            shape = (-1, STATES, inner)
            perfect[block] += explained_by(move.reshape(shape), slopes.reshape(shape))
    hedges = load(folder, note, number, names)
    methods.slopes.traders = [Trader(note, hedge) for hedge in hedges.values()]
    total, found = [], {name: [] for name in names}
    for block in range(CEILING_BLOCKS):
        rng = np.random.default_rng([*seed, 1, block])
        slopes = methods.capped_slopes(rng.normal(size=(len(note.dt), assets, BLOCK)))
        slopes = slopes[greeks_of]
        total.append(slopes.var(axis=1))
        for name, trader in zip(names, methods.slopes.traders):
            left = (slopes - trader.gain).var(axis=1)
            found[name].append(total[-1] - left)
    total = np.mean(total, axis=0)
    shares = {
        name: {
            "share": (np.mean(rows, axis=0) / total).tolist(),
            "error": (np.std(rows, axis=0, ddof=1) / total / len(rows) ** 0.5).tolist(),
        }
        for name, rows in {"perfect": perfect, **found}.items()
    }
    return {"note": number, "assets": assets, "dates": dates, **shares}


def passes(logs: np.ndarray) -> bool:
    """``logs`` holds each note's log of the speed-up."""
    mean, low, _ = np.exp(interval(logs))
    return bool(mean >= PASS and low > LOWER_END)


def agree(distances: list[np.ndarray]) -> dict:
    """One list for each case, in standard errors: is any far, and is the average?"""
    every = np.abs(np.concatenate(distances))
    limit = float(norm.ppf(1 - 0.05 / 2 / every.size))
    means = np.array([case.mean() for case in distances])
    average = float(means.mean() / means.std(ddof=1) * np.sqrt(means.size))
    return {
        "tests": every.size,
        "largest": float(every.max()),
        "limit": limit,
        "average": average,
        "passes": bool(every.max() <= limit and abs(average) <= 1.96),
    }


def checks(cells: list[dict], names: list[str]) -> dict:
    rows = json.loads(REFERENCE.read_text(encoding="utf-8"))
    truth = {(r["note"], r["assets"]): r for r in rows}
    result = {}
    for name in names:
        gaps = []
        for cell in cells:
            exact = truth[cell["note"], cell["assets"]]
            mean, error = estimate(cell, name)
            spread = np.hypot(error, exact["standard_error"])
            gaps.append((mean - exact["mean"]) / spread)
        result[name] = {
            "gain": agree([np.array(c[name]["gain_distance"]) for c in cells]),
            "bias": agree(gaps),
            "tail": max(c[name]["tail"] for c in cells),
        }
        result[name]["passes"] = bool(
            result[name]["gain"]["passes"]
            and result[name]["bias"]["passes"]
            and result[name]["tail"] <= TAIL_LIMIT
        )
    return result


def verdict(cells: list[dict], timing: list[dict], names: list[str]) -> dict:
    taken = {
        (r["note"], r["assets"]): {k: r[k] for k in ("slopes", *names, "correction")}
        for r in timing
    }
    rows = [
        {
            "note": c["note"],
            "assets": c["assets"],
            **score(c, taken[c["note"], c["assets"]]),
        }
        for c in cells
    ]
    speed = {}
    for assets in sorted({row["assets"] for row in rows}):
        chosen = [row for row in rows if row["assets"] == assets]
        for name in names:
            ratios = [r["slopes"]["report"] / r[name]["report"] for r in chosen]
            logs = np.log(ratios)
            speed[f"{assets} stocks, {name}"] = {
                "speed_up": np.exp(interval(logs)).tolist(),
                "goes_on": bool(np.exp(logs.mean()) >= GO_ON),
                "passes": passes(logs),
                "by_note": ratios,
            }
    return {"checks": checks(cells, names), "speed": speed, "rows": rows}


def train_all(cases, settings, folder: Path, blocks: int, workers: int) -> list[dict]:
    from train_g2 import train  # The other modes do without PyTorch.

    folder.mkdir(parents=True, exist_ok=True)
    result = []
    for number, assets in cases:
        note, seed = note_of(number, assets), [TRAIN_SEED, number, assets]
        # Block 0 of the seed sets the cap. Training starts from another stream.
        limits = capped(note, list(greeks.normals_of(note, BLOCK, [*seed, 0]))).limits
        limits = limits[1 : 1 + 2 * assets]
        hedges, report = train(note, [*seed, 1], settings, limits, blocks, workers)
        for setting, hedge in hedges.items():
            hedge.save(folder / f"{number}-{assets}-{name_of(setting)}.npz")
        result.append({"note": number, "assets": assets, **report})
        print(json.dumps(result[-1]), flush=True)
    return result


def setting_of(text: str) -> tuple[int, int]:
    dates, units = text.split("x")
    return int(dates), int(units)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "mode", choices=["train", "variance", "time", "ceiling", "verdict"]
    )
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument("--settings", type=setting_of, nargs="+", default=SETTINGS)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    numbers, sizes, seed = STEPS[args.step]
    cases = [(number, assets) for assets in reversed(sizes) for number in numbers]
    names = [name_of(setting) for setting in args.settings]
    if args.mode == "train":
        result = train_all(cases, args.settings, args.models, args.blocks, args.workers)
    elif args.mode == "verdict":
        inputs = [json.loads(p.read_text(encoding="utf-8")) for p in args.inputs]
        result = verdict(*inputs, names)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    elif args.mode == "ceiling":
        grouped = {}
        for setting in args.settings:
            grouped.setdefault(setting[0], []).append(name_of(setting))
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [
                pool.submit(ceiling_cell, *case, dates, args.models, chosen)
                for case in cases
                for dates, chosen in grouped.items()
            ]
            result = [job.result() for job in jobs]
    else:
        action = variance_cell if args.mode == "variance" else time_cell
        # One fresh process each, so that no case slows the next.
        with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
            jobs = [
                pool.submit(action, *case, seed, args.models, names) for case in cases
            ]
            result = [job.result() for job in jobs]
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
