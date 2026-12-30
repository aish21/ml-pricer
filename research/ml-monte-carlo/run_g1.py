"""Stage G1: the fastest risk report without ML. See stages/g1-best-without-ml.md.

Run from the repository root. ``time`` should run alone.

    python research/ml-monte-carlo/run_g1.py reference --workers 5 --out <reference>
    python research/ml-monte-carlo/run_g1.py variance --workers 5 --out <variance>
    python research/ml-monte-carlo/run_g1.py scale --workers 5 --out <scale>
    python research/ml-monte-carlo/run_g1.py time --out <time>
    python research/ml-monte-carlo/run_g1.py verdict <reference> <variance> <scale> <time>
        --out <file>

Amendment 3 measures the two methods with slopes again. Its files go last to ``verdict``.

    python research/ml-monte-carlo/run_g1.py again --workers 5 --out <again>
    python research/ml-monte-carlo/run_g1.py capped --workers 5 --out <capped>
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np
from scipy.stats import norm

import classical
import greeks
from general_hedge import Generator
from report import ReportEngine, bumps_of
from run_g0 import (
    BLOCK,
    JUDGED_SIZES,
    MODEL,
    NOTES,
    REPORT_PATHS,
    SIZES,
    SMALLER,
    SMOOTH_LIMIT,
    interval,
    note_of,
)
from slopes import SlopeEngine
from sobol import DatePoints

PAIRS = BLOCK // 2
BLOCKS, CORRECTION_BLOCKS, REFERENCE_BLOCKS, SCALE_BLOCKS = 16, 4, 256, 4
SCRAMBLES, SCRAMBLE_PATHS, ROUNDS = 256, 4_096, 5
VARIANCE_SEED, TIME_SEED, REFERENCE_SEED, AGAIN_SEED = 1020, 1021, 1022, 1024
METHODS = ("pairs", "plain", "survive", "smooth", "slopes", "slopes-sobol")
RULES = METHODS[1:4]
CHECKED = METHODS[1:]
# Paths for the correction, for each path of the slopes.
SHARE = {"slopes": 0.1, "slopes-sobol": 0.15}
CLOSE = 1.2  # The simpler method wins when it is this near.
GREEK_ACCURACY, PRICE_ACCURACY = 2e-5, 5e-4  # In value for one bump, and in price.
G0_SPLIT = run_r1.HERE / "results" / "027-split.json"


def widths(kinds) -> np.ndarray:
    """Each Greek's accuracy as a slope. A bump goes both ways, so it spans two sizes."""
    return np.array([2 * GREEK_ACCURACY / (2 * greeks.SIZES[kind]) for kind in kinds])


def report_seconds(kinds, variance: np.ndarray, pair_seconds: float) -> float:
    """Until every Greek is accurate enough, from the variance of a pair."""
    return float(np.max((1.96 / widths(kinds)) ** 2 * variance) * pair_seconds)


class Methods:
    """Each method's samples from given normals: the price, then every Greek."""

    def __init__(self, note) -> None:
        self.note, self.bumps = note, bumps_of(note.n_assets)
        self.engines = {rule: ReportEngine(note, rule) for rule in RULES}
        self.slopes = SlopeEngine(note)
        self.spans = np.array([2 * bump.size for bump in self.bumps])[:, None]
        self.limits = np.full((1 + len(self.bumps), 1), np.inf)

    def cap(self, normals: list[np.ndarray]) -> None:
        """Hold slopes to the largest bumped value here. The correction makes up for it."""
        bumped = self.greeks_of(self.engines["smooth"].payoffs(normals))
        self.limits[1:, 0] = np.abs(bumped[1:]).max(axis=1)

    def samples(self, method: str, normals: list[np.ndarray]):
        """Pair means of the values, and of controls whose mean is zero."""
        values, controls = self.paths(method, normals)
        return classical.pair_means(values), classical.pair_means(controls)

    def paths(self, method: str, normals):
        if method == "slopes":
            return self.capped_slopes(normals), self.slopes.controls()
        engine = self.engines[method]
        return self.greeks_of(engine.payoffs(normals)), engine.controls()

    def greeks_of(self, paid: np.ndarray) -> np.ndarray:
        return np.concatenate([paid[:1], (paid[2::2] - paid[1::2]) / self.spans])

    def correction(self, normals: list[np.ndarray]) -> np.ndarray:
        """What the bumped Greeks add to the slopes. The price needs nothing."""
        bumped = self.greeks_of(self.engines["smooth"].payoffs(normals))
        return classical.pair_means(bumped - self.capped_slopes(normals))

    def capped_slopes(self, normals) -> np.ndarray:
        price, slopes = self.slopes.values(normals)
        values = np.concatenate([price[None], slopes])
        return np.clip(values, -self.limits, self.limits)


def summary(samples: np.ndarray, pairs_each: int = 1) -> dict:
    """``pairs_each``: how many pairs' worth of paths one sample averages."""
    variance = samples.var(axis=1, ddof=1)
    return {
        "mean": samples.mean(axis=1).tolist(),
        "standard_error": np.sqrt(variance / samples.shape[1]).tolist(),
        "variance": (variance * pairs_each).tolist(),
    }


def measure(
    note,
    seed: list[int],
    rules=RULES,
    capped=False,
    blocks=BLOCKS,
    correction_blocks=CORRECTION_BLOCKS,
    scrambles=SCRAMBLES,
) -> dict:
    """The mean and noise of every method. ``pairs`` pays what ``plain`` pays."""
    methods = Methods(note)
    samples = {method: [] for method in (*rules, "slopes", "slopes-sobol")}
    samples["correction"], coefficients = [], {}
    for block in range(blocks + 1 + correction_blocks):
        normals = list(greeks.normals_of(note, BLOCK, [*seed, block]))
        if block > blocks:
            samples["correction"].append(methods.correction(normals))
            continue
        if capped and block == 0:
            methods.cap(normals)
        for method in (*rules, "slopes"):
            values, controls = methods.samples(method, normals)
            if block == 0:
                fitted = greeks.coefficients(values.T, controls)
                coefficients[method] = fitted.T
            else:
                samples[method].append(values - coefficients[method] @ controls)
    points = DatePoints(note)
    for number in range(scrambles):
        normals = points.normals(SCRAMBLE_PATHS, [*seed, blocks + 100 + number])
        values, controls = methods.paths("slopes", normals)
        left = values - coefficients["slopes"] @ controls
        samples["slopes-sobol"].append(left.mean(axis=1, keepdims=True))
    return {
        name: summary(
            np.concatenate(parts, axis=1),
            SCRAMBLE_PATHS // 2 if name == "slopes-sobol" else 1,
        )
        for name, parts in samples.items()
    }


def estimate(cell: dict, method: str) -> tuple[np.ndarray, np.ndarray]:
    """The method's answers and their standard errors, with any correction added."""
    mean, error = (np.array(cell[method][k]) for k in ("mean", "standard_error"))
    if method in SHARE:
        mean = mean + cell["correction"]["mean"]
        error = np.hypot(error, cell["correction"]["standard_error"])
    return mean, error


def variance_cell(number: int, assets: int) -> dict:
    cell = measure(note_of(number, assets), [VARIANCE_SEED, number, assets])
    return {"note": number, "assets": assets, **cell}


def again_cell(number: int, assets: int, capped=False) -> dict:
    """Amendment 3: the methods with slopes on new paths."""
    seed = [AGAIN_SEED, number, assets]
    cell = measure(note_of(number, assets), seed, (), capped, correction_blocks=BLOCKS)
    return {"note": number, "assets": assets, **cell}


def capped_cell(number: int, assets: int) -> dict:
    return again_cell(number, assets, capped=True)


def reference_cell(number: int, assets: int) -> dict:
    note = note_of(number, assets)
    methods, parts = Methods(note), []
    for block in range(REFERENCE_BLOCKS + 1):
        seed = [REFERENCE_SEED, number, assets, block]
        values, controls = methods.samples(
            "plain", greeks.normals_of(note, BLOCK, seed)
        )
        if block == 0:
            fitted = greeks.coefficients(values.T, controls).T
        else:
            parts.append(values - fitted @ controls)
    return {
        "note": number,
        "assets": assets,
        **summary(np.concatenate(parts, axis=1)),
    }


def scale_cell(number: int, assets: int) -> dict:
    """Check 4: how much noisier delta and vega get with a smaller bump."""
    note = note_of(number, assets)
    noise = []
    for divisor in (1, SMALLER):
        smaller = {kind: size / divisor for kind, size in greeks.SIZES.items()}
        with patch.dict(greeks.SIZES, smaller):
            methods = Methods(note)
            parts = []
            for block in range(SCALE_BLOCKS):
                seed = [VARIANCE_SEED, number, assets, block]
                normals = greeks.normals_of(note, BLOCK, seed)
                parts.append(methods.samples("smooth", normals)[0])
        noise.append(np.concatenate(parts, axis=1).var(axis=1, ddof=1))
    growth = noise[1] / noise[0]
    return {
        "note": number,
        "assets": assets,
        "delta": growth[1 : 1 + assets].tolist(),
        "vega": growth[1 + assets : 1 + 2 * assets].tolist(),
    }


def time_cell(number: int, assets: int) -> dict:
    """Seconds for one block of each method, and of a price with today's network."""
    note = note_of(number, assets)
    methods, network = Methods(note), Generator.load(MODEL)
    points, hedge = DatePoints(note), network.hedge_for(note)
    rows = 1 + len(methods.bumps)
    fitted = np.zeros((rows, 3 * assets - 1))

    def pairs(seed):
        normals = list(greeks.normals_of(note, BLOCK, seed))
        greeks.price_samples(note, normals, None)
        for bump in methods.bumps:
            greeks.greek_samples(note, bump, normals, (None, None))

    def one_run(method):
        def run(seed):
            normals = greeks.normals_of(note, BLOCK, seed)
            values, controls = methods.samples(method, normals)
            (values - fitted @ controls).mean(axis=1)

        return run

    def sobol(seed):
        for part in range(BLOCK // SCRAMBLE_PATHS):
            normals = points.normals(SCRAMBLE_PATHS, [*seed, part])
            values, controls = methods.paths("slopes", normals)
            (values - fitted @ controls).mean(axis=1)

    actions = {
        "pairs": pairs,
        **{method: one_run(method) for method in (*RULES, "slopes")},
        "slopes-sobol": sobol,
        "correction": lambda seed: methods.correction(
            list(greeks.normals_of(note, BLOCK, seed))
        ),
        "network-price": lambda seed: greeks.price_samples(
            note, greeks.normals_of(note, BLOCK, seed), hedge
        ),
        "generator": lambda seed: network.hedge_for(note),
    }
    seconds = {name: [] for name in actions}
    names = list(actions)
    for round_number in range(ROUNDS):
        for name in names[round_number:] + names[:round_number]:
            started = time.perf_counter()
            actions[name]([TIME_SEED, number, round_number])
            seconds[name].append(time.perf_counter() - started)
    taken = {name: float(np.median(values)) for name, values in seconds.items()}
    taken["network-price"] += taken.pop("generator") * BLOCK / REPORT_PATHS
    return {"note": number, "assets": assets, **taken}


def score(cell: dict, taken: dict) -> dict[str, dict]:
    """Seconds to a report and to a price, for every method in one case."""
    kinds = [bump.kind for bump in bumps_of(cell["assets"])]
    result = {}
    for method in METHODS:
        noise = np.array(cell["plain" if method == "pairs" else method]["variance"])
        seconds = taken[method]
        price = (1.96 / PRICE_ACCURACY) ** 2 * noise[0] * seconds / PAIRS
        if method in SHARE:
            noise = noise + np.array(cell["correction"]["variance"]) / SHARE[method]
            seconds = seconds + SHARE[method] * taken["correction"]
        report = report_seconds(kinds, noise[1:], seconds / PAIRS)
        worst = int(np.argmax(noise[1:] / widths(kinds) ** 2))
        result[method] = {
            "report": report,
            "price": float(price),
            "decided_by": kinds[worst],
            "variance": {
                k: float(noise[1:][np.array(kinds) == k].max()) for k in kinds
            },
        }
    return result


def rival(seconds: dict[str, float]) -> str:
    """The simplest method near the fastest. ``seconds`` runs from simple to not."""
    best = min(seconds.values())
    return next(name for name, value in seconds.items() if value <= CLOSE * best)


def bias_check(reference: list[dict], cells: list[dict]) -> dict:
    truth = {(r["note"], r["assets"]): r for r in reference}
    gaps = {method: [] for method in CHECKED}
    for cell in cells:
        exact = truth[cell["note"], cell["assets"]]
        for method in CHECKED:
            mean, error = estimate(cell, method)
            spread = np.hypot(error, exact["standard_error"])
            gaps[method].append((mean - exact["mean"]) / spread)
    tests = sum(gap.size for rows in gaps.values() for gap in rows)
    limit = float(norm.ppf(1 - 0.05 / 2 / tests))
    average_limit = float(norm.ppf(1 - 0.05 / 2 / len(CHECKED)))
    result = {"tests": tests, "limit": limit, "average_limit": average_limit}
    for method, rows in gaps.items():
        # Numbers of one case share their paths, so the average is taken by case.
        means = np.array([gap.mean() for gap in rows])
        average = float(means.mean() / means.std(ddof=1) * np.sqrt(means.size))
        every = np.abs(np.concatenate(rows))
        result[method] = {
            "largest": float(every.max()),
            "beyond_1.96": f"{int((every > 1.96).sum())} of {every.size}",
            "average": average,
            "passes": bool(every.max() <= limit and abs(average) <= average_limit),
        }
    return result


def scale_check(rows: list[dict]) -> dict:
    growth = {
        kind: [value for row in rows for value in row[kind]]
        for kind in ("delta", "vega")
    }
    largest = {kind: max(values) for kind, values in growth.items()}
    return {
        "largest": largest,
        "median": {kind: float(np.median(v)) for kind, v in growth.items()},
        "passes": max(largest.values()) < SMOOTH_LIMIT,
    }


def verdict(reference, cells, scale, timing, again=None) -> dict:
    """``again`` replaces what ``cells`` say about the methods with slopes."""
    cells = [{**old, **new} for old, new in zip(cells, again or cells, strict=True)]
    taken = {(r["note"], r["assets"]): r for r in timing}
    judged = [c for c in cells if c["assets"] in JUDGED_SIZES]
    keys = [(c["note"], c["assets"]) for c in judged]
    scores = [score(c, taken[key]) for c, key in zip(judged, keys)]
    network = {
        (r["note"], r["assets"]): r["network"]["variance"]
        for r in json.loads(G0_SPLIT.read_text(encoding="utf-8"))
        if r["kind"] == "price"
    }

    def logs(method, goal="report", sizes=JUDGED_SIZES):
        """One average of logarithms for each note."""
        rows = [
            [
                np.log(s[method][goal])
                for s, (number, assets) in zip(scores, keys)
                if number == wanted and assets in sizes
            ]
            for wanted in range(NOTES)
        ]
        return np.mean(rows, axis=1)

    bias = bias_check(reference, cells)
    passing = [m for m in METHODS if bias["plain" if m == "pairs" else m]["passes"]]
    smooth = scale_check(scale)
    if not smooth["passes"]:
        passing = [m for m in passing if m != "smooth"]
    totals = {m: float(np.exp(logs(m).mean())) for m in passing}
    chosen = rival(totals)
    price = [
        (1.96 / PRICE_ACCURACY) ** 2
        * network[number, 10]
        * taken[number, 10]["network-price"]
        / PAIRS
        for number in range(NOTES)
    ]
    report = np.exp(logs(chosen, sizes=(10,)))
    ratio = np.exp(interval(np.log(report / price))).tolist()
    return {
        "bias": bias,
        "smoothness": smooth,
        "seconds": totals,
        "rival": chosen,
        "stop": ratio[0] <= 1,
        "report_over_network_price": ratio,
        "network_price_seconds": float(np.exp(np.mean(np.log(price)))),
        "faster_than": {
            m: np.exp(interval(logs(m) - logs(chosen))).tolist()
            for m in METHODS
            if m != chosen
        },
        "by_size": {
            str(n): {
                m: {
                    goal: float(np.exp(logs(m, goal, (n,)).mean()))
                    for goal in ("report", "price")
                }
                for m in METHODS
            }
            for n in JUDGED_SIZES
        },
        "rows": [
            {"note": number, "assets": assets, **s}
            for (number, assets), s in zip(keys, scores)
        ],
    }


def main() -> None:
    cells = {
        "reference": reference_cell,
        "variance": variance_cell,
        "again": again_cell,
        "capped": capped_cell,
        "scale": scale_cell,
        "time": time_cell,
    }
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=[*cells, "verdict"])
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "verdict":
        inputs = [json.loads(p.read_text(encoding="utf-8")) for p in args.inputs]
        result = verdict(*inputs)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    else:
        sizes = JUDGED_SIZES if args.mode in ("time", "scale") else SIZES
        cases = [(i, n) for n in reversed(sizes) for i in range(NOTES)]
        # One fresh process each, so that no case slows the next.
        with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
            result = list(pool.map(cells[args.mode], *zip(*cases)))
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
