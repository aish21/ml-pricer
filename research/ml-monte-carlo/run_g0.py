"""Stage G0: where the noise in a Greek comes from. See stages/g0-greek-noise.md.

Run from the repository root. ``time`` should run alone.

    python research/ml-monte-carlo/run_g0.py split --workers 5 --out <split>
    python research/ml-monte-carlo/run_g0.py scale --out <scale>
    python research/ml-monte-carlo/run_g0.py time --out <time>
    python research/ml-monte-carlo/run_g0.py verdict <split> <scale> <time> --out <file>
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
from scipy.stats import norm, t

import classical
import greeks
from general_hedge import Generator, hedge_steps
from greeks import PARTS, Bump
from worst_of import WIDE, sample_note

MODEL = run_r1.HERE / "models" / "general.npz"
NOTES, SIZES, JUDGED_SIZES = 12, (1, 3, 5, 10), (3, 5, 10)
BLOCK, BLOCKS = run_r1.BLOCK_PATHS, 8
SPLIT_SEED, TIME_SEED = 1010, 1011
ROUNDS, REPORT_PATHS = 5, 16_384  # The generator runs once for so many paths.
JUDGED = ("delta", "vega")
METHODS = ("engine", "network")
SMALLER = 4  # Check 4 divides the bump by this.
SMOOTH_LIMIT, JUMP_LIMIT = 1.5, 2.5

NEW, NEW_SEED = 100, 113


def note_of(number: int, assets: int):
    """The tuning notes, or from ``NEW`` on stage G3's new ones from the wide range."""
    if number >= NEW:
        rng = np.random.default_rng([NEW_SEED, number - NEW])
        return sample_note(rng, within=WIDE)(assets)
    cells = dict(run_r1.notes(run_r1.TUNING_SEED, NOTES, (assets,)))
    return cells[number, assets]


def bumps_of(assets: int) -> list[Bump]:
    each = [Bump(kind, i) for kind in JUDGED for i in range(min(assets, 3))]
    return each + [Bump("correlation")] * (assets > 1) + [Bump("rate")]


def hedge_for(note):
    """The audited network, or with one stock the exact grid's ideal hedge."""
    if note.n_assets == 1:
        return greeks.exact_solution(note, hedge_steps(note))[1]
    return Generator.load(MODEL).hedge_for(note)


def without_controls(blocks: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Every block but the first, less helpers whose coefficients the first gave.

    A sample may have parts. Helpers are smooth, so they come out of part 0.
    """
    (pilot, pilot_controls), *rest = blocks
    beta = greeks.coefficients(pilot.sum(axis=0), pilot_controls)
    corrected = []
    for parts, controls in rest:
        parts = parts.copy()
        parts[0] -= beta @ controls
        corrected.append(parts)
    return np.concatenate(corrected, axis=1)


def summary(parts: np.ndarray) -> dict:
    total = parts.sum(axis=0)
    variance = total.var(ddof=1)
    result = {
        "mean": float(total.mean()),
        "standard_error": float(np.sqrt(variance / total.size)),
        "variance": float(variance),
    }
    if len(parts) > 1:
        shares = [np.cov(part, total)[0, 1] / variance for part in parts]
        result["share"] = dict(zip(PARTS, map(float, shares)))
        result["part_variance"] = dict(zip(PARTS, map(float, parts.var(1, ddof=1))))
    return result


def compare(engine, network) -> dict:
    """Both methods, and the hedge's own mean in standard errors: it should be zero."""
    gain = np.concatenate(
        [(a - b).sum(axis=0) for (a, _), (b, _) in zip(engine[1:], network[1:])]
    )
    return {
        "engine": summary(without_controls(engine)),
        "network": summary(without_controls(network)),
        "gain_z": float(gain.mean() / gain.std(ddof=1) * np.sqrt(gain.size)),
    }


def split_bump(note, bump: Bump, blocks: list[list[np.ndarray]]) -> dict:
    markets = bump.markets(note)
    hedges = tuple(hedge_for(market) for market in markets)
    engine, network = [], []
    for normals in blocks:
        plain, hedged = greeks.split(note, bump, normals, hedges)
        slope, controls = greeks.greek_samples(note, bump, normals, hedges)
        hedged = classical.pair_means(hedged)
        np.testing.assert_allclose(hedged.sum(axis=0), slope, atol=1e-9)
        engine.append((classical.pair_means(plain), controls))
        network.append((hedged, controls))
    return compare(engine, network)


def split_cell(number: int, assets: int, blocks: int = BLOCKS) -> list[dict]:
    note = note_of(number, assets)
    seeds = [[SPLIT_SEED, number, assets, block] for block in range(blocks + 1)]
    normals = [list(greeks.normals_of(note, BLOCK, seed)) for seed in seeds]
    hedge = hedge_for(note)
    prices = [
        [
            (values[None], controls)
            for values, controls in (
                greeks.price_samples(note, block, held) for block in normals
            )
        ]
        for held in (None, hedge)
    ]
    rows = [{"kind": "price", "asset": 0, **compare(*prices)}]
    for bump in bumps_of(assets):
        result = split_bump(note, bump, normals)
        rows.append({"kind": bump.kind, "asset": bump.asset, **result})
    return [{"note": number, "assets": assets, **row} for row in rows]


def scale() -> list[dict]:
    """Check 4, on tuning note 0 with 3 stocks: the same split with a smaller bump."""
    note = note_of(0, 3)
    seeds = [[SPLIT_SEED, 0, 3, block] for block in range(BLOCKS + 1)]
    normals = [list(greeks.normals_of(note, BLOCK, seed)) for seed in seeds]
    rows = []
    for kind in JUDGED:
        for divisor in (1, SMALLER):
            smaller = {kind: greeks.SIZES[kind] / divisor}
            with patch.dict(greeks.SIZES, smaller):
                result = split_bump(note, Bump(kind), normals)
            rows.append({"kind": kind, "divisor": divisor, **result})
    return rows


def time_cell(number: int, assets: int) -> list[dict]:
    """Seconds for one block, with the generator's share for every market."""
    note, network = note_of(number, assets), Generator.load(MODEL)
    actions, seconds = {}, {}
    for kind in ("price", *JUDGED):
        bump = None if kind == "price" else Bump(kind)
        markets = bump.markets(note) if bump else (note,)
        for method in METHODS:
            hedges = [
                network.hedge_for(market) if method == "network" else None
                for market in markets
            ]
            actions[kind, method] = bump, hedges
            seconds[kind, method] = []
    writing = []
    for round_number in range(ROUNDS):
        started = time.perf_counter()
        network.hedge_for(note)
        writing.append(time.perf_counter() - started)
        keys = list(actions)
        for key in keys[round_number:] + keys[:round_number]:
            bump, hedges = actions[key]
            started = time.perf_counter()
            normals = greeks.normals_of(note, BLOCK, [TIME_SEED, number, round_number])
            if bump:
                greeks.greek_samples(note, bump, list(normals), hedges)
            else:
                greeks.price_samples(note, normals, hedges[0])
            seconds[key].append(time.perf_counter() - started)
    rows = []
    for kind in ("price", *JUDGED):
        row = {"note": number, "assets": assets, "kind": kind}
        for method in METHODS:
            row[method] = float(np.median(seconds[kind, method]))
        markets = len(actions[kind, "network"][1])
        row["network"] += markets * float(np.median(writing)) * BLOCK / REPORT_PATHS
        rows.append(row)
    return rows


def speed_ups(split: list[dict], timing: list[dict]) -> list[dict]:
    seconds = {(r["note"], r["assets"], r["kind"]): r for r in timing}
    rows = []
    for row in split:
        taken = seconds.get((row["note"], row["assets"], row["kind"]))
        if taken:
            noise = row["engine"]["variance"] / row["network"]["variance"]
            speed = noise * taken["engine"] / taken["network"]
            keys = ("note", "assets", "kind", "asset")
            rows.append(
                {**{k: row[k] for k in keys}, "noise": noise, "speed_up": speed}
            )
    return rows


def by_note(rows, value, keep=lambda row: True) -> np.ndarray:
    """Averages over stocks, then over sizes, for each note."""
    cells: dict[int, dict[int, list]] = {}
    for row in filter(keep, rows):
        sizes = cells.setdefault(row["note"], {})
        sizes.setdefault(row["assets"], []).append(value(row))
    return np.array(
        [
            np.mean([np.mean(v, axis=0) for v in cells[note].values()], axis=0)
            for note in sorted(cells)
        ]
    )


def interval(values: np.ndarray) -> list[float]:
    """The mean and its 95% t interval over notes."""
    reach = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return [float(values.mean() + side * reach) for side in (0, -1, 1)]


def judge_c5(ratios: dict[str, np.ndarray]) -> str:
    """``ratios`` holds each note's log of Greek speed-up over price speed-up."""
    limits = [interval(values) for values in ratios.values()]
    if any(mean <= 0 for mean, _, _ in limits):
        return "refuted"
    return "holds" if all(low > 0 for _, low, _ in limits) else "undecided"


def judge_c6(shares: dict[str, tuple[float, ...]]) -> str:
    """``shares`` holds the average share of each of ``PARTS``."""
    if any(sum(share[1:]) < 0.5 for share in shares.values()):
        return "refuted"
    largest = all(share[3] == max(share[1:]) for share in shares.values())
    return "holds" if largest else "holds in part"


def bias_check(split: list[dict]) -> dict:
    """Greeks of one cell share their paths, so the average is taken by cell first."""
    distances = np.array([row["gain_z"] for row in split])
    cells: dict[tuple, list[float]] = {}
    for row in split:
        cells.setdefault((row["note"], row["assets"]), []).append(row["gain_z"])
    means = np.array([np.mean(values) for values in cells.values()])
    limit = float(norm.ppf(1 - 0.05 / 2 / distances.size))
    average = float(means.mean() / means.std(ddof=1) * np.sqrt(means.size))
    largest = float(np.abs(distances).max())
    return {
        "tests": distances.size,
        "largest": largest,
        "limit": limit,
        "beyond_1.96": int(np.sum(np.abs(distances) > 1.96)),
        "average": average,
        "passes": largest <= limit and abs(average) <= 1.96,
    }


def scale_check(rows: list[dict]) -> dict:
    result, passes = {}, True
    for kind in JUDGED:
        large, small = (
            next(r for r in rows if (r["kind"], r["divisor"]) == (kind, divisor))
            for divisor in (1, SMALLER)
        )
        smooth, jumps = (
            sum(small["network"]["part_variance"][part] for part in group)
            / sum(large["network"]["part_variance"][part] for part in group)
            for group in (PARTS[:1], PARTS[1:])
        )
        result[kind] = {"smooth": smooth, "jumps": jumps}
        passes &= smooth < SMOOTH_LIMIT and jumps > JUMP_LIMIT
    return {**result, "passes": passes}


def verdict(split: list[dict], scale_rows: list[dict], timing: list[dict]) -> dict:
    rows = speed_ups(split, timing)
    kinds = ("price", *JUDGED)
    logs = {
        kind: by_note(
            rows, lambda r: np.log(r["speed_up"]), lambda r, k=kind: r["kind"] == k
        )
        for kind in kinds
    }
    ratios = {kind: logs[kind] - logs["price"] for kind in JUDGED}

    def shares(kind, sizes, method="network"):
        return by_note(
            split,
            lambda r: list(r[method]["share"].values()),
            lambda r: r["kind"] == kind and r["assets"] in sizes,
        )

    def share_table(kind, sizes, method="network"):
        values = shares(kind, sizes, method)
        table = {part: interval(values[:, i]) for i, part in enumerate(PARTS)}
        return {**table, "all_jumps": interval(values[:, 1:].sum(axis=1))}

    judged = {kind: shares(kind, JUDGED_SIZES).mean(axis=0) for kind in JUDGED}
    by_size = {
        f"{n} {kind}": {
            name: float(
                np.exp(
                    np.mean(
                        [
                            np.log(r[name])
                            for r in rows
                            if (r["assets"], r["kind"]) == (n, kind)
                        ]
                    )
                )
            )
            for name in ("noise", "speed_up")
        }
        for n in JUDGED_SIZES
        for kind in kinds
    }
    return {
        "bias": bias_check(split),
        "scale": scale_check(scale_rows),
        "c5": judge_c5(ratios),
        "c6": judge_c6(judged),
        "speed_up": {k: np.exp(interval(v)).tolist() for k, v in logs.items()},
        "greek_over_price": {
            k: np.exp(interval(v)).tolist() for k, v in ratios.items()
        },
        "speed_up_by_size": by_size,
        "share": {kind: share_table(kind, JUDGED_SIZES) for kind in JUDGED},
        "share_by_size": {
            f"{n} {kind}": share_table(kind, (n,))
            for kind in (*JUDGED, "correlation", "rate")
            for n in SIZES
            if n > 1 or kind != "correlation"
        },
        "engine_share": {
            kind: share_table(kind, JUDGED_SIZES, "engine") for kind in JUDGED
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["split", "scale", "time", "verdict"])
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "verdict":
        inputs = [json.loads(p.read_text(encoding="utf-8")) for p in args.inputs]
        report = verdict(*inputs)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    elif args.mode == "scale":
        report = scale()
    elif args.mode == "time":
        # One fresh process each: in a long one, storing the normals gets slower.
        cells = [(i, n) for i in range(NOTES) for n in JUDGED_SIZES]
        with ProcessPoolExecutor(1, max_tasks_per_child=1) as pool:
            report = [r for rows in pool.map(time_cell, *zip(*cells)) for r in rows]
    else:
        cells = [(i, n) for n in reversed(SIZES) for i in range(NOTES)]
        with ProcessPoolExecutor(args.workers) as pool:
            report = [r for rows in pool.map(split_cell, *zip(*cells)) for r in rows]
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
