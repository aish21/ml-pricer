"""Stage G3: one network for every note's risk report. See stages/g3-one-network.md.

Run from the repository root. Step 1 needs PyTorch and G2's networks.

    python research/ml-monte-carlo/run_g3.py jumps --models <folder> --workers 6 --out <file>
    python research/ml-monte-carlo/run_g3.py train-price --models <folder> --workers 6 --out <file>
    python research/ml-monte-carlo/run_g3.py price --models <folder> --workers 6 --out <file>

Step 2a, on the tuning notes:

    python research/ml-monte-carlo/run_g3.py rules --workers 6 --out <file>

And on notes 3 to 11. ``rule-time`` should run alone:

    python research/ml-monte-carlo/run_g3.py rule-noise --models <folder> --workers 6 --out <noise>
    python research/ml-monte-carlo/run_g3.py rule-time --models <folder> --out <time>
    python research/ml-monte-carlo/run_g3.py rule-verdict <noise> <time> --out <file>
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np

import choosing
import classical
import greeks
from chooser import RunnerUp, features
from general_slopes import GeneralHedge
from report import bumps_of
from run_g0 import BLOCK, interval, note_of
from run_g1 import PAIRS, ROUNDS, summary, widths
from run_g2 import (
    BLOCKS,
    CEILING_BLOCKS,
    STATES,
    TRAIN_SEED,
    agree,
    best_split,
    capped,
    explained_by,
    load,
    score,
    tail,
)
from slope_hedge import SlopeHedge, Trader
from slopes import SlopeEngine

SETTING, NAME = (24, 8), "24x8"
JUMPS_SEED, PRICE_SEED, RULE_SEED = 1040, 1042, 1043
PICKED = np.geomspace(0.01, 1, 41)  # Shares of paths that get the correction.
JUMPS_CASES = [(n, 10) for n in range(3)] + [(n, 5) for n in range(3, 6)]
RULE, CHECK_SHARE, FIX_SHARES = "both, paths", 0.06, (0.03, 0.06, 0.12)
RULE_TEST_SEED, RULE_TIME_SEED = 1044, 1052
TEST_CASES = [(n, k) for k in (10, 5) for n in range(3, 12)]
RULE_CASES = [(n, k) for k in (10, 5) for n in range(3)]
PRICE_CASES = [(n, k) for k in (10, 5) for n in range(3, 6)]
C7_RATIO, C8_RATIO = 0.7, 1.3
TINY = 1e-3  # Of a price, or in volatility.
G2 = run_r1.HERE / "results"


def judge(logs: np.ndarray, least: float) -> dict:
    """``logs`` holds each case's log of a ratio that must average at least ``least``."""
    mean, low, high = np.exp(interval(np.asarray(logs)))
    return {"ratio": [mean, low, high], "holds": bool(mean >= least)}


# C7: the most a hedge could cut with the jumps left in.


def move_between(note, normals: list[np.ndarray], start: int, end: int) -> np.ndarray:
    """Independent standard normals for the move from one step to another."""
    roots = np.sqrt(note.dt[start:end])
    total = sum(root * z for root, z in zip(roots, normals[start:end]))
    return total / np.sqrt((roots**2).sum())


def cut(before: np.ndarray, share: np.ndarray) -> float:
    """How many times less noise the noisiest number has once ``share`` is explained."""
    return float(before.max() / (before * (1 - share)).max())


def jumps_cell(number: int, assets: int, folder: Path) -> dict:
    """Single paths. For every delta and vega: the noise of plain bumping and the part
    that perfect holdings explain, then the noise of slopes and what G2's hedge leaves."""
    note, seed = note_of(number, assets), [JUMPS_SEED, number, assets]
    methods = capped(note, list(greeks.normals_of(note, BLOCK, [*seed, 0])))
    hedge = load(folder, note, number, [NAME])[NAME]
    plain, rows = methods.engines["plain"], slice(1, 1 + 2 * assets)
    explained = np.zeros((CEILING_BLOCKS, 2 * assets))
    for trade, step in enumerate(hedge.steps):
        end = (*hedge.steps, len(note.dt))[trade + 1]
        for block in range(CEILING_BLOCKS):
            rng = np.random.default_rng([*seed, 2, trade, block])
            past = rng.normal(size=(step, assets, STATES)).repeat(BLOCK // STATES, 2)
            normals = [*past, *rng.normal(size=(len(note.dt) - step, assets, BLOCK))]
            bumped = methods.greeks_of(plain.payoffs(normals))[rows]
            shape = (-1, STATES, BLOCK // STATES)
            move = move_between(note, normals, step, end).reshape(shape)
            explained[block] += explained_by(move, bumped.reshape(shape))
    methods.slopes.traders = [Trader(note, hedge)]
    noise = {name: [] for name in ("jumps", "smooth", "hedged")}
    for block in range(CEILING_BLOCKS):
        rng = np.random.default_rng([*seed, 1, block])
        normals = list(rng.normal(size=(len(note.dt), assets, BLOCK)))
        slopes = methods.capped_slopes(normals)[rows]
        left = slopes - methods.slopes.traders[0].gain
        bumped = methods.greeks_of(plain.payoffs(normals))[rows]
        for name, samples in zip(noise, (bumped, slopes, left)):
            noise[name].append(samples.var(axis=1, ddof=1))
    noise = {name: np.mean(values, axis=0) for name, values in noise.items()}
    share = explained.mean(axis=0) / noise["jumps"]
    error = explained.std(axis=0, ddof=1) / noise["jumps"] / CEILING_BLOCKS**0.5
    vega = slice(assets, None)
    return {
        "note": number,
        "assets": assets,
        **{name: values.tolist() for name, values in noise.items()},
        "share": share.tolist(),
        "share_error": error.tolist(),
        "ceiling": cut(noise["jumps"][vega], share[vega]),
        "removing_jumps": float(
            noise["jumps"][vega].max() / noise["smooth"][vega].max()
        ),
        "hedge": float(noise["smooth"][vega].max() / noise["hedged"][vega].max()),
    }


# C8: a network trained on the price, whose gain is differentiated.


def price_gain(note, hedge: SlopeHedge, normals: list[np.ndarray]) -> np.ndarray:
    import torch

    from train_g2 import Model

    engine = SlopeEngine(note)
    engine.traders = [trader := Trader(note, steps=hedge.steps)]
    engine.values(normals)
    names = ("common", "gap", "move")
    seen = {
        name: torch.tensor(np.stack([r[name] for r in trader.records]))
        for name in names
    }
    with torch.no_grad():
        model = Model(note, hedge.steps, hedge.parts)
        return model.price_gain(seen).numpy()[0].astype(float)


def gain_slopes(note, hedge: SlopeHedge, normals, size: float = TINY) -> np.ndarray:
    """Slopes of the price hedge's gain in every stock's price, then every volatility."""
    slopes = []
    for kind in ("performance", "vols"):
        for asset in range(note.n_assets):
            one = np.arange(note.n_assets) == asset
            ends = []
            for side in (-1, 1):
                value = getattr(note, kind)
                step = side * size * one * (value if kind == "performance" else 1)
                moved = replace(note, **{kind: value + step})
                ends.append(price_gain(moved, hedge, normals))
            slopes.append((ends[1] - ends[0]) / (2 * size))
    return np.array(slopes)


def fit(values, gains, controls) -> np.ndarray:
    """For each number, the best size of its own gain and of every control."""
    return np.array(
        [
            greeks.coefficients(value[None].T, np.vstack([gain, controls]))[:, 0]
            for value, gain in zip(values, gains)
        ]
    )


def left(values, gains, controls, fitted) -> np.ndarray:
    return values - fitted[:, :1] * gains - fitted[:, 1:] @ controls


def price_name(number: int, assets: int) -> str:
    return f"{number}-{assets}-price.npz"


def price_cell(number: int, assets: int, folder: Path) -> dict:
    """The rival, G2's hedge and the price's hedge, on the same paths. The price's hedge
    also gets its best size for each Greek, which G2's does not need."""
    note, seed = note_of(number, assets), [PRICE_SEED, number, assets]
    by_price = SlopeHedge.load(folder / price_name(number, assets), note)
    hedge = load(folder, note, number, [NAME])[NAME]
    methods = capped(note, list(greeks.normals_of(note, BLOCK, [*seed, 0])))
    methods.slopes.traders = [trader := Trader(note, hedge)]
    kept, fitted = {"slopes": [], NAME: [], "price": []}, {}
    hedged = slice(1, 1 + 2 * assets)
    for block in range(BLOCKS + 1):
        normals = list(greeks.normals_of(note, BLOCK, [*seed, block]))
        values, controls = methods.samples("slopes", normals)
        gains = {name: np.zeros_like(values) for name in kept}
        gains[NAME][hedged] = classical.pair_means(trader.gain)
        slopes = gain_slopes(note, by_price, normals)
        gains["price"][hedged] = classical.pair_means(slopes)
        for name, gain in gains.items():
            if block == 0:
                plain = greeks.coefficients((values - gain).T, controls).T
                sizes = np.hstack([np.ones((len(values), 1)), plain])
                if name == "price":
                    sizes[hedged] = fit(values[hedged], gain[hedged], controls)
                fitted[name] = sizes
            else:
                kept[name].append(left(values, gain, controls, fitted[name]))
    cell = {"note": number, "assets": assets}
    for name, parts in kept.items():
        samples = np.concatenate(parts, axis=1)
        cell[name] = {**summary(samples), "tail": tail(samples[1:], BLOCKS)}
    return cell


def judge_c8(cells: list[dict]) -> dict:
    """Report times. The price's hedge is charged what G2's takes, which favours it."""

    def saved(name):
        rows = json.loads((G2 / name).read_text(encoding="utf-8"))
        return {(row["note"], row["assets"]): row for row in rows}

    corrections, timing = saved("031-variance.json"), saved("031-time.json")
    rows = []
    for cell in cells:
        case = cell["note"], cell["assets"]
        taken = {k: timing[case][k] for k in ("slopes", NAME, "correction")}
        taken["price"] = taken[NAME]
        whole = {**cell, "correction": corrections[case]["correction"]}
        scores = score(whole, taken)
        reports = {name: scores[name]["report"] for name in ("slopes", NAME, "price")}
        rows.append({"note": case[0], "assets": case[1], **reports})
    logs = [np.log(row["price"] / row[NAME]) for row in rows]
    return {"c8": judge(logs, C8_RATIO), "rows": rows}


def judge_c7(cells: list[dict]) -> dict:
    return judge([np.log(c["hedge"] / c["ceiling"]) for c in cells], C7_RATIO)


# Step 2: which paths get the correction.


def hedges_of(note, number: int, folder: Path | None, general: Path | None) -> dict:
    """G2's own network for this note, and the one that serves every note."""
    hedges = load(folder, note, number, [NAME]) if folder else {}
    if general:
        hedges["general"] = GeneralHedge.load(general).hedge_for(note)
    return hedges


def distances(samples: np.ndarray) -> np.ndarray:
    """Averages that should be zero, in standard errors. One that never moves is zero."""
    error = samples.std(axis=1, ddof=1) / samples.shape[1] ** 0.5
    mean = samples.mean(axis=1)
    return np.divide(mean, error, out=np.zeros_like(mean), where=error > 0)


def choice_cell(
    number,
    assets,
    seed: int,
    folder: Path | None = None,
    choosers=None,
    checked=RULE,
    general=None,
    times: int = 1,
) -> dict:
    """Noise of a pair for every Greek, in units of its accuracy.

    ``even`` is today's correction, on paths of its own. ``whole`` is each method with
    every path corrected, and ``added`` what picking a share of them adds to it.
    ``checked`` is the way of picking that is tested for bias. A repeat uses ``times``
    as many blocks.
    """
    note, seed = note_of(number, assets), [seed, number, assets]
    units = widths([bump.kind for bump in bumps_of(assets)])[:, None]
    hedges = hedges_of(note, number, folder, general)
    methods = capped(note, list(greeks.normals_of(note, BLOCK, [*seed, 0])))
    methods.slopes.traders = [Trader(note, hedge) for hedge in hedges.values()]
    methods.slopes.traders.append(runner := RunnerUp())
    rows, fitted, found, gaps = slice(0, 2 * assets), {}, [], []
    earned = {name: [] for name in hedges}
    for block in range(times * BLOCKS + 1):
        normals = list(greeks.normals_of(note, BLOCK, [*seed, block]))
        slopes = methods.slopes.values(normals)[1] / units
        controls = classical.pair_means(methods.slopes.controls())
        limits = methods.limits[1:] / units
        held = np.clip(slopes, -limits, limits)
        gains = {"slopes": np.zeros_like(held)}
        for name, trader in zip(hedges, methods.slopes.traders):
            gains[name] = np.zeros_like(held)
            gains[name][rows] = trader.gain / units[rows]
            earned[name].append(classical.pair_means(gains[name][rows]))
        left_of = {n: classical.pair_means(held - gain) for n, gain in gains.items()}
        if block == 0:
            for name, samples in left_of.items():
                fitted[name] = greeks.coefficients(samples.T, controls).T
            continue
        bumped = methods.greeks_of(methods.engines["smooth"].payoffs(normals))[1:]
        fix = bumped / units - held
        on_pairs = classical.pair_means(fix)
        row = {"even": on_pairs.var(axis=1), "main": {}, "whole": {}, "added": {}}
        for name, samples in left_of.items():
            samples = samples - fitted[name] @ controls
            row["main"][name] = samples.var(axis=1)
            row["whole"][name] = (samples + on_pairs).var(axis=1)
        guesses = choosing.guesses(methods.slopes, slopes[rows], 1.0)
        if choosers:
            seen = features(methods.slopes, runner, slopes[rows])
            guesses |= {name: one.size(seen) for name, one in choosers.items()}
        for name, guess in guesses.items():
            pairs = classical.pair_means(guess[None])[0]
            row["added"][name + ", paths"] = [
                choosing.added_noise(fix, choosing.chances(guess, s)) for s in PICKED
            ]
            row["added"][name + ", pairs"] = [
                choosing.added_noise_by_pairs(fix, choosing.chances(pairs, s))
                for s in PICKED
            ]
        chance = choosing.chances(guesses[checked.split(",")[0]], CHECK_SHARE)
        picked = choosing.pick(chance, [*seed, block, 1])
        gaps.append(choosing.missed(fix, chance, picked))
        found.append(row)

    total, variance = np.sum(gaps, axis=0)
    never = variance == 0
    return {
        "note": number,
        "assets": assets,
        "blocks": found,
        "picking_distance": np.where(never, 0, total / np.sqrt(variance + never)),
        "gain_distance": {
            name: distances(np.concatenate(parts, axis=1))
            for name, parts in earned.items()
        },
    }


def noise_of(cell: dict, part: str, name: str | None = None) -> np.ndarray:
    blocks = [row[part] if name is None else row[part][name] for row in cell["blocks"]]
    return np.mean(blocks, axis=0)


def report_work(cell: dict, method: str, seconds: float, fix: float, guess=None):
    """Noise times seconds for one block at the best share of corrected paths. ``fix``
    is for a whole block of corrections. Without a guess they are on other paths."""
    if guess is None:
        main, extra = noise_of(cell, "main", method), noise_of(cell, "even")
        return best_split(main, extra, seconds, fix)
    noise = noise_of(cell, "whole", method) + noise_of(cell, "added", guess)
    work = noise.max(axis=1) * (seconds + PICKED * fix)
    return float(PICKED[np.argmin(work)]), float(work.min())


def rule_time_cell(number, assets, folder, choosers=None, general=None) -> dict:
    """Seconds for a block: the old way, with paths picked, and for picked paths alone."""
    note = note_of(number, assets)
    hedges = hedges_of(note, number, folder, general)
    pilot = list(greeks.normals_of(note, BLOCK, [RULE_TIME_SEED, number, ROUNDS]))
    methods = capped(note, pilot)
    units = widths([bump.kind for bump in bumps_of(assets)])[: 2 * assets, None]
    gained = slice(1, 1 + 2 * assets)

    def normals(number_of_round):
        return greeks.normals_of(note, BLOCK, [RULE_TIME_SEED, number, number_of_round])

    def main(chosen, picking, chooser=None):
        def run(at):
            methods.slopes.traders = [Trader(note, hedge) for hedge in chosen]
            traders, runner = list(methods.slopes.traders), RunnerUp()
            if chooser:
                methods.slopes.traders.append(runner)
            drawn = kept.through(normals(at)) if picking else normals(at)
            price, slopes = methods.slopes.values(drawn)
            values = np.concatenate([price[None], slopes])
            held = np.clip(values, -methods.limits, methods.limits)
            for trader in traders:
                held[gained] -= trader.gain
            controls = classical.pair_means(methods.slopes.controls())
            (
                classical.pair_means(held)
                - np.ones((len(held), len(controls))) @ controls
            )
            if chooser:
                seen = features(methods.slopes, runner, slopes[: 2 * assets] / units)
                choosing.pick(choosing.chances(chooser.size(seen), 0.05), [at])
            elif picking:
                guess = choosing.guesses(methods.slopes, slopes[: 2 * assets], units)
                choosing.pick(choosing.chances(guess[RULE.split(",")[0]], 0.05), [at])

        return run

    def fix(share):
        def run(at):
            picked = choosing.pick(np.full(BLOCK, share), [at])
            chance = np.full(BLOCK, share)
            choosing.correction(methods, kept.normals, zeros, chance, picked)

        return run

    zeros = np.zeros((3 + 2 * assets - (assets == 1), BLOCK))
    kept = choosing.Kept(note, BLOCK)
    list(kept.through(normals(0)))
    actions = {
        "slopes": main([], False),
        "slopes, picking": main([], True),
        **{name: main([hedge], False) for name, hedge in hedges.items()},
        **{f"{name}, picking": main([hedge], True) for name, hedge in hedges.items()},
        "correction": lambda at: methods.correction(list(normals(at))),
        **{f"fix {share}": fix(share) for share in FIX_SHARES},
        **{
            f"{NAME}, {name}": main([hedges[NAME]], True, one)
            for name, one in (choosers or {}).items()
        },
    }
    if general:
        one = GeneralHedge.load(general)
        actions["generator"] = lambda at: one.hedge_for(note)
    seconds, order = {name: [] for name in actions}, list(actions)
    for at in range(ROUNDS):
        shift = at % len(order)
        for name in order[shift:] + order[:shift]:
            started = time.perf_counter()
            actions[name](at)
            seconds[name].append(time.perf_counter() - started)
    taken = {name: float(np.median(values)) for name, values in seconds.items()}
    return {"note": number, "assets": assets, **taken}


def reports(cell: dict, taken: dict, names) -> dict:
    """Seconds to a full report, by the old correction and with paths picked."""
    each, start = np.polyfit(FIX_SHARES, [taken[f"fix {s}"] for s in FIX_SHARES], 1)
    row, scale = {"note": cell["note"], "assets": cell["assets"]}, 1.96**2 / PAIRS
    for name in names:
        _, old = report_work(cell, name, taken[name], taken["correction"])
        seconds = taken[name + ", picking"] + max(start, 0)
        share, new = report_work(cell, name, seconds, each, RULE)
        row |= {name: old * scale, name + ", picking": new * scale}
        row[name + " share"] = share
    return row


def judge_rule(cells: list[dict], timing: list[dict]) -> dict:
    """Step 2a on notes 3 to 11: the old report over the new one."""
    times = {(row["note"], row["assets"]): row for row in timing}
    rows = [
        reports(cell, times[cell["note"], cell["assets"]], ("slopes", NAME))
        for cell in cells
    ]

    def ratio(over, under, assets):
        chosen = [row for row in rows if row["assets"] in assets]
        logs = np.log([row[over] / row[under] for row in chosen])
        return np.exp(interval(logs)).tolist()

    after = NAME + ", picking"
    speed = {
        f"{label}, {assets} stocks": ratio(over, under, assets)
        for assets in ((5,), (10,), (5, 10))
        for label, over, under in (
            ("rival gains", "slopes", "slopes, picking"),
            ("network over new rival", "slopes, picking", after),
            ("network over old rival", "slopes", after),
        )
    }
    chosen = "rival gains, (5, 10) stocks"
    check = agree([np.array(cell["picking_distance"]) for cell in cells])
    return {
        "adopted": bool(speed[chosen][0] >= 1.1 and check["passes"]),
        "speed": speed,
        "check": check,
        "rows": rows,
    }


def judge_settings(cells: list[dict]) -> dict:
    """Step 2a on the tuning notes, with the timings of entries 030 and 031's kind."""
    rows = json.loads((G2 / "030-time.json").read_text(encoding="utf-8"))
    ten = {k: np.mean([row[k] for row in rows]) for k in ("slopes", "correction")}
    rows = json.loads((G2 / "031-time.json").read_text(encoding="utf-8"))
    five = [row for row in rows if row["assets"] == 5]
    five = {k: np.mean([row[k] for row in five]) for k in ("slopes", "correction")}
    result = {}
    for name in cells[0]["blocks"][0]["added"]:
        logs, shares = [], []
        for cell in cells:
            taken = ten if cell["assets"] == 10 else five
            slopes, whole = taken["slopes"], taken["correction"]
            _, old = report_work(cell, "slopes", slopes, whole)
            share, new = report_work(cell, "slopes", slopes, whole - slopes, name)
            logs.append(np.log(old / new))
            shares.append(share)
        result[name] = {
            "faster": float(np.exp(np.mean(logs))),
            "by_case": np.exp(logs).tolist(),
            "shares": shares,
        }
    return result


def train_price(folder: Path, blocks: int, workers: int) -> list[dict]:
    """The notes, paths and settings of G2's step 2, with another aim."""
    from train_g2 import train

    result = []
    for number, assets in PRICE_CASES:
        note, seed = note_of(number, assets), [TRAIN_SEED, number, assets]
        limits = capped(note, list(greeks.normals_of(note, BLOCK, [*seed, 0]))).limits
        limits = limits[1 : 1 + 2 * assets]
        hedges, report = train(
            note, [*seed, 1], [SETTING], limits, blocks, workers, aim="price"
        )
        hedges[SETTING].save(folder / price_name(number, assets))
        result.append({"note": number, "assets": assets, **report})
        print(json.dumps(result[-1]), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "mode",
        choices=[
            "jumps",
            "train-price",
            "price",
            "rules",
            "rule-noise",
            "rule-time",
            "rule-verdict",
        ],
    )
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--blocks", type=int, default=4_400)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train-price":
        result = train_price(args.models, args.blocks, args.workers)
    elif args.mode == "rules":
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(choice_cell, *c, RULE_SEED) for c in RULE_CASES]
            cells = [job.result() for job in jobs]
        result = judge_settings(cells)
        print(json.dumps(result, indent=1))
    elif args.mode in ("rule-noise", "rule-time"):
        # One fresh process each, so that no case slows the next.
        with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
            if args.mode == "rule-time":
                jobs = [
                    pool.submit(rule_time_cell, *c, args.models) for c in TEST_CASES
                ]
            else:
                jobs = [
                    pool.submit(choice_cell, *c, RULE_TEST_SEED, args.models)
                    for c in TEST_CASES
                ]
            result = [job.result() for job in jobs]
    elif args.mode == "rule-verdict":
        inputs = [json.loads(p.read_text(encoding="utf-8")) for p in args.inputs]
        result = judge_rule(*inputs)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    else:
        cases, action, verdict = {
            "jumps": (JUMPS_CASES, jumps_cell, judge_c7),
            "price": (PRICE_CASES, price_cell, judge_c8),
        }[args.mode]
        with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
            jobs = [pool.submit(action, *case, args.models) for case in cases]
            cells = [job.result() for job in jobs]
        result = {"verdict": verdict(cells), "cells": cells}
        print(json.dumps(result["verdict"], indent=1))
    text = json.dumps(result, indent=1, default=np.ndarray.tolist)
    args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
