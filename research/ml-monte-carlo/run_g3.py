"""Stage G3: one network for every note's risk report. See stages/g3-one-network.md.

Run from the repository root. Step 1 needs PyTorch and G2's networks.

    python research/ml-monte-carlo/run_g3.py jumps --models <folder> --workers 6 --out <file>
    python research/ml-monte-carlo/run_g3.py train-price --models <folder> --workers 6 --out <file>
    python research/ml-monte-carlo/run_g3.py price --models <folder> --workers 6 --out <file>
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np

import classical
import greeks
from run_g0 import BLOCK, interval, note_of
from run_g1 import summary
from run_g2 import (
    BLOCKS,
    CEILING_BLOCKS,
    STATES,
    TRAIN_SEED,
    capped,
    explained_by,
    load,
    score,
    tail,
)
from slope_hedge import SlopeHedge, Trader
from slopes import SlopeEngine

SETTING, NAME = (24, 8), "24x8"
JUMPS_SEED, PRICE_SEED = 1040, 1042
JUMPS_CASES = [(n, 10) for n in range(3)] + [(n, 5) for n in range(3, 6)]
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
    parser.add_argument("mode", choices=["jumps", "train-price", "price"])
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=4_400)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train-price":
        result = train_price(args.models, args.blocks, args.workers)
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
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
