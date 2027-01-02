"""Stage M2: random volatility. See stages/m2-random-volatility.md. Run from the
repository root.

    python research/ml-monte-carlo/run_m2.py fit <045-market> <one-year volatilities> --out <market>
    python research/ml-monte-carlo/run_m2.py prices <market> --out <prices>
    python research/ml-monte-carlo/run_m2.py noise <market> --out <noise>
    python research/ml-monte-carlo/run_m2.py times <market> --out <times>
    python research/ml-monte-carlo/run_m2.py verdict <prices> <noise> <times> --out <file>

``times`` should run alone. ``--repeat`` uses new paths, four times as many.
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

import markets
import random_vols
import run_m1
from run_g0 import interval

NETWORK = str(Path(__file__).resolve().parent / "models" / "general-skew.npz")
PRICED = "simple", "all", *random_vols.MARKETS
REAL = "real-separate", "real-together"  # C14 and C15 are about these.
TIMED = "all", *REAL
NOTE_SEED, PRICE_SEED, NOISE_SEED, TIME_SEED, REPEAT_SEED = range(1080, 1085)
PRICE_BLOCKS, BIAS_TESTS = 128, 4
LEAST_SPEED, LEAST_REMOVED = 2, 0.5
MOST_MISS, MOST_MISSED = 0.003, 4  # In volatility, and in stocks.
CHECKED = (0.6, 0.8, 1.1)  # Strikes that nothing was fitted to.


def fit(data: dict, smiles: dict, symbol: str) -> dict:
    """What gives this stock's one-year options back when volatility is random."""
    stock = data["stocks"][symbol]
    terms = data["rate"], stock["dividend_yield"]
    points = np.array(sorted(point for point in smiles[symbol].values() if point))
    far = {
        str(strike): float(np.interp(strike, *points.T))
        for strike in (0.7, *CHECKED)
        if points[0, 0] - 0.01 <= strike <= points[-1, 0]
    }
    days = markets.day_vols(data["knots"], stock["vols"])
    shape = days / np.sqrt(np.mean(days**2))
    schedule, skew = shape * stock["all"]["level"], stock["all"]["skew"]
    strikes = [strike for strike in CHECKED if str(strike) in far]
    own = markets.option_vols(schedule, skew, *terms, (*random_vols.STRIKES, *strikes))
    wanted = {
        "matched": own[:3].tolist(),
        "real": [far["0.7"], stock["at_90"], stock["vols"][-1]],
    }
    wanted["real-fast"] = wanted["real"]
    speeds = {name: speed for name, speed, _ in random_vols.MARKETS.values()}
    found = {
        name: {
            **random_vols.fitted(shape, wanted[name], speed, *terms),
            "wanted": wanted[name],
        }
        for name, speed in speeds.items()
    }
    options = random_vols.Options(shape, speeds["real"], *terms, random_vols.FIT_SEED)
    real = [found["real"][name] for name in ("level", "swing", "tie")]
    market = np.array([far[str(strike)] for strike in strikes])
    check = {  # The model's volatility less the market's.
        "all": dict(zip(map(str, strikes), (own[3:] - market).tolist())),
        "real": dict(
            zip(map(str, strikes), (options.vols(*real, strikes) - market).tolist())
        ),
    }
    return {**stock, **found, "far": far, "check": check}


def run_part(part: str, data: dict, workers: int, repeat: bool) -> list[dict]:
    """The new network. Today's runs beside it, and is not a rival."""
    ours = partial(run_m1.hedge_from, NETWORK)
    both = {"networks": {"network": ours, "today": run_m0.network_for}}
    more = run_m0.TIMES if repeat else 1
    base = {"prices": PRICE_SEED, "noise": NOISE_SEED, "times": TIME_SEED}[part]
    given = {"base": REPEAT_SEED if repeat else base, "seed": NOTE_SEED}
    if part == "prices":
        given |= {"hedge_for": ours, "blocks": more * PRICE_BLOCKS}
        return run_m0.run_cells(
            run_m0.price_cell, data, PRICED, workers, False, **given
        )
    if part == "noise":
        given |= {**both, "blocks": more * run_m0.NOISE_BLOCKS}
        return run_m0.run_cells(run_m0.noise_cell, data, TIMED, workers, False, **given)
    return run_m0.run_cells(run_m0.time_cell, data, TIMED, 1, True, **both, **given)


def verdict_of(rows: list[list[float]], holds, refuted) -> str:
    """Each row is an average and its 95% interval."""
    if any(refuted(row) for row in rows):
        return "refuted"
    return "holds" if all(holds(row) for row in rows) else "undecided"


def judge_prices(cells: list[dict]) -> dict:
    """C14: does the skew rule remove at least half of the page's error?"""
    price = {(c["market"], c["note"], c["assets"]): c["network"][0] for c in cells}

    def table(market: str) -> np.ndarray:  # (note, size)
        return np.array(
            [[price[market, i, n] for n in run_m0.SIZES] for i in range(run_m0.NOTES)]
        )

    prices = {market: table(market) for market in PRICED}

    def error(market: str, truth: str) -> np.ndarray:
        return np.abs(prices[market] - prices[truth]).mean(axis=1)

    def moved(market: str, start: str) -> dict:
        gap = prices[market] - prices[start]
        sizes = {f"{n} stocks": interval(g) for n, g in zip(run_m0.SIZES, gap.T)}
        return {"every": interval(gap.mean(axis=1)), **sizes}

    left = {
        market: interval(
            error("all", market) - (1 - LEAST_REMOVED) * error("simple", market)
        )
        for market in PRICED[2:]
    }
    checks = run_m0.bias_checks(cells, BIAS_TESTS)
    return {
        "C14": verdict_of(
            [left[market] for market in REAL],
            holds=lambda row: row[2] < 0,
            refuted=lambda row: row[0] > 0,
        ),
        "less_half_of_simples_error": left,
        "error_of_simple": {m: interval(error("simple", m)) for m in PRICED[2:]},
        "error_of_all": {m: interval(error("all", m)) for m in PRICED[2:]},
        "moved": {
            f"{market} less {start}": moved(market, start)
            for market, start in (
                ("simple", "all"),
                *((market, "all") for market in PRICED[2:]),
                ("real-together", "matched"),
                ("real-together", "real-separate"),
                ("real-fast", "real-together"),
            )
        },
        "checks": checks,
        "unbiased": all(check["passes"] for check in checks.values()),
    }


def judge_speed(noise: list[dict], times: list[dict]) -> dict:
    """C15: is the network still at least twice as fast as the fastest rival?"""
    needed = run_m1.seconds_needed(noise, times)
    others = ["engine", *run_m0.QUICK]

    def compared(market: str, rivals, ours="network") -> dict[tuple, float]:
        return {
            key: min(seconds[rival] for rival in rivals) / seconds[ours]
            for (name, *key), seconds in needed.items()
            if name == market
            for key in [tuple(key)]
        }

    def by_cell(ratios: dict[tuple, float]) -> dict[str, list[float]]:
        return {
            f"{size} stocks, {target}": run_m1.over_notes(
                {k: v for k, v in ratios.items() if k[1:] == (size, target)}
            )
            for size in run_m0.SIZES
            for target in run_m1.TARGETS
        }

    fastest = {market: compared(market, others) for market in TIMED}
    speed = {market: by_cell(ratios) for market, ratios in fastest.items()}
    cut = {
        market: {
            (row["note"], row["assets"]): row["variance"]["engine"]
            / row["variance"]["network"]
            for row in noise
            if row["market"] == market
        }
        for market in TIMED
    }
    return {
        "C15": verdict_of(
            [row for market in REAL for row in speed[market].values()],
            holds=lambda row: row[1] >= LEAST_SPEED,
            refuted=lambda row: row[0] < LEAST_SPEED,
        ),
        "speed": speed,
        "speed_overall": {m: run_m1.over_notes(r) for m, r in fastest.items()},
        "kept_of_all": {
            market: run_m1.over_notes(
                {k: v / fastest["all"][k] for k, v in fastest[market].items()}
            )
            for market in REAL
        },
        "noise_cut": {
            market: run_m1.over_notes(found) for market, found in cut.items()
        },
        "over_today": {
            market: run_m1.over_notes(compared(market, ["today"])) for market in TIMED
        },
        "slower_than_engine": {
            market: len(
                {k[:2] for k, v in compared(market, ["engine"]).items() if v < 1}
            )
            for market in TIMED
        },
        "long_tails": {
            f"{row['market']}, {row['note']}, {row['assets']}, {name}": tail
            for row in noise
            for name, tail in row["tail"].items()
            if tail > run_m0.TAIL_LIMIT
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["fit", "prices", "noise", "times", "verdict"])
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    given = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    if args.part == "fit":
        data, smiles = given
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = {s: pool.submit(fit, data, smiles, s) for s in data["stocks"]}
            stocks = {symbol: job.result() for symbol, job in jobs.items()}
        report = {**data, "stocks": stocks}
        missed = {
            name: [s for s, stock in stocks.items() if stock[name]["miss"] > MOST_MISS]
            for name in ("matched", "real", "real-fast")
        }
        print("Not fitted:", missed)
        if max(map(len, missed.values())) > MOST_MISSED:
            print("Too many. The plan says to stop here.")
    elif args.part == "verdict":
        prices, noise, times = (file["rows"] for file in given)
        report = {"prices": judge_prices(prices), "speed": judge_speed(noise, times)}
        print(json.dumps(report, indent=1))
    else:
        rows = run_part(args.part, given[0], args.workers, args.repeat)
        report = {"run_seconds": time.perf_counter() - started, "rows": rows}
    text = json.dumps(report, indent=1) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
