"""Stage M0: today's network in richer markets. See stages/m0-realistic-markets.md.
Run from the repository root. ``option_quotes.py`` makes the first file.

    python research/ml-monte-carlo/run_m0.py calibrate <quotes> --workers 6 --out <markets>
    python research/ml-monte-carlo/run_m0.py price <markets> --workers 6 --out <prices>
    python research/ml-monte-carlo/run_m0.py noise <markets> --workers 6 --out <noise>
    python research/ml-monte-carlo/run_m0.py time <markets> --out <time>
    python research/ml-monte-carlo/run_m0.py verdict <prices> <noise> <time> --out <file>
    python research/ml-monte-carlo/run_m0.py closer <run B's prices> <run C's> --out <file>

``--repeat`` uses new paths, four times as many. ``time`` should run alone.
``--markets simple pairs`` runs only those (Amendment 2).
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1
import numpy as np
from scipy.stats import norm

import classical
import markets
import random_vols
import worst_of
from general_hedge import Generator
from run_g0 import interval
from run_r5 import MODEL, TARGETS, fit_quick, seconds_to, timed
from worst_of import WIDE, RandomSource, WorstOfNote, sample_note

MARKETS = "simple", "pairs", "term", "skew", "all"
JUDGED = "pairs", "skew"  # C10 is about these two.
NOTES, SIZES, MOST_STOCKS = 24, (3, 5, 10), 10
MOST_NOTES = 30  # M1's exam takes this many, from another seed.
NOTE_SEED, PRICE_SEED, NOISE_SEED, TIME_SEED, REPEAT_SEED = range(1060, 1065)
BLOCK = run_r1.BLOCK_PATHS
PRICE_BLOCKS, NOISE_BLOCKS, GROUPS, ROUNDS, TIMES = 256, 32, 32, 5, 4
QUICK = {
    "log-12": ("log", 12, 8_192),
    "square-12": ("square", 12, 8_192),
    "log-48": ("log", 48, 8_192),
}
METHODS = "engine", "network", *QUICK
ENGINE, NETWORK, FIRST, FIT = range(4)  # Random streams.

LEAST_MOVE, LEAST_KEPT, MOST_LOSERS, TAIL_LIMIT = 0.001, 0.5, 0.05, 3
# Largest and average, for gains and for prices, in each of two runs.
BIAS_TESTS, FALSE_ALARMS = 8, 0.05


def calibrate(data: dict, symbol: str) -> dict:
    """What gives this stock's one-year options back, without and with a schedule."""
    stock, knots = data["stocks"][symbol], data["knots"]
    shapes = {
        "skew": np.ones(markets.DAYS),
        "all": markets.day_vols(knots, stock["vols"]),
    }
    found = {}
    for name, shape in shapes.items():
        wanted = stock["at_90"], stock["vols"][-1]
        terms = data["rate"], stock["dividend_yield"]
        schedule, skew = markets.calibrate(shape, *wanted, *terms)
        level = float(np.sqrt(np.mean(schedule**2)))
        found[name] = {"level": level, "skew": skew}
    return {**stock, **found}


@lru_cache
def contracts_and_baskets(n_stocks: int, seed: int):
    rng = np.random.default_rng(seed)
    return [
        (
            sample_note(rng, within=WIDE)(1).contract,
            rng.choice(n_stocks, MOST_STOCKS, replace=False),
        )
        for _ in range(MOST_NOTES)
    ]


def note_of(data, number: int, assets: int, market: str, seed=NOTE_SEED) -> WorstOfNote:
    chosen = random_vols.MARKETS.get(market)  # M2's. They start from All.
    symbols = list(data["stocks"])
    contract, basket = contracts_and_baskets(len(symbols), seed)[number]
    basket = basket[:assets]
    stocks = [data["stocks"][symbols[i]] for i in basket]
    vols = np.array([stock["vols"][-1] for stock in stocks])
    dividends = np.array([stock["dividend_yield"] for stock in stocks])
    pairs = np.array(data["correlations"])[np.ix_(basket, basket)]
    real = WorstOfNote(contract, np.ones(assets), data["rate"], dividends, vols, pairs)
    twin = markets.simple_twin(real)
    if market == "simple":
        return twin
    market = "all" if chosen else market
    correlation = pairs if market in ("pairs", "all") else twin.correlation
    if market == "pairs":
        return markets.richer(twin, correlation)
    schedule = np.ones((markets.DAYS, assets)) * vols
    if market in ("term", "all"):
        days = [markets.day_vols(data["knots"], stock["vols"]) for stock in stocks]
        schedule = np.stack(days, axis=1)
    if market == "term":
        return markets.richer(twin, correlation, schedule)

    def fitted(fit: str, *names: str) -> list[np.ndarray]:
        return [np.array([stock[fit][name] for stock in stocks]) for name in names]

    levels, skews = fitted(market, "level", "skew")
    if not chosen:
        return markets.richer(twin, correlation, schedule * levels / vols, skews)
    fit, speed, link = chosen
    levels, swings, ties = fitted(fit, "level", "swing", "tie")
    note = markets.richer(twin, correlation, schedule * levels / vols, skews)
    return random_vols.randomised(note, swings, ties, speed, link)


load = lru_cache(Generator.load)


def network_for(note: WorstOfNote):
    network = load(MODEL)
    if isinstance(note, markets.RicherNote):
        return markets.network_hedge(network, note)
    return network.hedge_for(note)


NETWORKS = {"network": network_for}  # M1 scores others as well.


def quick_for(note: WorstOfNote, seed, name: str):
    fit = markets.fit_quick if isinstance(note, markets.RicherNote) else fit_quick
    return fit(note, seed, *QUICK[name])


def run_block(note: WorstOfNote, seed, hedge=None) -> worst_of.Simulation:
    richer = isinstance(note, markets.RicherNote)
    draw = classical.mirrored(classical.generator(seed))
    second = None
    if isinstance(note, random_vols.RandomNote):
        # Prices then move on the same random numbers as in the other markets.
        second = classical.mirrored(classical.generator([*seed, random_vols.STREAM]))
    source = RandomSource(note, BLOCK, draw, second)
    module = markets if richer else worst_of
    return module.simulate(note, source, BLOCK, hedge)


def samples_of(run: worst_of.Simulation) -> np.ndarray:
    """Each pair's payoff, less the gain if there is one."""
    paid = run.payoffs if run.gain is None else run.payoffs - run.gain
    return classical.pair_means(paid)


def helpers_of(samples: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """The best multiple of each final price, to use on other paths."""
    centred = controls - controls.mean(axis=1, keepdims=True)
    return np.linalg.solve(centred @ centred.T, centred @ samples)


def estimator(note: WorstOfNote, seed, hedge=None):
    """Prices a block by its seed. The helpers are fitted here and then fixed."""
    first = run_block(note, seed, hedge)
    beta = helpers_of(samples_of(first), classical.pair_means(first.terminal))

    def estimate(seed) -> np.ndarray:
        run = run_block(note, seed, hedge)
        return samples_of(run) - beta @ classical.pair_means(run.terminal)

    return estimate


class Average:
    """The mean and standard error of samples that come in blocks."""

    def __init__(self) -> None:
        self.means: list[float] = []
        self.squares, self.count = 0.0, 0

    def add(self, values: np.ndarray) -> None:
        self.means.append(float(values.mean()))
        self.squares += float(values @ values)
        self.count += values.size

    def result(self) -> list[float]:
        mean = float(np.mean(self.means))
        variance = self.squares / self.count - mean**2
        return [mean, float(np.sqrt(variance / (self.count - 1)))]


def price_cell(
    data,
    market,
    number,
    assets,
    blocks=PRICE_BLOCKS,
    base=PRICE_SEED,
    seed=NOTE_SEED,
    hedge_for=network_for,
) -> dict:
    """The price by the engine and by the network, and the average of the gain. All
    markets use the same random numbers, so their differences are precise."""
    note = note_of(data, number, assets, market, seed)
    key = [base, number, assets]
    engine = estimator(note, [*key, FIRST, ENGINE])
    hedge = hedge_for(note)
    first = run_block(note, [*key, FIRST, NETWORK], hedge)
    controls = classical.pair_means(first.terminal)
    beta = helpers_of(samples_of(first), controls)
    gain_beta = helpers_of(classical.pair_means(first.gain), controls)
    found = {name: Average() for name in ("engine", "network", "gain")}
    for block in range(blocks):
        found["engine"].add(engine([*key, ENGINE, block]))
        run = run_block(note, [*key, NETWORK, block], hedge)
        controls = classical.pair_means(run.terminal)
        found["network"].add(samples_of(run) - beta @ controls)
        found["gain"].add(classical.pair_means(run.gain) - gain_beta @ controls)
    groups = np.reshape(found["network"].means, (min(GROUPS, blocks), -1)).mean(axis=1)
    return {
        "market": market,
        "note": number,
        "assets": assets,
        **{name: average.result() for name, average in found.items()},
        "groups": groups.tolist(),
    }


def hedges_for(note, key, networks) -> dict:
    hedges = {"engine": None, **{name: make(note) for name, make in networks.items()}}
    for index, name in enumerate(QUICK):
        hedges[name] = quick_for(note, [*key, FIT, index], name)
    return hedges


def noise_cell(
    data,
    market,
    number,
    assets,
    blocks=NOISE_BLOCKS,
    base=NOISE_SEED,
    seed=NOTE_SEED,
    networks=NETWORKS,
) -> dict:
    """Variance for each path, and the noisiest block over the median one."""
    note, key = note_of(data, number, assets, market, seed), [base, number, assets]
    variance, tail = {}, {}
    for name, hedge in hedges_for(note, key, networks).items():
        estimate = estimator(note, [*key, FIRST], hedge)
        every = np.array([estimate([*key, ENGINE, b]) for b in range(blocks)])
        by_block = every.reshape(NOISE_BLOCKS, -1).var(axis=1, ddof=1)
        variance[name] = float(2 * every.var(ddof=1))  # A pair is two paths.
        tail[name] = float(by_block.max() / max(np.median(by_block), 1e-300))
    case = {"market": market, "note": number, "assets": assets}
    return {**case, "variance": variance, "tail": tail}


def time_cell(
    data,
    market,
    number,
    assets,
    rounds=ROUNDS,
    base=TIME_SEED,
    seed=NOTE_SEED,
    networks=NETWORKS,
) -> dict:
    """Seconds for a block, methods alternating, and for what comes before it."""
    note = note_of(data, number, assets, market, seed)
    key = [base, number, assets]
    hedges, setup = {"engine": None}, {"engine": 0.0}
    for name, make in networks.items():
        make(note)  # Reads the file, which a server does once.
        hedges[name], setup[name] = timed(lambda _, make=make: make(note), 6)
    for name in QUICK:
        hedges[name], setup[name] = timed(
            lambda i, name=name: quick_for(note, [*key, FIT, i], name), 3
        )
    methods = {n: estimator(note, [*key, FIRST], h) for n, h in hedges.items()}
    seconds: dict[str, list[float]] = {name: [] for name in methods}
    names = list(methods)
    for number_ in range(rounds):
        shift = number_ % len(names)
        for name in names[shift:] + names[:shift]:
            started = time.perf_counter()
            methods[name]([*key, ENGINE, number_])
            seconds[name].append(time.perf_counter() - started)
    return {
        "market": market,
        "note": number,
        "assets": assets,
        "seconds": {name: float(np.median(s)) for name, s in seconds.items()},
        "setup": setup,
    }


def bias_limits(tests: int, checks=BIAS_TESTS) -> tuple[float, float]:
    """For the largest distance of so many, and for their average."""
    share = FALSE_ALARMS / checks / 2
    return float(norm.ppf(1 - share / tests)), float(norm.ppf(1 - share))


def check_bias(distances: dict[tuple, list[float]], checks=BIAS_TESTS) -> dict:
    """``distances`` holds each note and size's, one for each market. Those share
    their random numbers, so they count as one in the average."""
    every = np.concatenate([np.abs(v) for v in distances.values()])
    limit, average_limit = bias_limits(every.size, checks)
    means = np.array([np.mean(v) for v in distances.values()])
    average = float(means.mean() / means.std(ddof=1) * np.sqrt(means.size))
    return {
        "tests": every.size,
        "largest": float(every.max()),
        "limit": limit,
        "average": average,
        "average_limit": average_limit,
        "passes": bool(every.max() <= limit and abs(average) <= average_limit),
    }


def bias_checks(cells: list[dict], checks=BIAS_TESTS) -> dict:
    gains: dict[tuple, list[float]] = {}
    prices: dict[tuple, list[float]] = {}
    for cell in cells:
        case = cell["note"], cell["assets"]
        mean, error = cell["gain"]
        gains.setdefault(case, []).append(mean / error)
        (ours, our_error), (plain, plain_error) = cell["network"], cell["engine"]
        distance = (ours - plain) / np.hypot(our_error, plain_error)
        prices.setdefault(case, []).append(distance)
    return {"gain": check_bias(gains, checks), "price": check_bias(prices, checks)}


def judge_closer(cells: list[dict]) -> dict:
    """Does Pairs bring the price nearer to All than Simple is? See Amendment 3."""
    price = {(c["market"], c["note"], c["assets"]): c["network"][0] for c in cells}

    def nearer(number: int, assets: int) -> float:
        simple, pairs, everything = (
            price[market, number, assets] for market in ("simple", "pairs", "all")
        )
        return abs(everything - simple) - abs(everything - pairs)

    gained = np.array([[nearer(i, n) for n in SIZES] for i in range(NOTES)])
    overall = interval(gained.mean(axis=1))
    by_size = {f"{n} stocks": interval(g) for n, g in zip(SIZES, gained.T)}
    checks = bias_checks([c for c in cells if c["market"] == "pairs"])
    return {
        "closer": bool(overall[1] > 0 and (gained.mean(axis=0) >= 0).all()),
        "nearer_by": overall,
        "nearer_by_size": by_size,
        "checks": checks,
        "unbiased": all(check["passes"] for check in checks.values()),
    }


def judge_prices(cells: list[dict]) -> dict:
    at = {(c["market"], c["note"], c["assets"]): c for c in cells}
    checks = bias_checks(cells)
    change, moves = {}, {}
    for market in [m for m in MARKETS[1:] if any(key[0] == m for key in at)]:
        for assets in SIZES:
            gaps, errors = [], []
            for (name, number, size), cell in at.items():
                if (name, size) == (market, assets):
                    twin = at["simple", number, assets]
                    paired = np.subtract(cell["groups"], twin["groups"])
                    gaps.append(paired.mean())
                    errors.append(paired.std(ddof=1) / np.sqrt(paired.size))
            row = {
                "size": interval(np.abs(gaps)),
                "signed": interval(np.array(gaps)),
                "largest": float(np.abs(gaps).max()),
                "typical_error": float(np.median(errors)),
            }
            change[f"{market}, {assets} stocks"] = row
            moved = row["size"][0] >= LEAST_MOVE
            moves[market] = bool(moves.get(market) or moved)
    unbiased = all(check["passes"] for check in checks.values())
    return {"moves": moves, "change": change, "checks": checks, "unbiased": unbiased}


def exp(values) -> list[float]:
    return [float(value) for value in np.exp(values)]


def judge_speed(noise: list[dict], timing: list[dict]) -> dict:
    def key(row):
        return row["market"], row["note"], row["assets"]

    times = {key(row): row for row in timing}
    if len(times) != len(noise) or times.keys() != {key(row) for row in noise}:
        raise ValueError("The noise and the times are not of the same cases.")
    logs: dict[tuple, float] = {}
    engine_logs: dict[tuple, float] = {}
    for row in noise:
        taken = times[key(row)]
        for target in TARGETS:
            needed = {
                name: seconds_to(
                    {
                        "path_variance": variance,
                        "seconds": taken["seconds"][name],
                        "setup": taken["setup"][name],
                    },
                    target,
                )
                for name, variance in row["variance"].items()
            }
            ours = needed.pop("network")
            logs[*key(row), target] = np.log(min(needed.values()) / ours)
            engine_logs[*key(row), target] = np.log(needed["engine"] / ours)

    present = [m for m in MARKETS if any(row["market"] == m for row in noise)]
    numbers = sorted({row["note"] for row in noise})
    speed, over_engine, kept, by_size, slower = {}, {}, {}, {}, {}
    for market in present:
        losers = set()
        for target in TARGETS:
            for n in SIZES:
                name = f"{market}, {n} stocks, {target}"
                of = np.array([logs[market, i, n, target] for i in numbers])
                engine = np.array([engine_logs[market, i, n, target] for i in numbers])
                twin = np.array([logs["simple", i, n, target] for i in numbers])
                speed[name], over_engine[name] = (
                    exp(interval(of)),
                    exp(interval(engine)),
                )
                by_size[name] = exp(interval(of - twin))
                losers |= {(i, n) for i, log in zip(numbers, engine) if log < 0}
            shares = [
                np.mean(
                    [
                        logs[market, i, n, target] - logs["simple", i, n, target]
                        for n in SIZES
                    ]
                )
                for i in numbers
            ]
            kept[f"{market}, {target}"] = exp(interval(np.array(shares)))
        slower[market] = len(losers)

    def verdict(names, needed=1) -> str:
        found = [kept[f"{market}, {target}"] for market in names for target in TARGETS]
        if any(average < LEAST_KEPT for average, _, _ in found):
            return "refuted"
        if len(names) < needed:
            return "needs both"
        holds = all(low >= LEAST_KEPT for _, low, _ in found)
        return "holds" if holds else "undecided"

    others = [market for market in present if market != "simple"]
    cases = len(numbers) * len(SIZES)
    tails = {
        f"{', '.join(map(str, key(row)))}, {name}": tail
        for row in noise
        for name, tail in row["tail"].items()
        if tail > TAIL_LIMIT
    }
    return {
        "C10": verdict([m for m in others if m in JUDGED], len(JUDGED)),
        "keeps_half": {market: verdict([market]) for market in others},
        "can_be_served": {
            market: slower[market] <= MOST_LOSERS * cases
            and all(
                low > 1
                for name, (_, low, _) in speed.items()
                if name.startswith(f"{market},")
            )
            for market in others
        },
        "kept": kept,
        "kept_by_size": by_size,
        "speed": speed,
        "speed_over_engine": over_engine,
        "slower_than_engine": slower,
        "long_tails": tails,
    }


def cases_of(names, notes=NOTES) -> list[tuple[str, int, int]]:
    sizes = sorted(SIZES, reverse=True)
    return [(m, i, n) for n in sizes for i in range(notes) for m in names]


def run_cells(
    action, data, names, workers: int, fresh: bool, notes=NOTES, **given
) -> list[dict]:
    """Every case. A timed one gets a new process, so that none slows the next."""
    cases = cases_of(names, notes)
    tasks = {"max_tasks_per_child": 1} if fresh else {}
    with ProcessPoolExecutor(workers, **tasks) as pool:
        jobs = {pool.submit(action, data, *case, **given): case for case in cases}
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 30 == 0:
                print(done, "of", len(jobs), flush=True)
        return [job.result() for job in jobs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "mode", choices=["calibrate", "price", "noise", "time", "verdict", "closer"]
    )
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--markets", nargs="+", choices=MARKETS, default=MARKETS)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    given = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    data = given[0]
    if args.mode == "calibrate":
        symbols = list(data["stocks"])
        with ProcessPoolExecutor(args.workers) as pool:
            found = pool.map(calibrate, [data] * len(symbols), symbols)
        report = {**data, "stocks": dict(zip(symbols, found))}
    elif args.mode == "verdict":
        prices, noise, timing = (file["rows"] for file in given)
        report = {"prices": judge_prices(prices), "speed": judge_speed(noise, timing)}
        print(json.dumps(report, indent=1))
    elif args.mode == "closer":
        report = judge_closer([row for file in given for row in file["rows"]])
        print(json.dumps(report, indent=1))
    else:
        action, more = {
            "price": (price_cell, {"blocks": PRICE_BLOCKS}),
            "noise": (noise_cell, {"blocks": NOISE_BLOCKS}),
            "time": (time_cell, {}),
        }[args.mode]
        if args.repeat and more:
            more = {"blocks": TIMES * more["blocks"], "base": REPEAT_SEED}
        alone = args.mode == "time"
        rows = run_cells(action, data, args.markets, args.workers, alone, **more)
        report = {"run_seconds": time.perf_counter() - started, "rows": rows}
    text = json.dumps(report, indent=1) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
