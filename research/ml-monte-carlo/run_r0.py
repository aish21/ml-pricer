"""Stage R0: how fast could a perfect hedge make today's note? See stages/.

Run from the repository root:

    python research/ml-monte-carlo/run_r0.py --out research/ml-monte-carlo/results/001.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import numpy as np  # noqa: E402

from hedged_kernel import simulate_hedged  # noqa: E402
from phoenix_grid import PhoenixGrid, hedge_schedule  # noqa: E402
from src.final.fast_engine import build_path_plan, simulate_payoffs  # noqa: E402
from unittests.helpers import golden_contract_and_market  # noqa: E402

REFERENCES = HERE.parents[1] / "unittests/golden/phoenix-high-precision-reference.json"
PARTS = (1, 3, 6, 13, 26, None)
SEED = 20261223
N_PATHS = 32_768
BOOTSTRAPS = 10_000
FAMILY_LEVEL = 0.05


def mirrored(seed: list[int]):
    """Antithetic draws, as the engine makes them."""
    rng = np.random.Generator(np.random.PCG64(seed))

    def draw(_: int) -> np.ndarray:
        half = rng.standard_normal(N_PATHS // 2)
        return np.concatenate([half, -half])

    return draw


def pairs(samples: np.ndarray) -> np.ndarray:
    half = N_PATHS // 2
    return (samples[:half] + samples[half:]) / 2


def run_baseline(plan, seed):
    started = time.perf_counter()
    payoffs, controls = simulate_payoffs(plan, mirrored(seed), N_PATHS)
    y, c = pairs(payoffs), pairs(controls)
    centred = c - c.mean()
    beta = float(centred @ (y - y.mean()) / (centred @ centred))
    samples = y - beta * (c - plan.control_expectation)
    mean, variance = float(samples.mean()), float(samples.var(ddof=1))
    elapsed = time.perf_counter() - started
    return mean, variance, elapsed, float(payoffs.var(ddof=1))


def run_hedged(plan, seed, hedge):
    started = time.perf_counter()
    payoffs, gain = simulate_hedged(plan, mirrored(seed), N_PATHS, hedge)
    residual = payoffs - gain
    samples = pairs(residual)
    mean, variance = float(samples.mean()), float(samples.var(ddof=1))
    elapsed = time.perf_counter() - started
    return mean, variance, elapsed, float(residual.var(ddof=1))


def network_seconds(repeats: int = 50) -> float:
    """Median time for one date's forward pass of a 3-16-16-1 network."""
    rng = np.random.default_rng(0)
    sizes = [(3, 16), (16, 16), (16, 1)]
    layers = [rng.standard_normal(size).astype(np.float32) for size in sizes]
    inputs = rng.standard_normal((N_PATHS, 3)).astype(np.float32)
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        out = inputs
        for layer in layers[:-1]:
            out = np.maximum(out @ layer + 0.1, 0.0)
        out = out @ layers[-1]
        times.append(time.perf_counter() - started)
    return float(np.median(times))


def interval(log_ratios: np.ndarray, level: float) -> list[float]:
    """Bootstrap over rounds of the geometric mean over notes and rounds."""
    rng = np.random.default_rng(SEED)
    per_round = log_ratios.mean(axis=0)
    picks = rng.integers(0, per_round.size, (BOOTSTRAPS, per_round.size))
    tail = 100 * level / 2
    bounds = np.percentile(per_round[picks].mean(axis=1), [tail, 100 - tail])
    return [float(value) for value in np.exp(bounds)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cases = json.loads(REFERENCES.read_text(encoding="utf-8"))["cases"]
    notes = []
    for case in cases:
        plan = build_path_plan(*golden_contract_and_market(case))
        started = time.perf_counter()
        grid = PhoenixGrid(plan)
        settings = []
        for parts in PARTS:
            schedule = hedge_schedule(plan, parts)
            price, hedge, arrivals = grid.solve(schedule, table=True)
            settings.append(
                {
                    "parts": parts,
                    "dates": len(schedule),
                    "hedge": hedge,
                    "value_function_variance": grid.value_function_variance(
                        schedule, arrivals
                    ),
                }
            )
        notes.append(
            {
                "case_id": case["case_id"],
                "plan": plan,
                "price": price,
                "z_reference": (price - case["price"]) / case["standard_error"],
                "settings": settings,
                "grid_seconds": time.perf_counter() - started,
            }
        )
        print(
            case["case_id"],
            "grid",
            round(notes[-1]["grid_seconds"], 1),
            "s",
            flush=True,
        )

    # (note, round, method, [mean, pair variance, seconds, single-path variance])
    runs = np.zeros((len(notes), args.rounds, 1 + len(PARTS), 4))
    network = []
    for round_number in range(args.rounds):
        for i, note in enumerate(notes):
            seed = [SEED, i, round_number]
            order = np.roll(np.arange(1 + len(PARTS)), round_number)
            for method in order:
                if method == 0:
                    runs[i, round_number, 0] = run_baseline(note["plan"], seed)
                else:
                    hedge = note["settings"][method - 1]["hedge"]
                    runs[i, round_number, method] = run_hedged(
                        note["plan"], seed, hedge
                    )
        network.append(network_seconds())

    work = np.log(runs[..., 1] * runs[..., 2])
    level = FAMILY_LEVEL / len(PARTS)
    network_time = float(np.median(network))
    summary = []
    for k, parts in enumerate(PARTS, start=1):
        log_speed = work[:, :, 0] - work[:, :, k]
        dates = np.array([note["settings"][k - 1]["dates"] for note in notes])
        with_network = runs[:, :, k, 2] + dates[:, None] * network_time
        log_network = work[:, :, 0] - np.log(runs[:, :, k, 1] * with_network)
        summary.append(
            {
                "parts": parts,
                "dates": dates.tolist(),
                "speed_up": float(np.exp(log_speed.mean())),
                "speed_up_interval": interval(log_speed, level),
                "speed_up_with_network": float(np.exp(log_network.mean())),
                "speed_up_with_network_interval": interval(log_network, level),
            }
        )

    report = {
        "n_paths": N_PATHS,
        "rounds": args.rounds,
        "seed": SEED,
        "interval_level": 1 - level,
        "network_seconds_per_date": network_time,
        "summary": summary,
        "notes": [],
    }
    for i, note in enumerate(notes):
        pooled = runs[i].mean(axis=0)
        rows = []
        for k, setting in enumerate(note["settings"], start=1):
            error = np.sqrt(pooled[k, 1] / (args.rounds * N_PATHS / 2))
            rows.append(
                {
                    "dates": setting["dates"],
                    "z_against_grid": float((pooled[k, 0] - note["price"]) / error),
                    "variance_ratio": float(pooled[0, 1] / pooled[k, 1]),
                    "time_ratio": float(np.median(runs[i, :, k, 2] / runs[i, :, 0, 2])),
                    "speed_up": float(np.exp((work[i, :, 0] - work[i, :, k]).mean())),
                    "path_variance_hedged": float(pooled[k, 3]),
                    "path_variance_value_function": setting["value_function_variance"],
                }
            )
        report["notes"].append(
            {
                "case_id": note["case_id"],
                "grid_price": note["price"],
                "z_reference": note["z_reference"],
                "grid_seconds": note["grid_seconds"],
                "baseline_seconds": float(np.median(runs[i, :, 0, 2])),
                "path_variance_plain": float(pooled[0, 3]),
                "settings": rows,
            }
        )
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
