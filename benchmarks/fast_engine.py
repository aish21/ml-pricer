"""Speed and variance-reduction benchmark for the fast Phoenix engine.

Run from the repository root:

    python benchmarks/fast_engine.py              print the tables
    python benchmarks/fast_engine.py --check R    exit 1 if fast / reference < R

The gate compares the two engines on the same machine, so the ratio does not
depend on how fast the machine is. Every timing is the best of five runs after
one warm-up, and covers the whole pricing call.
"""

import argparse
import math
import platform
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable

# Run as a script, Python puts benchmarks/ on the path rather than the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.final.fast_engine import (
    CONFIDENCE_Z,
    build_path_plan,
    price_phoenix_fast,
    simulate_payoffs,
)
from src.final.market import EquityMarketSegment
from src.final.reference_pricer import price_phoenix_reference
from unittests.helpers import make_contract, make_term_structure

REFERENCE_PATHS = 20_000
FAST_PATHS = 262_144
VARIANCE_REDUCTION_PATHS = 200_000
TARGET_HALF_WIDTH = 0.001
REPEATS = 5
SEED = 42
# The pilot that sizes the reference run uses its own seed, so the timed run
# does not reuse the draws it was sized on.
PILOT_SEED = SEED + 1
# Path counts at which plain Monte Carlo matches the shadow surrogate's error.
SMALL_RUN_PATHS = (16, 20)

# Each maps a seed to a function that returns that many standard normals.
GENERATORS = {
    "legacy RandomState.randn": lambda seed: np.random.RandomState(seed).randn,
    "PCG64 standard_normal": lambda seed: np.random.Generator(
        np.random.PCG64(seed)
    ).standard_normal,
}

NOTES = {
    "default, vol 0.20": (make_contract(), make_term_structure()),
    "vol 0.35": (
        make_contract(),
        make_term_structure(
            [
                EquityMarketSegment(
                    end_time_years=1.0,
                    risk_free_rate=0.03,
                    dividend_yield=0.0,
                    volatility=0.35,
                )
            ]
        ),
    ),
}

VARIANCE_REDUCTIONS = {
    "plain": {"antithetic": False, "control_variate": False},
    "antithetic only": {"antithetic": True, "control_variate": False},
    "control variate only": {"antithetic": False, "control_variate": True},
    "both": {"antithetic": True, "control_variate": True},
}


def best_time(run: Callable[[], dict[str, Any]]) -> tuple[float, dict[str, Any]]:
    """Seconds for the fastest of ``REPEATS`` runs after one warm-up."""
    result = run()
    timings = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        result = run()
        timings.append(time.perf_counter() - started)
    return min(timings), result


def fast_run(contract, market, n_paths: int, **flags) -> Callable[[], dict]:
    """A fixed run of ``n_paths`` paths: no target and no deadline."""
    return partial(
        price_phoenix_fast,
        contract,
        market,
        seed=SEED,
        half_width=None,
        deadline_ms=None,
        max_paths=n_paths,
        **flags,
    )


def throughput_ratios() -> list[float]:
    """Print paths per second for both engines and return fast / reference."""
    print("## Throughput\n")
    print(
        f"Reference: {REFERENCE_PATHS:,} paths. Fast: {FAST_PATHS:,} paths, "
        "antithetic and control variate on.\n"
    )
    print("| Note | Reference paths/s | Fast paths/s | Fast / reference |")
    print("|---|---:|---:|---:|")
    ratios = []
    for name, (contract, market) in NOTES.items():
        reference_seconds, _ = best_time(
            partial(price_phoenix_reference, contract, market, REFERENCE_PATHS, SEED)
        )
        fast_seconds, result = best_time(fast_run(contract, market, FAST_PATHS))
        assert result["n_paths"] == FAST_PATHS
        reference_rate = REFERENCE_PATHS / reference_seconds
        fast_rate = FAST_PATHS / fast_seconds
        ratios.append(fast_rate / reference_rate)
        print(
            f"| {name} | {reference_rate:,.0f} | {fast_rate:,.0f} "
            f"| {ratios[-1]:.2f} |"
        )
    print()
    return ratios


def variance_reduction_tables() -> None:
    """Print the paths and time each variance reduction needs for the target."""
    print("## Variance reduction\n")
    print(
        f"Fixed {VARIANCE_REDUCTION_PATHS:,}-path runs. Paths needed for "
        f"+/-{TARGET_HALF_WIDTH} = n_paths * (achieved half-width / "
        f"{TARGET_HALF_WIDTH})^2; time to target = paths needed * time per path.\n"
    )
    for name, (contract, market) in NOTES.items():
        print(f"### {name}\n")
        print(
            "| Reduction | Price | Half-width | Paths needed | Time per path (us) "
            "| Time to target (ms) | Time cut vs plain |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|")
        plain_ms = None
        for label, flags in VARIANCE_REDUCTIONS.items():
            seconds, result = best_time(
                fast_run(contract, market, VARIANCE_REDUCTION_PATHS, **flags)
            )
            per_path = seconds / result["n_paths"]
            paths_needed = (
                result["n_paths"]
                * (result["achieved_half_width"] / TARGET_HALF_WIDTH) ** 2
            )
            target_ms = paths_needed * per_path * 1000.0
            if plain_ms is None:
                plain_ms = target_ms
            print(
                f"| {label} | {result['price']:.5f} "
                f"| {result['achieved_half_width']:.6f} | {paths_needed:,.0f} "
                f"| {per_path * 1e6:.3f} | {target_ms:.1f} "
                f"| {1 - target_ms / plain_ms:.1%} |"
            )
        print()


def end_to_end_table() -> None:
    """Print the time each engine takes to price to the target half-width.

    The fast engine runs adaptively and finds its own path count. The
    reference engine is given, up front, the count its payoff standard
    deviation implies, which favours the reference.
    """
    print("## End to end\n")
    print(
        f"Fast: adaptive run to +/-{TARGET_HALF_WIDTH}, no deadline. Reference: "
        f"the path count a {REFERENCE_PATHS:,}-path pilot (seed {PILOT_SEED}) "
        f"implies for +/-{TARGET_HALF_WIDTH}, given up front.\n"
    )
    print(
        "| Note | Reference paths | Reference half-width | Reference (ms) "
        "| Fast paths | Fast batches | Fast half-width | Fast (ms) "
        "| Reference / fast |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, (contract, market) in NOTES.items():
        pilot = price_phoenix_reference(contract, market, REFERENCE_PATHS, PILOT_SEED)
        payoff_std = pilot["standard_error"] * math.sqrt(REFERENCE_PATHS)
        reference_paths = math.ceil(
            (CONFIDENCE_Z * payoff_std / TARGET_HALF_WIDTH) ** 2
        )
        reference_seconds, reference = best_time(
            partial(price_phoenix_reference, contract, market, reference_paths, SEED)
        )
        fast_seconds, fast = best_time(
            partial(
                price_phoenix_fast,
                contract,
                market,
                seed=SEED,
                half_width=TARGET_HALF_WIDTH,
                deadline_ms=None,
            )
        )
        reference_half_width = CONFIDENCE_Z * reference["standard_error"]
        print(
            f"| {name} | {reference_paths:,} | {reference_half_width:.6f} "
            f"| {reference_seconds * 1000.0:.1f} | {fast['n_paths']:,} "
            f"| {fast['batches']} | {fast['achieved_half_width']:.6f} "
            f"| {fast_seconds * 1000.0:.1f} "
            f"| {reference_seconds / fast_seconds:.2f} |"
        )
    print()


def kernel_run(contract, market, generator: str) -> Callable[[], dict]:
    """Plain streaming kernel on ``REFERENCE_PATHS`` paths, fed ``generator``."""

    def run() -> dict[str, Any]:
        plan = build_path_plan(contract, market)
        draw = GENERATORS[generator](SEED)
        payoffs, _ = simulate_payoffs(
            plan, lambda _: draw(REFERENCE_PATHS), REFERENCE_PATHS
        )
        return {"price": float(payoffs.mean())}

    return run


def speed_up_by_change_table() -> None:
    """Print the streaming kernel's and the generator's shares of the speed-up."""
    print("## Speed-up by change\n")
    print(
        f"Plain Monte Carlo, {REFERENCE_PATHS:,} paths, no variance reduction. "
        "Kernel gain = reference / (kernel + RandomState); generator gain = "
        "(kernel + RandomState) / (kernel + PCG64); both = reference / "
        "(kernel + PCG64).\n"
    )
    print(
        "| Note | Reference (ms) | Kernel + RandomState (ms) | Kernel + PCG64 (ms) "
        "| Kernel gain | Generator gain | Both |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, (contract, market) in NOTES.items():
        reference_seconds, _ = best_time(
            partial(price_phoenix_reference, contract, market, REFERENCE_PATHS, SEED)
        )
        legacy_seconds, _ = best_time(
            kernel_run(contract, market, "legacy RandomState.randn")
        )
        pcg_seconds, _ = best_time(
            kernel_run(contract, market, "PCG64 standard_normal")
        )
        print(
            f"| {name} | {reference_seconds * 1000.0:.1f} "
            f"| {legacy_seconds * 1000.0:.1f} | {pcg_seconds * 1000.0:.1f} "
            f"| {reference_seconds / legacy_seconds:.2f} "
            f"| {legacy_seconds / pcg_seconds:.2f} "
            f"| {reference_seconds / pcg_seconds:.2f} |"
        )
    print()


def small_run_table() -> None:
    """Print the reference engine's time for the smallest useful runs."""
    print("## Small runs\n")
    print("Reference engine, whole pricing call.\n")
    print("| Note | Paths | Time (ms) |")
    print("|---|---:|---:|")
    for name, (contract, market) in NOTES.items():
        for n_paths in SMALL_RUN_PATHS:
            seconds, _ = best_time(
                partial(price_phoenix_reference, contract, market, n_paths, SEED)
            )
            print(f"| {name} | {n_paths} | {seconds * 1000.0:.2f} |")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        type=float,
        metavar="RATIO",
        help="only measure throughput; exit 1 if a note's ratio is below RATIO",
    )
    args = parser.parse_args()

    print(
        f"Python {platform.python_version()}, numpy {np.__version__}, "
        f"{platform.platform()}, {platform.processor()}\n"
    )
    ratios = throughput_ratios()
    if args.check is not None:
        lowest = min(ratios)
        if lowest < args.check:
            print(f"FAIL: lowest ratio {lowest:.2f} is below {args.check}")
            return 1
        print(f"OK: lowest ratio {lowest:.2f} is at least {args.check}")
        return 0
    variance_reduction_tables()
    end_to_end_table()
    speed_up_by_change_table()
    small_run_table()
    return 0


if __name__ == "__main__":
    sys.exit(main())
