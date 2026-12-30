"""Time to the same error, with the learned hedge and without it.

``python benchmarks/worst_of.py --check 2`` fails if ML is not at least that many
times faster on the 5-stock note below. Speed is variance times time, so neither
way has to run to a target. Batches alternate, because machines drift.
"""

import argparse
import sys
import time

import numpy as np

from src.final.worst_of.engine import price_worst_of
from src.final.worst_of.network import load_hedge_network
from src.final.worst_of.note import WorstOfNote

ROUNDS = 7
PATHS = 65_536
NOTE = WorstOfNote(
    observations=4,
    autocall_barrier=1.0,
    coupon_barrier=0.7,
    coupon_rate=0.03,
    knock_in=0.6,
    memory_coupon=True,
    rate=0.04,
    correlation=0.4,
    vols=np.linspace(0.2, 0.45, 5),
    dividends=np.full(5, 0.01),
)


def cost(seed: int, network) -> float:
    started = time.perf_counter()
    result = price_worst_of(
        NOTE,
        seed=seed,
        half_width=None,
        deadline_ms=None,
        network=network,
        max_paths=PATHS,
    )
    return result["standard_error"] ** 2 * (time.perf_counter() - started)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=float, help="fail below this speed-up")
    minimum = parser.parse_args().check

    network = load_hedge_network()
    ratios = [cost(i, None) / cost(100 + i, network) for i in range(ROUNDS)]
    speed_up = float(np.median(ratios))
    print(
        f"ML reaches the same error {speed_up:.2f}x faster "
        f"(range {min(ratios):.2f} to {max(ratios):.2f}, {ROUNDS} rounds)"
    )
    if minimum is not None and speed_up < minimum:
        print(f"below the required {minimum}x", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
