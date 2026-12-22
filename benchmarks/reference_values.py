"""One-off high-precision reference prices from the reference engine.

Run from the repository root:

    python benchmarks/reference_values.py                    all agreement cases
    python benchmarks/reference_values.py --case coverage    one case, others kept

Each case is priced in chunks of ``CHUNK_PATHS`` paths with seeds
``FIRST_CHUNK_SEED + i``, and the chunks are pooled exactly. The output file is
updated case by case and is frozen once committed; this script is kept for
provenance, not to regenerate the values.
"""

import argparse
import json
import math
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

# Run as a script, Python puts benchmarks/ on the path rather than the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.final.reference_pricer import price_phoenix_reference
from unittests.helpers import golden_contract_and_market, load_golden_fixture

DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "unittests"
    / "golden"
    / "phoenix-high-precision-reference.json"
)
CHUNK_PATHS = 20_000
FIRST_CHUNK_SEED = 1_000_000
AGREEMENT_PATHS = 2_000_000
COVERAGE_PATHS = 10_000_000

DESCRIPTION = (
    "Frozen high-precision reference prices, never regenerated. Each price is "
    "the exact pooled mean of reference-engine (price_phoenix_reference) runs "
    f"of {CHUNK_PATHS:,} paths, seeded {FIRST_CHUNK_SEED} + chunk index, made "
    "by benchmarks/reference_values.py. standard_error pools within-chunk and "
    "between-chunk variance exactly. Generated on {generated}."
)

DEFAULT_MARKET = {
    "spot": 100.0,
    "segments": [
        {
            "end_time_years": 1.0,
            "risk_free_rate": 0.03,
            "dividend_yield": 0.0,
            "volatility": 0.2,
        }
    ],
}
# The coverage case: the default note at a volatility where a typical run at
# the coverage test's target needs at least three batches.
COVERAGE_MARKET = {
    "spot": 100.0,
    "segments": [
        {
            "end_time_years": 1.0,
            "risk_free_rate": 0.03,
            "dividend_yield": 0.0,
            "volatility": 0.35,
        }
    ],
}


def contract_fields(**overrides: Any) -> dict[str, Any]:
    """The default one-year note's stored fields, with overrides applied."""
    fields = {
        "reference_level": 100.0,
        "maturity_years": 1.0,
        "observation_times_years": [0.2, 0.45, 0.7, 1.0],
        "autocall_barrier_fracs": [1.05] * 4,
        "coupon_barrier_frac": 1.0,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.7,
        "prior_knock_in_breached": False,
        "memory_coupon": False,
        "unpaid_coupon_count": 0,
    }
    fields.update(overrides)
    return fields


def case_definitions() -> dict[str, dict[str, Any]]:
    """Contract and market of every case this script can generate."""
    golden = load_golden_fixture()["cases"][0]
    return {
        "golden-baseline": {
            "contract": golden["contract"],
            "market": golden["market"],
            "n_paths": AGREEMENT_PATHS,
        },
        "seasoned-memory-unpaid": {
            "contract": contract_fields(
                memory_coupon=True, unpaid_coupon_count=2, reference_level=120.0
            ),
            "market": DEFAULT_MARKET,
            "n_paths": AGREEMENT_PATHS,
        },
        "new-issue-memory": {
            "contract": contract_fields(memory_coupon=True),
            "market": DEFAULT_MARKET,
            "n_paths": AGREEMENT_PATHS,
        },
        "knocked-in-step-down": {
            "contract": contract_fields(
                prior_knock_in_breached=True,
                autocall_barrier_fracs=[1.05, 1.0, 0.95, 0.9],
                coupon_barrier_frac=0.9,
            ),
            "market": DEFAULT_MARKET,
            "n_paths": AGREEMENT_PATHS,
        },
        "coverage": {
            "contract": contract_fields(),
            "market": COVERAGE_MARKET,
            "n_paths": COVERAGE_PATHS,
        },
    }


def pool_chunks(
    means: np.ndarray, variances: np.ndarray, chunk_paths: int
) -> tuple[float, float]:
    """Exact mean and standard error of equal-size chunks pooled together.

    ``variances`` are the chunks' sample variances (ddof=1). The pooled sample
    variance is (sum (n-1) s_i^2 + sum n (m_i - m)^2) / (N - 1).
    """
    means = np.asarray(means, dtype=float)
    variances = np.asarray(variances, dtype=float)
    total = chunk_paths * len(means)
    mean = float(np.mean(means))
    within = (chunk_paths - 1) * float(np.sum(variances))
    between = chunk_paths * float(np.sum((means - mean) ** 2))
    variance = (within + between) / (total - 1)
    return mean, math.sqrt(variance / total)


def price_case(definition: dict[str, Any]) -> dict[str, Any]:
    """Price one case in chunks and return its stored record."""
    contract, market = golden_contract_and_market(definition)
    n_chunks = definition["n_paths"] // CHUNK_PATHS
    means, variances = [], []
    for i in range(n_chunks):
        result = price_phoenix_reference(
            contract, market, CHUNK_PATHS, FIRST_CHUNK_SEED + i
        )
        means.append(result["price"])
        variances.append(result["payoff_std"] ** 2)
    price, standard_error = pool_chunks(means, variances, CHUNK_PATHS)
    return {
        "contract": definition["contract"],
        "market": definition["market"],
        "n_paths": n_chunks * CHUNK_PATHS,
        "chunk_paths": CHUNK_PATHS,
        "first_chunk_seed": FIRST_CHUNK_SEED,
        "price": price,
        "standard_error": standard_error,
    }


def main() -> int:
    definitions = case_definitions()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--case",
        action="append",
        choices=sorted(definitions),
        help="case to generate; repeatable; default is every agreement case",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    stored = {"description": "", "cases": []}
    if args.out.exists():
        stored = json.loads(args.out.read_text(encoding="utf-8"))
    cases = {case["case_id"]: case for case in stored["cases"]}

    agreement_cases = [case_id for case_id in definitions if case_id != "coverage"]
    for case_id in args.case or agreement_cases:
        started = time.perf_counter()
        record = price_case(definitions[case_id])
        cases[case_id] = {"case_id": case_id, **record}
        print(
            f"{case_id}: price {record['price']!r} "
            f"se {record['standard_error']!r} "
            f"({time.perf_counter() - started:.1f} s)",
            flush=True,
        )

    output = {
        "description": stored["description"]
        or DESCRIPTION.format(generated=date.today().isoformat()),
        "cases": list(cases.values()),
    }
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
