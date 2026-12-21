"""Accuracy against cost: the Phase 3 surrogates versus Monte Carlo.

Runs the pre-registered study in docs/surrogate-vs-monte-carlo-v1.md:

- fresh evaluation cases, priced to high precision as the reference;
- pseudo-random and quasi-Monte Carlo at a ladder of path budgets;
- the audited Phase 3 surrogates, timed in three serving modes;
- the cheapest Monte Carlo budget that matches the surrogate, and the speedup there.

This is research only: it changes no serving artifact or runtime behaviour.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from lightgbm import Booster

from src.final.atomic_io import write_json_atomic
from src.final.barrier_reverse_convertible import BarrierReverseConvertiblePayoff
from src.final.data_generator import build_simulation_time_grid
from src.final.evaluation_stats import (
    absolute_error_intervals,
    bootstrap_interval,
    mean_statistic,
)
from src.final.expanded_shadow_runtime import SafeTreeModel
from src.final.expanded_surrogate_labels import (
    contract_event_times,
    discounted_path_payoffs,
)
from src.final.expanded_surrogate_phase2 import (
    EXTENDED_REGIME_WEIGHTS,
    Phase2Case,
    Phase2Config,
    Phase2Dataset,
    case_from_payloads,
    curve_feature_values,
)
from src.final.expanded_surrogate_phase3 import export_serving_model
from src.final.payoffs import PhoenixPayoff
from src.final.reference_pricer import (
    DEFAULT_REFERENCE_STEPS,
    price_barrier_reverse_convertible_reference,
    price_phoenix_v3_piecewise_reference,
)
from src.final.surrogate_data import standard_normal_shocks
from src.final.surrogate_datasets import DatasetSpec, build_datasets, derive_seed

LOGGER = logging.getLogger(__name__)

STUDY_VERSION = "surrogate-vs-monte-carlo-v1"
STUDY_SEED = 20_261_222
DESIGN_DOC = "docs/surrogate-vs-monte-carlo-v1.md"
PRODUCTS = ("phoenix_v3", "barrier_reverse_convertible")
METHODS = ("pseudo_random", "quasi_monte_carlo")
PRODUCTION_DEFAULT_PATHS = 2_000
WARMUP_CASES = 5
DEFAULT_OUTPUT_ROOT = Path("data/surrogate_vs_monte_carlo")
DEFAULT_REPORT_PATH = Path("final/research_candidates/surrogate_vs_monte_carlo.json")
DEFAULT_PHASE3_REPORT = Path("final/research_candidates/expanded_surrogate_phase3.json")
# Seed roles: the reference set is 0, and each Monte Carlo method is 1 + its index.
_ROLE_REFERENCE = 0


class SurrogateVsMonteCarloError(ValueError):
    pass


@dataclass(frozen=True)
class ComparisonConfig:
    evaluation_samples: int = 1_000
    reference_paths_per_replication: int = 4_096
    reference_replications: int = 16
    pseudo_random_budgets: tuple[int, ...] = (
        125,
        250,
        500,
        1_000,
        2_000,
        4_000,
        8_000,
        16_000,
    )
    quasi_monte_carlo_budgets: tuple[int, ...] = (
        128,
        256,
        512,
        1_024,
        2_048,
        4_096,
        8_192,
        16_384,
    )
    timing_cases: int = 200
    batch_repeats: int = 3
    bootstrap_resamples: int = 2_000

    def __post_init__(self) -> None:
        for budgets in self.budgets().values():
            if not budgets or budgets[0] < 2 or list(budgets) != sorted(set(budgets)):
                raise SurrogateVsMonteCarloError(
                    "budgets must be distinct, increasing and at least 2"
                )
        if PRODUCTION_DEFAULT_PATHS not in self.pseudo_random_budgets:
            raise SurrogateVsMonteCarloError(
                "the pseudo-random budgets must include production's default"
            )
        if any(paths & (paths - 1) for paths in self.quasi_monte_carlo_budgets):
            raise SurrogateVsMonteCarloError("Sobol budgets must be powers of two")
        if not WARMUP_CASES <= self.timing_cases <= self.evaluation_samples:
            raise SurrogateVsMonteCarloError(
                "timing cases must come from the evaluation set"
            )
        if self.batch_repeats < 1:
            raise SurrogateVsMonteCarloError("batch timing needs at least one repeat")
        # Sample count, reference paths and replications are validated by Phase 2.
        _phase2_config(self)

    def budgets(self) -> dict[str, tuple[int, ...]]:
        return {
            "pseudo_random": self.pseudo_random_budgets,
            "quasi_monte_carlo": self.quasi_monte_carlo_budgets,
        }


def _phase2_config(config: ComparisonConfig) -> Phase2Config:
    return Phase2Config(
        evaluation_samples=config.evaluation_samples,
        evaluation_paths_per_replication=config.reference_paths_per_replication,
        label_replications=config.reference_replications,
        seed=STUDY_SEED,
        compare_incumbent=False,
    )


def _reference_spec(product_key: str, config: ComparisonConfig) -> DatasetSpec:
    product = PRODUCTS.index(product_key)
    return DatasetSpec(
        product_key=product_key,
        role="evaluation",
        samples=config.evaluation_samples,
        paths_per_replication=config.reference_paths_per_replication,
        label_replications=config.reference_replications,
        extended_fraction=_phase2_config(config).evaluation_extended_fraction,
        dataset_seed=derive_seed(STUDY_SEED, product, _ROLE_REFERENCE, 0),
        label_seed=derive_seed(STUDY_SEED, product, _ROLE_REFERENCE, 1),
    )


def monte_carlo_seed(product_key: str, method: str, case_index: int, paths: int) -> int:
    return derive_seed(
        STUDY_SEED,
        PRODUCTS.index(product_key),
        1 + METHODS.index(method),
        case_index,
        paths,
    )


def monte_carlo_price(case: Phase2Case, method: str, paths: int, seed: int) -> float:
    """One complete Monte Carlo pricing call, as a caller would make it."""
    contract, market = case.contract, case.market
    if method == "pseudo_random":
        if case.product_key == "phoenix_v3":
            result = price_phoenix_v3_piecewise_reference(
                PhoenixPayoff(), contract, market, n_paths=paths, seed=seed
            )
        else:
            result = price_barrier_reverse_convertible_reference(
                BarrierReverseConvertiblePayoff(),
                contract,
                market,
                n_paths=paths,
                seed=seed,
            )
        return float(result["price"])
    if method == "quasi_monte_carlo":
        grid = build_simulation_time_grid(
            contract.maturity_years,
            DEFAULT_REFERENCE_STEPS,
            contract_event_times(contract),
        )
        shocks = standard_normal_shocks(
            method="sobol", n_paths=paths, n_steps=len(grid) - 1, seed=seed
        )
        payoffs = discounted_path_payoffs(
            market=market, contract=contract, time_grid=grid, shocks=shocks
        )
        return float(np.mean(payoffs))
    raise SurrogateVsMonteCarloError(f"unknown Monte Carlo method {method!r}")


def _case_estimates(
    task: tuple[int, Phase2Case, ComparisonConfig],
) -> dict[str, list[float]]:
    index, case, config = task
    return {
        method: [
            monte_carlo_price(
                case,
                method,
                paths,
                monte_carlo_seed(case.product_key, method, index, paths),
            )
            for paths in budgets
        ]
        for method, budgets in config.budgets().items()
    }


def _estimates(
    cases: Mapping[str, Sequence[Phase2Case]], config: ComparisonConfig, workers: int
) -> dict[str, dict[str, np.ndarray]]:
    """Every Monte Carlo price, as (cases x budgets) arrays per product and method."""
    tasks = [
        (index, case, config)
        for product_cases in cases.values()
        for index, case in enumerate(product_cases)
    ]
    if workers == 1:
        rows = [_case_estimates(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            rows = list(executor.map(_case_estimates, tasks, chunksize=10))
    estimates, start = {}, 0
    for product, product_cases in cases.items():
        product_rows = rows[start : start + len(product_cases)]
        start += len(product_cases)
        estimates[product] = {
            method: np.asarray([row[method] for row in product_rows])
            for method in METHODS
        }
    return estimates


@dataclass(frozen=True)
class _Surrogate:
    booster: Booster
    serving: SafeTreeModel
    candidate_id: str
    model_checksum: str


def _load_surrogate(product_key: str, phase3_report: Mapping[str, Any]) -> _Surrogate:
    """The audited Phase 3 model, refused unless its trees match the audit's."""
    record = phase3_report["products"][product_key]
    booster = Booster(model_file=record["model"]["path"])
    serving, tree_bytes = export_serving_model(booster, product_key)
    checksum = f"sha256:{hashlib.sha256(tree_bytes).hexdigest()}"
    if checksum != record["selected"]["model_checksum"]:
        raise SurrogateVsMonteCarloError(
            f"{product_key} model does not match its audited trees"
        )
    return _Surrogate(booster, serving, record["audit"]["candidate_id"], checksum)


def _milliseconds(function: Callable[..., object], *args: Any) -> float:
    started = time.perf_counter()
    function(*args)
    return (time.perf_counter() - started) * 1000.0


def _profile(timings: Sequence[float]) -> dict[str, float]:
    return {
        "p50": float(np.median(timings)),
        "p95": float(np.quantile(timings, 0.95)),
    }


def _timings(
    cases: Sequence[Phase2Case], surrogate: _Surrogate, config: ComparisonConfig
) -> dict[str, Any]:
    """Single-threaded cost per price of every estimator, on the same cases."""

    def serving_path(case: Phase2Case) -> float:
        return surrogate.serving.predict(
            curve_feature_values(case.market, case.contract)
        )

    def native_single_row(case: Phase2Case) -> np.ndarray:
        features = curve_feature_values(case.market, case.contract)
        return surrogate.booster.predict(features[None, :], num_threads=1)

    def native_batch(batch: Sequence[Phase2Case]) -> np.ndarray:
        features = np.stack([curve_feature_values(c.market, c.contract) for c in batch])
        return surrogate.booster.predict(features, num_threads=1)

    sample = cases[: config.timing_cases]
    for case in sample[:WARMUP_CASES]:
        serving_path(case)
        native_single_row(case)
        for method, budgets in config.budgets().items():
            monte_carlo_price(case, method, budgets[0], seed=0)
    batch = [_milliseconds(native_batch, cases) for _ in range(config.batch_repeats)]
    product_key = cases[0].product_key
    return {
        "surrogate": {
            "serving_path": _profile([_milliseconds(serving_path, c) for c in sample]),
            "native_single_row": _profile(
                [_milliseconds(native_single_row, c) for c in sample]
            ),
            "native_batch": {"p50": float(np.median(batch)) / len(cases)},
        },
        "monte_carlo": {
            method: {
                paths: _profile(
                    [
                        _milliseconds(
                            monte_carlo_price,
                            case,
                            method,
                            paths,
                            monte_carlo_seed(product_key, method, index, paths),
                        )
                        for index, case in enumerate(sample)
                    ]
                )
                for paths in budgets
            }
            for method, budgets in config.budgets().items()
        },
    }


def _mae_by_regime(errors: np.ndarray, regimes: np.ndarray) -> dict[str, float]:
    slices = {"core": regimes == "core", "extended": regimes != "core"}
    slices.update({regime: regimes == regime for regime in EXTENDED_REGIME_WEIGHTS})
    return {
        name: float(np.mean(errors[mask]))
        for name, mask in slices.items()
        if mask.any()
    }


def _accuracy(
    errors: np.ndarray, regimes: np.ndarray, config: ComparisonConfig
) -> dict[str, Any]:
    return {
        **absolute_error_intervals(
            errors, resamples=config.bootstrap_resamples, seed=STUDY_SEED
        ),
        "mae_by_regime": _mae_by_regime(errors, regimes),
    }


def _reading(difference: Mapping[str, Any]) -> str:
    """How a (Monte Carlo - surrogate) MAE interval compares the two."""
    if difference["low"] > 0.0:
        return "surrogate_more_accurate"
    if difference["high"] < 0.0:
        return "monte_carlo_more_accurate"
    return "not_distinguishable"


def matched_budget(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The cheapest budget the data cannot show to be less accurate than the surrogate."""
    return next(
        (row for row in rows if row["paired_mae_difference"]["low"] <= 0.0), None
    )


def _study_product(
    dataset: Phase2Dataset,
    cases: Sequence[Phase2Case],
    estimates: Mapping[str, np.ndarray],
    surrogate: _Surrogate,
    config: ComparisonConfig,
) -> dict[str, Any]:
    regimes = np.asarray(dataset.market_regimes)
    predictions = np.asarray(
        [surrogate.serving.predict(row) for row in dataset.curve_features]
    )
    surrogate_errors = np.abs(predictions - dataset.labels)
    LOGGER.info("%s: timing estimators", dataset.product_key)
    timings = _timings(cases, surrogate, config)
    surrogate_times = timings["surrogate"]

    monte_carlo = {}
    for method, budgets in config.budgets().items():
        rows = []
        for column, paths in enumerate(budgets):
            errors = np.abs(estimates[method][:, column] - dataset.labels)
            difference = bootstrap_interval(
                errors - surrogate_errors,
                mean_statistic,
                resamples=config.bootstrap_resamples,
                seed=STUDY_SEED,
            )
            rows.append(
                {
                    "paths": paths,
                    "accuracy": _accuracy(errors, regimes, config),
                    "paired_mae_difference": difference,
                    "reading": _reading(difference),
                    "time_ms": timings["monte_carlo"][method][paths],
                }
            )
        matched = matched_budget(rows)
        monte_carlo[method] = {
            "budgets": rows,
            "matched_budget": (
                None
                if matched is None
                else {
                    "paths": matched["paths"],
                    "time_p50_ms": matched["time_ms"]["p50"],
                    "speedup": {
                        mode: matched["time_ms"]["p50"] / times["p50"]
                        for mode, times in surrogate_times.items()
                    },
                }
            ),
        }
    production_default = next(
        row
        for row in monte_carlo["pseudo_random"]["budgets"]
        if row["paths"] == PRODUCTION_DEFAULT_PATHS
    )
    return {
        "reference": {
            "dataset_id": dataset.dataset_id,
            "cases": len(dataset.labels),
            "paths_per_case": config.reference_paths_per_replication
            * config.reference_replications,
            "mean_standard_error": float(np.mean(dataset.label_standard_errors)),
        },
        "surrogate": {
            "candidate_id": surrogate.candidate_id,
            "model_checksum": surrogate.model_checksum,
            "accuracy": _accuracy(surrogate_errors, regimes, config),
            "time_ms": surrogate_times,
        },
        "monte_carlo": monte_carlo,
        "c1_production_default": {
            "paths": PRODUCTION_DEFAULT_PATHS,
            "paired_mae_difference": production_default["paired_mae_difference"],
            "reading": production_default["reading"],
        },
    }


def run_comparison(
    config: ComparisonConfig | None = None,
    *,
    products: Sequence[str] = PRODUCTS,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    report_path: Path = DEFAULT_REPORT_PATH,
    phase3_report_path: Path = DEFAULT_PHASE3_REPORT,
    workers: int = 1,
) -> dict[str, Any]:
    config = config or ComparisonConfig()
    if workers < 1:
        raise SurrogateVsMonteCarloError("workers must be at least 1")
    phase3_report = json.loads(Path(phase3_report_path).read_text(encoding="utf-8"))
    # Check the models before spending any time on labels.
    surrogates = {p: _load_surrogate(p, phase3_report) for p in products}

    started = time.perf_counter()
    built = build_datasets(
        [_reference_spec(p, config) for p in products],
        _phase2_config(config),
        output_root,
        workers,
    )
    datasets = dict(zip(products, built))
    cases = {
        product: [
            case_from_payloads(
                product,
                market_payload=market,
                contract_payload=contract,
                market_regime=regime,
            )
            for market, contract, regime in zip(
                dataset.market_payloads,
                dataset.contract_payloads,
                dataset.market_regimes,
            )
        ]
        for product, dataset in datasets.items()
    }
    LOGGER.info("References ready in %.1fs", time.perf_counter() - started)
    estimates = _estimates(cases, config, workers)
    priced = time.perf_counter()
    LOGGER.info("Monte Carlo estimates ready in %.1fs", priced - started)

    results = {
        product: _study_product(
            datasets[product],
            cases[product],
            estimates[product],
            surrogates[product],
            config,
        )
        for product in products
    }
    report = {
        "schema_version": STUDY_VERSION,
        "design_doc": DESIGN_DOC,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "runtime_approved": False,
        "study_seed": STUDY_SEED,
        "config": asdict(config),
        "phase3_report": Path(phase3_report_path).as_posix(),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "products": results,
        "duration_seconds": {
            "references_and_estimates": priced - started,
            "timing_and_analysis": time.perf_counter() - priced,
        },
    }
    write_json_atomic(report_path, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 2),
        help="processes used to price the references and Monte Carlo estimates",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--phase3-report", type=Path, default=DEFAULT_PHASE3_REPORT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    report = run_comparison(
        output_root=args.output_root,
        report_path=args.report,
        phase3_report_path=args.phase3_report,
        workers=args.workers,
    )
    for product, result in report["products"].items():
        for method, summary in result["monte_carlo"].items():
            LOGGER.info(
                "%s %s matched budget: %s", product, method, summary["matched_budget"]
            )
        LOGGER.info("%s C1: %s", product, result["c1_production_default"]["reading"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
