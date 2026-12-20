"""What limits the expanded surrogates' accuracy?

Runs the pre-registered study in docs/surrogate-error-diagnosis-v1.md. It has
three experiments: a learning curve, a fixed Monte Carlo budget split, and a
capacity check. All three are scored on one diagnostic test set.

This is research only: it trains no serving candidate and opens no sealed audit.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from lightgbm import LGBMRegressor
from scipy.optimize import OptimizeWarning, curve_fit

from src.final.atomic_io import write_json_atomic
from src.final.evaluation_stats import bootstrap_interval, mean_statistic
from src.final.expanded_surrogate_phase2 import (
    Phase2Config,
    Phase2Dataset,
    balanced_l1_parameters,
    build_dataset,
    save_dataset,
    sliced_metrics,
)

LOGGER = logging.getLogger(__name__)

STUDY_VERSION = "surrogate-error-diagnosis-v1"
STUDY_SEED = 20_261_220
DESIGN_DOC = "docs/surrogate-error-diagnosis-v1.md"
PRODUCTS = ("phoenix_v3", "barrier_reverse_convertible")
FEATURE_SETS = ("flat", "curve")
DEFAULT_OUTPUT_ROOT = Path("data/surrogate_error_diagnosis")
DEFAULT_REPORT_PATH = Path("final/research_candidates/surrogate_error_diagnosis.json")

# Decision thresholds fixed in the design doc before the study ran.
H1_MIN_RELATIVE_IMPROVEMENT = 0.15
H3_MIN_RELATIVE_IMPROVEMENT = 0.05

_POOL_ROLE, _TEST_ROLE, _SUBSAMPLE_ROLE, _MODEL_ROLE = 0, 1, 2, 3


class SurrogateDiagnosisError(ValueError):
    pass


@dataclass(frozen=True)
class DiagnosisConfig:
    pool_chunks: int = 8
    chunk_samples: int = 4_000
    test_samples: int = 2_000
    pool_paths_per_replication: int = 128
    test_paths_per_replication: int = 512
    label_replications: int = 8
    learning_curve_sizes: tuple[int, ...] = (
        1_000,
        2_000,
        4_000,
        8_000,
        16_000,
        32_000,
    )
    reference_cases: int = 4_000
    repeats: int = 3
    trees: int = 1_000
    num_leaves: int = 31
    capacity_variants: tuple[tuple[int, int], ...] = ((127, 1_000), (127, 4_000))
    bootstrap_resamples: int = 2_000

    @property
    def pool_samples(self) -> int:
        return self.pool_chunks * self.chunk_samples

    @property
    def largest_cases(self) -> int:
        return self.learning_curve_sizes[-1]

    def __post_init__(self) -> None:
        sizes = self.learning_curve_sizes
        if not sizes or list(sizes) != sorted(set(sizes)) or sizes[0] < 4:
            raise SurrogateDiagnosisError(
                "learning curve sizes must be strictly increasing and at least 4"
            )
        if self.largest_cases > self.pool_samples:
            raise SurrogateDiagnosisError("learning curve exceeds the training pool")
        if self.reference_cases not in sizes:
            raise SurrogateDiagnosisError("reference_cases must be a curve size")
        replications = self.label_replications
        if replications < 2 or replications & (replications - 1):
            raise SurrogateDiagnosisError("label_replications must be a power of two")
        if self.reference_cases * replications > self.pool_samples:
            raise SurrogateDiagnosisError(
                "the fixed-budget split needs reference_cases * label_replications "
                "pool cases"
            )
        if self.repeats < 1:
            raise SurrogateDiagnosisError("repeats must be at least 1")
        # Sample counts, path counts and trees are validated by Phase2Config.
        _phase2_config(self)


def _phase2_config(config: DiagnosisConfig) -> Phase2Config:
    return Phase2Config(
        paths_per_replication=config.pool_paths_per_replication,
        evaluation_paths_per_replication=config.test_paths_per_replication,
        label_replications=config.label_replications,
        trees=config.trees,
        seed=STUDY_SEED,
        compare_incumbent=False,
    )


def budget_splits(config: DiagnosisConfig) -> list[tuple[int, int]]:
    """(cases, replications) pairs that all spend the reference path budget."""
    splits = []
    replications = config.label_replications
    while replications >= 1:
        cases = config.reference_cases * config.label_replications // replications
        splits.append((cases, replications))
        replications //= 2
    return splits


def _seed(*keys: int) -> int:
    sequence = np.random.SeedSequence([STUDY_SEED, *keys])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _build(
    product_key: str,
    chunk: int | None,
    config: DiagnosisConfig,
    output_root: Path,
) -> Phase2Dataset:
    """Load or label one training-pool chunk, or the test set when chunk is None."""
    phase2 = _phase2_config(config)
    product = PRODUCTS.index(product_key)
    if chunk is None:
        role_code, part = _TEST_ROLE, 0
        role, samples = "evaluation", config.test_samples
        paths = config.test_paths_per_replication
        extended = phase2.evaluation_extended_fraction
    else:
        role_code, part = _POOL_ROLE, chunk
        role, samples = "development", config.chunk_samples
        paths = config.pool_paths_per_replication
        extended = phase2.development_extended_fraction
    dataset = build_dataset(
        product_key,
        role=role,
        samples=samples,
        paths_per_replication=paths,
        extended_fraction=extended,
        config=phase2,
        dataset_seed=_seed(product, role_code, part, 0),
        label_seed=_seed(product, role_code, part, 1),
        output_root=output_root,
    )
    save_dataset(dataset, output_root)
    return dataset


def _build_all(
    products: Sequence[str],
    config: DiagnosisConfig,
    output_root: Path,
    workers: int,
) -> dict[tuple[str, int | None], Phase2Dataset]:
    tasks = [
        (product, chunk)
        for product in products
        for chunk in (*range(config.pool_chunks), None)
    ]
    if workers == 1:
        datasets = [_build(p, c, config, output_root) for p, c in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            datasets = list(
                executor.map(
                    _build,
                    [product for product, _ in tasks],
                    [chunk for _, chunk in tasks],
                    [config] * len(tasks),
                    [output_root] * len(tasks),
                )
            )
    return dict(zip(tasks, datasets))


def _test_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    summary = {
        name: {
            "mae": metrics[name]["mae"],
            "p95_absolute_error": metrics[name]["p95_absolute_error"],
        }
        for name in ("overall", "core", "extended")
        if name in metrics
    }
    summary["by_regime_mae"] = {
        regime: values["mae"] for regime, values in metrics["by_regime"].items()
    }
    return summary


def _aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def values(path: Sequence[str]) -> np.ndarray:
        result = []
        for record in records:
            value: Any = record
            for key in path:
                value = value[key]
            result.append(value)
        return np.asarray(result, dtype=np.float64)

    overall = values(("test", "overall", "mae"))
    regimes = records[0]["test"]["by_regime_mae"]
    return {
        "repeats": len(records),
        "mae_mean": float(overall.mean()),
        "mae_range": float(overall.max() - overall.min()),
        "p95_mean": float(values(("test", "overall", "p95_absolute_error")).mean()),
        "core_mae_mean": float(values(("test", "core", "mae")).mean()),
        "extended_mae_mean": float(values(("test", "extended", "mae")).mean()),
        "train_mae_mean": float(values(("train_mae",)).mean()),
        "by_regime_mae_mean": {
            regime: float(values(("test", "by_regime_mae", regime)).mean())
            for regime in regimes
        },
    }


def _power_law(sizes: Sequence[int], maes: Sequence[float]) -> dict[str, float] | None:
    """Describe MAE(n) = a * n**-b + c; a description, not a forecast."""
    n = np.asarray(sizes, dtype=np.float64)
    y = np.asarray(maes, dtype=np.float64)
    if len(n) < 4:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            (a, b, c), _ = curve_fit(
                lambda x, a, b, c: a * x**-b + c,
                n,
                y,
                p0=(y[0] * np.sqrt(n[0]), 0.5, 0.0),
                bounds=([0.0, 0.0, 0.0], [np.inf, 3.0, np.inf]),
                maxfev=20_000,
            )
    except (RuntimeError, ValueError):
        return None
    return {"a": float(a), "b": float(b), "c": float(c)}


def _features(dataset: Phase2Dataset, feature_set: str) -> np.ndarray:
    return dataset.flat_features if feature_set == "flat" else dataset.curve_features


class _ProductStudy:
    """Fits for one product, memoised so shared configurations train once."""

    def __init__(
        self,
        product_key: str,
        pool: Sequence[Phase2Dataset],
        test: Phase2Dataset,
        config: DiagnosisConfig,
    ) -> None:
        self.product_key = product_key
        self.test = test
        self.config = config
        self.phase2 = _phase2_config(config)
        self.features = {
            name: np.concatenate([_features(c, name) for c in pool])
            for name in FEATURE_SETS
        }
        self.replication_means = np.concatenate([c.replication_means for c in pool])
        product = PRODUCTS.index(product_key)
        self.orders = [
            np.random.default_rng(_seed(product, _SUBSAMPLE_ROLE, repeat)).permutation(
                len(self.replication_means)
            )
            for repeat in range(config.repeats)
        ]
        self._records: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._errors: dict[tuple[Any, ...], np.ndarray] = {}

    def key(
        self,
        feature_set: str = "curve",
        cases: int | None = None,
        replications: int | None = None,
        num_leaves: int | None = None,
        trees: int | None = None,
    ) -> tuple[Any, ...]:
        config = self.config
        return (
            feature_set,
            config.largest_cases if cases is None else cases,
            config.label_replications if replications is None else replications,
            config.num_leaves if num_leaves is None else num_leaves,
            config.trees if trees is None else trees,
        )

    def records(self, key: tuple[Any, ...]) -> list[dict[str, Any]]:
        feature_set, cases, replications, num_leaves, trees = key
        result = []
        for repeat, order in enumerate(self.orders):
            if (*key, repeat) not in self._records:
                rows = order[:cases]
                labels = self.replication_means[rows, :replications].mean(axis=1)
                parameters = {
                    **balanced_l1_parameters(
                        replace(
                            self.phase2,
                            trees=trees,
                            seed=_seed(
                                PRODUCTS.index(self.product_key), _MODEL_ROLE, repeat
                            ),
                        )
                    ),
                    "num_leaves": num_leaves,
                }
                model = LGBMRegressor(**parameters)
                model.fit(self.features[feature_set][rows], labels)
                train_predictions = model.predict(self.features[feature_set][rows])
                predictions = model.predict(_features(self.test, feature_set))
                self._records[(*key, repeat)] = {
                    "repeat": repeat,
                    "train_mae": float(np.mean(np.abs(train_predictions - labels))),
                    "test": _test_summary(sliced_metrics(self.test, predictions)),
                }
                if repeat == 0:
                    self._errors[key] = np.abs(predictions - self.test.labels)
            result.append(self._records[(*key, repeat)])
        return result

    def summary(self, key: tuple[Any, ...]) -> dict[str, Any]:
        feature_set, cases, replications, num_leaves, trees = key
        return {
            "features": feature_set,
            "cases": cases,
            "paths_per_label": replications * self.config.pool_paths_per_replication,
            "num_leaves": num_leaves,
            "trees": trees,
            **_aggregate(self.records(key)),
        }

    def paired(
        self, candidate: tuple[Any, ...], baseline: tuple[Any, ...]
    ) -> dict[str, Any]:
        """Bootstrap CI of candidate MAE minus baseline MAE on shared test cases."""
        self.records(candidate)
        self.records(baseline)
        return bootstrap_interval(
            self._errors[candidate] - self._errors[baseline],
            mean_statistic,
            resamples=self.config.bootstrap_resamples,
            seed=STUDY_SEED,
        )

    def repeat_maes(self, key: tuple[Any, ...]) -> np.ndarray:
        return np.asarray([r["test"]["overall"]["mae"] for r in self.records(key)])


def _relative_improvement(candidate: float, baseline: float) -> float:
    return 1.0 - candidate / baseline


def _decisions(study: _ProductStudy) -> dict[str, Any]:
    config = study.config
    reference = study.key(cases=config.reference_cases)
    largest = study.key()

    h1_change = study.paired(largest, reference)
    h1_gain = _relative_improvement(
        study.repeat_maes(largest).mean(), study.repeat_maes(reference).mean()
    )

    many_cheap = study.key(
        cases=config.reference_cases * config.label_replications, replications=1
    )
    h2_change = study.paired(many_cheap, reference)
    if h2_change["high"] < 0.0:
        h2 = "supported"
    elif h2_change["low"] > 0.0:
        h2 = "rejected"
    else:
        h2 = "inconclusive"

    variants = [
        study.key(num_leaves=leaves, trees=trees)
        for leaves, trees in config.capacity_variants
    ]
    best = min(variants, key=lambda key: study.repeat_maes(key).mean())
    h3_change = study.paired(best, largest)
    h3_gain = _relative_improvement(
        study.repeat_maes(best).mean(), study.repeat_maes(largest).mean()
    )

    def gaps(cases: int) -> np.ndarray:
        flat = study.repeat_maes(study.key("flat", cases=cases))
        curve = study.repeat_maes(study.key("curve", cases=cases))
        return (flat - curve) / flat

    gap_reference, gap_largest = gaps(config.reference_cases), gaps(
        config.largest_cases
    )
    spread = max(np.ptp(gap_reference), np.ptp(gap_largest))
    gap_growth = float(gap_largest.mean() - gap_reference.mean())

    return {
        "H1_data_limited": {
            "supported": bool(
                h1_gain >= H1_MIN_RELATIVE_IMPROVEMENT and h1_change["high"] < 0.0
            ),
            "relative_mae_improvement": h1_gain,
            "paired_mae_change": h1_change,
        },
        "H2_more_cases_beat_more_paths": {
            "outcome": h2,
            "paired_mae_change": h2_change,
        },
        "H3_capacity_limited": {
            "supported": bool(
                h3_gain >= H3_MIN_RELATIVE_IMPROVEMENT and h3_change["high"] < 0.0
            ),
            "best_variant": {"num_leaves": best[3], "trees": best[4]},
            "relative_mae_improvement": h3_gain,
            "paired_mae_change": h3_change,
        },
        "H4_flat_features_floor": {
            "supported": bool(gap_growth > spread),
            "relative_gap_at_reference": float(gap_reference.mean()),
            "relative_gap_at_largest": float(gap_largest.mean()),
            "gap_growth": gap_growth,
            "repeat_spread": float(spread),
        },
    }


def _study_product(
    product_key: str,
    pool: Sequence[Phase2Dataset],
    test: Phase2Dataset,
    config: DiagnosisConfig,
) -> dict[str, Any]:
    study = _ProductStudy(product_key, pool, test, config)
    curve = [
        {name: study.summary(study.key(name, cases=n)) for name in FEATURE_SETS}
        for n in config.learning_curve_sizes
    ]
    return {
        "data": {
            "pool_dataset_ids": [chunk.dataset_id for chunk in pool],
            "test_dataset_id": test.dataset_id,
            "pool_cases": len(study.replication_means),
            "test_cases": len(test.labels),
            "pool_mean_label_standard_error": float(
                np.mean(np.concatenate([c.label_standard_errors for c in pool]))
            ),
            "test_mean_label_standard_error": float(
                np.mean(test.label_standard_errors)
            ),
        },
        "learning_curve": {
            "by_size": curve,
            "power_law_curve_mae": _power_law(
                config.learning_curve_sizes,
                [point["curve"]["mae_mean"] for point in curve],
            ),
        },
        "fixed_budget": [
            study.summary(study.key(cases=cases, replications=replications))
            for cases, replications in budget_splits(config)
        ],
        "capacity": [
            study.summary(study.key(num_leaves=leaves, trees=trees))
            for leaves, trees in ((config.num_leaves, config.trees),)
            + config.capacity_variants
        ],
        "decisions": _decisions(study),
    }


def run_diagnosis(
    config: DiagnosisConfig | None = None,
    *,
    products: Sequence[str] = PRODUCTS,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    report_path: Path = DEFAULT_REPORT_PATH,
    workers: int = 1,
) -> dict[str, Any]:
    config = config or DiagnosisConfig()
    if workers < 1:
        raise SurrogateDiagnosisError("workers must be at least 1")
    started = time.perf_counter()
    datasets = _build_all(products, config, output_root, workers)
    labelled = time.perf_counter()
    LOGGER.info("Datasets ready in %.1fs", labelled - started)

    results = {}
    for product in products:
        LOGGER.info("Training %s", product)
        pool = [datasets[(product, chunk)] for chunk in range(config.pool_chunks)]
        results[product] = _study_product(
            product, pool, datasets[(product, None)], config
        )

    report = {
        "schema_version": STUDY_VERSION,
        "design_doc": DESIGN_DOC,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "sealed_audits_opened": 0,
        "study_seed": STUDY_SEED,
        "config": asdict(config),
        "products": results,
        "duration_seconds": {
            "datasets": labelled - started,
            "training": time.perf_counter() - labelled,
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
        help="processes used to generate labels",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    report = run_diagnosis(
        output_root=args.output_root,
        report_path=args.report,
        workers=args.workers,
    )
    for product, result in report["products"].items():
        LOGGER.info("%s decisions: %s", product, result["decisions"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
