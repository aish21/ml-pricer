"""Phase 3: train on many cheap labels and judge one candidate on a sealed audit.

Runs the pre-registered study in docs/expanded-surrogate-phase3-v1.md:

- two training arms of equal Monte Carlo cost, standard and tail-enriched;
- a capacity grid, filtered by serving size and latency limits;
- selection on validation only;
- one ledgered audit per product.

This is research only: it changes no serving artifact or runtime behaviour.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from lightgbm import Booster, LGBMRegressor

from src.final.atomic_io import write_json_atomic
from src.final.audit_ledger import DEFAULT_AUDIT_LEDGER, open_sealed_audit
from src.final.evaluation_stats import (
    absolute_error_intervals,
    bootstrap_interval,
    gate_with_uncertainty,
    mean_statistic,
)
from src.final.expanded_shadow_artifact import canonical_bytes, compact_tree
from src.final.expanded_shadow_reaudit import THRESHOLDS
from src.final.expanded_shadow_runtime import MAX_MODEL_BYTES, SafeTreeModel
from src.final.expanded_surrogate_phase2 import (
    Phase2Config,
    Phase2Dataset,
    balanced_l1_parameters,
    curve_feature_order_for,
    sliced_metrics,
)
from src.final.surrogate_datasets import DatasetSpec, build_datasets, derive_seed

LOGGER = logging.getLogger(__name__)

STUDY_VERSION = "expanded-surrogate-phase3-v1"
STUDY_SEED = 20_261_221
DESIGN_DOC = "docs/expanded-surrogate-phase3-v1.md"
PRODUCTS = ("phoenix_v3", "barrier_reverse_convertible")
ARMS = ("standard", "tail_enriched")
TAIL_REGIME = "rate_tail_low_volatility"
DEFAULT_OUTPUT_ROOT = Path("data/expanded_surrogate_phase3")
DEFAULT_REPORT_PATH = Path("final/research_candidates/expanded_surrogate_phase3.json")

# Limits and rules fixed in the design doc before the study ran.
SERVING_PREDICT_P95_MS = 3.0
H5_MAX_OVERALL_MAE_INCREASE = 0.02
PARITY_TOLERANCE = 1e-12
PARITY_ROWS = 128
_ROLE_STANDARD, _ROLE_TAIL, _ROLE_VALIDATION, _ROLE_AUDIT, _ROLE_MODEL = range(5)


class ExpandedSurrogatePhase3Error(ValueError):
    pass


@dataclass(frozen=True)
class Phase3Config:
    standard_chunks: int = 8
    tail_chunks: int = 1
    chunk_samples: int = 16_000
    training_paths_per_replication: int = 64
    training_label_replications: int = 2
    validation_samples: int = 2_000
    audit_samples: int = 2_000
    evaluation_paths_per_replication: int = 512
    evaluation_label_replications: int = 8
    capacity_grid: tuple[tuple[int, int], ...] = (
        (31, 1_000),
        (63, 2_000),
        (127, 1_000),
        (127, 2_000),
        (255, 1_000),
    )
    latency_rows: int = 500
    bootstrap_resamples: int = 2_000

    def __post_init__(self) -> None:
        if not 1 <= self.tail_chunks < self.standard_chunks:
            raise ExpandedSurrogatePhase3Error(
                "tail chunks must replace some, but not all, standard chunks"
            )
        if not self.capacity_grid or any(
            leaves < 2 or trees < 1 for leaves, trees in self.capacity_grid
        ):
            raise ExpandedSurrogatePhase3Error("capacity grid is invalid")
        if not 1 <= self.latency_rows <= self.validation_samples:
            raise ExpandedSurrogatePhase3Error(
                "latency rows must come from the validation set"
            )
        # Sample counts, path counts and replications are validated by Phase 2.
        _phase2_config(self)


def _phase2_config(config: Phase3Config) -> Phase2Config:
    return Phase2Config(
        paths_per_replication=config.training_paths_per_replication,
        evaluation_paths_per_replication=config.evaluation_paths_per_replication,
        label_replications=config.training_label_replications,
        seed=STUDY_SEED,
        compare_incumbent=False,
    )


def _specs(product_key: str, config: Phase3Config) -> dict[str, DatasetSpec]:
    phase2 = _phase2_config(config)
    product = PRODUCTS.index(product_key)

    def spec(role_code: int, part: int, **values: Any) -> DatasetSpec:
        return DatasetSpec(
            product_key=product_key,
            dataset_seed=derive_seed(STUDY_SEED, product, role_code, part, 0),
            label_seed=derive_seed(STUDY_SEED, product, role_code, part, 1),
            **values,
        )

    training = {
        "role": "development",
        "samples": config.chunk_samples,
        "paths_per_replication": config.training_paths_per_replication,
        "label_replications": config.training_label_replications,
    }
    evaluation = {
        "paths_per_replication": config.evaluation_paths_per_replication,
        "label_replications": config.evaluation_label_replications,
        "extended_fraction": phase2.evaluation_extended_fraction,
    }
    specs = {
        f"standard_{chunk}": spec(
            _ROLE_STANDARD,
            chunk,
            extended_fraction=phase2.development_extended_fraction,
            **training,
        )
        for chunk in range(config.standard_chunks)
    }
    specs.update(
        {
            f"tail_{chunk}": spec(
                _ROLE_TAIL,
                chunk,
                extended_fraction=1.0,
                regime_weights=((TAIL_REGIME, 1.0),),
                **training,
            )
            for chunk in range(config.tail_chunks)
        }
    )
    specs["validation"] = spec(
        _ROLE_VALIDATION,
        0,
        role="validation",
        samples=config.validation_samples,
        **evaluation,
    )
    specs["audit"] = spec(
        _ROLE_AUDIT, 0, role="audit", samples=config.audit_samples, **evaluation
    )
    return specs


def _arms(
    datasets: Mapping[str, Phase2Dataset], config: Phase3Config
) -> dict[str, list[Phase2Dataset]]:
    standard = [datasets[f"standard_{c}"] for c in range(config.standard_chunks)]
    tail = [datasets[f"tail_{c}"] for c in range(config.tail_chunks)]
    return {
        "standard": standard,
        "tail_enriched": standard[: config.standard_chunks - config.tail_chunks] + tail,
    }


def _validation_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    summary = {
        name: {
            "mae": metrics[name]["mae"],
            "p95_absolute_error": metrics[name]["p95_absolute_error"],
        }
        for name in ("overall", "core", "extended")
        if name in metrics
    }
    summary["by_regime"] = {
        regime: {
            "samples": values["samples"],
            "mae": values["mae"],
            "p95_absolute_error": values["p95_absolute_error"],
        }
        for regime, values in metrics["by_regime"].items()
    }
    return summary


def export_serving_model(
    booster: Booster, product_key: str
) -> tuple[SafeTreeModel, bytes]:
    """The trees as production would load them, and their canonical payload."""
    trees = tuple(
        compact_tree(item["tree_structure"])
        for item in booster.dump_model()["tree_info"]
    )
    serving = SafeTreeModel(
        product_key=product_key,
        contract_version="",
        artifact_id="",
        feature_order=curve_feature_order_for(product_key),
        feature_domain={},
        schedule_policy="",
        trees=trees,
        manifest={},
    )
    return serving, canonical_bytes(list(trees))


def _serving_profile(
    serving: SafeTreeModel, tree_bytes: bytes, rows: np.ndarray
) -> dict[str, Any]:
    """Size and single-row latency of the serving predictor."""
    for row in rows[:20]:
        serving.predict(row)
    timings = []
    for row in rows:
        started = time.perf_counter()
        serving.predict(row)
        timings.append((time.perf_counter() - started) * 1000.0)
    predict_p95 = float(np.quantile(timings, 0.95))
    return {
        "model_checksum": f"sha256:{hashlib.sha256(tree_bytes).hexdigest()}",
        "tree_payload_bytes": len(tree_bytes),
        "predict_p50_ms": float(np.median(timings)),
        "predict_p95_ms": predict_p95,
        "eligible": bool(
            len(tree_bytes) <= MAX_MODEL_BYTES and predict_p95 <= SERVING_PREDICT_P95_MS
        ),
    }


@dataclass
class _Fit:
    arm: str
    num_leaves: int
    trees: int
    model: LGBMRegressor
    profile: dict[str, Any]
    validation_errors: np.ndarray
    validation: dict[str, Any]

    def describe(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "num_leaves": self.num_leaves,
            "trees": self.trees,
            **self.profile,
            "validation": self.validation,
        }


def _fit(
    product_key: str,
    arm: str,
    pool: Sequence[Phase2Dataset],
    validation: Phase2Dataset,
    num_leaves: int,
    trees: int,
    config: Phase3Config,
) -> _Fit:
    parameters = {
        **balanced_l1_parameters(
            replace(
                _phase2_config(config),
                trees=trees,
                seed=derive_seed(STUDY_SEED, PRODUCTS.index(product_key), _ROLE_MODEL),
            )
        ),
        "num_leaves": num_leaves,
    }
    model = LGBMRegressor(**parameters)
    model.fit(
        np.concatenate([chunk.curve_features for chunk in pool]),
        np.concatenate([chunk.labels for chunk in pool]),
    )
    predictions = model.predict(validation.curve_features)
    # Exported trees are large Python objects: measure them, then let them go.
    profile = _serving_profile(
        *export_serving_model(model.booster_, product_key),
        validation.curve_features[: config.latency_rows],
    )
    return _Fit(
        arm=arm,
        num_leaves=num_leaves,
        trees=trees,
        model=model,
        profile=profile,
        validation_errors=np.abs(predictions - validation.labels),
        validation=_validation_summary(sliced_metrics(validation, predictions)),
    )


def _select(fits: Sequence[_Fit]) -> _Fit:
    eligible = [fit for fit in fits if fit.profile["eligible"]]
    if not eligible:
        raise ExpandedSurrogatePhase3Error("no candidate meets the serving limits")
    return min(
        eligible,
        key=lambda fit: (
            fit.validation["overall"]["mae"],
            fit.profile["predict_p95_ms"],
        ),
    )


def _tail_enrichment(
    fits: Sequence[_Fit],
    selected: _Fit,
    validation: Phase2Dataset,
    config: Phase3Config,
) -> dict[str, Any]:
    by_arm = {
        fit.arm: fit
        for fit in fits
        if (fit.num_leaves, fit.trees) == (selected.num_leaves, selected.trees)
    }
    standard, tail = by_arm["standard"], by_arm["tail_enriched"]
    tail_rows = np.asarray(validation.market_regimes) == TAIL_REGIME
    difference = tail.validation_errors - standard.validation_errors
    tail_change = bootstrap_interval(
        difference[tail_rows],
        mean_statistic,
        resamples=config.bootstrap_resamples,
        seed=STUDY_SEED,
    )
    overall_increase = (
        tail.validation["overall"]["mae"] / standard.validation["overall"]["mae"] - 1.0
    )
    return {
        "capacity": {"num_leaves": selected.num_leaves, "trees": selected.trees},
        "rate_tail_cases": int(np.sum(tail_rows)),
        "rate_tail_mae_change": tail_change,
        "overall_mae_relative_change": overall_increase,
        "supported": bool(
            tail_change["high"] < 0.0
            and overall_increase <= H5_MAX_OVERALL_MAE_INCREASE
        ),
    }


def _audit(
    product_key: str,
    selected: _Fit,
    audit: Phase2Dataset,
    config: Phase3Config,
    ledger_path: Path,
) -> dict[str, Any]:
    candidate_id = (
        "sha256:"
        + hashlib.sha256(
            canonical_bytes(
                {
                    "schema_version": STUDY_VERSION,
                    "product_key": product_key,
                    "arm": selected.arm,
                    "num_leaves": selected.num_leaves,
                    "trees": selected.trees,
                    "model_checksum": selected.profile["model_checksum"],
                }
            )
        ).hexdigest()
    )
    opening = open_sealed_audit(
        audit_dataset_id=audit.dataset_id,
        candidate_id=candidate_id,
        purpose=STUDY_VERSION,
        ledger_path=ledger_path,
    )
    predictions = selected.model.predict(audit.curve_features)
    serving, _ = export_serving_model(selected.model.booster_, product_key)
    parity = max(
        abs(serving.predict(row) - expected)
        for row, expected in zip(
            audit.curve_features[:PARITY_ROWS], predictions[:PARITY_ROWS]
        )
    )
    if parity > PARITY_TOLERANCE:
        raise ExpandedSurrogatePhase3Error("exported trees failed prediction parity")
    intervals = absolute_error_intervals(
        np.abs(predictions - audit.labels),
        resamples=config.bootstrap_resamples,
        seed=STUDY_SEED,
    )
    gates = {
        name: gate_with_uncertainty(intervals[name], threshold)
        for name, threshold in THRESHOLDS.items()
    }
    passed = all(gate["passed"] for gate in gates.values())
    return {
        "candidate_id": candidate_id,
        "audit_dataset_id": audit.dataset_id,
        "ledger": {
            "purpose": opening.purpose,
            "opened_at": opening.opened_at,
            "first_opening": opening.first_opening,
        },
        "serving_parity_max_abs_error": parity,
        "intervals": intervals,
        "gates": gates,
        "slices": _validation_summary(sliced_metrics(audit, predictions)),
        "mean_label_standard_error": float(np.mean(audit.label_standard_errors)),
        "verdict": "PASS" if passed and selected.profile["eligible"] else "FAIL",
    }


def _save_model(
    selected: _Fit, product_key: str, candidate_id: str, output_root: Path
) -> dict[str, str]:
    directory = output_root / product_key / "models"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{candidate_id.removeprefix('sha256:')}.txt"
    selected.model.booster_.save_model(str(path))
    return {
        "path": path.as_posix(),
        "sha256": f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}",
    }


def _study_product(
    product_key: str,
    datasets: Mapping[str, Phase2Dataset],
    config: Phase3Config,
    output_root: Path,
    ledger_path: Path,
) -> dict[str, Any]:
    validation, audit = datasets["validation"], datasets["audit"]
    fits = []
    for arm, pool in _arms(datasets, config).items():
        for num_leaves, trees in config.capacity_grid:
            LOGGER.info("%s: fitting %s %s x %s", product_key, arm, num_leaves, trees)
            fits.append(
                _fit(product_key, arm, pool, validation, num_leaves, trees, config)
            )
    selected = _select(fits)
    audit_result = _audit(product_key, selected, audit, config, ledger_path)
    arm_regimes = {
        arm: np.concatenate([np.asarray(c.market_regimes) for c in pool])
        for arm, pool in _arms(datasets, config).items()
    }
    return {
        "data": {
            "dataset_ids": {name: d.dataset_id for name, d in datasets.items()},
            "arm_cases": {arm: len(r) for arm, r in arm_regimes.items()},
            "arm_rate_tail_share": {
                arm: float(np.mean(r == TAIL_REGIME)) for arm, r in arm_regimes.items()
            },
            "training_mean_label_standard_error": float(
                np.mean(datasets["standard_0"].label_standard_errors)
            ),
            "validation_mean_label_standard_error": float(
                np.mean(validation.label_standard_errors)
            ),
        },
        "candidates": [fit.describe() for fit in fits],
        "selected": selected.describe(),
        "tail_enrichment": _tail_enrichment(fits, selected, validation, config),
        "audit": audit_result,
        "model": _save_model(
            selected, product_key, audit_result["candidate_id"], output_root
        ),
    }


def run_phase3(
    config: Phase3Config | None = None,
    *,
    products: Sequence[str] = PRODUCTS,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    report_path: Path = DEFAULT_REPORT_PATH,
    ledger_path: Path = DEFAULT_AUDIT_LEDGER,
    workers: int = 1,
) -> dict[str, Any]:
    config = config or Phase3Config()
    started = time.perf_counter()
    specs = {product: _specs(product, config) for product in products}
    flat = [
        (p, name, spec) for p, named in specs.items() for name, spec in named.items()
    ]
    built = build_datasets(
        [spec for _, _, spec in flat], _phase2_config(config), output_root, workers
    )
    datasets: dict[str, dict[str, Phase2Dataset]] = {p: {} for p in products}
    for (product, name, _), dataset in zip(flat, built):
        datasets[product][name] = dataset
    labelled = time.perf_counter()
    LOGGER.info("Datasets ready in %.1fs", labelled - started)

    results = {
        product: _study_product(
            product, datasets[product], config, output_root, ledger_path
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
        "serving_limits": {
            "predict_p95_ms": SERVING_PREDICT_P95_MS,
            "max_tree_payload_bytes": MAX_MODEL_BYTES,
        },
        "gate_thresholds": THRESHOLDS,
        "products": results,
        "duration_seconds": {
            "datasets": labelled - started,
            "training_and_audit": time.perf_counter() - labelled,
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
    parser.add_argument("--audit-ledger", type=Path, default=DEFAULT_AUDIT_LEDGER)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    report = run_phase3(
        output_root=args.output_root,
        report_path=args.report,
        ledger_path=args.audit_ledger,
        workers=args.workers,
    )
    for product, result in report["products"].items():
        LOGGER.info("%s audit verdict: %s", product, result["audit"]["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
