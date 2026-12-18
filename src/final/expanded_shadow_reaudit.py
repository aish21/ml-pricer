"""Re-audit the pinned shadow artifacts against the production teacher.

The pinned artifacts were selected and audited in expanded experiment v2,
whose labels came from flat markets on a coarse 64-step grid. Production
prices piecewise term structures on the 252-step grid with exact event dates,
so the original audit numbers do not describe the error the shadow campaign
will observe. This script measures that error directly:

* fresh cases drawn on piecewise term-structure markets (core regime), from a
  seed no earlier experiment used;
* each case checked by the same runtime feature and domain code the API uses,
  with domain coverage reported rather than silently filtered;
* labels from the production-parity Monte Carlo teacher;
* predictions from the verified runtime tree walker, not LightGBM, so latency
  is the latency production would see;
* bootstrap intervals, with gates passing only when the upper bound clears the
  original thresholds.

The audit set is recorded in the sealed-audit ledger against the artifact ID,
so it cannot be reused to tune a successor. Nothing here changes runtime
policy: the report is evidence for a human reviewer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.final.audit_ledger import DEFAULT_AUDIT_LEDGER, open_sealed_audit
from src.final.evaluation_stats import absolute_error_intervals, gate_with_uncertainty
from src.final.expanded_shadow_runtime import (
    DEFAULT_ARTIFACT_ROOT,
    SUPPORTED_PRODUCTS,
    ExpandedShadowDomainError,
    check_domain,
    load_pinned_model,
    shadow_features,
)
from src.final.expanded_surrogate_labels import replicated_price_label
from src.final.expanded_surrogate_phase2 import _sample_case
from src.final.reference_pricer import DEFAULT_REFERENCE_STEPS

LOGGER = logging.getLogger(__name__)
REAUDIT_VERSION = "expanded-shadow-production-teacher-reaudit-v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO_ROOT / "final" / "research_candidates" / "expanded_shadow_reaudit.json"
)
# Distinct from every Phase 1/2 and experiment v2 seed.
DEFAULT_SEED = 20_261_218
CONFIDENCE_LEVEL = 0.95
# The thresholds the artifacts were originally promoted to shadow against.
THRESHOLDS = {"mae": 0.015, "p95_absolute_error": 0.04}
LATENCY_THRESHOLD_MS = 5.0


def _audit_dataset_id(
    product_key: str,
    *,
    samples: int,
    seed: int,
    paths_per_replication: int,
    label_replications: int,
) -> str:
    identity = {
        "version": REAUDIT_VERSION,
        "product_key": product_key,
        "samples": samples,
        "seed": seed,
        "paths_per_replication": paths_per_replication,
        "label_replications": label_replications,
        "production_steps": DEFAULT_REFERENCE_STEPS,
        "market_regime": "core",
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _r2(labels: np.ndarray, predictions: np.ndarray) -> float | None:
    if len(labels) < 2:
        return None
    total = float(np.sum((labels - labels.mean()) ** 2))
    if total == 0.0:
        return None
    return 1.0 - float(np.sum((labels - predictions) ** 2)) / total


def reaudit_product(
    product_key: str,
    *,
    samples: int,
    seed: int,
    paths_per_replication: int,
    label_replications: int,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    ledger_path: Path = DEFAULT_AUDIT_LEDGER,
    bootstrap_resamples: int = 2_000,
) -> dict[str, Any]:
    model = load_pinned_model(product_key, artifact_root)
    audit_id = _audit_dataset_id(
        product_key,
        samples=samples,
        seed=seed,
        paths_per_replication=paths_per_replication,
        label_replications=label_replications,
    )
    opening = open_sealed_audit(
        audit_dataset_id=audit_id,
        candidate_id=model.artifact_id,
        purpose=REAUDIT_VERSION,
        ledger_path=ledger_path,
    )

    product_offset = list(SUPPORTED_PRODUCTS).index(product_key) * 1_000_003
    random = np.random.default_rng(seed + product_offset)
    label_seed = seed + product_offset + 1
    rejected: dict[str, int] = {}
    labels: list[float] = []
    label_errors: list[float] = []
    predictions: list[float] = []
    latencies_ms: list[float] = []
    started = time.perf_counter()

    for index in range(samples):
        case = _sample_case(
            product_key,
            random,
            case_index=index,
            market_regime="core",
            barrier_focus_probability=0.60,
        )
        try:
            values = shadow_features(product_key, case.market, case.contract)
            check_domain(model, values)
        except ExpandedShadowDomainError as exc:
            reason = str(exc).split(":")[0]
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        vector = np.asarray(
            [values[name] for name in model.feature_order], dtype=np.float64
        )
        predict_started = time.perf_counter()
        prediction = model.predict(vector)
        latencies_ms.append((time.perf_counter() - predict_started) * 1_000.0)
        label = replicated_price_label(
            market=case.market,
            contract=case.contract,
            paths_per_replication=paths_per_replication,
            label_replications=label_replications,
            production_steps=DEFAULT_REFERENCE_STEPS,
            confidence_level=CONFIDENCE_LEVEL,
            label_seed=label_seed,
            sample_index=index,
        )
        labels.append(label.price)
        label_errors.append(label.standard_error)
        predictions.append(prediction)
        if (index + 1) % max(1, samples // 10) == 0:
            LOGGER.info(
                "%s: %s/%s cases in %.1fs",
                product_key,
                index + 1,
                samples,
                time.perf_counter() - started,
            )

    in_domain = len(labels)
    result: dict[str, Any] = {
        "product_key": product_key,
        "artifact_id": model.artifact_id,
        "audit_dataset_id": audit_id,
        "ledger": opening.to_dict(),
        "cases_drawn": samples,
        "cases_in_domain": in_domain,
        "domain_coverage": in_domain / samples if samples else None,
        "domain_rejections": rejected,
        "original_audit_metrics": dict(
            (model.manifest.get("sealed_audit") or {}).get("metrics") or {}
        ),
        "duration_seconds": time.perf_counter() - started,
    }
    if in_domain < 2:
        result["decision"] = "insufficient_in_domain_cases"
        return result

    label_array = np.asarray(labels)
    prediction_array = np.asarray(predictions)
    absolute_errors = np.abs(prediction_array - label_array)
    intervals = absolute_error_intervals(
        absolute_errors, resamples=bootstrap_resamples, seed=seed
    )
    gates = {
        name: gate_with_uncertainty(intervals[name], threshold)
        for name, threshold in THRESHOLDS.items()
    }
    p95_latency = float(np.quantile(latencies_ms, 0.95))
    gates["p95_runtime_latency_ms"] = {
        "threshold": LATENCY_THRESHOLD_MS,
        "estimate": p95_latency,
        "passed": p95_latency <= LATENCY_THRESHOLD_MS,
    }
    result.update(
        {
            "metrics": {
                "mae": float(absolute_errors.mean()),
                "p95_absolute_error": float(np.quantile(absolute_errors, 0.95)),
                "max_absolute_error": float(absolute_errors.max()),
                "bias": float(np.mean(prediction_array - label_array)),
                "r2": _r2(label_array, prediction_array),
                "mean_label_standard_error": float(np.mean(label_errors)),
                "median_runtime_latency_ms": float(np.median(latencies_ms)),
                "p95_runtime_latency_ms": p95_latency,
            },
            "confidence_intervals": intervals,
            "gates": gates,
            "decision": (
                "consistent_with_original_audit"
                if all(gate["passed"] for gate in gates.values())
                else "does_not_meet_original_thresholds"
            ),
        }
    )
    return result


def run_reaudit(
    *,
    samples: int = 200,
    seed: int = DEFAULT_SEED,
    paths_per_replication: int = 2_048,
    label_replications: int = 8,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    ledger_path: Path = DEFAULT_AUDIT_LEDGER,
    output_path: Path | None = DEFAULT_OUTPUT,
    products: Sequence[str] = tuple(SUPPORTED_PRODUCTS),
) -> dict[str, Any]:
    if samples < 2:
        raise ValueError("samples must be at least 2")
    if label_replications < 2:
        raise ValueError("label_replications must be at least 2")
    report = {
        "schema_version": REAUDIT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "teacher": {
            "production_steps": DEFAULT_REFERENCE_STEPS,
            "markets": "piecewise term structures, core regime",
            "event_grid": "exact contract event dates",
            "paths_per_label": paths_per_replication * label_replications,
            "label_replications": label_replications,
        },
        "runtime_policy_changed": False,
        "products": [
            reaudit_product(
                product_key,
                samples=samples,
                seed=seed,
                paths_per_replication=paths_per_replication,
                label_replications=label_replications,
                artifact_root=artifact_root,
                ledger_path=ledger_path,
            )
            for product_key in products
        ],
    }
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--paths-per-replication", type=int, default=2_048)
    parser.add_argument("--label-replications", type=int, default=8)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--audit-ledger", type=Path, default=DEFAULT_AUDIT_LEDGER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args(argv)
    report = run_reaudit(
        samples=arguments.samples,
        seed=arguments.seed,
        paths_per_replication=arguments.paths_per_replication,
        label_replications=arguments.label_replications,
        artifact_root=arguments.artifact_root,
        ledger_path=arguments.audit_ledger,
        output_path=arguments.output,
    )
    summary = {
        item["product_key"]: {
            key: item.get(key)
            for key in ("decision", "domain_coverage", "metrics", "gates")
        }
        for item in report["products"]
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
