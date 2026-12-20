"""Pinned expanded-shadow artifacts: verification, features and inference.

This is the artifact format's runtime half; ``expanded_shadow_artifact`` is
the packaging half. It has no web or settings dependencies, so the API service
and offline research (campaigns, re-audits) evaluate the same verified model
with the same feature code.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

import numpy as np

from src.final.barrier_reverse_convertible import BarrierReverseConvertibleV1Contract
from src.final.market import EquityMarketTermStructure
from src.final.phoenix_contract import PhoenixSingleV3Contract

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_SCHEMA = "expanded-shadow-artifact-v1"
REGISTRY_SCHEMA = "expanded-shadow-registry-v2"
DEFAULT_ARTIFACT_ROOT = REPO_ROOT / "final" / "shadow_artifacts"
SUPPORTED_PRODUCTS = {
    "phoenix_v3": "phoenix-single-v3",
    "barrier_reverse_convertible": "barrier-reverse-convertible-v1",
}
# One entry per artifact directory; a changed file replaces only its own entry.
_CACHE: dict[tuple[Any, ...], "SafeTreeModel"] = {}
_CACHE_MAX_ENTRIES = 16
# Largest uncompressed tree payload the loader accepts.
MAX_MODEL_BYTES = 32_000_000
_CACHE_LOCK = Lock()


class ExpandedShadowError(RuntimeError):
    pass


class ExpandedShadowArtifactError(ExpandedShadowError):
    pass


class ExpandedShadowDomainError(ExpandedShadowError):
    pass


def _sha256(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _load_json(path: Path, *, max_bytes: int = 2_000_000) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size > max_bytes:
        raise ExpandedShadowArtifactError(f"invalid artifact metadata: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ExpandedShadowArtifactError(
            f"unreadable artifact metadata: {path.name}"
        ) from exc
    if not isinstance(value, dict):
        raise ExpandedShadowArtifactError(
            f"artifact metadata must be an object: {path.name}"
        )
    return value


def _validate_node(node: Any, feature_count: int, depth: int = 0) -> int:
    if not isinstance(node, dict) or depth > 64:
        raise ExpandedShadowArtifactError("invalid model tree")
    if set(node) == {"leaf"}:
        value = node["leaf"]
        if isinstance(value, bool) or not math.isfinite(float(value)):
            raise ExpandedShadowArtifactError("invalid model leaf")
        return 1
    if set(node) != {"feature", "threshold", "default_left", "left", "right"}:
        raise ExpandedShadowArtifactError("invalid model split")
    feature = node["feature"]
    threshold = node["threshold"]
    if (
        isinstance(feature, bool)
        or not isinstance(feature, int)
        or not 0 <= feature < feature_count
    ):
        raise ExpandedShadowArtifactError("invalid model feature index")
    if isinstance(threshold, bool) or not math.isfinite(float(threshold)):
        raise ExpandedShadowArtifactError("invalid model threshold")
    if not isinstance(node["default_left"], bool):
        raise ExpandedShadowArtifactError("invalid model missing-value branch")
    return (
        1
        + _validate_node(node["left"], feature_count, depth + 1)
        + _validate_node(node["right"], feature_count, depth + 1)
    )


@dataclass(frozen=True)
class SafeTreeModel:
    product_key: str
    contract_version: str
    artifact_id: str
    feature_order: tuple[str, ...]
    feature_domain: Mapping[str, tuple[float, float]]
    schedule_policy: str
    trees: tuple[dict[str, Any], ...]
    manifest: Mapping[str, Any]

    def predict(self, features: np.ndarray) -> float:
        if features.shape != (len(self.feature_order),) or not np.all(
            np.isfinite(features)
        ):
            raise ExpandedShadowError(
                "shadow features must be finite and match the schema"
            )
        total = 0.0
        for root in self.trees:
            node = root
            while "leaf" not in node:
                value = float(features[node["feature"]])
                go_left = (
                    node["default_left"]
                    if math.isnan(value)
                    else value <= node["threshold"]
                )
                node = node["left"] if go_left else node["right"]
            total += float(node["leaf"])
        if not math.isfinite(total):
            raise ExpandedShadowError("shadow prediction is not finite")
        return total


def load_pinned_model(product_key: str, artifact_root: Path) -> SafeTreeModel:
    """Load and fully verify the artifact the registry pins for a product."""
    if product_key not in SUPPORTED_PRODUCTS:
        raise ExpandedShadowArtifactError(f"no shadow adapter for {product_key}")
    artifact_root = Path(artifact_root)
    registry_path = artifact_root / "registry.json"
    registry = _load_json(registry_path)
    if registry.get("schema_version") != REGISTRY_SCHEMA:
        raise ExpandedShadowArtifactError("unsupported shadow registry schema")
    if registry.get("runtime_policy") != "shadow-only":
        raise ExpandedShadowArtifactError("registry is not shadow-only")
    pinned = (registry.get("artifacts") or {}).get(product_key)
    if not isinstance(pinned, dict):
        raise ExpandedShadowArtifactError(f"no pinned artifact for {product_key}")
    artifact_id = pinned.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id.startswith("sha256:"):
        raise ExpandedShadowArtifactError("invalid pinned artifact ID")
    manifest_checksum = pinned.get("manifest_checksum")
    if not isinstance(manifest_checksum, str) or not manifest_checksum.startswith(
        "sha256:"
    ):
        raise ExpandedShadowArtifactError("invalid pinned manifest checksum")
    directory = artifact_root / product_key / artifact_id.removeprefix("sha256:")
    manifest_path = directory / "manifest.json"
    model_path = directory / "model.json.gz"
    cache_key = (
        str(directory.resolve()),
        manifest_path.stat().st_mtime_ns if manifest_path.exists() else -1,
        model_path.stat().st_mtime_ns if model_path.exists() else -1,
        manifest_checksum,
    )
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached

    manifest = _load_json(manifest_path)
    # Canonical JSON, so line-ending conversion on checkout does not matter.
    if _sha256(_canonical_bytes(manifest)) != manifest_checksum:
        raise ExpandedShadowArtifactError("shadow manifest does not match registry")
    required = {
        "schema_version",
        "artifact_id",
        "product_key",
        "contract_version",
        "source_experiment_id",
        "model_checksum",
        "feature_order",
        "feature_domain",
        "schedule_policy",
        "tree_count",
        "shadow_eligible",
        "runtime_approved",
        "runtime_policy",
    }
    if not required.issubset(manifest):
        raise ExpandedShadowArtifactError("shadow manifest is incomplete")
    if (
        manifest["schema_version"] != ARTIFACT_SCHEMA
        or manifest["artifact_id"] != artifact_id
        or manifest["product_key"] != product_key
        or manifest["contract_version"] != SUPPORTED_PRODUCTS[product_key]
        or pinned.get("contract_version") != SUPPORTED_PRODUCTS[product_key]
        or manifest["shadow_eligible"] is not True
        or manifest["runtime_approved"] is not False
        or manifest["runtime_policy"] != "shadow-only"
    ):
        raise ExpandedShadowArtifactError("shadow manifest policy or identity mismatch")
    expected_artifact_id = _sha256(
        _canonical_bytes(
            {
                "schema_version": ARTIFACT_SCHEMA,
                "experiment_id": manifest["source_experiment_id"],
                "model_checksum": manifest["model_checksum"],
                "contract_version": manifest["contract_version"],
                "feature_order": manifest["feature_order"],
            }
        )
    )
    if expected_artifact_id != artifact_id:
        raise ExpandedShadowArtifactError("shadow artifact identity checksum mismatch")
    try:
        with gzip.open(model_path, "rb") as handle:
            model_bytes = handle.read(MAX_MODEL_BYTES + 1)
    except (OSError, EOFError) as exc:
        raise ExpandedShadowArtifactError("shadow model is unreadable") from exc
    if (
        len(model_bytes) > MAX_MODEL_BYTES
        or _sha256(model_bytes) != manifest["model_checksum"]
    ):
        raise ExpandedShadowArtifactError("shadow model checksum mismatch")
    try:
        payload = json.loads(model_bytes)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ExpandedShadowArtifactError("shadow model JSON is invalid") from exc
    feature_order = tuple(manifest["feature_order"])
    if (
        not feature_order
        or len(feature_order) > 128
        or len(set(feature_order)) != len(feature_order)
        or payload.get("schema_version") != ARTIFACT_SCHEMA
        or payload.get("product_key") != product_key
        or payload.get("contract_version") != manifest["contract_version"]
        or tuple(payload.get("feature_order") or ()) != feature_order
    ):
        raise ExpandedShadowArtifactError("shadow model schema mismatch")
    trees = tuple(payload.get("trees") or ())
    if not trees or len(trees) != manifest["tree_count"] or len(trees) > 2_000:
        raise ExpandedShadowArtifactError("shadow model tree count mismatch")
    nodes = sum(_validate_node(tree, len(feature_order)) for tree in trees)
    if nodes > 200_000:
        raise ExpandedShadowArtifactError("shadow model is too large")
    domain: dict[str, tuple[float, float]] = {}
    for name, bounds in manifest["feature_domain"].items():
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ExpandedShadowArtifactError("invalid feature domain")
        lower, upper = float(bounds[0]), float(bounds[1])
        if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
            raise ExpandedShadowArtifactError("invalid feature bounds")
        domain[str(name)] = (lower, upper)
    model = SafeTreeModel(
        product_key=product_key,
        contract_version=manifest["contract_version"],
        artifact_id=artifact_id,
        feature_order=feature_order,
        feature_domain=domain,
        schedule_policy=str(manifest["schedule_policy"]),
        trees=trees,
        manifest=manifest,
    )
    with _CACHE_LOCK:
        # Evict stale versions of this artifact only. Clearing the whole cache
        # made the two products evict each other on every request.
        for stale_key in [key for key in _CACHE if key[0] == cache_key[0]]:
            del _CACHE[stale_key]
        while len(_CACHE) >= _CACHE_MAX_ENTRIES:
            del _CACHE[next(iter(_CACHE))]
        _CACHE[cache_key] = model
    return model


# The artifacts were trained on evenly spaced schedules and only see the
# observation count. Real term sheets land on business days, so dates converted
# to year fractions miss the even grid by a few days. Accept that drift, but not
# a schedule whose shape is actually different.
SCHEDULE_TOLERANCE_DAYS = 7.0
SCHEDULE_TOLERANCE_PERIOD_FRACTION = 0.10


def _is_even_schedule(times: tuple[float, ...], maturity: float) -> bool:
    count = len(times)
    if count == 0 or maturity <= 0.0:
        return False
    period = maturity / count
    tolerance = min(
        SCHEDULE_TOLERANCE_DAYS / 365.0,
        SCHEDULE_TOLERANCE_PERIOD_FRACTION * period,
    )
    if not math.isclose(times[-1], maturity, rel_tol=0.0, abs_tol=1e-9):
        return False
    return all(
        abs(value - period * index) <= tolerance + 1e-12
        for index, value in enumerate(times, start=1)
    )


def _is_linear(values: tuple[float, ...]) -> bool:
    if len(values) <= 2:
        return True
    expected = np.linspace(values[0], values[-1], len(values))
    return bool(np.allclose(np.asarray(values), expected, rtol=0.0, atol=1e-9))


def shadow_features(
    product_key: str,
    market: EquityMarketTermStructure,
    contract: PhoenixSingleV3Contract | BarrierReverseConvertibleV1Contract,
) -> dict[str, float]:
    if market.currency != "USD" or market.underlier_type not in {
        "equity",
        "etf",
        "index",
    }:
        raise ExpandedShadowDomainError("model domain is USD equity-like underliers")
    equivalent = market.equivalent_flat_parameters(contract.maturity_years)
    spot_ratio = market.spot / contract.reference_level
    common = {
        "spot_to_reference": spot_ratio,
        "risk_free_rate": equivalent["risk_free_rate"],
        "dividend_yield": equivalent["dividend_yield"],
        "volatility": equivalent["volatility"],
        "maturity_years": contract.maturity_years,
    }
    if product_key == "phoenix_v3":
        if not isinstance(contract, PhoenixSingleV3Contract):
            raise ExpandedShadowDomainError("contract type does not match Phoenix v3")
        if not _is_even_schedule(
            contract.observation_times_years, contract.maturity_years
        ):
            raise ExpandedShadowDomainError("model requires evenly spaced observations")
        if not _is_linear(contract.autocall_barrier_fracs):
            raise ExpandedShadowDomainError(
                "model requires a linear autocall step-down"
            )
        first, final = (
            contract.autocall_barrier_fracs[0],
            contract.autocall_barrier_fracs[-1],
        )
        return {
            **common,
            "first_autocall_barrier_frac": first,
            "final_autocall_barrier_frac": final,
            "coupon_barrier_frac": contract.coupon_barrier_frac,
            "coupon_rate": contract.coupon_rate,
            "knock_in_frac": contract.knock_in_frac,
            "observation_count": float(len(contract.observation_times_years)),
            "memory_coupon": float(contract.memory_coupon),
            "unpaid_coupon_count": float(contract.unpaid_coupon_count),
            "prior_knock_in_breached": float(contract.prior_knock_in_breached),
            "spot_minus_first_autocall": spot_ratio - first,
            "spot_minus_final_autocall": spot_ratio - final,
            "spot_minus_coupon_barrier": spot_ratio - contract.coupon_barrier_frac,
            "spot_minus_knock_in": spot_ratio - contract.knock_in_frac,
            "autocall_stepdown": first - final,
            "coupon_including_unpaid": contract.coupon_rate
            * (1 + contract.unpaid_coupon_count),
        }
    if not isinstance(contract, BarrierReverseConvertibleV1Contract):
        raise ExpandedShadowDomainError(
            "contract type does not match reverse convertible"
        )
    if not _is_even_schedule(contract.coupon_times_years, contract.maturity_years):
        raise ExpandedShadowDomainError(
            "model requires evenly spaced coupon observations"
        )
    count = len(contract.coupon_times_years)
    return {
        **common,
        "coupon_rate_per_period": contract.coupon_rate_per_period,
        "strike_frac": contract.strike_frac,
        "knock_in_frac": contract.knock_in_frac,
        "coupon_count": float(count),
        "prior_knock_in_breached": float(contract.prior_knock_in_breached),
        "spot_minus_strike": spot_ratio - contract.strike_frac,
        "spot_minus_knock_in": spot_ratio - contract.knock_in_frac,
        "strike_minus_knock_in": contract.strike_frac - contract.knock_in_frac,
        "total_coupon_rate": contract.coupon_rate_per_period * count,
    }


def check_domain(model: SafeTreeModel, values: Mapping[str, float]) -> float:
    utilization = 0.0
    violations = []
    for name, (lower, upper) in model.feature_domain.items():
        value = float(values[name])
        if value < lower - 1e-12 or value > upper + 1e-12:
            violations.append(name)
        half_range = (upper - lower) / 2.0
        if half_range > 0:
            utilization = max(
                utilization, abs(value - (lower + upper) / 2.0) / half_range
            )
    if violations:
        raise ExpandedShadowDomainError(
            "outside trained domain: " + ", ".join(sorted(violations))
        )
    return utilization
