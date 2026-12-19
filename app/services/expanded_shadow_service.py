"""Fail-closed shadow inference for the expanded structured-product models."""

from __future__ import annotations

import logging
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app import settings as app_settings
from app.services.shadow_runtime import ShadowTimeoutError, run_with_timeout
from src.final.barrier_reverse_convertible import BarrierReverseConvertibleV1Contract
from src.final.expanded_shadow_runtime import (  # noqa: F401 - re-exported
    ARTIFACT_SCHEMA,
    DEFAULT_ARTIFACT_ROOT,
    REGISTRY_SCHEMA,
    REPO_ROOT,
    SCHEDULE_TOLERANCE_DAYS,
    SCHEDULE_TOLERANCE_PERIOD_FRACTION,
    SUPPORTED_PRODUCTS,
    ExpandedShadowArtifactError,
    ExpandedShadowDomainError,
    ExpandedShadowError,
    SafeTreeModel,
    _is_even_schedule,
    check_domain,
    load_pinned_model,
    shadow_features,
)
from src.final.market import EquityMarketTermStructure
from src.final.phoenix_contract import PhoenixSingleV3Contract

logger = logging.getLogger(__name__)


def _product_prefix(product_key: str) -> str:
    return "PHOENIX_V3" if product_key == "phoenix_v3" else "BRC_V1"


@dataclass(frozen=True)
class ExpandedShadowSettings:
    artifact_root: Path
    enabled: bool
    sample_rate: float
    timeout_ms: float

    @classmethod
    def from_env(cls, product_key: str) -> "ExpandedShadowSettings":
        prefix = _product_prefix(product_key)
        try:
            sample_rate = float(
                app_settings.env_text(f"{prefix}_SHADOW_SAMPLE_RATE", "0")
            )
            timeout_ms = float(
                app_settings.env_text("EXPANDED_SURROGATE_TIMEOUT_MS", "25")
            )
        except ValueError as exc:
            raise ExpandedShadowError(
                "expanded shadow settings must be numeric"
            ) from exc
        if not 0.0 <= sample_rate <= 1.0:
            raise ExpandedShadowError(f"{prefix}_SHADOW_SAMPLE_RATE must be in [0, 1]")
        if not 1.0 <= timeout_ms <= 1_000.0:
            raise ExpandedShadowError(
                "EXPANDED_SURROGATE_TIMEOUT_MS must be in [1, 1000]"
            )
        return cls(
            artifact_root=app_settings.env_path(
                "EXPANDED_SURROGATE_ARTIFACT_ROOT", DEFAULT_ARTIFACT_ROOT
            ),
            enabled=app_settings.env_flag(f"{prefix}_SHADOW_ENABLED", False),
            sample_rate=sample_rate,
            timeout_ms=timeout_ms,
        )


def _load_model(product_key: str, settings: ExpandedShadowSettings) -> SafeTreeModel:
    return load_pinned_model(product_key, settings.artifact_root)


def _sampled(
    product_key: str, market: EquityMarketTermStructure, contract_id: str, rate: float
) -> bool:
    digest = hashlib.sha256(
        f"{product_key}|{market.term_structure_id}|{contract_id}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    return bucket < rate


def _base(
    status: str, reason: str, *, artifact_id: str | None = None
) -> dict[str, Any]:
    return {
        "status": status,
        "mode": "shadow-only",
        "used_for_price": False,
        "reason": reason,
        "artifact_id": artifact_id,
        "runtime_approved": False,
    }


def evaluate_expanded_shadow(
    *,
    product_key: str,
    market: EquityMarketTermStructure,
    contract: PhoenixSingleV3Contract | BarrierReverseConvertibleV1Contract,
    reference_price: float,
    reference_standard_error: float,
    reference_latency_ms: float,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate a candidate without ever changing or delaying the reference result."""
    if product_key not in SUPPORTED_PRODUCTS:
        return _base("not_applicable", "no expanded shadow adapter for this product")
    try:
        settings = ExpandedShadowSettings.from_env(product_key)
        if not force and not settings.enabled:
            return _base("disabled", "shadow collection is disabled for this product")
        # Cheap checks first: unsampled requests never touch the artifact.
        if contract.contract_version != SUPPORTED_PRODUCTS[product_key]:
            return _base(
                "not_applicable",
                "contract version does not match the pinned artifact",
            )
        if not force and not _sampled(
            product_key, market, contract.contract_id, settings.sample_rate
        ):
            return _base(
                "not_sampled",
                "request was outside the configured shadow sample",
            )
        model = _load_model(product_key, settings)
        values = shadow_features(product_key, market, contract)
        utilization = check_domain(model, values)
        vector = np.asarray(
            [values[name] for name in model.feature_order], dtype=np.float64
        )
        started = time.perf_counter()
        try:
            prediction = float(
                run_with_timeout(model.predict, settings.timeout_ms / 1_000.0, vector)
            )
        except ShadowTimeoutError:
            return _base(
                "timeout",
                "shadow inference exceeded its latency budget",
                artifact_id=model.artifact_id,
            )
        latency_ms = (time.perf_counter() - started) * 1_000.0
        absolute_error = abs(prediction - float(reference_price))
        result = {
            **_base(
                "success",
                "shadow estimate recorded; Monte Carlo remains authoritative",
                artifact_id=model.artifact_id,
            ),
            "surrogate_price": prediction,
            "reference_price": float(reference_price),
            "absolute_error": absolute_error,
            "relative_error": absolute_error / max(abs(float(reference_price)), 1e-12),
            "error_to_reference_standard_error": absolute_error
            / max(float(reference_standard_error), 1e-12),
            "latency_ms": latency_ms,
            "reference_latency_ms": float(reference_latency_ms),
            "speedup": float(reference_latency_ms) / max(latency_ms, 1e-12),
            "maximum_domain_utilization": utilization,
            "contract_version": model.contract_version,
            "feature_schema": list(model.feature_order),
            "model_version": (
                f"{product_key}-{model.manifest.get('selected_candidate', 'candidate')}"
                "-expanded-v2"
            ),
            "validation_metrics": dict(
                (model.manifest.get("sealed_audit") or {}).get("metrics") or {}
            ),
        }
        return result
    except ExpandedShadowDomainError as exc:
        return _base("out_of_domain", str(exc))
    except ExpandedShadowArtifactError:
        return _base("unavailable", "pinned shadow artifact failed validation")
    except Exception:
        logger.warning("expanded shadow step failed safely", exc_info=True)
        return _base("error", "shadow inference failed safely")


def get_expanded_shadow_status() -> dict[str, Any]:
    products: dict[str, Any] = {}
    for product_key in SUPPORTED_PRODUCTS:
        try:
            settings = ExpandedShadowSettings.from_env(product_key)
            model = _load_model(product_key, settings)
            products[product_key] = {
                "enabled": settings.enabled,
                "sample_rate": settings.sample_rate,
                "timeout_ms": settings.timeout_ms,
                "artifact_available": True,
                "artifact_id": model.artifact_id,
                "contract_version": model.contract_version,
                "runtime_policy": "shadow-only",
                "runtime_approved": False,
            }
        except Exception:
            logger.warning("expanded shadow step failed safely", exc_info=True)
            products[product_key] = {
                "enabled": False,
                "sample_rate": 0.0,
                "artifact_available": False,
                "runtime_policy": "shadow-only",
                "runtime_approved": False,
            }
    return {
        "version": ARTIFACT_SCHEMA,
        "automatic_promotion_permitted": False,
        "products": products,
    }
