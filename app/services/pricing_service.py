"""Phoenix reference pricing, with an optional shadow surrogate beside it."""

import logging
import time
from typing import Any, Callable, Literal

from src.final.market import (
    EQUITY_GBM_PIECEWISE_MODEL_VERSION,
    EquityMarketTermStructure,
    MarketDataValidationError,
)
from src.final.phoenix_contract import (
    PHOENIX_SINGLE_V3_CONTRACT_VERSION,
    PhoenixSingleV3Contract,
)
from src.final.fast_engine import price_phoenix_fast
from src.final.reference_pricer import DEFAULT_REFERENCE_SEED, price_phoenix_reference

logger = logging.getLogger(__name__)

MAX_REFERENCE_PATHS = 20_000
PRICING_WARNINGS = (
    "Missed memory coupons are paid only when a later observation satisfies the "
    "coupon condition; unpaid coupons are not guaranteed.",
    "Historical knock-in and unpaid-coupon state are caller-supplied and are not "
    "inferred from market data.",
    "Knock-in monitoring from valuation onward is discrete on the simulation grid.",
)


class PricingServiceError(Exception):
    pass


class InvalidPricingInputError(PricingServiceError):
    pass


def validate_reference_path_count(n_paths: Any) -> int:
    try:
        n_paths_int = int(n_paths)
    except (TypeError, ValueError) as exc:
        raise InvalidPricingInputError("invalid Monte Carlo path count") from exc
    if n_paths_int < 1 or n_paths_int > MAX_REFERENCE_PATHS:
        raise InvalidPricingInputError(
            f"Monte Carlo path count must be between 1 and {MAX_REFERENCE_PATHS}"
        )
    return n_paths_int


def price_phoenix(
    market: EquityMarketTermStructure,
    contract: PhoenixSingleV3Contract,
    n_paths: int = 500,
    seed: int = DEFAULT_REFERENCE_SEED,
) -> dict[str, Any]:
    """Price a Phoenix with Monte Carlo; the shadow model never changes it."""
    if not isinstance(market, EquityMarketTermStructure):
        raise InvalidPricingInputError("invalid equity market term structure")
    if not isinstance(contract, PhoenixSingleV3Contract):
        raise InvalidPricingInputError("invalid Phoenix contract")
    validated_paths = validate_reference_path_count(n_paths)

    started = time.perf_counter()
    try:
        reference = price_phoenix_reference(
            contract, market, n_paths=validated_paths, seed=int(seed)
        )
    except MarketDataValidationError as exc:
        raise InvalidPricingInputError(str(exc)) from exc
    latency_ms = int(round((time.perf_counter() - started) * 1000))

    result = _build_result(
        market,
        contract,
        pricing_method="monte_carlo_reference",
        estimate=reference,
        n_paths=validated_paths,
        latency_ms=latency_ms,
    )
    result["reference"] = reference
    _attach_expanded_shadow(result=result, market=market, contract=contract)
    return result


def price_phoenix_to_accuracy(
    market: EquityMarketTermStructure,
    contract: PhoenixSingleV3Contract,
    half_width: float,
    deadline_ms: int,
    seed: int = DEFAULT_REFERENCE_SEED,
    *,
    queued_ms: float = 0.0,
    remaining_ms: float | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Price with the fast engine until a 95% half-width or the deadline is met.

    ``remaining_ms`` is what queueing left of ``deadline_ms``, and is the
    engine's budget; without it the engine gets the whole deadline.
    """
    if not isinstance(market, EquityMarketTermStructure):
        raise InvalidPricingInputError("invalid equity market term structure")
    if not isinstance(contract, PhoenixSingleV3Contract):
        raise InvalidPricingInputError("invalid Phoenix contract")

    started = time.perf_counter()
    try:
        estimate = price_phoenix_fast(
            contract,
            market,
            seed=int(seed),
            half_width=float(half_width),
            deadline_ms=float(deadline_ms if remaining_ms is None else remaining_ms),
            cancelled=cancelled,
        )
    except MarketDataValidationError as exc:
        raise InvalidPricingInputError(str(exc)) from exc
    latency_ms = int(round((time.perf_counter() - started) * 1000))

    result = _build_result(
        market,
        contract,
        pricing_method="monte_carlo_adaptive",
        estimate=estimate,
        n_paths=estimate["n_paths"],
        latency_ms=latency_ms,
    )
    result["accuracy"] = {
        "target_half_width": estimate["target_half_width"],
        "achieved_half_width": estimate["achieved_half_width"],
        "target_met": estimate["target_met"],
        "stopped_by": estimate["stopped_by"],
        "n_paths": estimate["n_paths"],
        "batches": estimate["batches"],
        "deadline_ms": int(deadline_ms),
        "queued_ms": int(round(queued_ms)),
        "elapsed_ms": int(round(estimate["elapsed_ms"])),
        "engine_version": estimate["engine_version"],
    }
    result["surrogate_shadow"] = _inactive_shadow(
        "disabled", "the shadow surrogate runs only beside reference-engine prices"
    )
    return result


def _inactive_shadow(status: str, reason: str) -> dict[str, Any]:
    return {
        "status": status,
        "mode": "shadow-only",
        "used_for_price": False,
        "runtime_approved": False,
        "reason": reason,
        "telemetry_status": "disabled",
    }


def _build_result(
    market: EquityMarketTermStructure,
    contract: PhoenixSingleV3Contract,
    *,
    pricing_method: Literal["monte_carlo_reference", "monte_carlo_adaptive"],
    estimate: dict[str, Any],
    n_paths: int,
    latency_ms: int,
) -> dict[str, Any]:
    """The fields every price result carries, whichever engine produced it."""
    return {
        "product_key": "phoenix",
        "contract_version": PHOENIX_SINGLE_V3_CONTRACT_VERSION,
        "contract": contract.to_dict(),
        "model_version": EQUITY_GBM_PIECEWISE_MODEL_VERSION,
        "pricing_method": pricing_method,
        "price": estimate["price"],
        "standard_error": estimate["standard_error"],
        "confidence_interval": estimate["confidence_interval"],
        "n_paths": n_paths,
        "seed": estimate["seed"],
        "latency_ms": latency_ms,
        "underlier": {
            "symbol": market.symbol,
            "type": market.underlier_type,
            "currency": market.currency,
        },
        "market_term_structure": market.to_dict(),
        "warnings": list(PRICING_WARNINGS),
    }


def _attach_expanded_shadow(
    *,
    result: dict[str, Any],
    market: EquityMarketTermStructure,
    contract: PhoenixSingleV3Contract,
) -> None:
    """Attach best-effort ML evidence without changing the reference result."""
    try:
        from app.services.expanded_shadow_monitoring import (
            expanded_telemetry_enabled,
            record_expanded_shadow_observation,
        )
        from app.services.expanded_shadow_service import evaluate_expanded_shadow
        from app.services.shadow_runtime import telemetry_writer

        shadow = evaluate_expanded_shadow(
            product_key="phoenix_v3",
            market=market,
            contract=contract,
            reference_price=result["price"],
            reference_standard_error=result["standard_error"],
            reference_latency_ms=result["latency_ms"],
        )
        if not expanded_telemetry_enabled() or shadow.get("status") in {
            "disabled",
            "not_sampled",
        }:
            shadow["telemetry_status"] = "disabled"
        else:
            # SQLite writes happen on a background worker, never in the request.
            queued = telemetry_writer.submit(
                record_expanded_shadow_observation,
                product_key="phoenix_v3",
                market=market,
                contract=contract,
                reference_price=result["price"],
                reference_standard_error=result["standard_error"],
                reference_latency_ms=result["latency_ms"],
                shadow_result=dict(shadow),
                reference_paths=int(result["n_paths"]),
                reference_seed=int(result["seed"]),
            )
            shadow["telemetry_status"] = "queued" if queued else "dropped"
        result["surrogate_shadow"] = shadow
    except Exception:
        logger.warning(
            "shadow evaluation failed; reference price unaffected", exc_info=True
        )
        result["surrogate_shadow"] = _inactive_shadow(
            "error", "expanded shadow integration failed safely"
        )
