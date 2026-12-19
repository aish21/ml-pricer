"""Public interfaces for the validated reference pricer.

Exports are resolved lazily so importing one piece of the pricer does not
import the rest, and never imports an optional training stack.
"""

from importlib import import_module
from typing import Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "BasePayoff": (".payoffs", "BasePayoff"),
    "PhoenixPayoff": (".payoffs", "PhoenixPayoff"),
    "BarrierReverseConvertiblePayoff": (
        ".barrier_reverse_convertible",
        "BarrierReverseConvertiblePayoff",
    ),
    "BarrierReverseConvertibleV1Contract": (
        ".barrier_reverse_convertible",
        "BarrierReverseConvertibleV1Contract",
    ),
    "PhoenixSingleV2Contract": (".phoenix_contract", "PhoenixSingleV2Contract"),
    "PhoenixSingleV3Contract": (".phoenix_contract", "PhoenixSingleV3Contract"),
    "PhoenixContractValidationError": (
        ".phoenix_contract",
        "PhoenixContractValidationError",
    ),
    "EquityMarketSnapshot": (".market", "EquityMarketSnapshot"),
    "EquityMarketSegment": (".market", "EquityMarketSegment"),
    "EquityMarketTermStructure": (".market", "EquityMarketTermStructure"),
    "EquityMarketDataProvider": (".market", "EquityMarketDataProvider"),
    "MarketDataValidationError": (".market", "MarketDataValidationError"),
    "price_reference": (".reference_pricer", "price_reference"),
    "price_phoenix_piecewise_reference": (
        ".reference_pricer",
        "price_phoenix_piecewise_reference",
    ),
    "price_phoenix_v2_piecewise_reference": (
        ".reference_pricer",
        "price_phoenix_v2_piecewise_reference",
    ),
    "price_phoenix_v3_piecewise_reference": (
        ".reference_pricer",
        "price_phoenix_v3_piecewise_reference",
    ),
    "price_barrier_reverse_convertible_reference": (
        ".reference_pricer",
        "price_barrier_reverse_convertible_reference",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
