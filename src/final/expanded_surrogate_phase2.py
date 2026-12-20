"""Domain-expanded, term-structure-aware surrogate research experiment.

Phase 2 keeps the Phase 1 production-parity label protocol and balanced
LightGBM learner fixed. It expands live-market coverage and compares a flat
feature control with a curve-aware candidate on exactly the same labels.

Nothing in this module can approve or package a runtime artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import lightgbm
import numpy as np
from lightgbm import LGBMRegressor
from scipy.stats import t as student_t
from sklearn.metrics import mean_absolute_error, r2_score

from src.final.audit_ledger import DEFAULT_AUDIT_LEDGER, open_sealed_audit
from src.final.evaluation_stats import absolute_error_intervals
from src.final.atomic_io import dump_joblib_atomic, write_json_atomic
from src.final.barrier_reverse_convertible import (
    BARRIER_REVERSE_CONVERTIBLE_V1,
    BarrierReverseConvertibleV1Contract,
)
from src.final.expanded_surrogate_labels import (
    ExpandedContract,
    ReplicatedPriceLabel,
    contract_event_times,
    replicated_price_label,
)
from src.final.expanded_surrogate_phase1 import (
    BRC_FEATURE_ORDER,
    PHOENIX_FEATURE_ORDER,
)
from src.final.market import EquityMarketSegment, EquityMarketTermStructure
from src.final.phoenix_contract import (
    PHOENIX_SINGLE_V3_CONTRACT_VERSION,
    PhoenixSingleV3Contract,
)
from src.final.reference_pricer import DEFAULT_REFERENCE_STEPS


LOGGER = logging.getLogger(__name__)
EXPERIMENT_VERSION = "expanded-surrogate-phase2-v1"
FEATURE_PROTOCOL_VERSION = "expanded-curve-event-state-features-v1"
LABEL_PROTOCOL_VERSION = "expanded-production-parity-rqmc-label-v1"
DOMAIN_PROTOCOL_VERSION = "expanded-live-market-domain-v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data" / "expanded_surrogate_phase2"
PRODUCT_KEYS = ("phoenix_v3", "barrier_reverse_convertible")
CURVE_TIME_FRACTIONS = (0.25, 0.50, 0.75, 1.0)
EXTENDED_REGIME_WEIGHTS = {
    "high_volatility": 0.40,
    "high_dividend": 0.25,
    "joint_high_volatility_dividend": 0.25,
    "rate_tail_low_volatility": 0.10,
}
EXPANDED_MARKET_DOMAIN = {
    "risk_free_rate": (-0.01, 0.10),
    "dividend_yield": (0.0, 0.08),
    "volatility": (0.06, 0.90),
}
INCUMBENT_MARKET_DOMAIN = {
    "risk_free_rate": (0.0, 0.07),
    "dividend_yield": (0.0, 0.04),
    "volatility": (0.10, 0.50),
}
MAX_CONTRACT_EVENTS = 8

CURVE_BUCKET_FEATURE_ORDER = (
    "risk_free_rate_q1",
    "risk_free_rate_q2",
    "risk_free_rate_q3",
    "risk_free_rate_q4",
    "dividend_yield_q1",
    "dividend_yield_q2",
    "dividend_yield_q3",
    "dividend_yield_q4",
    "volatility_q1",
    "volatility_q2",
    "volatility_q3",
    "volatility_q4",
    "risk_free_rate_back_minus_front",
    "dividend_yield_back_minus_front",
    "volatility_back_minus_front",
    "first_event_risk_free_rate",
    "first_event_dividend_yield",
    "first_event_volatility",
)
EVENT_STATE_FEATURE_ORDER = tuple(
    name
    for event_index in range(1, MAX_CONTRACT_EVENTS + 1)
    for name in (
        f"log_drift_to_event_{event_index}",
        f"sqrt_variance_to_event_{event_index}",
        f"discount_factor_to_event_{event_index}",
    )
)
TERM_STRUCTURE_FEATURE_ORDER = (
    *CURVE_BUCKET_FEATURE_ORDER,
    *EVENT_STATE_FEATURE_ORDER,
)


class ExpandedSurrogatePhase2Error(ValueError):
    pass


@dataclass(frozen=True)
class Phase2Config:
    development_samples: int = 4_000
    validation_samples: int = 600
    evaluation_samples: int = 400
    audit_samples: int = 400
    paths_per_replication: int = 128
    evaluation_paths_per_replication: int = 512
    audit_paths_per_replication: int = 512
    label_replications: int = 8
    production_steps: int = DEFAULT_REFERENCE_STEPS
    confidence_level: float = 0.95
    development_extended_fraction: float = 0.35
    validation_extended_fraction: float = 0.50
    evaluation_extended_fraction: float = 0.50
    audit_extended_fraction: float = 0.50
    seed: int = 20_260_726
    trees: int = 1_000
    barrier_focus_probability: float = 0.60
    # The incumbent is a gitignored local joblib; tests and clean checkouts
    # disable the comparison so the report does not depend on the machine.
    compare_incumbent: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.compare_incumbent, bool):
            raise ExpandedSurrogatePhase2Error("compare_incumbent must be boolean")
        for name in (
            "development_samples",
            "validation_samples",
            "evaluation_samples",
            "audit_samples",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 4:
                raise ExpandedSurrogatePhase2Error(f"{name} must be an integer >= 4")
        for name in (
            "paths_per_replication",
            "evaluation_paths_per_replication",
            "audit_paths_per_replication",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 8
                or value & (value - 1)
            ):
                raise ExpandedSurrogatePhase2Error(
                    f"{name} must be a power of two and at least 8"
                )
        if (
            isinstance(self.label_replications, bool)
            or not isinstance(self.label_replications, int)
            or not 2 <= self.label_replications <= 32
        ):
            raise ExpandedSurrogatePhase2Error(
                "label_replications must be between 2 and 32"
            )
        if (
            isinstance(self.production_steps, bool)
            or not isinstance(self.production_steps, int)
            or self.production_steps != DEFAULT_REFERENCE_STEPS
        ):
            raise ExpandedSurrogatePhase2Error(
                f"production_steps must equal {DEFAULT_REFERENCE_STEPS}"
            )
        if not 0.80 <= self.confidence_level < 1.0:
            raise ExpandedSurrogatePhase2Error(
                "confidence_level must be in [0.80, 1.0)"
            )
        for name in (
            "development_extended_fraction",
            "validation_extended_fraction",
            "evaluation_extended_fraction",
            "audit_extended_fraction",
            "barrier_focus_probability",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ExpandedSurrogatePhase2Error(f"{name} must be in [0, 1]")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**32
        ):
            raise ExpandedSurrogatePhase2Error("seed must be a uint32")
        if (
            isinstance(self.trees, bool)
            or not isinstance(self.trees, int)
            or not 1 <= self.trees <= 10_000
        ):
            raise ExpandedSurrogatePhase2Error("trees must be between 1 and 10000")


@dataclass(frozen=True)
class Phase2Case:
    product_key: str
    market: EquityMarketTermStructure
    contract: ExpandedContract
    flat_features: np.ndarray
    curve_features: np.ndarray
    market_regime: str
    incumbent_market_domain: bool


@dataclass(frozen=True)
class Phase2Dataset:
    product_key: str
    role: str
    flat_features: np.ndarray
    curve_features: np.ndarray
    labels: np.ndarray
    label_standard_errors: np.ndarray
    confidence_interval_low: np.ndarray
    confidence_interval_high: np.ndarray
    effective_steps: np.ndarray
    market_regimes: tuple[str, ...]
    incumbent_market_domain: np.ndarray
    market_payloads: tuple[str, ...]
    contract_payloads: tuple[str, ...]
    replication_means: np.ndarray
    dataset_id: str
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        samples = len(self.labels)
        flat_order = flat_feature_order_for(self.product_key)
        curve_order = curve_feature_order_for(self.product_key)
        if self.role not in {
            "development",
            "validation",
            "evaluation",
            "audit",
        }:
            raise ExpandedSurrogatePhase2Error("dataset role is invalid")
        if self.flat_features.shape != (samples, len(flat_order)):
            raise ExpandedSurrogatePhase2Error("dataset flat feature shape is invalid")
        if self.curve_features.shape != (samples, len(curve_order)):
            raise ExpandedSurrogatePhase2Error("dataset curve feature shape is invalid")
        for name, values in (
            ("label_standard_errors", self.label_standard_errors),
            ("confidence_interval_low", self.confidence_interval_low),
            ("confidence_interval_high", self.confidence_interval_high),
            ("effective_steps", self.effective_steps),
            ("market_regimes", self.market_regimes),
            ("incumbent_market_domain", self.incumbent_market_domain),
            ("market_payloads", self.market_payloads),
            ("contract_payloads", self.contract_payloads),
        ):
            if len(values) != samples:
                raise ExpandedSurrogatePhase2Error(f"{name} does not align with labels")
        if self.replication_means.shape[0] != samples:
            raise ExpandedSurrogatePhase2Error(
                "replication means do not align with labels"
            )
        for values in (
            self.flat_features,
            self.curve_features,
            self.labels,
            self.label_standard_errors,
            self.confidence_interval_low,
            self.confidence_interval_high,
            self.replication_means,
        ):
            if not np.all(np.isfinite(values)):
                raise ExpandedSurrogatePhase2Error("dataset values must be finite")
        if np.any(self.label_standard_errors < 0.0):
            raise ExpandedSurrogatePhase2Error(
                "label standard errors must be non-negative"
            )
        if np.any(self.confidence_interval_low > self.labels) or np.any(
            self.confidence_interval_high < self.labels
        ):
            raise ExpandedSurrogatePhase2Error(
                "confidence intervals must contain their labels"
            )
        if np.any(self.effective_steps < DEFAULT_REFERENCE_STEPS):
            raise ExpandedSurrogatePhase2Error(
                "effective steps cannot be below the production grid"
            )
        allowed_regimes = {"core", *EXTENDED_REGIME_WEIGHTS}
        if any(regime not in allowed_regimes for regime in self.market_regimes):
            raise ExpandedSurrogatePhase2Error("dataset market regime is invalid")


def flat_feature_order_for(product_key: str) -> tuple[str, ...]:
    if product_key == "phoenix_v3":
        return PHOENIX_FEATURE_ORDER
    if product_key == "barrier_reverse_convertible":
        return BRC_FEATURE_ORDER
    raise ExpandedSurrogatePhase2Error("unknown product")


def curve_feature_order_for(product_key: str) -> tuple[str, ...]:
    return (*flat_feature_order_for(product_key), *TERM_STRUCTURE_FEATURE_ORDER)


def _even_schedule(maturity: float, count: int) -> tuple[float, ...]:
    values = [maturity * index / count for index in range(1, count + 1)]
    values[-1] = maturity
    return tuple(values)


def _validated_regime_weights(
    regime_weights: Mapping[str, float] | None,
) -> dict[str, float]:
    """Extended-regime mixture weights; the Phase 2 mixture by default."""
    if regime_weights is None:
        return dict(EXTENDED_REGIME_WEIGHTS)
    weights = {name: float(value) for name, value in regime_weights.items()}
    if (
        not weights
        or not set(weights) <= set(EXTENDED_REGIME_WEIGHTS)
        or any(not 0.0 < value <= 1.0 for value in weights.values())
        or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12)
    ):
        raise ExpandedSurrogatePhase2Error(
            "regime weights must be positive extended regimes summing to one"
        )
    return weights


def _allocate_regimes(
    samples: int,
    *,
    extended_fraction: float,
    random: np.random.Generator,
    regime_weights: Mapping[str, float] = EXTENDED_REGIME_WEIGHTS,
) -> tuple[str, ...]:
    extended_samples = int(round(samples * extended_fraction))
    core_samples = samples - extended_samples
    weighted_counts = {
        name: extended_samples * weight for name, weight in regime_weights.items()
    }
    counts = {name: int(math.floor(value)) for name, value in weighted_counts.items()}
    remainder = extended_samples - sum(counts.values())
    priority = sorted(
        weighted_counts,
        key=lambda name: (
            weighted_counts[name] - counts[name],
            regime_weights[name],
        ),
        reverse=True,
    )
    for name in priority[:remainder]:
        counts[name] += 1
    regimes = ["core"] * core_samples
    for name in regime_weights:
        regimes.extend([name] * counts[name])
    random.shuffle(regimes)
    return tuple(regimes)


def _market_parameters(
    random: np.random.Generator,
    regime: str,
) -> tuple[float, float, float, float, float, float]:
    if regime == "core":
        return (
            random.uniform(0.0, 0.07),
            random.uniform(0.0, 0.04),
            random.uniform(0.10, 0.50),
            random.uniform(-0.025, 0.025),
            random.uniform(-0.015, 0.015),
            random.uniform(-0.15, 0.15),
        )
    if regime == "high_volatility":
        return (
            random.uniform(0.0, 0.08),
            random.uniform(0.0, 0.05),
            random.uniform(0.50, 0.82),
            random.uniform(-0.04, 0.04),
            random.uniform(-0.025, 0.025),
            random.uniform(-0.30, 0.30),
        )
    if regime == "high_dividend":
        return (
            random.uniform(0.0, 0.08),
            random.uniform(0.045, 0.075),
            random.uniform(0.10, 0.55),
            random.uniform(-0.04, 0.04),
            random.uniform(-0.04, 0.04),
            random.uniform(-0.22, 0.22),
        )
    if regime == "joint_high_volatility_dividend":
        return (
            random.uniform(-0.005, 0.09),
            random.uniform(0.045, 0.075),
            random.uniform(0.50, 0.82),
            random.uniform(-0.05, 0.05),
            random.uniform(-0.04, 0.04),
            random.uniform(-0.32, 0.32),
        )
    if regime == "rate_tail_low_volatility":
        return (
            random.choice(
                np.asarray(
                    [
                        random.uniform(-0.008, 0.005),
                        random.uniform(0.075, 0.098),
                    ]
                )
            ),
            random.uniform(0.0, 0.05),
            random.uniform(0.065, 0.14),
            random.uniform(-0.06, 0.06),
            random.uniform(-0.025, 0.025),
            random.uniform(-0.08, 0.08),
        )
    raise ExpandedSurrogatePhase2Error("unknown market regime")


def _piecewise_market(
    random: np.random.Generator,
    *,
    spot: float,
    maturity: float,
    symbol: str,
    regime: str,
) -> EquityMarketTermStructure:
    (
        rate_level,
        dividend_level,
        volatility_level,
        rate_slope,
        dividend_slope,
        volatility_slope,
    ) = _market_parameters(random, regime)
    shape_scale = 1.0 if regime == "core" else 1.6
    clip_domain = (
        INCUMBENT_MARKET_DOMAIN if regime == "core" else EXPANDED_MARKET_DOMAIN
    )
    segments = []
    for fraction in CURVE_TIME_FRACTIONS:
        centered = fraction - 0.625
        segments.append(
            EquityMarketSegment(
                end_time_years=maturity * fraction,
                risk_free_rate=float(
                    np.clip(
                        rate_level
                        + rate_slope * centered
                        + random.normal(0.0, 0.0015 * shape_scale),
                        *clip_domain["risk_free_rate"],
                    )
                ),
                dividend_yield=float(
                    np.clip(
                        dividend_level
                        + dividend_slope * centered
                        + random.normal(0.0, 0.0008 * shape_scale),
                        *clip_domain["dividend_yield"],
                    )
                ),
                volatility=float(
                    np.clip(
                        volatility_level
                        + volatility_slope * centered
                        + random.normal(0.0, 0.0075 * shape_scale),
                        *clip_domain["volatility"],
                    )
                ),
            )
        )
    timestamp = datetime(2026, 7, 26, 12, 0, tzinfo=timezone.utc)
    return EquityMarketTermStructure(
        symbol=symbol,
        underlier_type="equity",
        currency="USD",
        valuation_time=timestamp,
        market_data_time=timestamp,
        spot=spot,
        segments=tuple(segments),
        calendar="WEEKDAYS",
        day_count="ACT/365F",
        source=DOMAIN_PROTOCOL_VERSION,
    )


def term_structure_feature_values(
    market: EquityMarketTermStructure,
    contract: ExpandedContract,
) -> np.ndarray:
    """Summarize any piecewise curve into four economically aligned buckets."""
    maturity = contract.maturity_years
    starts = (0.0, 0.25 * maturity, 0.50 * maturity, 0.75 * maturity)
    ends = (0.25 * maturity, 0.50 * maturity, 0.75 * maturity, maturity)
    rates = []
    dividends = []
    volatilities = []
    for start, end in zip(starts, ends):
        interval = end - start
        rates.append(market.integrated_risk_free_rate(start, end) / interval)
        dividends.append(market.integrated_dividend_yield(start, end) / interval)
        volatilities.append(
            math.sqrt(market.integrated_variance(start, end) / interval)
        )
    first_event = contract_event_times(contract)[0]
    values = [
        *rates,
        *dividends,
        *volatilities,
        rates[-1] - rates[0],
        dividends[-1] - dividends[0],
        volatilities[-1] - volatilities[0],
        market.integrated_risk_free_rate(0.0, first_event) / first_event,
        market.integrated_dividend_yield(0.0, first_event) / first_event,
        math.sqrt(market.integrated_variance(0.0, first_event) / first_event),
    ]
    event_times = list(contract_event_times(contract))
    event_times.extend(
        [contract.maturity_years] * (MAX_CONTRACT_EVENTS - len(event_times))
    )
    for event_time in event_times:
        integrated_rate = market.integrated_risk_free_rate(0.0, event_time)
        integrated_dividend = market.integrated_dividend_yield(0.0, event_time)
        integrated_variance = market.integrated_variance(0.0, event_time)
        values.extend(
            [
                integrated_rate - integrated_dividend - 0.5 * integrated_variance,
                math.sqrt(integrated_variance),
                math.exp(-integrated_rate),
            ]
        )
    return np.asarray(values, dtype=np.float64)


def _is_in_incumbent_market_domain(
    market: EquityMarketTermStructure,
    maturity: float,
) -> bool:
    equivalent = market.equivalent_flat_parameters(maturity)
    return all(
        lower <= equivalent[name] <= upper
        for name, (lower, upper) in INCUMBENT_MARKET_DOMAIN.items()
    )


def _flat_phoenix_features(
    market: EquityMarketTermStructure,
    contract: PhoenixSingleV3Contract,
) -> np.ndarray:
    equivalent = market.equivalent_flat_parameters(contract.maturity_years)
    spot_ratio = market.spot / contract.reference_level
    first = contract.autocall_barrier_fracs[0]
    final = contract.autocall_barrier_fracs[-1]
    observations = len(contract.observation_times_years)
    return np.asarray(
        [
            spot_ratio,
            equivalent["risk_free_rate"],
            equivalent["dividend_yield"],
            equivalent["volatility"],
            contract.maturity_years,
            first,
            final,
            contract.coupon_barrier_frac,
            contract.coupon_rate,
            contract.knock_in_frac,
            observations,
            float(contract.memory_coupon),
            contract.unpaid_coupon_count,
            float(contract.prior_knock_in_breached),
            spot_ratio - first,
            spot_ratio - final,
            spot_ratio - contract.coupon_barrier_frac,
            spot_ratio - contract.knock_in_frac,
            first - final,
            contract.coupon_rate * (1 + contract.unpaid_coupon_count),
        ],
        dtype=np.float64,
    )


def _flat_brc_features(
    market: EquityMarketTermStructure,
    contract: BarrierReverseConvertibleV1Contract,
) -> np.ndarray:
    equivalent = market.equivalent_flat_parameters(contract.maturity_years)
    spot_ratio = market.spot / contract.reference_level
    coupon_count = len(contract.coupon_times_years)
    return np.asarray(
        [
            spot_ratio,
            equivalent["risk_free_rate"],
            equivalent["dividend_yield"],
            equivalent["volatility"],
            contract.maturity_years,
            contract.coupon_rate_per_period,
            contract.strike_frac,
            contract.knock_in_frac,
            coupon_count,
            float(contract.prior_knock_in_breached),
            spot_ratio - contract.strike_frac,
            spot_ratio - contract.knock_in_frac,
            contract.strike_frac - contract.knock_in_frac,
            contract.coupon_rate_per_period * coupon_count,
        ],
        dtype=np.float64,
    )


def _sample_phoenix_case(
    random: np.random.Generator,
    *,
    case_index: int,
    market_regime: str,
    barrier_focus_probability: float,
) -> Phase2Case:
    reference = 100.0
    maturity = random.uniform(0.5, 2.0)
    observations = int(random.integers(2, 9))
    first_autocall = random.uniform(0.98, 1.20)
    coupon_barrier = random.uniform(0.65, min(1.05, first_autocall))
    final_autocall = random.uniform(coupon_barrier, first_autocall)
    autocall_schedule = tuple(
        float(value)
        for value in np.linspace(first_autocall, final_autocall, observations)
    )
    knock_in = random.uniform(0.45, min(0.85, coupon_barrier))
    if random.random() < barrier_focus_probability:
        anchor = random.choice(
            np.asarray([1.0, first_autocall, final_autocall, coupon_barrier, knock_in])
        )
        spot_ratio = float(np.clip(anchor + random.normal(0.0, 0.035), 0.55, 1.35))
    else:
        spot_ratio = random.uniform(0.55, 1.35)
    memory_coupon = bool(random.integers(0, 2))
    contract = PhoenixSingleV3Contract(
        reference_level=reference,
        maturity_years=maturity,
        observation_times_years=_even_schedule(maturity, observations),
        autocall_barrier_fracs=autocall_schedule,
        coupon_barrier_frac=coupon_barrier,
        coupon_rate=random.uniform(0.005, 0.04),
        knock_in_frac=knock_in,
        prior_knock_in_breached=bool(random.random() < 0.15),
        memory_coupon=memory_coupon,
        unpaid_coupon_count=int(random.integers(0, 4)) if memory_coupon else 0,
    )
    market = _piecewise_market(
        random,
        spot=reference * spot_ratio,
        maturity=maturity,
        symbol=f"PHASE2-PHX-{case_index:06d}",
        regime=market_regime,
    )
    flat = _flat_phoenix_features(market, contract)
    return Phase2Case(
        product_key="phoenix_v3",
        market=market,
        contract=contract,
        flat_features=flat,
        curve_features=np.concatenate(
            [flat, term_structure_feature_values(market, contract)]
        ),
        market_regime=market_regime,
        incumbent_market_domain=_is_in_incumbent_market_domain(market, maturity),
    )


def _sample_brc_case(
    random: np.random.Generator,
    *,
    case_index: int,
    market_regime: str,
    barrier_focus_probability: float,
) -> Phase2Case:
    reference = 100.0
    maturity = random.uniform(0.25, 2.0)
    coupon_count = int(random.integers(1, 9))
    strike = random.uniform(0.90, 1.10)
    knock_in = random.uniform(0.45, min(0.90, strike))
    if random.random() < barrier_focus_probability:
        anchor = random.choice(np.asarray([1.0, strike, knock_in]))
        spot_ratio = float(np.clip(anchor + random.normal(0.0, 0.035), 0.55, 1.35))
    else:
        spot_ratio = random.uniform(0.55, 1.35)
    contract = BarrierReverseConvertibleV1Contract(
        reference_level=reference,
        maturity_years=maturity,
        coupon_times_years=_even_schedule(maturity, coupon_count),
        coupon_rate_per_period=random.uniform(0.005, 0.04),
        strike_frac=strike,
        knock_in_frac=knock_in,
        prior_knock_in_breached=bool(random.random() < 0.15),
    )
    market = _piecewise_market(
        random,
        spot=reference * spot_ratio,
        maturity=maturity,
        symbol=f"PHASE2-BRC-{case_index:06d}",
        regime=market_regime,
    )
    flat = _flat_brc_features(market, contract)
    return Phase2Case(
        product_key="barrier_reverse_convertible",
        market=market,
        contract=contract,
        flat_features=flat,
        curve_features=np.concatenate(
            [flat, term_structure_feature_values(market, contract)]
        ),
        market_regime=market_regime,
        incumbent_market_domain=_is_in_incumbent_market_domain(market, maturity),
    )


def sample_case(
    product_key: str,
    random: np.random.Generator,
    *,
    case_index: int,
    market_regime: str,
    barrier_focus_probability: float,
) -> Phase2Case:
    if product_key == "phoenix_v3":
        return _sample_phoenix_case(
            random,
            case_index=case_index,
            market_regime=market_regime,
            barrier_focus_probability=barrier_focus_probability,
        )
    if product_key == "barrier_reverse_convertible":
        return _sample_brc_case(
            random,
            case_index=case_index,
            market_regime=market_regime,
            barrier_focus_probability=barrier_focus_probability,
        )
    raise ExpandedSurrogatePhase2Error("unknown product")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _dataset_metadata(
    product_key: str,
    *,
    role: str,
    samples: int,
    paths_per_replication: int,
    extended_fraction: float,
    config: Phase2Config,
    dataset_seed: int,
    label_seed: int,
    regime_weights: Mapping[str, float],
) -> dict[str, Any]:
    return {
        "schema_version": EXPERIMENT_VERSION,
        "feature_protocol_version": FEATURE_PROTOCOL_VERSION,
        "label_protocol_version": LABEL_PROTOCOL_VERSION,
        "domain_protocol_version": DOMAIN_PROTOCOL_VERSION,
        "product_key": product_key,
        "role": role,
        "samples": samples,
        "paths_per_replication": paths_per_replication,
        "label_replications": config.label_replications,
        "total_paths_per_label": (paths_per_replication * config.label_replications),
        "production_steps": config.production_steps,
        "confidence_level": config.confidence_level,
        "sampling_method": "independently_scrambled_sobol",
        "replication_seed_strategy": (
            "numpy.SeedSequence(label_seed, sample_index, replication)"
        ),
        "curve_time_fractions": list(CURVE_TIME_FRACTIONS),
        "flat_feature_order": list(flat_feature_order_for(product_key)),
        "curve_feature_order": list(curve_feature_order_for(product_key)),
        "extended_fraction": extended_fraction,
        "extended_regime_weights": dict(regime_weights),
        "barrier_focus_probability": config.barrier_focus_probability,
        "expanded_market_domain": {
            name: list(bounds) for name, bounds in EXPANDED_MARKET_DOMAIN.items()
        },
        "dataset_seed": dataset_seed,
        "label_seed": label_seed,
    }


def _assemble_dataset(
    product_key: str,
    *,
    role: str,
    cases: Sequence[Phase2Case],
    labels: Sequence[ReplicatedPriceLabel],
    metadata: Mapping[str, Any],
) -> Phase2Dataset:
    flat_features = np.stack([case.flat_features for case in cases])
    curve_features = np.stack([case.curve_features for case in cases])
    prices = np.asarray([label.price for label in labels], dtype=np.float64)
    standard_errors = np.asarray(
        [label.standard_error for label in labels],
        dtype=np.float64,
    )
    half_widths = np.asarray(
        [label.confidence_half_width for label in labels],
        dtype=np.float64,
    )
    effective_steps = np.asarray(
        [label.effective_steps for label in labels],
        dtype=np.int64,
    )
    replication_means = np.asarray(
        [label.replication_means for label in labels],
        dtype=np.float64,
    )
    market_payloads = tuple(
        json.dumps(
            case.market.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        )
        for case in cases
    )
    contract_payloads = tuple(
        json.dumps(
            case.contract.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        )
        for case in cases
    )
    incumbent_domain = np.asarray(
        [case.incumbent_market_domain for case in cases],
        dtype=np.bool_,
    )
    regimes = tuple(case.market_regime for case in cases)
    digest = hashlib.sha256()
    digest.update(_canonical_bytes(metadata))
    for array in (
        flat_features,
        curve_features,
        prices,
        standard_errors,
        half_widths,
        effective_steps,
        incumbent_domain,
        replication_means,
    ):
        digest.update(np.ascontiguousarray(array).tobytes())
    for value in (*regimes, *market_payloads, *contract_payloads):
        digest.update(value.encode("utf-8"))
    dataset_id = f"sha256:{digest.hexdigest()}"
    return Phase2Dataset(
        product_key=product_key,
        role=role,
        flat_features=flat_features,
        curve_features=curve_features,
        labels=prices,
        label_standard_errors=standard_errors,
        confidence_interval_low=prices - half_widths,
        confidence_interval_high=prices + half_widths,
        effective_steps=effective_steps,
        market_regimes=regimes,
        incumbent_market_domain=incumbent_domain,
        market_payloads=market_payloads,
        contract_payloads=contract_payloads,
        replication_means=replication_means,
        dataset_id=dataset_id,
        metadata=metadata,
    )


def _market_from_payload(payload: Mapping[str, Any]) -> EquityMarketTermStructure:
    def timestamp(name: str) -> datetime:
        return datetime.fromisoformat(str(payload[name]).replace("Z", "+00:00"))

    return EquityMarketTermStructure(
        symbol=str(payload["symbol"]),
        underlier_type=str(payload["underlier_type"]),
        currency=str(payload["currency"]),
        valuation_time=timestamp("valuation_time"),
        market_data_time=timestamp("market_data_time"),
        spot=float(payload["spot"]),
        segments=tuple(
            EquityMarketSegment(
                end_time_years=float(segment["end_time_years"]),
                risk_free_rate=float(segment["risk_free_rate"]),
                dividend_yield=float(segment["dividend_yield"]),
                volatility=float(segment["volatility"]),
            )
            for segment in payload["segments"]
        ),
        calendar=str(payload["calendar"]),
        day_count=str(payload["day_count"]),
        source=str(payload["source"]),
    )


def _contract_from_payload(
    product_key: str,
    payload: Mapping[str, Any],
) -> ExpandedContract:
    if product_key == "phoenix_v3":
        return PhoenixSingleV3Contract(
            reference_level=float(payload["reference_level"]),
            maturity_years=float(payload["maturity_years"]),
            observation_times_years=tuple(
                float(value) for value in payload["observation_times_years"]
            ),
            autocall_barrier_fracs=tuple(
                float(value) for value in payload["autocall_barrier_fracs"]
            ),
            coupon_barrier_frac=float(payload["coupon_barrier_frac"]),
            coupon_rate=float(payload["coupon_rate"]),
            knock_in_frac=float(payload["knock_in_frac"]),
            prior_knock_in_breached=bool(payload["prior_knock_in_breached"]),
            memory_coupon=bool(payload["memory_coupon"]),
            unpaid_coupon_count=int(payload["unpaid_coupon_count"]),
        )
    if product_key == "barrier_reverse_convertible":
        return BarrierReverseConvertibleV1Contract(
            reference_level=float(payload["reference_level"]),
            maturity_years=float(payload["maturity_years"]),
            coupon_times_years=tuple(
                float(value) for value in payload["coupon_times_years"]
            ),
            coupon_rate_per_period=float(payload["coupon_rate_per_period"]),
            strike_frac=float(payload["strike_frac"]),
            knock_in_frac=float(payload["knock_in_frac"]),
            prior_knock_in_breached=bool(payload["prior_knock_in_breached"]),
        )
    raise ExpandedSurrogatePhase2Error("unknown product")


def _case_from_payloads(
    product_key: str,
    *,
    market_payload: str,
    contract_payload: str,
    market_regime: str,
) -> Phase2Case:
    market = _market_from_payload(json.loads(market_payload))
    contract = _contract_from_payload(product_key, json.loads(contract_payload))
    if isinstance(contract, PhoenixSingleV3Contract):
        flat = _flat_phoenix_features(market, contract)
    else:
        flat = _flat_brc_features(market, contract)
    return Phase2Case(
        product_key=product_key,
        market=market,
        contract=contract,
        flat_features=flat,
        curve_features=np.concatenate(
            [flat, term_structure_feature_values(market, contract)]
        ),
        market_regime=market_regime,
        incumbent_market_domain=_is_in_incumbent_market_domain(
            market,
            contract.maturity_years,
        ),
    )


def _cache_matches(
    manifest: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> bool:
    exact_fields = (
        "label_protocol_version",
        "domain_protocol_version",
        "product_key",
        "role",
        "samples",
        "paths_per_replication",
        "label_replications",
        "production_steps",
        "confidence_level",
        "extended_fraction",
        "dataset_seed",
        "label_seed",
    )
    if any(manifest.get(name) != expected.get(name) for name in exact_fields):
        return False
    if manifest.get("extended_regime_weights") != expected["extended_regime_weights"]:
        return False
    return math.isclose(
        float(
            manifest.get(
                "barrier_focus_probability",
                0.60,
            )
        ),
        float(expected["barrier_focus_probability"]),
        rel_tol=0.0,
        abs_tol=0.0,
    )


def _load_cached_labels(
    product_key: str,
    *,
    role: str,
    output_root: Path,
    metadata: Mapping[str, Any],
) -> tuple[list[Phase2Case], list[ReplicatedPriceLabel]] | None:
    directory = output_root / product_key / "datasets"
    for manifest_path in sorted(
        directory.glob(f"{role}-*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not _cache_matches(manifest, metadata):
            continue
        data_path = manifest_path.with_name(str(manifest["data_file"]))
        checksum = f"sha256:{hashlib.sha256(data_path.read_bytes()).hexdigest()}"
        if checksum != manifest.get("data_file_sha256"):
            raise ExpandedSurrogatePhase2Error(
                f"cached {product_key} {role} dataset checksum failed"
            )
        with np.load(data_path, allow_pickle=False) as stored:
            market_payloads = tuple(str(value) for value in stored["market_payloads"])
            contract_payloads = tuple(
                str(value) for value in stored["contract_payloads"]
            )
            regimes = tuple(str(value) for value in stored["market_regimes"])
            cases = [
                _case_from_payloads(
                    product_key,
                    market_payload=market_payload,
                    contract_payload=contract_payload,
                    market_regime=regime,
                )
                for market_payload, contract_payload, regime in zip(
                    market_payloads,
                    contract_payloads,
                    regimes,
                )
            ]
            standard_errors = stored["label_standard_errors"]
            multiplier = float(
                student_t.ppf(
                    0.5 + float(metadata["confidence_level"]) / 2.0,
                    df=int(metadata["label_replications"]) - 1,
                )
            )
            half_widths = standard_errors * multiplier
            labels = [
                ReplicatedPriceLabel(
                    price=float(price),
                    standard_error=float(standard_error),
                    confidence_half_width=float(half_width),
                    effective_steps=int(effective_steps),
                    replication_means=tuple(
                        float(value) for value in replication_means
                    ),
                )
                for (
                    price,
                    standard_error,
                    half_width,
                    effective_steps,
                    replication_means,
                ) in zip(
                    stored["labels"],
                    standard_errors,
                    half_widths,
                    stored["effective_steps"],
                    stored["replication_means"],
                )
            ]
        if len(cases) != int(metadata["samples"]):
            raise ExpandedSurrogatePhase2Error(
                f"cached {product_key} {role} dataset size is invalid"
            )
        LOGGER.info(
            "Reusing %s cached %s labels and rebuilding %s features",
            product_key,
            role,
            FEATURE_PROTOCOL_VERSION,
        )
        return cases, labels
    return None


def build_dataset(
    product_key: str,
    *,
    role: str,
    samples: int,
    paths_per_replication: int,
    extended_fraction: float,
    config: Phase2Config,
    dataset_seed: int,
    label_seed: int,
    output_root: Path | None = None,
    regime_weights: Mapping[str, float] | None = None,
) -> Phase2Dataset:
    weights = _validated_regime_weights(regime_weights)
    metadata = _dataset_metadata(
        product_key,
        role=role,
        samples=samples,
        paths_per_replication=paths_per_replication,
        extended_fraction=extended_fraction,
        config=config,
        dataset_seed=dataset_seed,
        label_seed=label_seed,
        regime_weights=weights,
    )
    cached = (
        _load_cached_labels(
            product_key,
            role=role,
            output_root=output_root,
            metadata=metadata,
        )
        if output_root is not None
        else None
    )
    if cached is not None:
        cases, labels = cached
        return _assemble_dataset(
            product_key,
            role=role,
            cases=cases,
            labels=labels,
            metadata=metadata,
        )

    started = time.perf_counter()
    LOGGER.info(
        "Generating %s %s labels (%s samples, %.0f%% extended, %sx%s paths)",
        product_key,
        role,
        samples,
        extended_fraction * 100.0,
        config.label_replications,
        paths_per_replication,
    )
    random = np.random.default_rng(dataset_seed)
    regimes = _allocate_regimes(
        samples,
        extended_fraction=extended_fraction,
        random=random,
        regime_weights=weights,
    )
    cases = [
        sample_case(
            product_key,
            random,
            case_index=index,
            market_regime=regime,
            barrier_focus_probability=config.barrier_focus_probability,
        )
        for index, regime in enumerate(regimes)
    ]
    labels: list[ReplicatedPriceLabel] = []
    progress_interval = max(1, min(100, samples // 10))
    for index, case in enumerate(cases):
        labels.append(
            replicated_price_label(
                market=case.market,
                contract=case.contract,
                paths_per_replication=paths_per_replication,
                label_replications=config.label_replications,
                production_steps=config.production_steps,
                confidence_level=config.confidence_level,
                label_seed=label_seed,
                sample_index=index,
            )
        )
        completed = index + 1
        if completed % progress_interval == 0 or completed == samples:
            LOGGER.info(
                "Generated %s/%s %s %s labels in %.1fs",
                completed,
                samples,
                product_key,
                role,
                time.perf_counter() - started,
            )
    return _assemble_dataset(
        product_key,
        role=role,
        cases=cases,
        labels=labels,
        metadata=metadata,
    )


def save_dataset(dataset: Phase2Dataset, output_root: Path) -> dict[str, Any]:
    directory = output_root / dataset.product_key / "datasets"
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset.role}-{dataset.dataset_id.removeprefix('sha256:')}"
    data_path = directory / f"{stem}.npz"
    manifest_path = directory / f"{stem}.json"
    np.savez_compressed(
        data_path,
        flat_features=dataset.flat_features,
        curve_features=dataset.curve_features,
        labels=dataset.labels,
        label_standard_errors=dataset.label_standard_errors,
        confidence_interval_low=dataset.confidence_interval_low,
        confidence_interval_high=dataset.confidence_interval_high,
        effective_steps=dataset.effective_steps,
        market_regimes=np.asarray(dataset.market_regimes),
        incumbent_market_domain=dataset.incumbent_market_domain,
        market_payloads=np.asarray(dataset.market_payloads),
        contract_payloads=np.asarray(dataset.contract_payloads),
        replication_means=dataset.replication_means,
    )
    half_widths = (
        dataset.confidence_interval_high - dataset.confidence_interval_low
    ) / 2.0
    regime_counts = {
        regime: dataset.market_regimes.count(regime)
        for regime in ("core", *EXTENDED_REGIME_WEIGHTS)
    }
    manifest = {
        **dict(dataset.metadata),
        "dataset_id": dataset.dataset_id,
        "data_file": data_path.name,
        "data_file_sha256": (
            f"sha256:{hashlib.sha256(data_path.read_bytes()).hexdigest()}"
        ),
        "market_regime_counts": regime_counts,
        "incumbent_market_domain_fraction": float(
            np.mean(dataset.incumbent_market_domain)
        ),
        "label_standard_error": {
            "mean": float(np.mean(dataset.label_standard_errors)),
            "median": float(np.median(dataset.label_standard_errors)),
            "p95": float(np.quantile(dataset.label_standard_errors, 0.95)),
        },
        "confidence_half_width": {
            "mean": float(np.mean(half_widths)),
            "p95": float(np.quantile(half_widths, 0.95)),
        },
        "effective_steps": {
            "minimum": int(np.min(dataset.effective_steps)),
            "maximum": int(np.max(dataset.effective_steps)),
        },
    }
    write_json_atomic(manifest_path, manifest)
    return {
        "dataset_id": dataset.dataset_id,
        "data_path": str(data_path),
        "manifest_path": str(manifest_path),
        "summary": manifest,
    }


def balanced_l1_parameters(config: Phase2Config) -> dict[str, Any]:
    return {
        "objective": "regression_l1",
        "learning_rate": 0.025,
        "num_leaves": 31,
        "min_child_samples": 15,
        "reg_lambda": 0.01,
        "n_estimators": config.trees,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "n_jobs": -1,
        "random_state": config.seed,
        "verbosity": -1,
    }


def _metrics(
    dataset: Phase2Dataset,
    predictions: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    selected = (
        np.ones(len(dataset.labels), dtype=np.bool_)
        if mask is None
        else np.asarray(mask, dtype=np.bool_)
    )
    if selected.shape != dataset.labels.shape or not np.any(selected):
        raise ExpandedSurrogatePhase2Error("metric slice is empty or invalid")
    predicted = np.asarray(predictions, dtype=np.float64)
    if predicted.shape != dataset.labels.shape or not np.all(np.isfinite(predicted)):
        raise ExpandedSurrogatePhase2Error("model predictions are invalid")
    labels = dataset.labels[selected]
    chosen_predictions = predicted[selected]
    residuals = chosen_predictions - labels
    absolute = np.abs(residuals)
    half_width = (
        dataset.confidence_interval_high[selected]
        - dataset.confidence_interval_low[selected]
    ) / 2.0
    return {
        "samples": int(np.sum(selected)),
        "mae": float(mean_absolute_error(labels, chosen_predictions)),
        "p95_absolute_error": float(np.quantile(absolute, 0.95)),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "bias": float(np.mean(residuals)),
        "r2": (
            float(r2_score(labels, chosen_predictions)) if len(labels) >= 2 else None
        ),
        "within_label_confidence_interval_fraction": float(
            np.mean(absolute <= half_width)
        ),
        "mean_label_standard_error": float(
            np.mean(dataset.label_standard_errors[selected])
        ),
        "p95_label_confidence_half_width": float(np.quantile(half_width, 0.95)),
    }


def sliced_metrics(
    dataset: Phase2Dataset,
    predictions: np.ndarray,
) -> dict[str, Any]:
    regimes = np.asarray(dataset.market_regimes)
    extended = regimes != "core"
    result = {"overall": _metrics(dataset, predictions), "by_regime": {}}
    for name, mask in (
        ("core", ~extended),
        ("extended", extended),
        ("incumbent_market_domain", dataset.incumbent_market_domain),
        ("expanded_only", ~dataset.incumbent_market_domain),
    ):
        if np.any(mask):
            result[name] = _metrics(dataset, predictions, mask)
    for regime in ("core", *EXTENDED_REGIME_WEIGHTS):
        mask = regimes == regime
        if np.any(mask):
            result["by_regime"][regime] = _metrics(dataset, predictions, mask)
    return result


def _latency_ms(model: LGBMRegressor, features: np.ndarray) -> float:
    observations = []
    for row in features[: min(100, len(features))]:
        started = time.perf_counter()
        model.booster_.predict(row.reshape(1, -1))
        observations.append((time.perf_counter() - started) * 1_000.0)
    return float(np.median(observations))


def _incumbent_model(product_key: str) -> tuple[Any | None, str | None]:
    latest = (
        REPO_ROOT
        / "final"
        / "research_candidates"
        / product_key
        / "latest_experiment.json"
    )
    if not latest.exists():
        return None, None
    payload = json.loads(latest.read_text(encoding="utf-8"))
    package = REPO_ROOT / str(payload["package_path"])
    model_path = package / "model.joblib"
    if not model_path.exists():
        return None, None
    return joblib.load(model_path), str(payload.get("experiment_id"))


def _predict(model: Any, features: np.ndarray) -> np.ndarray:
    booster = getattr(model, "booster_", None)
    if booster is not None:
        return np.asarray(booster.predict(features), dtype=np.float64)
    return np.asarray(model.predict(features), dtype=np.float64)


def _candidate_id(
    product_key: str,
    *,
    datasets: Sequence[Phase2Dataset],
    learner_parameters: Mapping[str, Any],
) -> str:
    payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "feature_protocol_version": FEATURE_PROTOCOL_VERSION,
        "label_protocol_version": LABEL_PROTOCOL_VERSION,
        "domain_protocol_version": DOMAIN_PROTOCOL_VERSION,
        "product_key": product_key,
        "dataset_ids": {dataset.role: dataset.dataset_id for dataset in datasets},
        "flat_feature_order": list(flat_feature_order_for(product_key)),
        "curve_feature_order": list(curve_feature_order_for(product_key)),
        "learner_parameters": dict(learner_parameters),
    }
    return f"sha256:{hashlib.sha256(_canonical_bytes(payload)).hexdigest()}"


def _comparison_delta(
    comparisons: Mapping[str, Any],
    *,
    left: str,
    right: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for role in ("validation", "evaluation", "audit"):
        if role not in comparisons[left] or role not in comparisons[right]:
            continue
        result[role] = {}
        for slice_name in ("overall", "core", "extended", "expanded_only"):
            if (
                slice_name not in comparisons[left][role]
                or slice_name not in comparisons[right][role]
            ):
                continue
            left_metrics = comparisons[left][role][slice_name]
            right_metrics = comparisons[right][role][slice_name]
            result[role][slice_name] = {
                metric: float(left_metrics[metric] - right_metrics[metric])
                for metric in ("mae", "p95_absolute_error", "rmse")
            }
    return result


def _validation_selection(comparisons: Mapping[str, Any]) -> dict[str, Any]:
    # Recorded from the inputs actually present, not asserted as a literal.
    audit_metrics_present = any("audit" in item for item in comparisons.values())
    flat = comparisons["phase2_flat_control"]["validation"]
    curve = comparisons["phase2_curve_aware"]["validation"]
    checks = {}
    for slice_name in ("overall", "core", "extended", "expanded_only"):
        checks[slice_name] = {}
        for metric in ("mae", "p95_absolute_error"):
            delta = float(curve[slice_name][metric] - flat[slice_name][metric])
            checks[slice_name][metric] = {
                "curve_minus_flat": delta,
                "passed": delta <= 0.0,
            }
    passed = all(
        check["passed"]
        for slice_checks in checks.values()
        for check in slice_checks.values()
    )
    return {
        "rule": (
            "curve-aware validation MAE and P95 must not exceed the flat "
            "control on overall, core, extended, or expanded-only slices"
        ),
        "checks": checks,
        "passed": passed,
        "selected_candidate": (
            "phase2_curve_aware" if passed else "phase2_flat_control"
        ),
        "audit_used_for_selection": audit_metrics_present,
    }


def _run_product(
    product_key: str,
    *,
    config: Phase2Config,
    output_root: Path,
    product_offset: int,
    audit_ledger_path: Path,
) -> dict[str, Any]:
    LOGGER.info("Starting Phase 2 experiment for %s", product_key)
    development = build_dataset(
        product_key,
        role="development",
        samples=config.development_samples,
        paths_per_replication=config.paths_per_replication,
        extended_fraction=config.development_extended_fraction,
        config=config,
        dataset_seed=config.seed + product_offset + 101,
        label_seed=config.seed + product_offset + 10_001,
        output_root=output_root,
    )
    stored_datasets = {development.role: save_dataset(development, output_root)}
    validation = build_dataset(
        product_key,
        role="validation",
        samples=config.validation_samples,
        paths_per_replication=config.paths_per_replication,
        extended_fraction=config.validation_extended_fraction,
        config=config,
        dataset_seed=config.seed + product_offset + 20_001,
        label_seed=config.seed + product_offset + 30_001,
        output_root=output_root,
    )
    stored_datasets[validation.role] = save_dataset(validation, output_root)
    evaluation = build_dataset(
        product_key,
        role="evaluation",
        samples=config.evaluation_samples,
        paths_per_replication=config.evaluation_paths_per_replication,
        extended_fraction=config.evaluation_extended_fraction,
        config=config,
        dataset_seed=config.seed + product_offset + 50_001,
        label_seed=config.seed + product_offset + 60_001,
        output_root=output_root,
    )
    stored_datasets[evaluation.role] = save_dataset(evaluation, output_root)
    audit = build_dataset(
        product_key,
        role="audit",
        samples=config.audit_samples,
        paths_per_replication=config.audit_paths_per_replication,
        extended_fraction=config.audit_extended_fraction,
        config=config,
        dataset_seed=config.seed + product_offset + 80_001,
        label_seed=config.seed + product_offset + 90_001,
        output_root=output_root,
    )
    stored_datasets[audit.role] = save_dataset(audit, output_root)

    parameters = balanced_l1_parameters(config)
    LOGGER.info("Training fixed flat and curve-aware ablation for %s", product_key)
    flat_control = LGBMRegressor(**parameters)
    flat_control.fit(development.flat_features, development.labels)
    curve_aware = LGBMRegressor(**parameters)
    curve_aware.fit(development.curve_features, development.labels)
    candidate_id = _candidate_id(
        product_key,
        datasets=(development, validation),
        learner_parameters=parameters,
    )
    models_dir = (
        output_root / product_key / "models" / candidate_id.removeprefix("sha256:")[:16]
    )
    flat_path = models_dir / "balanced_l1_flat_control.joblib"
    curve_path = models_dir / "balanced_l1_curve_aware.joblib"
    dump_joblib_atomic(flat_path, flat_control)
    dump_joblib_atomic(curve_path, curve_aware)

    comparisons: dict[str, Any] = {}
    incumbent, incumbent_id = (
        _incumbent_model(product_key) if config.compare_incumbent else (None, None)
    )
    if incumbent is not None:
        comparisons["incumbent_v2_extrapolation"] = {
            "experiment_id": incumbent_id,
            "note": (
                "Predictions outside the incumbent domain are research "
                "extrapolations and would fail closed in shadow runtime."
            ),
            "validation": sliced_metrics(
                validation,
                _predict(incumbent, validation.flat_features),
            ),
        }
    for name, model, feature_name in (
        ("phase2_flat_control", flat_control, "flat_features"),
        ("phase2_curve_aware", curve_aware, "curve_features"),
    ):
        validation_features = getattr(validation, feature_name)
        comparisons[name] = {
            "validation": sliced_metrics(
                validation,
                _predict(model, validation_features),
            ),
        }
    selection = _validation_selection(comparisons)

    # Comparisons between candidates and against the incumbent use the
    # held-out evaluation set. Only the validation-selected candidate ever
    # sees the sealed audit, and the ledger refuses any other candidate.
    if incumbent is not None:
        comparisons["incumbent_v2_extrapolation"]["evaluation"] = sliced_metrics(
            evaluation,
            _predict(incumbent, evaluation.flat_features),
        )
    models = {
        "phase2_flat_control": (flat_control, "flat_features"),
        "phase2_curve_aware": (curve_aware, "curve_features"),
    }
    for name, (model, feature_name) in models.items():
        evaluation_features = getattr(evaluation, feature_name)
        comparisons[name].update(
            {
                "evaluation": sliced_metrics(
                    evaluation,
                    _predict(model, evaluation_features),
                ),
                "median_single_row_latency_ms": _latency_ms(
                    model,
                    evaluation_features,
                ),
            }
        )

    selected_name = selection["selected_candidate"]
    selected_model, selected_features = models[selected_name]
    opening = open_sealed_audit(
        audit_dataset_id=audit.dataset_id,
        candidate_id=f"{candidate_id}#{selected_name}",
        purpose=f"{EXPERIMENT_VERSION}:{product_key}",
        ledger_path=audit_ledger_path,
    )
    audit_predictions = _predict(selected_model, getattr(audit, selected_features))
    comparisons[selected_name]["audit"] = sliced_metrics(audit, audit_predictions)
    audit_intervals = absolute_error_intervals(
        np.abs(audit_predictions - audit.labels),
        seed=config.seed,
    )
    comparison_deltas = {
        "curve_aware_minus_flat_control": _comparison_delta(
            comparisons,
            left="phase2_curve_aware",
            right="phase2_flat_control",
        )
    }
    if "incumbent_v2_extrapolation" in comparisons:
        comparison_deltas["curve_aware_minus_incumbent"] = _comparison_delta(
            comparisons,
            left="phase2_curve_aware",
            right="incumbent_v2_extrapolation",
        )
    return {
        "product_key": product_key,
        "candidate_id": candidate_id,
        "contract_version": (
            PHOENIX_SINGLE_V3_CONTRACT_VERSION
            if product_key == "phoenix_v3"
            else BARRIER_REVERSE_CONVERTIBLE_V1
        ),
        "flat_feature_order": list(flat_feature_order_for(product_key)),
        "curve_feature_order": list(curve_feature_order_for(product_key)),
        "datasets": stored_datasets,
        "learner": {
            "class": "lightgbm.LGBMRegressor",
            "library_version": lightgbm.__version__,
            "parameters": parameters,
            "pre_registered_candidate": "phase2_curve_aware",
            "algorithm_changed_from_phase1": False,
            "label_weighting": "none",
            "flat_control_model_path": str(flat_path),
            "curve_aware_model_path": str(curve_path),
        },
        "comparisons": comparisons,
        "comparison_deltas": comparison_deltas,
        "validation_selection": selection,
        "sealed_audit": {
            "dataset_id": audit.dataset_id,
            "opened_after_validation_selection": not selection[
                "audit_used_for_selection"
            ],
            "opened_for_candidates": [
                name for name, item in comparisons.items() if "audit" in item
            ],
            "selected_candidate": selected_name,
            "metrics": comparisons[selected_name]["audit"],
            "confidence_intervals": audit_intervals,
            "ledger": opening.to_dict(),
            "promotion_decision": "not_performed",
        },
        "runtime_approved": False,
        "runtime_artifact_created": False,
        "status": "research_only",
    }


def run_phase2_experiment(
    *,
    config: Phase2Config | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    audit_ledger_path: Path = DEFAULT_AUDIT_LEDGER,
) -> dict[str, Any]:
    active = config or Phase2Config()
    started = time.perf_counter()
    products = [
        _run_product(
            product_key,
            config=active,
            output_root=Path(output_root),
            product_offset=index * 1_000_003,
            audit_ledger_path=Path(audit_ledger_path),
        )
        for index, product_key in enumerate(PRODUCT_KEYS)
    ]
    report = {
        "experiment_version": EXPERIMENT_VERSION,
        "feature_protocol_version": FEATURE_PROTOCOL_VERSION,
        "label_protocol_version": LABEL_PROTOCOL_VERSION,
        "domain_protocol_version": DOMAIN_PROTOCOL_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": time.perf_counter() - started,
        "configuration": {
            **active.__dict__,
            "curve_time_fractions": list(CURVE_TIME_FRACTIONS),
            "sampling_method": "independently_scrambled_sobol",
            "expanded_market_domain": {
                name: list(bounds) for name, bounds in EXPANDED_MARKET_DOMAIN.items()
            },
            "extended_regime_weights": EXTENDED_REGIME_WEIGHTS,
        },
        "products": products,
        "runtime_policy_changed": False,
        "runtime_artifact_created": False,
        "status": "research_only",
    }
    identity_payload = {
        "experiment_version": report["experiment_version"],
        "feature_protocol_version": report["feature_protocol_version"],
        "label_protocol_version": report["label_protocol_version"],
        "domain_protocol_version": report["domain_protocol_version"],
        "configuration": report["configuration"],
        "products": [
            {
                "product_key": product["product_key"],
                "candidate_id": product["candidate_id"],
                "contract_version": product["contract_version"],
                "dataset_ids": {
                    role: stored["dataset_id"]
                    for role, stored in product["datasets"].items()
                },
                "learner": {
                    key: value
                    for key, value in product["learner"].items()
                    if key
                    not in {
                        "flat_control_model_path",
                        "curve_aware_model_path",
                    }
                },
                "comparisons": {
                    name: {
                        key: value
                        for key, value in comparison.items()
                        if key != "median_single_row_latency_ms"
                    }
                    for name, comparison in product["comparisons"].items()
                },
                "comparison_deltas": product["comparison_deltas"],
                "validation_selection": product["validation_selection"],
                # Ledger timestamps vary between identical reruns.
                "sealed_audit": {
                    key: value
                    for key, value in product["sealed_audit"].items()
                    if key != "ledger"
                },
            }
            for product in products
        ],
        "runtime_policy_changed": report["runtime_policy_changed"],
        "runtime_artifact_created": report["runtime_artifact_created"],
        "status": report["status"],
    }
    identity = hashlib.sha256(_canonical_bytes(identity_payload)).hexdigest()
    report["experiment_id"] = f"sha256:{identity}"
    reports_root = Path(output_root) / "reports"
    write_json_atomic(reports_root / f"{identity}.json", report)
    write_json_atomic(Path(output_root) / "phase2_report.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-samples", type=int, default=4_000)
    parser.add_argument("--validation-samples", type=int, default=600)
    parser.add_argument("--evaluation-samples", type=int, default=400)
    parser.add_argument("--audit-samples", type=int, default=400)
    parser.add_argument("--paths-per-replication", type=int, default=128)
    parser.add_argument(
        "--evaluation-paths-per-replication",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--audit-paths-per-replication",
        type=int,
        default=512,
    )
    parser.add_argument("--label-replications", type=int, default=8)
    parser.add_argument("--trees", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20_260_726)
    parser.add_argument(
        "--development-extended-fraction",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--validation-extended-fraction",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--evaluation-extended-fraction",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--audit-extended-fraction",
        type=float,
        default=0.50,
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--audit-ledger", type=Path, default=DEFAULT_AUDIT_LEDGER)
    parser.add_argument(
        "--skip-incumbent",
        action="store_true",
        help="Do not compare against the local v2 joblib incumbent.",
    )
    arguments = parser.parse_args(argv)
    result = run_phase2_experiment(
        config=Phase2Config(
            development_samples=arguments.development_samples,
            validation_samples=arguments.validation_samples,
            evaluation_samples=arguments.evaluation_samples,
            audit_samples=arguments.audit_samples,
            paths_per_replication=arguments.paths_per_replication,
            evaluation_paths_per_replication=(
                arguments.evaluation_paths_per_replication
            ),
            audit_paths_per_replication=(arguments.audit_paths_per_replication),
            label_replications=arguments.label_replications,
            development_extended_fraction=(arguments.development_extended_fraction),
            validation_extended_fraction=(arguments.validation_extended_fraction),
            evaluation_extended_fraction=(arguments.evaluation_extended_fraction),
            audit_extended_fraction=arguments.audit_extended_fraction,
            seed=arguments.seed,
            trees=arguments.trees,
            compare_incumbent=not arguments.skip_incumbent,
        ),
        output_root=arguments.output_root,
        audit_ledger_path=arguments.audit_ledger,
    )
    print(
        json.dumps(
            {
                "experiment_id": result["experiment_id"],
                "status": result["status"],
                "duration_seconds": result["duration_seconds"],
                "report_path": str(arguments.output_root / "phase2_report.json"),
                "products": {
                    item["product_key"]: {
                        "selected_candidate": item["validation_selection"][
                            "selected_candidate"
                        ],
                        "audit": item["sealed_audit"]["metrics"]["overall"],
                    }
                    for item in result["products"]
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
