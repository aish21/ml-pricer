"""Shared production-parity labels for expanded-product ML experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

from src.final.barrier_reverse_convertible import (
    BarrierReverseConvertiblePayoff,
    BarrierReverseConvertibleV1Contract,
)
from src.final.data_generator import (
    build_simulation_time_grid,
    simulate_piecewise_gbm_paths,
)
from src.final.market import EquityMarketTermStructure
from src.final.payoffs import PhoenixPayoff
from src.final.phoenix_contract import PhoenixSingleV3Contract
from src.final.surrogate_data import standard_normal_shocks


ExpandedContract = PhoenixSingleV3Contract | BarrierReverseConvertibleV1Contract


@dataclass(frozen=True)
class ReplicatedPriceLabel:
    price: float
    standard_error: float
    confidence_half_width: float
    effective_steps: int
    replication_means: tuple[float, ...]


def contract_event_times(contract: ExpandedContract) -> tuple[float, ...]:
    if isinstance(contract, PhoenixSingleV3Contract):
        return contract.observation_times_years
    if isinstance(contract, BarrierReverseConvertibleV1Contract):
        return contract.coupon_times_years
    raise TypeError("unsupported expanded-product contract")


def discounted_path_payoffs(
    *,
    market: EquityMarketTermStructure,
    contract: ExpandedContract,
    time_grid: np.ndarray,
    shocks: np.ndarray,
) -> np.ndarray:
    paths = simulate_piecewise_gbm_paths(
        market=market,
        T=contract.maturity_years,
        n_steps=len(time_grid) - 1,
        n_paths=len(shocks),
        seed=None,
        standard_normal_shocks=shocks,
        time_grid_years=time_grid,
    )
    equivalent = market.equivalent_flat_parameters(contract.maturity_years)
    params = contract.to_payoff_params(
        risk_free_rate=equivalent["risk_free_rate"],
        volatility=equivalent["volatility"],
    )
    if isinstance(contract, PhoenixSingleV3Contract):
        return PhoenixPayoff().compute_payoff_with_explicit_schedule_and_discount_curve(
            paths=paths,
            params=params,
            path_times_years=time_grid,
            observation_times_years=contract.observation_times_years,
            prior_knock_in_breached=contract.prior_knock_in_breached,
            discount_factor=market.discount_factor,
            autocall_barrier_fracs=contract.autocall_barrier_fracs,
            memory_coupon=contract.memory_coupon,
            unpaid_coupon_count=contract.unpaid_coupon_count,
        )
    ledger = BarrierReverseConvertiblePayoff().compute_event_ledger(
        paths=paths,
        params=params,
        path_times_years=time_grid,
        coupon_times_years=contract.coupon_times_years,
        prior_knock_in_breached=contract.prior_knock_in_breached,
        discount_factor=market.discount_factor,
    )
    return (
        ledger["coupon_pv"]
        + ledger["protected_principal_pv"]
        + ledger["downside_redemption_pv"]
    )


def replicated_price_label(
    *,
    market: EquityMarketTermStructure,
    contract: ExpandedContract,
    paths_per_replication: int,
    label_replications: int,
    production_steps: int,
    confidence_level: float,
    label_seed: int,
    sample_index: int,
) -> ReplicatedPriceLabel:
    """Price one case with independently scrambled Sobol replications."""
    time_grid = build_simulation_time_grid(
        contract.maturity_years,
        production_steps,
        contract_event_times(contract),
    )
    effective_steps = len(time_grid) - 1
    replication_means = []
    for replication in range(label_replications):
        seed_sequence = np.random.SeedSequence([label_seed, sample_index, replication])
        seed = int(seed_sequence.generate_state(1, dtype=np.uint32)[0])
        shocks = standard_normal_shocks(
            method="sobol",
            n_paths=paths_per_replication,
            n_steps=effective_steps,
            seed=seed,
        )
        payoffs = discounted_path_payoffs(
            market=market,
            contract=contract,
            time_grid=time_grid,
            shocks=shocks,
        )
        replication_means.append(float(np.mean(payoffs)))
    values = np.asarray(replication_means, dtype=np.float64)
    standard_error = float(np.std(values, ddof=1) / math.sqrt(len(values)))
    multiplier = float(
        student_t.ppf(0.5 + confidence_level / 2.0, df=label_replications - 1)
    )
    return ReplicatedPriceLabel(
        price=float(np.mean(values)),
        standard_error=standard_error,
        confidence_half_width=multiplier * standard_error,
        effective_steps=effective_steps,
        replication_means=tuple(float(value) for value in values),
    )
