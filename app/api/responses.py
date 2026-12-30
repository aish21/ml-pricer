"""Response shapes for the routes the web app reads.

Every model keeps ``extra="allow"``: the schema names the fields the UI relies
on, while anything else the services return still reaches the client.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class _Response(BaseModel):
    model_config = ConfigDict(extra="allow")


class SegmentEcho(_Response):
    end_time_years: float
    risk_free_rate: float
    dividend_yield: float
    volatility: float


class MarketEcho(_Response):
    schema_version: Literal["equity-market-term-structure-v1"]
    symbol: str
    underlier_type: Literal["equity", "etf", "index"]
    currency: str
    valuation_time: str
    market_data_time: str
    spot: float
    segments: list[SegmentEcho]
    calendar: str
    day_count: str
    source: str
    term_structure_id: str
    age_seconds: float
    max_time_years: float


class ContractEcho(_Response):
    contract_version: Literal["phoenix-single-v3"]
    reference_level: float
    maturity_years: float
    observation_times_years: list[float]
    autocall_barrier_fracs: list[float]
    coupon_barrier_frac: float
    coupon_rate: float
    knock_in_frac: float
    prior_knock_in_breached: bool
    memory_coupon: bool
    unpaid_coupon_count: int
    contract_id: str


class AccuracyResult(_Response):
    target_half_width: float
    achieved_half_width: float
    target_met: bool
    stopped_by: Literal["target", "deadline", "path_cap"]
    n_paths: int
    batches: int
    deadline_ms: int
    queued_ms: int
    elapsed_ms: int
    engine_version: str


class PriceResult(_Response):
    pricing_method: Literal["monte_carlo_reference", "monte_carlo_adaptive"]
    price: float
    standard_error: float
    confidence_interval: tuple[float, float]
    n_paths: int
    seed: int
    latency_ms: int
    accuracy: AccuracyResult | None = None
    contract: ContractEcho
    market_term_structure: MarketEcho


class PriceEnvelope(_Response):
    status: Literal["success"]
    result: PriceResult


class Estimate(_Response):
    price: float
    standard_error: float
    confidence_interval_low: float
    confidence_interval_high: float


class ConvergencePoint(Estimate):
    n_paths: int


class CashflowComponent(_Response):
    component: Literal[
        "coupon_pv",
        "autocall_principal_pv",
        "maturity_protected_pv",
        "maturity_downside_pv",
    ]
    expected_pv: float
    standard_error: float


class Cashflows(_Response):
    components: list[CashflowComponent]
    autocall_probability: float
    downside_probability: float
    expected_coupon_count: float


class SurfaceCell(_Response):
    spot_shock_pct: float
    volatility_shock_abs: float
    price: float
    price_change: float
    standard_error: float


class Surface(_Response):
    spot_shocks_pct: list[float]
    volatility_shocks_abs: list[float]
    cells: list[SurfaceCell]


class Diagnostics(_Response):
    diagnostic_id: str
    base: Estimate
    convergence: list[ConvergencePoint]
    cashflows: Cashflows
    surface: Surface


class DiagnosticsEnvelope(_Response):
    status: Literal["success"]
    diagnostics: Diagnostics


class BaseValuation(_Response):
    price: float


class Sensitivity(_Response):
    value: float
    standard_error: float
    statistically_resolved_95pct: bool
    units: str


class RiskResult(_Response):
    risk_id: str
    base_valuation: BaseValuation
    sensitivities: dict[
        Literal["delta", "gamma", "vega", "rho", "dividend_rho"], Sensitivity
    ]


class RiskEnvelope(_Response):
    status: Literal["success"]
    result: RiskResult


class ResearchMarketEnvelope(_Response):
    status: Literal["success"]
    market_term_structure: MarketEcho
    market_calibration: dict


class MlUse(_Response):
    used: bool
    # How many paths the plain engine would need for the error this price reached.
    plain_paths: int | None
    unavailable_reason: str | None


class WorstOfResult(_Response):
    pricing_method: Literal["monte_carlo_ml_hedge", "monte_carlo_adaptive"]
    price: float
    standard_error: float
    confidence_interval: tuple[float, float]
    n_paths: int
    seed: int
    latency_ms: int
    ml: MlUse
    accuracy: AccuracyResult


class WorstOfEnvelope(_Response):
    status: Literal["success"]
    result: WorstOfResult


class BasketStock(_Response):
    symbol: str
    volatility: float
    dividend_yield: float


class BasketMarket(_Response):
    stocks: list[BasketStock]
    correlation: float
    risk_free_rate: float
    as_of: str


class BasketMarketEnvelope(_Response):
    status: Literal["success"]
    market: BasketMarket
