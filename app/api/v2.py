"""The pricing API: one Phoenix contract, priced, explained, shocked and bumped."""

import functools
import logging
from datetime import datetime
from typing import Any, Callable, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.final.market import (
    EQUITY_MARKET_TERM_STRUCTURE_VERSION,
    EquityMarketSegment,
    EquityMarketTermStructure,
    MarketDataValidationError,
)
from src.final.phoenix_contract import (
    PHOENIX_SINGLE_V3_CONTRACT_VERSION,
    PhoenixContractValidationError,
    PhoenixSingleV3Contract,
)
from app.api.responses import (
    DiagnosticsEnvelope,
    PriceEnvelope,
    ResearchMarketEnvelope,
    RiskEnvelope,
)
from app.compute import ComputeTicket, run_compute
from app.services.diagnostics_service import (
    InvalidDiagnosticsInputError,
    get_phoenix_diagnostics,
)
from app.services.expanded_shadow_monitoring import (
    ExpandedShadowMonitoringError,
    get_expanded_shadow_readiness,
    get_expanded_shadow_summary,
    replay_expanded_shadow_observations,
)
from app.services.expanded_shadow_service import get_expanded_shadow_status
from app.services.market_data_common import (
    LiveMarketDataError,
    MarketDataConfigurationError,
    MarketDataInvalidResponseError,
    MarketDataNotFoundError,
    MarketDataRateLimitError,
    MarketDataRequestError,
    MarketDataStaleError,
    MarketDataUpstreamError,
)
from app.services.market_snapshot_store import (
    MarketSnapshotStoreError,
    save_research_market_snapshot,
)
from app.services.pricing_service import (
    InvalidPricingInputError,
    PricingServiceError,
    price_phoenix,
    price_phoenix_to_accuracy,
)
from app.services.research_market_data import get_research_market_data_service
from app.services.risk_service import (
    InvalidRiskInputError,
    RiskAnalyticsError,
    calculate_phoenix_risk,
    run_phoenix_scenario,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2", tags=["api-v2"])

SHADOW_PRODUCT = "phoenix_v3"
Seed = Field(default=42, ge=0, le=4_294_967_295)
DEFAULT_PRICE_PATHS = 2000


class EquityMarketSegmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    end_time_years: float = Field(gt=0.0, le=50.0)
    risk_free_rate: float = Field(ge=-0.25, le=1.0)
    dividend_yield: float = Field(ge=-0.25, le=1.0)
    volatility: float = Field(gt=0.0, le=5.0)

    def to_domain(self) -> EquityMarketSegment:
        return EquityMarketSegment(**self.model_dump())


class EquityMarketTermStructureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["equity-market-term-structure-v1"] = (
        EQUITY_MARKET_TERM_STRUCTURE_VERSION
    )
    symbol: str = Field(min_length=1, max_length=64)
    underlier_type: Literal["equity", "etf", "index"]
    currency: str = Field(min_length=3, max_length=3)
    valuation_time: datetime
    market_data_time: datetime
    spot: float = Field(gt=0.0, le=1_000_000_000.0)
    segments: list[EquityMarketSegmentRequest] = Field(min_length=1, max_length=252)
    calendar: str = Field(min_length=1, max_length=32)
    day_count: str = Field(min_length=1, max_length=16)
    source: str = Field(min_length=1, max_length=128)
    term_structure_id: str | None = Field(
        default=None,
        min_length=71,
        max_length=71,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    age_seconds: float | None = Field(default=None, ge=0.0)
    max_time_years: float | None = Field(default=None, gt=0.0, le=50.0)

    def to_domain(self) -> EquityMarketTermStructure:
        market = EquityMarketTermStructure(
            symbol=self.symbol,
            underlier_type=self.underlier_type,
            currency=self.currency,
            valuation_time=self.valuation_time,
            market_data_time=self.market_data_time,
            spot=self.spot,
            segments=tuple(segment.to_domain() for segment in self.segments),
            calendar=self.calendar,
            day_count=self.day_count,
            source=self.source,
        )
        # A market echoed back from an earlier response must still describe
        # the same inputs; a mismatch means it was edited or corrupted.
        if (
            self.term_structure_id is not None
            and self.term_structure_id != market.term_structure_id
        ):
            raise MarketDataValidationError(
                "term_structure_id does not match the supplied market inputs"
            )
        if (
            self.age_seconds is not None
            and abs(self.age_seconds - market.age_seconds) > 1e-6
        ):
            raise MarketDataValidationError(
                "age_seconds does not match the supplied market timestamps"
            )
        if (
            self.max_time_years is not None
            and abs(self.max_time_years - market.max_time_years) > 1e-12
        ):
            raise MarketDataValidationError(
                "max_time_years does not match the final market segment"
            )
        return market


class PhoenixContractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["phoenix-single-v3"] = PHOENIX_SINGLE_V3_CONTRACT_VERSION
    reference_level: float = Field(gt=0.0, le=1_000_000_000.0)
    maturity_years: float = Field(gt=0.0, le=30.0)
    observation_times_years: list[float] = Field(min_length=1, max_length=252)
    autocall_barrier_fracs: list[float] = Field(min_length=1, max_length=252)
    coupon_barrier_frac: float = Field(gt=0.0, le=3.0)
    coupon_rate: float = Field(ge=0.0, le=1.0)
    knock_in_frac: float = Field(gt=0.0, le=1.0)
    prior_knock_in_breached: bool
    memory_coupon: bool
    unpaid_coupon_count: int = Field(default=0, ge=0, le=252)

    def to_domain(self) -> PhoenixSingleV3Contract:
        payload = self.model_dump()
        payload["observation_times_years"] = tuple(self.observation_times_years)
        payload["autocall_barrier_fracs"] = tuple(self.autocall_barrier_fracs)
        return PhoenixSingleV3Contract(**payload)


class AccuracyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    half_width: float = Field(ge=0.0002, le=0.05)
    deadline_ms: int = Field(default=1000, ge=50, le=2000)


class PhoenixPricingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: EquityMarketTermStructureRequest
    contract: PhoenixContractRequest
    n_paths: int | None = Field(default=None, ge=1, le=20_000)
    accuracy: AccuracyRequest | None = None
    seed: int = Seed

    @model_validator(mode="after")
    def _paths_or_accuracy(self) -> "PhoenixPricingRequest":
        if self.n_paths is not None and self.accuracy is not None:
            raise ValueError("send either n_paths or accuracy, not both")
        return self


class PhoenixDiagnosticsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: EquityMarketTermStructureRequest
    contract: PhoenixContractRequest
    n_paths: int = Field(default=2000, ge=100, le=5_000)
    seed: int = Seed
    convergence_path_counts: list[int] = Field(default_factory=list, max_length=8)
    spot_shocks_pct: list[float] = Field(default_factory=list, max_length=11)
    volatility_shocks_abs: list[float] = Field(default_factory=list, max_length=11)


class EquityMarketSegmentShockRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_index: int = Field(ge=0, le=251)
    rate_bps: float | None = Field(default=None, ge=-10_000.0, le=10_000.0)
    dividend_bps: float | None = Field(default=None, ge=-10_000.0, le=10_000.0)
    volatility_abs: float | None = Field(default=None, ge=-5.0, le=5.0)


class EquityMarketShockRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spot_pct: float | None = Field(default=None, gt=-100.0, le=1_000.0)
    rate_parallel_bps: float | None = Field(default=None, ge=-10_000.0, le=10_000.0)
    dividend_parallel_bps: float | None = Field(default=None, ge=-10_000.0, le=10_000.0)
    volatility_parallel_abs: float | None = Field(default=None, ge=-5.0, le=5.0)
    segment_shocks: list[EquityMarketSegmentShockRequest] = Field(
        default_factory=list, max_length=252
    )


class PhoenixScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: EquityMarketTermStructureRequest
    contract: PhoenixContractRequest
    shock: EquityMarketShockRequest
    n_paths: int = Field(default=2000, ge=1, le=20_000)
    seed: int = Seed


class RiskBumpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spot_relative: float = Field(default=0.01, gt=0.0, le=0.5)
    volatility_absolute: float = Field(default=0.01, gt=0.0, le=1.0)
    rate_bps: float = Field(default=10.0, gt=0.0, le=5_000.0)
    dividend_bps: float = Field(default=10.0, gt=0.0, le=5_000.0)


class PhoenixRiskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: EquityMarketTermStructureRequest
    contract: PhoenixContractRequest
    bumps: RiskBumpRequest = Field(default_factory=RiskBumpRequest)
    n_paths: int = Field(default=2000, ge=1, le=20_000)
    seed: int = Seed


class ResearchEquityMarketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, max_length=64)
    underlier_type: Literal["equity", "etf"]
    currency: Literal["USD"] = "USD"


class ResearchTermStructureBuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: ResearchEquityMarketRequest
    maturity_years: float = Field(gt=0.0, le=30.0)


_CLIENT_ERRORS = (
    InvalidPricingInputError,
    InvalidDiagnosticsInputError,
    InvalidRiskInputError,
    MarketDataValidationError,
    PhoenixContractValidationError,
    MarketDataRequestError,
)
_UPSTREAM_ERRORS = (MarketDataInvalidResponseError, MarketDataUpstreamError)
_UNAVAILABLE_ERRORS = (
    PricingServiceError,
    RiskAnalyticsError,
    MarketDataConfigurationError,
    MarketDataRateLimitError,
    MarketDataStaleError,
    LiveMarketDataError,
)


def _status_code(exc: Exception) -> int | None:
    """One status mapping for every endpoint; None means an unexpected error.

    Order matters: specific subclasses are checked before their base classes.
    """
    if isinstance(exc, MarketDataNotFoundError):
        return 404
    if isinstance(exc, _CLIENT_ERRORS):
        return 422
    if isinstance(exc, _UPSTREAM_ERRORS):
        return 502
    if isinstance(exc, _UNAVAILABLE_ERRORS):
        return 503
    return None


def api_errors(failure_message: str) -> Callable[[Callable[..., Any]], Any]:
    """Map domain errors to responses; log anything else and return a bare 500.

    ``functools.wraps`` keeps the endpoint's signature for validation.
    """

    def decorate(endpoint: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(endpoint)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return await endpoint(*args, **kwargs)
            except Exception as exc:
                status_code = _status_code(exc)
                if status_code is not None:
                    return JSONResponse(
                        {"status": "error", "message": str(exc)},
                        status_code=status_code,
                    )
                logger.exception("request failed")
                return JSONResponse(
                    {"status": "error", "message": failure_message}, status_code=500
                )

        return wrapper

    return decorate


def _unavailable(message: str) -> JSONResponse:
    return JSONResponse({"status": "error", "message": message}, status_code=503)


# exclude_unset keeps reference results from gaining ``accuracy: null``. It is
# route-wide and recursive: a defaulted field added to PriceResult, MarketEcho
# or ContractEcho would vanish from price responses unless the service sets it.
@router.post(
    "/phoenix/price", response_model=PriceEnvelope, response_model_exclude_unset=True
)
@api_errors("pricing failed")
async def price(req: PhoenixPricingRequest, request: Request):
    def work(ticket: ComputeTicket):
        market, contract = req.market.to_domain(), req.contract.to_domain()
        if req.accuracy is not None:
            result = price_phoenix_to_accuracy(
                market,
                contract,
                half_width=req.accuracy.half_width,
                deadline_ms=req.accuracy.deadline_ms,
                seed=req.seed,
                queued_ms=ticket.queued_ms,
                remaining_ms=ticket.remaining_ms,
                cancelled=ticket.cancelled,
            )
        else:
            result = price_phoenix(
                market=market,
                contract=contract,
                n_paths=DEFAULT_PRICE_PATHS if req.n_paths is None else req.n_paths,
                seed=req.seed,
            )
        return {"status": "success", "result": result}

    return await run_compute(
        request,
        work,
        deadline_ms=None if req.accuracy is None else req.accuracy.deadline_ms,
    )


@router.post("/phoenix/diagnostics", response_model=DiagnosticsEnvelope)
@api_errors("diagnostics failed")
async def diagnostics(req: PhoenixDiagnosticsRequest, request: Request):
    def work(ticket: ComputeTicket):
        result = get_phoenix_diagnostics(
            market=req.market.to_domain(),
            contract=req.contract.to_domain(),
            n_paths=req.n_paths,
            seed=req.seed,
            convergence_path_counts=req.convergence_path_counts,
            spot_shocks_pct=req.spot_shocks_pct,
            volatility_shocks_abs=req.volatility_shocks_abs,
        )
        return {"status": "success", "diagnostics": result}

    return await run_compute(request, work)


@router.post("/phoenix/scenario")
@api_errors("scenario calculation failed")
async def scenario(req: PhoenixScenarioRequest, request: Request):
    def work(ticket: ComputeTicket):
        result = run_phoenix_scenario(
            market=req.market.to_domain(),
            contract=req.contract.to_domain(),
            shock=req.shock.model_dump(exclude_none=True),
            n_paths=req.n_paths,
            seed=req.seed,
        )
        return {"status": "success", "result": result}

    return await run_compute(request, work)


@router.post("/phoenix/risk", response_model=RiskEnvelope)
@api_errors("risk calculation failed")
async def risk(req: PhoenixRiskRequest, request: Request):
    def work(ticket: ComputeTicket):
        result = calculate_phoenix_risk(
            market=req.market.to_domain(),
            contract=req.contract.to_domain(),
            bumps=req.bumps.model_dump(),
            n_paths=req.n_paths,
            seed=req.seed,
        )
        return {"status": "success", "result": result}

    return await run_compute(request, work)


@router.post(
    "/market-data/research-term-structure", response_model=ResearchMarketEnvelope
)
@api_errors("research market build failed")
async def build_research_term_structure(
    req: ResearchTermStructureBuildRequest, request: Request
):
    def work(ticket: ComputeTicket):
        built = get_research_market_data_service().build_term_structure(
            symbol=req.market.symbol,
            underlier_type=req.market.underlier_type,
            maturity_years=req.maturity_years,
        )
        try:
            snapshot = save_research_market_snapshot(
                market=built.market.to_dict(), calibration=built.calibration
            )
        except MarketSnapshotStoreError:
            return _unavailable("research market could not be frozen")
        return {
            "status": "success",
            "market_term_structure": built.market.to_dict(),
            "market_calibration": built.calibration,
            "market_snapshot": snapshot,
        }

    return await run_compute(request, work)


@router.get("/phoenix/shadow/status")
def shadow_status():
    return {"status": "success", "runtime": get_expanded_shadow_status()}


@router.get("/phoenix/shadow/metrics")
def shadow_metrics(limit: int = Query(default=5_000, ge=1, le=100_000)):
    try:
        monitoring = get_expanded_shadow_summary(limit=limit)
    except ExpandedShadowMonitoringError:
        return _unavailable("shadow monitoring unavailable")
    return {"status": "success", "monitoring": monitoring}


@router.get("/phoenix/shadow/readiness")
def shadow_readiness(limit: int = Query(default=100_000, ge=1, le=100_000)):
    try:
        readiness = get_expanded_shadow_readiness(limit=limit)
    except ExpandedShadowMonitoringError:
        return _unavailable("shadow readiness unavailable")
    return {"status": "success", "readiness": readiness}


@router.post("/phoenix/shadow/replay")
async def shadow_replay(
    request: Request, limit: int = Query(default=100, ge=1, le=1_000)
):
    def work(ticket: ComputeTicket):
        try:
            replay = replay_expanded_shadow_observations(SHADOW_PRODUCT, limit=limit)
        except ExpandedShadowMonitoringError:
            return _unavailable("shadow replay unavailable")
        return {"status": "success", "replay": replay}

    return await run_compute(request, work)
