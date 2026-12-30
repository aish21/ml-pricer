"""The worst-of endpoints: a note on several stocks, priced with a learned hedge."""

from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, Request
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from app.api.responses import BasketMarketEnvelope, WorstOfEnvelope
from app.api.v2 import AccuracyRequest, Seed, api_errors
from app.compute import ComputeTicket, run_compute
from app.services.worst_of_service import (
    build_basket_market,
    price_worst_of_to_accuracy,
)
from src.final.worst_of.note import MAX_STOCKS, TRAINED_RANGES, WorstOfNote

router = APIRouter(prefix="/api/v2/worst-of", tags=["worst-of"])

Symbol = Annotated[
    str, StringConstraints(min_length=1, max_length=16, pattern=r"^[A-Za-z0-9.\-]+$")
]


def trained(name: str) -> Field:
    """A number the network was audited on; anything outside is refused."""
    low, high = TRAINED_RANGES[name]
    return Field(ge=low, le=high)


def _each_once(symbols: list[str]) -> list[str]:
    if len({symbol.upper() for symbol in symbols}) < len(symbols):
        raise ValueError("each stock may appear only once")
    return symbols


class WorstOfNoteRequest(BaseModel):
    """A new one-year note. Levels are fractions of each stock's starting price."""

    model_config = ConfigDict(extra="forbid")

    observations: Literal[2, 4, 6, 12]
    autocall_barrier_frac: float = trained("autocall_barrier")
    coupon_barrier_frac: float = trained("coupon_barrier")
    coupon_rate: float = trained("coupon_rate")
    knock_in_frac: float = trained("knock_in")
    memory_coupon: bool = True

    @model_validator(mode="after")
    def _levels_in_order(self) -> "WorstOfNoteRequest":
        if self.coupon_barrier_frac > self.autocall_barrier_frac:
            raise ValueError("the coupon barrier must not be above the autocall level")
        if self.knock_in_frac > self.coupon_barrier_frac:
            raise ValueError("the knock-in must not be above the coupon barrier")
        return self


class BasketStockRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: Symbol
    volatility: float = trained("vol")
    dividend_yield: float = trained("dividend")


class WorstOfPricingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: WorstOfNoteRequest
    stocks: list[BasketStockRequest] = Field(min_length=2, max_length=MAX_STOCKS)
    correlation: float = trained("correlation")
    risk_free_rate: float = trained("rate")
    accuracy: AccuracyRequest
    use_ml: bool = True
    seed: int = Seed

    @model_validator(mode="after")
    def _stocks_once(self) -> "WorstOfPricingRequest":
        _each_once([stock.symbol for stock in self.stocks])
        return self

    def to_domain(self) -> WorstOfNote:
        return WorstOfNote(
            observations=self.note.observations,
            autocall_barrier=self.note.autocall_barrier_frac,
            coupon_barrier=self.note.coupon_barrier_frac,
            coupon_rate=self.note.coupon_rate,
            knock_in=self.note.knock_in_frac,
            memory_coupon=self.note.memory_coupon,
            rate=self.risk_free_rate,
            correlation=self.correlation,
            vols=np.array([stock.volatility for stock in self.stocks]),
            dividends=np.array([stock.dividend_yield for stock in self.stocks]),
        )


class BasketMarketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbols: Annotated[
        list[Symbol],
        Field(min_length=2, max_length=MAX_STOCKS),
        AfterValidator(_each_once),
    ]


@router.post("/price", response_model=WorstOfEnvelope)
@api_errors("pricing failed")
async def price(req: WorstOfPricingRequest, request: Request):
    def work(ticket: ComputeTicket):
        result = price_worst_of_to_accuracy(
            req.to_domain(),
            use_ml=req.use_ml,
            half_width=req.accuracy.half_width,
            deadline_ms=req.accuracy.deadline_ms,
            seed=req.seed,
            queued_ms=ticket.queued_ms,
            remaining_ms=ticket.remaining_ms,
            cancelled=ticket.cancelled,
        )
        return {"status": "success", "result": result}

    return await run_compute(request, work, deadline_ms=req.accuracy.deadline_ms)


@router.post("/market", response_model=BasketMarketEnvelope)
@api_errors("market build failed")
async def market(req: BasketMarketRequest, request: Request):
    def work(ticket: ComputeTicket):
        return {"status": "success", "market": build_basket_market(req.symbols)}

    return await run_compute(request, work)
