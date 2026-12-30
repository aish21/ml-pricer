"""Pricing the worst-of note, and live inputs for its basket."""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from app.services.market_data_common import LiveMarketDataError
from app.services.research_market_data import (
    ResearchMarketInvalidResponseError,
    ResearchMarketUnsupportedError,
    get_research_market_data_service,
)
from src.final.worst_of.engine import price_worst_of
from src.final.worst_of.network import (
    HedgeNetwork,
    HedgeNetworkError,
    load_hedge_network,
)
from src.final.worst_of.note import WorstOfNote

logger = logging.getLogger(__name__)

# Of about 250 trading days. Fewer shared days make the correlation a guess.
MIN_SHARED_RETURNS = 200
# Each stock takes several provider calls, nearly all of it waiting.
MARKET_THREADS = 4
# A build holds a compute slot while it waits for providers, so only one runs at a time.
_market_build = threading.Lock()


@lru_cache(maxsize=1)
def hedge_network() -> HedgeNetwork | None:
    """The network, read once. Without it, notes are priced the plain way."""
    try:
        return load_hedge_network()
    except HedgeNetworkError:
        logger.exception("worst-of notes will be priced without ML")
        return None


def price_worst_of_to_accuracy(
    note: WorstOfNote,
    *,
    use_ml: bool,
    half_width: float,
    deadline_ms: int,
    seed: int,
    queued_ms: float,
    remaining_ms: float,
    cancelled: Callable[[], bool],
) -> dict[str, Any]:
    """Price until the 95% half-width or the deadline. ``remaining_ms`` is what
    queueing left of ``deadline_ms``."""
    network = hedge_network() if use_ml else None
    estimate = price_worst_of(
        note,
        seed=seed,
        half_width=half_width,
        deadline_ms=remaining_ms,
        network=network,
        cancelled=cancelled,
    )
    elapsed_ms = int(round(estimate["elapsed_ms"]))
    return {
        "pricing_method": "monte_carlo_ml_hedge" if network else "monte_carlo_adaptive",
        "price": estimate["price"],
        "standard_error": estimate["standard_error"],
        "confidence_interval": estimate["confidence_interval"],
        "n_paths": estimate["n_paths"],
        "seed": seed,
        "latency_ms": elapsed_ms,
        "ml": {
            "used": network is not None,
            "plain_paths": estimate["plain_paths"],
            "unavailable_reason": (
                "the hedge network could not be loaded"
                if use_ml and network is None
                else None
            ),
        },
        "accuracy": {
            "target_half_width": estimate["target_half_width"],
            "achieved_half_width": estimate["achieved_half_width"],
            "target_met": estimate["target_met"],
            "stopped_by": estimate["stopped_by"],
            "n_paths": estimate["n_paths"],
            "batches": estimate["batches"],
            "deadline_ms": deadline_ms,
            "queued_ms": int(round(queued_ms)),
            "elapsed_ms": elapsed_ms,
            "engine_version": estimate["engine_version"],
        },
    }


def build_basket_market(
    symbols: Sequence[str], *, providers: Any = None, now: datetime | None = None
) -> dict[str, Any]:
    """One-year volatility, dividend yield and rate, and the basket's correlation.

    The correlation is the average over all pairs, from the past year's daily
    returns. ``providers`` has the four data sources of the research market service.
    """
    if not _market_build.acquire(blocking=False):
        raise LiveMarketDataError(
            "live data for another basket is being fetched; retry shortly"
        )
    try:
        return _build_basket_market(symbols, providers, now)
    finally:
        _market_build.release()


def _build_basket_market(
    symbols: Sequence[str], providers: Any, now: datetime | None
) -> dict[str, Any]:
    providers = providers or get_research_market_data_service()
    now = now or datetime.now(timezone.utc)

    def stock(symbol: str) -> tuple[dict[str, Any], pd.Series]:
        quote = providers.quote_service.get_quote(symbol)[0].quote
        if quote.currency != "USD":
            raise ResearchMarketUnsupportedError(f"{symbol} is not priced in USD")
        dividend = providers.dividend_provider.get_yield(symbol, quote.spot, now)
        (option,) = providers.option_provider.get_points(
            symbol, quote.spot, now, (1.0,)
        )
        inputs = {
            "symbol": symbol,
            "volatility": option.volatility,
            "dividend_yield": dividend.continuous_yield,
        }
        return inputs, providers.dividend_provider.get_closes(symbol, now)

    curve = providers.treasury_provider.get_curve(now)
    with ThreadPoolExecutor(MARKET_THREADS) as pool:
        stocks = list(pool.map(stock, symbols))
    return {
        "stocks": [inputs for inputs, _ in stocks],
        "correlation": _average_correlation([closes for _, closes in stocks]),
        "risk_free_rate": curve.continuous_zero_rate(1.0),
        "as_of": now.isoformat(),
    }


def _average_correlation(closes: Sequence[pd.Series]) -> float:
    prices = pd.concat(closes, axis=1, join="inner").dropna()
    returns = np.diff(np.log(prices.to_numpy()), axis=0)
    if len(returns) < MIN_SHARED_RETURNS:
        raise ResearchMarketInvalidResponseError(
            "the stocks do not share a year of price history"
        )
    pairs = np.corrcoef(returns.T)[np.triu_indices(len(closes), 1)]
    return float(pairs.mean())
