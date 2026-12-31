"""Real volatilities for M0, step 0. See stages/m0-realistic-markets.md.

Run once with the app's environment, from the repository root. The raw quotes stay
out of git; only what is fitted to them is kept.

    venv/Scripts/python.exe research/ml-monte-carlo/option_quotes.py download --raw <file> --basket <page's saved market>
    venv/Scripts/python.exe research/ml-monte-carlo/option_quotes.py fit --raw <file> --basket <page's saved market> --out <file>
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from app.services.market_data_common import LiveMarketDataError  # noqa: E402
from app.services.research_market_data import YFinanceOptionProvider  # noqa: E402

KNOTS = (1 / 12, 0.25, 0.5, 1.0)  # The app's, in years.
COLUMNS = ["strike", "bid", "ask", "impliedVolatility"]
STRIKES, WIDEST_SPREAD, LEAST_STRIKES = (0.8, 1.2), 0.05, 6
FORWARD_STRIKES, VOLATILITIES = 5, (0.01, 5.0)
ATTEMPTS, PAUSE = 4, 5.0


def market_open(when: datetime) -> bool:
    """Holidays are not known here."""
    local = when.astimezone(ZoneInfo("America/New_York"))
    minutes = local.hour * 60 + local.minute
    return local.weekday() < 5 and 9 * 60 + 30 <= minutes < 16 * 60


def download_stock(symbol: str, now: datetime) -> dict:
    import yfinance

    ticker = yfinance.Ticker(symbol)
    expiries = YFinanceOptionProvider()._parse_expiries(ticker.options, now)
    dates = {min(expiries, key=lambda e: abs(e[1] - knot))[0] for knot in KNOTS}
    chains = {}
    for date in sorted(dates):
        chain = ticker.option_chain(date)
        chains[date] = {
            side: json.loads(getattr(chain, side)[COLUMNS].to_json(orient="records"))
            for side in ("calls", "puts")
        }
    return {"spot": float(ticker.fast_info["last_price"]), "chains": chains}


def download(symbols: list[str]) -> dict:
    now, stocks = datetime.now(timezone.utc), {}
    if not market_open(now):
        raise SystemExit("The US market is closed.")
    for symbol in symbols:
        for attempt in range(1, ATTEMPTS + 1):
            try:
                stocks[symbol] = download_stock(symbol, now)
                break
            except Exception as error:  # The provider raises many kinds.
                print(symbol, attempt, repr(error), flush=True)
                time.sleep(PAUSE * attempt)
        print(symbol, symbol in stocks, flush=True)
    return {"as_of": now.isoformat(), "stocks": stocks}


def implied_volatility(side, value, forward, strike, years) -> float:
    """``side`` is 1 for a call and -1 for a put, ``value`` the price carried to expiry.
    NaN if no volatility gives it."""

    def miss(volatility):
        width = volatility * np.sqrt(years)
        d = np.log(forward / strike) / width + width / 2
        return (
            side * (forward * ndtr(side * d) - strike * ndtr(side * (d - width)))
            - value
        )

    low, high = VOLATILITIES
    return brentq(miss, low, high) if miss(low) < 0 < miss(high) else np.nan


def smile_points(
    chain: dict, spot: float, years: float, rate: float
) -> tuple[float, float] | None:
    """The volatility at 90% and 100% of today's price, from a curve through puts
    below it and calls above. The provider's own volatilities ignore the interest rate
    and the dividend, so they are worked out here from the prices."""
    puts, calls = (
        pd.DataFrame(chain[name], columns=COLUMNS).assign(side=side)
        for name, side in (("puts", -1), ("calls", 1))
    )
    quotes = pd.concat([puts, calls])
    quotes = quotes[(quotes.bid > 0) & (quotes.ask >= quotes.bid)]
    quotes["value"] = np.exp(rate * years) * (quotes.bid + quotes.ask) / 2

    # A call less a put on the same strike is worth the forward less the strike.
    pairs = quotes.pivot(index="strike", columns="side", values="value")
    pairs = pairs.reindex(columns=[-1, 1]).dropna()
    if pairs.empty:
        return None
    nearest = np.argsort(np.abs(pairs.index.to_numpy() - spot))[:FORWARD_STRIKES]
    forward = float(np.median((pairs.index + pairs[1] - pairs[-1]).iloc[nearest]))

    level = quotes.strike / spot
    quotes = quotes[
        level.between(STRIKES[0] - 1e-9, STRIKES[1] + 1e-9)
        & ((quotes.ask - quotes.bid) / spot <= WIDEST_SPREAD)
        & ((quotes.side == 1) == (quotes.strike >= spot))
    ]
    vols = np.array(
        [
            implied_volatility(q.side, q.value, forward, q.strike, years)
            for q in quotes.itertuples()
        ]
    )
    found = np.isfinite(vols)
    k, vols = np.log(quotes.strike.to_numpy(float) / spot)[found], vols[found]
    if len(k) < LEAST_STRIKES or k.min() > np.log(0.9) or k.max() < 0:
        return None
    curve = np.polyfit(k, vols, 2)
    return float(np.polyval(curve, np.log(0.9))), float(curve[-1])


def read_stock(symbol: str, raw: dict, now: datetime, rate: float) -> dict | None:
    """At-the-money volatility at each knot, by the app's own rules but for the last,
    which comes from the smile. None if the quotes are not usable."""

    def frames(date):
        chain = raw["chains"][date]
        return SimpleNamespace(
            **{side: pd.DataFrame(chain[side], columns=COLUMNS) for side in chain}
        )

    ticker = SimpleNamespace(options=tuple(raw["chains"]), option_chain=frames)
    provider = YFinanceOptionProvider(ticker_factory=lambda _: ticker)
    try:
        points = provider.get_points(symbol, raw["spot"], now, KNOTS)
    except LiveMarketDataError as error:
        print(symbol, error)
        return None
    smile = smile_points(
        raw["chains"][points[-1].expiry],
        raw["spot"],
        points[-1].option_time_years,
        rate,
    )
    if smile is None:
        print(symbol, "has no usable one-year smile")
        return None
    return {
        "vols": [*(point.volatility for point in points[:-1]), smile[1]],
        "at_90": smile[0],
    }


def fill_in(found: dict, saved_vols: dict[str, float]) -> dict:
    """A stock without usable quotes keeps the page's volatility and gets the median
    shape of the others."""
    usable = [stock for stock in found.values() if stock]
    shape = np.median(
        [[v / s["vols"][-1] for v in (*s["vols"], s["at_90"])] for s in usable], axis=0
    )
    result = {}
    for symbol, stock in found.items():
        if stock is None:
            *vols, at_90 = (shape * saved_vols[symbol]).tolist()
            stock = {"vols": vols, "at_90": at_90}
        result[symbol] = {**stock, "usable": found[symbol] is not None}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["download", "fit"])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--basket", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    basket = json.loads(args.basket.read_text(encoding="utf-8"))
    saved = {stock["symbol"]: stock for stock in basket["stocks"]}
    if args.mode == "download":
        args.raw.write_text(json.dumps(download(list(saved))), encoding="utf-8")
        return
    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    now = datetime.fromisoformat(raw["as_of"])
    found = {
        symbol: read_stock(symbol, raw["stocks"][symbol], now, basket["risk_free_rate"])
        if symbol in raw["stocks"]
        else None
        for symbol in saved
    }
    stocks = fill_in(found, {s: stock["volatility"] for s, stock in saved.items()})
    for symbol, stock in stocks.items():
        stock["dividend_yield"] = saved[symbol]["dividend_yield"]
    report = {
        "as_of": raw["as_of"],
        "correlations_as_of": basket["as_of"],
        "rate": basket["risk_free_rate"],
        "knots": KNOTS,
        "usable": sum(stock["usable"] for stock in stocks.values()),
        "stocks": stocks,
        "correlations": basket["correlations"],
    }
    text = json.dumps(report, indent=1) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(report["usable"], "of", len(stocks), "usable")


if __name__ == "__main__":
    main()
