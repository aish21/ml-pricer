# Market quotes

ML Pricer uses yfinance for credential-free research market data. The adapter remains behind `LiveMarketDataService`; payoff and Monte Carlo
modules never import yfinance or call Yahoo Finance directly.

No account, API key, `.env` file, or provider selection is required. Installing
the API dependency group installs the pinned yfinance version and SciPy, which
yfinance uses when its enabled price-repair path checks for sporadic currency
unit errors.

Official references:

- [yfinance documentation](https://ranaroussi.github.io/yfinance/)
- [yfinance source and usage disclaimer](https://github.com/ranaroussi/yfinance)

## What the adapter retrieves

For each symbol, the adapter requests five days of one-minute history and uses
the latest non-empty regular-session `Close`. This makes the price and timestamp
come from the same observable bar instead of combining an undated current-price
field with separate history.

The normalized quote contains:

- the latest available one-minute close and bar timestamp;
- currency, including normalization of supported minor currency units;
- exchange and instrument-type metadata when Yahoo supplies them;
- Yahoo's reported data delay when present;
- cache and data-age metadata; and
- an explicit `research_only` flag.

Yahoo symbol syntax identifies the listing. Examples include `AAPL`, `SPY`, and
`^SPX`; there is no separate exchange parameter.

The pricer accepts equity, ETF, and equity-index underliers because those
match the equity-style GBM model. yfinance can
retrieve other symbol classes, but FX, rates, commodities, futures, and crypto
must not be pushed through this model without their own carry, calendar, quote,
and model conventions.

## How the quote is used

The quote supplies spot, bar time, currency, exchange and type metadata. It is
one input to the
[research market builder](equity-research-market-v1.md), which adds a Treasury
par-yield proxy, trailing cash distributions and near-ATM option volatility,
and returns an immutable term structure:

```text
POST /api/v2/market-data/research-term-structure
```

Provider status is reported under `market_data` in `GET /health/ready`. This is
research pricing from a recent market bar, not a calibrated live market.

## Operational behavior

- Requests have a bounded timeout and two attempts by default.
- Rate-limit, missing-symbol, malformed-data, and availability failures use
  sanitized application errors.
- Quotes are cached per symbol for 60 seconds in a bounded, thread-safe LRU.
- Future-dated, stale, malformed, and non-positive bars are rejected before
  simulation.
- The default maximum age is seven days so the previous regular close remains
  usable over weekends and holidays. Every response exposes the actual age.
- Provider minor-unit quotes (`GBp`, `ZAc`, and `ILA`) are converted to `GBP`,
  `ZAR`, and `ILS`; the raw unit, raw price, and conversion factor are retained.

Advanced users can override `MARKET_DATA_REQUEST_TIMEOUT_SECONDS`,
`MARKET_DATA_CACHE_TTL_SECONDS`, `MARKET_DATA_MAX_QUOTE_AGE_SECONDS`,
`MARKET_DATA_FUTURE_TOLERANCE_SECONDS`, `MARKET_DATA_MAX_ATTEMPTS`, and
`MARKET_DATA_MAX_CACHE_ENTRIES`. No setting is required for normal use.

The cache is process-local. It is deliberately simple for a hobby application.

## Usage boundary

yfinance is open-source software, but it is not affiliated with or endorsed by
Yahoo. Its own project documentation says it is intended for research and
educational purposes and that Yahoo Finance data is intended for personal use.
Do not treat this adapter as an authoritative valuation feed or expose it as a
commercial redistribution service.
