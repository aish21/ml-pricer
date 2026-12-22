# Equity Risk Analytics v1

`equity-risk-analytics-v1` is the finite-difference risk contract for the
[Phoenix contract](phoenix-contract.md). It consumes an immutable
`equity-market-term-structure-v1` and prices every bump with
`equity-gbm-piecewise-v1`.

This is a research risk estimate per unit notional. It is not a hedge or a
capital calculation.

## Frozen-market rule

The base market is never recalibrated while a scenario or Greek is running.
The following values are frozen:

- product terms and observation schedule;
- contractual reference spot and therefore all absolute barrier levels;
- the base term-structure segmentation;
- calibration identifier, model version, path count, step count, and seed.

A spot shock changes the simulated market spot. It does not redefine the
contractual starting level or rescale the barriers. A curve shock changes only
the named segment inputs.

## Common random numbers

Base, up, and down valuations use the same matrix of standard normal shocks.
For a scenario with pathwise present values `PV_base(i)` and `PV_shock(i)`, the
reported P&L estimator is:

```text
dPV = mean(PV_shock(i) - PV_base(i))
SE(dPV) = sample_std(PV_shock(i) - PV_base(i)) / sqrt(N)
```

This paired estimator captures the covariance between the two valuations and
normally has much less Monte Carlo noise than subtracting two independent
prices. Every scenario P&L and Greek includes a standard error and 95%
confidence interval.

## Scenario shocks

`equity-market-scenario-v1` supports additive shocks to:

- `spot_pct`: relative spot movement in percent;
- `rate_parallel_bps`: all forward-rate segments, in basis points;
- `dividend_parallel_bps`: all dividend-yield segments, in basis points;
- `volatility_parallel_abs`: all segment volatilities in decimal volatility;
- `segment_shocks`: additive changes to one or more zero-based segment indexes.

Parallel and segment changes are additive. Duplicate segment indexes, empty
shocks, non-finite values, and shocks that make a market field invalid are
rejected.

Example:

```json
{
  "spot_pct": -10.0,
  "rate_parallel_bps": 25.0,
  "segment_shocks": [
    {
      "segment_index": 1,
      "volatility_abs": 0.02
    }
  ]
}
```

## Risk measures

The default symmetric bumps are 1% spot, 1 volatility point, 10 basis points
of rates, and 10 basis points of dividend yield.

For bump `h`, the service calculates:

```text
Delta = (V(S+h) - V(S-h)) / (2h)
Gamma = (V(S+h) - 2V(S) + V(S-h)) / h^2
Vega  = (V(vol+h) - V(vol-h)) / (2h), scaled to one vol point
Rho   = (V(r+h) - V(r-h)) / (2h), scaled to 100 basis points
DividendRho = (V(q+h) - V(q-h)) / (2h), scaled to 100 basis points
```

The output states units explicitly:

| Measure | Output unit |
| --- | --- |
| Delta | price per one currency unit of spot |
| Gamma | price per squared currency unit of spot |
| Vega | price change per one volatility point (`0.01`) |
| Rho | price change per 100 basis points of rates |
| Dividend rho | price change per 100 basis points of dividend yield |

Pathwise finite differences also produce a standard error, 95% confidence
interval, signal-to-noise ratio, and `statistically_resolved_95pct` flag.

## API

Send a frozen curve and the full contract:

```text
POST /api/v2/phoenix/scenario
POST /api/v2/phoenix/risk
```

Scenario example, with `market` an `equity-market-term-structure-v1` curve
(for instance one returned by `POST /api/v2/market-data/research-term-structure`):

```json
{
  "market": { "schema_version": "equity-market-term-structure-v1", "...": "..." },
  "contract": { "contract_version": "phoenix-single-v3", "...": "..." },
  "shock": {
    "spot_pct": -10.0,
    "volatility_parallel_abs": 0.02
  },
  "n_paths": 2000,
  "seed": 42
}
```

Risk requests replace `shock` with optional `bumps`. Omitting `bumps` uses the
documented defaults.

Scenario and risk requests always take a path count and run the reference
engine, so base and bumped valuations share common random numbers. Only
`POST /api/v2/phoenix/price` also accepts an accuracy target instead of
`n_paths`; see [accuracy-budgeted pricing](accuracy-budgeted-pricing.md).

## Provenance

Each result carries the frozen curve's identifier, the contract id, contract
and model versions, seed, path and step counts, the normalized shocks or bump
sizes, base and shocked identifiers, values, and uncertainty estimates.

## Frontend

The web app shows:

- the price with its standard error and 95% confidence interval, and summary statistics;
- a Value breakdown and a Convergence chart;
- a Risk tab with price changes for standard moves in spot, volatility, rates and dividends, and a spot/volatility grid.

Scenarios are available through the API but are not in the web app.

Analysis always reuses the exact market and contract the price was computed
on, so a seasoned note keeps its reference level, knock-in history and memory
balance under every shock. The price itself comes from the adaptive engine;
the Risk tab is a separate reference-engine run on `min(paths used, 10,000)`
paths.

## Limitations

- Bump-and-revalue Greeks are local numerical estimates, not analytic hedges.
- Phoenix barriers and autocall decisions are discontinuous, so Gamma and small
  bumps can remain noisy even with common random numbers.
- There is no theta in v1. Advancing valuation time requires explicit calendar,
  fixing, accrued-coupon, and market-data roll rules.
- There is no cross-Greek, volatility-skew, correlation, credit, funding, or
  issuer-default risk.
- The research-market sources keep their data-quality and licensing
  limitations.
