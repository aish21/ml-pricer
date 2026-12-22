# Equity market term structure v1

`equity-market-term-structure-v1` is the market every pricing request carries.
It describes rates, dividends and volatility as deterministic
piecewise-constant segments rather than one flat `r`, `q` and `sigma`.

The corresponding model version is `equity-gbm-piecewise-v1`.

## Segment convention

Every segment contains:

- `end_time_years`;
- continuously compounded `risk_free_rate`;
- continuous `dividend_yield`; and
- instantaneous `volatility`.

A segment applies from the previous segment end, exclusive, through its own end
time. The first segment starts at time zero. End times must be strictly
increasing.

For example:

```json
"segments": [
  {
    "end_time_years": 0.5,
    "risk_free_rate": 0.035,
    "dividend_yield": 0.012,
    "volatility": 0.18
  },
  {
    "end_time_years": 1.0,
    "risk_free_rate": 0.04,
    "dividend_yield": 0.013,
    "volatility": 0.21
  }
]
```

means the first values apply over `(0, 0.5]` and the second over `(0.5, 1.0]`.
The final segment must cover the product maturity. The implementation refuses
to extrapolate a final value silently.

## Dynamics

Under the risk-neutral measure, a simulation interval `[t0, t1]` uses:

```text
log(S(t1) / S(t0)) = integral(r-q)dt - 0.5 integral(sigma^2)dt
                      + sqrt(integral(sigma^2)dt) Z
```

The integrals are split exactly at every segment boundary, including when a
Monte Carlo step crosses a tenor knot. Cashflows at time `t` use:

```text
D(0,t) = exp(-integral(0,t) r(u)du)
```

This is still a deterministic-coefficient GBM. It is not local volatility,
stochastic volatility, a smile model, or a full strike-dependent implied
volatility surface.

## Flat markets

A single segment is ordinary constant-coefficient GBM. The tests check that it
reproduces the closed-form GBM path for the same shocks.

## Request

Every `POST /api/v2/phoenix/*` request sends the market as `market`, beside
the [contract](phoenix-contract.md):

```json
{
  "market": {
    "schema_version": "equity-market-term-structure-v1",
    "symbol": "SPY",
    "underlier_type": "etf",
    "currency": "USD",
    "valuation_time": "2026-07-14T12:00:00Z",
    "market_data_time": "2026-07-14T11:59:58Z",
    "spot": 620.0,
    "segments": [
      {
        "end_time_years": 0.5,
        "risk_free_rate": 0.035,
        "dividend_yield": 0.012,
        "volatility": 0.18
      },
      {
        "end_time_years": 1.0,
        "risk_free_rate": 0.04,
        "dividend_yield": 0.013,
        "volatility": 0.21
      }
    ],
    "calendar": "XNYS",
    "day_count": "ACT/365F",
    "source": "request"
  },
  "contract": { "contract_version": "phoenix-single-v3", "...": "..." },
  "n_paths": 2000,
  "seed": 42
}
```

## Provenance and calibration boundary

The schema fingerprints all identity, timestamp, spot, segment, convention, and
source fields into `term_structure_id`. This makes a pricing run attributable
and reproducible.

A caller can send its own curve, or build one with the approximate,
credential-free [research market builder](equity-research-market-v1.md). Risk
runs freeze the same curve for scenarios and sensitivities under
[`equity-risk-analytics-v1`](equity-risk-analytics-v1.md).
