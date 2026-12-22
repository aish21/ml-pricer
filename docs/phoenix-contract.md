# Phoenix contract

`phoenix-single-v3` is the only contract the service prices. It describes the
remaining state of a single-underlier Phoenix autocallable at the valuation
time, so the same contract values a note issued today and one issued a year
ago.

## Market facts and contract facts

Live spot is a market observation. The reference level is a contractual value
fixed when the note was struck, and every barrier is a fraction of it. Once a
note is seasoned the two differ, and the note may already have crossed its
knock-in barrier. Both facts belong in the contract, not the market.

A new issue is the special case where the reference level equals today's spot,
the observations are evenly spaced, the autocall barrier is flat, and there is
no history. The frontend builds exactly that contract for a new issue.

## State

- `reference_level`: the contractual underlier level;
- `maturity_years`: remaining time from valuation to maturity;
- `observation_times_years`: strictly increasing remaining event times; the
  last equals `maturity_years`;
- `autocall_barrier_fracs`: one barrier per observation, constant or
  non-increasing, and never below the coupon barrier;
- `coupon_barrier_frac`, `coupon_rate` (per observation) and `knock_in_frac`;
- `prior_knock_in_breached`: whether the knock-in was observed before
  valuation;
- `memory_coupon` and `unpaid_coupon_count`: whether missed coupons carry
  forward, and how many are outstanding at valuation.

The note is assumed still active. The complete normalized state is hashed into
`contract_id`, so two requests with the same id price the same note.

## Event rules

At each observation while the note is active:

1. If spot is at or above the coupon barrier, pay the coupon. With memory on,
   also pay every carried coupon and reset the balance.
2. Otherwise, with memory on, add the missed coupon to the balance.
3. If spot is at or above that observation's autocall barrier, repay
   principal and end the note.

At maturity a surviving note repays par, unless it knocked in (on any
monitored date, or before valuation) and finishes below the reference level,
in which case it repays `final / reference`. Carried memory coupons are
conditional: if no later observation reaches the coupon line, they are lost.

## Simulation convention

Paths are piecewise GBM on a 252-step base grid with every contractual
observation time inserted exactly, so coupon and autocall decisions happen at
the requested times. Knock-in is monitored discretely on that grid. Cashflows
use the term-structure discount factor at each exact time.

## API

```text
POST /api/v2/phoenix/price
POST /api/v2/phoenix/diagnostics
POST /api/v2/phoenix/scenario
POST /api/v2/phoenix/risk
```

Each takes `market` (an `equity-market-term-structure-v1` curve), `contract`,
`n_paths` and `seed`, plus the shock or bumps for scenario and risk. A price
request may send an `accuracy` target instead of `n_paths`
([accuracy-budgeted pricing](accuracy-budgeted-pricing.md)). Because
all four take the full contract, scenario and Greeks honour a seasoned note's
reference level, knock-in history and memory balance.

## Limitations

- Knock-in monitoring is discrete on the simulation grid.
- Times are year fractions, not calendar dates with settlement conventions.
- Historical state is supplied by the caller rather than rebuilt from fixings.
- Credit, funding, fees and volatility skew are out of scope.
