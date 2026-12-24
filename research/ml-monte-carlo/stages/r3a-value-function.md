# R3a: a learned value function

Part 1 written 2026-12-24, before any run of this stage. Part 2 is written after
Part 1's result and before any training.

## Why this stage

R2's network hedge reached 1.79× the best classical method with 10 assets, and needs
2×. Its running cost is nearly the same as the classical hedge's, so what is missing
is variance. The programme's next idea is a value function, because a hedge cannot
react between its dates. **That reason was never measured.** The leftover variance
could equally come from a hedge that was not learned well, and then a value function
would fix the wrong thing. So this stage measures first and builds second.

## Part 1. Where is the leftover variance?

### The split

Let `Y` be the discounted payoff, `V_j` its expected value given the path up to hedge
date `j`, and `R_j` the assets' returns over the next interval, each with mean zero. The
hedge holds `h_j`. Then

`Y − Σ h_j·R_j − V_0 = Σ_j (V_{j+1} − V_j − h_j·R_j)`.

Each term has mean zero given the past, so terms on different dates are uncorrelated and
their variances add. Within a date, let `h*_j = Cov(R_j)⁻¹ Cov(V_{j+1}, R_j)` be the best
holding. Its error is uncorrelated with `R_j`, so the variance splits again:

`leftover = Σ_j E[Var(V_{j+1} − h*_j·R_j)] + Σ_j E[(h_j − h*_j)' Cov(R_j) (h_j − h*_j)]`.

- The first sum is the **floor**: what a perfect hedge on these dates still leaves. More
  training cannot touch it. A value function can.
- The second is the **fitting error**. A better hedge could remove it.

This is an identity, not an approximation.

### How it is measured, with no training

- **Fitting error.** Many paths share one past up to date `j` and then separate. Their
  covariance between leftover and `R_j` estimates `Cov(R_j)(h*_j − h_j)`. Two
  independent halves are multiplied, so noise does not count as error. `Cov(R_j)`
  is known exactly.
- **Where the floor sits.** Two paths that share a past up to date `j` have a covariance
  equal to the variance settled by then. The rise across an interval is that
  interval's share. Intervals that end on an observation date are compared with the
  rest, because coupons and calls make the value jump there.

### Settings, fixed in advance

| | |
| --- | --- |
| Notes | R1's 3 tuning notes at 1, 3 and 10 assets. No new notes are used |
| Hedges | R2's final network and final long-fitted hedge, as saved. Both trade on the same 96 dates |
| Fitting error | Every date, 8 rounds of 32 pasts with 2 × 128 futures |
| Place of the floor | Both ends of every interval that ends on an observation, 131,072 pairs |
| Seeds | 505, with the note and method |
| Limits | 2 processes of 1 thread, 2 GB, no container. Not timed, so they may run together |

All of it describes single paths, before antithetic pairing and the final-price controls.
The share of variance those two remove is reported beside it.

### Checks that must pass first

1. With one asset, the floor equals the variance left by the exact grid's perfect hedge
   on the same dates, within 5%.
2. The network and the long hedge trade on the same dates, so they must show the same
   floor, within their error.

### Decision rule

The programme keeps an idea if it adds at least 1.3×. At no extra cost, that means removing
23% of the leftover variance. A real method costs something and is imperfect, so the
bar is **35%**, averaged over the 3 notes, at 10 assets:

- if intervals ending on an observation hold at least 35% as floor, build a control for
  those few dates only;
- otherwise, if the whole floor is at least 35%, build a value function on every date;
- otherwise the hedge itself is the problem. A value function is not built, and Part 2
  plans a better hedge instead.

### Predictions

- The floor is over half of the network's leftover at every basket size, and its share
  falls as assets are added.
- Intervals ending on an observation are 4% to 13% of the dates and hold over half of the
  floor.
- The long hedge has at least twice the network's fitting error at 10 assets. That would
  explain why the network's lead grows.

## Part 2. The method

Not written yet.
