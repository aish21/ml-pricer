# R0: the ceiling on testbed A

Plan written 2026-12-23, before any timed run. Findings are added below it.

## Question

On today's one-asset note, how much faster could Monte Carlo get if the hedge
were perfect? A trained network can only approach that hedge, and costs more to
evaluate than a table. So this bounds what a learned hedge can do here (C1).

## Method

**Truth.** `phoenix_grid.py` prices the note by backward induction on a grid of
log-prices, integrating the exact one-step Gaussian density between the
barriers. The state is the price, whether the note has knocked in, and the number
of missed coupons. It uses the engine's monitoring dates, so both price the same
contract.

**Ideal hedge.** On hedge dates `t_0 < … < t_n` the martingale increments are
uncorrelated, so the residual variance is smallest when each date's hedge is

`h_j = Cov(V_{j+1}, X_{j+1} | state_j) / Var(X_{j+1} | state_j)`.

The grid gives this directly. It is not the usual delta: it is the best hedge for
trading only on those dates. Hedge dates always include the observation dates.

**Exact value function.** With the full state, the control
`Σ (V_{j+1} − V_j)` equals `Y − V_0` by cancellation, so the residual is zero on
any set of dates. That is an identity and needs no run. The useful
ceiling is a value function that sees the state only on the hedge dates and the
price between them only at the end of each interval. What it misses is
whether the note knocked in part-way. The grid gives that variance exactly.

**Baseline.** Today's engine: antithetic pairs with the terminal-price control.
The hedged version also uses antithetic pairs. The other classical baselines come
in R1.

**Network cost, exploratory.** The time to evaluate an untrained 3-16-16-1
network in NumPy at each hedge date. Its weights do not affect its speed. This
gives the speed-up of a network that had learned the ideal hedge exactly.

## Settings, fixed in advance

| | |
| --- | --- |
| Notes | The 5 cases in `unittests/golden/phoenix-high-precision-reference.json`. The programme said 3; these five already have frozen independent prices |
| Hedge dates | Each period between observations split into 1, 3, 6, 13, 26 parts, and every step |
| Paths | 32,768 per run (16,384 pairs) |
| Rounds | 20, methods alternating within each round |
| Seeds | 20261223 with the note and round number; all methods share a round's draws |
| Limits | 1 thread for timed runs, 2 GB, 10 minutes |

## Checks that must pass first

1. The grid price is within 2.58 standard errors of all five frozen prices (5%
   overall, corrected for five tests).
2. Halving the grid's panel width moves no price by more than 1e-8.
3. With the hedge switched off, the research kernel returns the same payoffs as
   the engine, path by path.
4. The hedged mean is within the 5%-overall limit of the grid price, corrected
   for the number of note and date combinations.

If one fails, the timings are not used.

## Decision rule for C1

The speed-up is the geometric mean over the five notes. Its interval is a
bootstrap over the 20 rounds, at 95% overall across the 6 date settings.

- **Refuted:** the upper end is below 2× at every setting.
- **Survives:** the lower end is at least 2× at some setting.
- Anything else is inconclusive.

R1 goes ahead either way.

## Predictions

- The best speed-up is between 2× and 6×, at 12 to 52 dates. C1 survives.
- Hedging at every step is slower than the best setting, because its cost
  outgrows its gain.
- On 4 dates the value function's residual variance is at least 3× smaller than
  the ideal hedge's, in the notes that can still knock in.

## Findings

Not run yet.
