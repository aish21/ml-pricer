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

Run once on 2026-12-23 at commit `c6be5c6`. Raw data: `results/001.json`.

**C1 survives.** With a perfect hedge, today's note prices up to 9.9× faster than
today's engine at equal error.

| Hedge dates per period | Dates in all | Speed-up, table lookup | Speed-up, with a network's cost |
| --- | ---: | ---: | ---: |
| 1 | 4–6 | 0.92 (0.91–0.93) | 0.82 |
| 3 | 12–18 | 1.93 (1.91–1.95) | 1.42 |
| 6 | 24–36 | 3.03 (2.99–3.07) | 1.81 |
| 13 | 52–78 | 4.85 (4.80–4.90) | 2.09 (2.07–2.10) |
| 26 | 104–156 | 6.79 (6.72–6.87) | 2.08 (2.06–2.11) |
| every step | 252–255 | 9.87 (9.74–9.99) | 2.08 (2.06–2.10) |

Geometric mean over the five notes. The intervals cover noise between rounds.
They do not cover the choice of notes, which was not random.

At every step the speed-up ran from 6.2× (seasoned note) to 18.2× (the
35% volatility note).

**All four checks passed.** The grid was within 1.35 standard errors of every
frozen price. The largest of the 30 bias statistics was 1.95, against a limit of
3.14.

**Predictions**

| Prediction | Outcome |
| --- | --- |
| Best speed-up between 2× and 6×, at 12 to 52 dates | **Wrong.** 9.9×, at every step |
| Hedging every step is slower than the best setting | **Wrong** for a table lookup. With a network's cost it gains nothing after about 52 dates |
| On the fewest dates the value function leaves at least 3× less variance | **Right.** 3.1× to 7.9× less, in the four notes that can still knock in |

**What it means**

1. **The cost of evaluating the model decides the outcome.** A table lookup adds
   about 100% to the run time at 255 dates. A 3-16-16-1 network took 1.9 ms per
   date for 32,768 paths, and that takes the best case from 9.9× to about 2.1×.
2. **A network of that size has no room for error on this note.** 2.1× assumes
   it learned the ideal hedge exactly. Any fitting error takes it towards or
   below the 2× target. The network column is exploratory and no gate used it.
3. **Few dates favour a value function.** This is early support for C3, not a
   test of it: it compares ideal versions, by variance only and without cost.
4. **A perfect hedge on the observation dates alone loses to today's engine.**
   The likely reason is that antithetic pairs help the terminal-price control
   more than they help the hedge. This was not tested.

**Decision.** Go to R1. Testbed A may get a network as a check of correctness. It
is not where a 2× claim should be made.
