# G1: the best risk report without ML

Written 2026-12-30, before any run of this stage. Results are added below. Changes go in a dated amendment.

## Question

How fast can a full risk report be made *without* ML? The fastest honest method found here becomes the
rival that a network must beat in G2. [G0](g0-greek-noise.md) says where to look: 97% to 99% of the engine's
noise in a Greek is jumps, mainly the autocall and the daily knock-in.

A **full report** is delta and vega for every stock, the correlation Greek and the rate Greek: 2n + 2 numbers.
The bumps are G0's.

## Three ideas

### 1. Turn every barrier into one threshold

Let `Σ` be the covariance of the log prices, `L` its root (with volatilities), and `z` a day's normals. There is one unit direction
`u ∝ L⁻¹1` that moves **every** log price by the same amount, `c = 1/√(1'Σ⁻¹1)` times the root of the time step. The worst
performer then moves by exactly that amount too, and it stays the worst.

So take one interval between observation dates. Split its random numbers into one standard normal `t`,
which shifts all stocks together, and the rest. A shift of `t` moves day `k` by `c·g_k·t`, where `g_k` is
a fixed profile that grows from 0. Given the rest:

| Decision | Happens when |
| --- | --- |
| Called at the end of the interval | `t ≥ T_call` |
| Coupon due | `t ≥ T_coupon` |
| Knocked in on **any day** of the interval | `t ≤ T_ki`, the largest of the days' thresholds |

Each threshold is one number per path, however many stocks or days there are. The daily knock-in costs one running
maximum. The chance of each decision is a normal probability, which changes smoothly.

**Survival weighting.** At each date a path pays the chance of being called, times what that is worth. It then goes on as
a path that was *not* called, with its weight reduced, by drawing `t` below `T_call`. Since `t` moves all
stocks alike, going on means adding one number to the path. Nothing is simulated twice.

**The knock-in.** The principal can be written as

`note with a knock-in = note already knocked in + a put that dies if the knock-in is touched`.

The first part has no knock-in to jump over. The second survives an interval if `T_ki < t < T_call`, and gets its own
weight and its own shift. At maturity both are integrated over `t` by formula.

**Memory coupons** need the count of missed coupons, which jumps. They are priced separately on the same path. The random
numbers around each observation date, from the middle of one period to the middle of the next, get a shift that is zero at
both ends. These shifts do not affect each other, so the chances multiply and the *expected* number of missed coupons can be
carried forward exactly.

All of this is an average of the same payoff over part of its randomness. It changes no price.

### 2. One simulation for the whole report

A bump of one stock leaves the other paths alone. The new worst performer is the lower of the moved stock and the worst of the
others. So each of the 4n + 4 bumped markets costs a few operations a day, not a new simulation. Only the
two correlation markets need new paths, from the same normals.

### 3. A hedge, and better random points, on top

- **Hedge.** Steering a path below a barrier breaks the fair game that the bias proof rests on. The way round it:
  *choose* the holding from the steered path, but earn the gain on the original, unsteered random moves. They are
  still a fair game, and the holding uses only the past, so the gain still averages zero. This also settles the difficulty
  that the plan noted for G2. The holdings are fitted by regression on each Greek directly.
- **Sobol points** for the moves between observation dates, with a random scramble for each batch.

## Methods

| Name | What it is |
| --- | --- |
| `pairs` | Two separate pricings for each Greek, as in G0 |
| `plain` | The same numbers from one simulation (idea 2) |
| `survive` | Survival weighting at the autocall only, knock-in and coupon left as jumps. The idea of Alm et al. [1] and Yu [2], with the shared shift. Not a copy of their code |
| `smooth` | All of idea 1 |
| `smooth-hedge` | With the regression hedge |
| `smooth-sobol` | With Sobol points |

All use mirrored pairs (except Sobol) and G0's helpers, with coefficients fitted on a separate block.

## How a report is scored

**Time to a full report:** the time until *every* number in it is accurate enough, at 95%. The worst Greek
decides.

| Number | Accuracy |
| --- | --- |
| Each Greek, as the change in value for one bump | ±0.00002, which is 0.2 cents on a note of 100 |
| Price, for comparison | ±0.0005, as on the site |

The Greek's accuracy is a choice. It is tighter than the price's because Greeks are smaller. It scales every
method alike, so it does not affect which one wins or by how much. It does affect the comparison with the price, so that
comparison is reported with a warning.

`time = (1.96 / accuracy)² × variance of a pair × seconds for a pair`. Time to fit a hedge is left out, which favours the rival, and is
reported.

## Settings, fixed in advance

| | |
| --- | --- |
| Notes | G0's 12 tuning notes, on 1, 3, 5 and 10 stocks. Judged on 3, 5 and 10 |
| Choosing details | Notes 0 to 2 only: the profile `g` (3 shapes) and the hedge (dates, bins). At most 12 settings in all |
| Variance | 16 blocks of 8,192 paths, after one for the coefficients. Sobol: 32 scrambles of 4,096 points |
| Reference | `plain`, 2,097,152 separate paths for each case |
| Timing | 1 thread, alone, a fresh process for each case, median of 5 alternating rounds |
| Seeds | 1020 variance, 1021 timing, 1022 reference, 1023 fitting and tuning |
| Limits | Up to 5 low-priority processes, about 2 GB each. No container |

## Checks that must pass first

1. **Exact answer.** With one stock, every method's price, delta, vega and rate Greek match the grid on all stored contracts, under 4
   standard errors.
2. **Same engine.** `plain` gives the payoffs of G0's separate pricings, path by path, to 1e-12.
3. **No bias.** Every method against the reference, for every number in every case. The largest gap is under the
   limit corrected for the number of tests, and the average gap is within 1.96 standard errors.
4. **No jumps left** in `smooth`: with a bump 4 times smaller, the variance of delta and vega grows by less than 1.5×. (G0
   found about 4× to 5× for plain bumping.)

## Rules

- **The rival** is the method with the lowest time to a full report, as a geometric mean over the 36 judged cases, among
  those that pass the checks. It is fixed before G2 starts.
- **Stop track G** if the rival's full report on 10 stocks takes no longer than one *price* from today's
  network. There would be little left for ML to win.
- Otherwise go on to G2.

**Smallest effect this can detect.** Two methods whose ratio varies between notes by about 0.3 in logarithm are told apart if
they differ by about 20%. Closer than that, the simpler one is chosen.

The rival's score here is slightly flattering, because it is chosen and measured on the same notes. G2 measures it
again beside the network.

## Predictions

1. `plain` makes a 10-stock report at least 8 times faster than `pairs`, at the same variance.
2. `smooth` cuts the variance of delta 5 to 15 times, and of vega 4 to 10 times. Less with 10 stocks than with 3, because `c` is
   smaller.
3. `survive` cuts delta by less than 2.5 times, because the knock-in stays.
4. `smooth` takes less than twice as long as `plain`.
5. The hedge helps a little on top, 1.2 to 2 times after its cost. Sobol helps more with few observation dates.
6. The stop rule does not fire.

## Amendment 1: slopes worked out backwards

Added 2026-12-30, before the main run. It follows a first look at variance and time on tuning notes 0 and 1, which the plan allows.

**What was seen.** `smooth` cuts the variance of delta 5 to 25 times and of vega 3.5 to 15 times. But it takes 2 to 6 times as long as
`plain`, not under 2 as predicted. Each of up to 45 bumped markets needs its own normal probabilities at every
observation date. Skipping repeated work saved up to a quarter, with payoffs unchanged to 1e-13.

**A method the plan missed.** With no jumps left, each path's value has a slope in every input. All the
slopes can be found from *one* simulation of the unbumped market by applying the chain rule from maturity back to today. This is the
*adjoint* method, or backpropagation in ML. The idea of path-wise Greeks for these notes is Yu's [2]. Leaving it out would make
the rival weaker than it should be.

**Keeping the same target.** A slope is the limit of a tiny bump, and our Greeks are defined by a bump of 1% or 1 point. The
two differ slightly. So the estimate has two parts:

`average slope, on many paths  +  average of (smooth bump − slope), on a few other paths`

The second part is small and has little noise, so it needs few paths. The sum estimates exactly the bumped Greek.

| New name | What it is |
| --- | --- |
| `slopes` | `smooth`, with slopes backwards plus the correction |

`slopes-hedge` and `slopes-sobol` replace `smooth-hedge` and `smooth-sobol` if `slopes` beats `smooth` on notes 0 to 2.

- **Paths for each part** are split to minimise the time, using variances and times from notes 0 to 2, with one split for each number
  of stocks.
- **Check 5, added.** On single paths, the slopes match a bump of one millionth, except on paths that sit on a kink.
- **Prediction.** `slopes` makes a 10-stock report 2 to 4 times faster than `smooth`.

## Amendment 2: details chosen on notes 0 to 2

Added 2026-12-30, before the main run. All figures come from seed 1023 on tuning notes 0 to 2. The 12 allowed settings are used up.

**Profile (3 settings).** Shapes 0, 0.25 and 0.5 are nearly equal. 0.25 was slightly the best and is used.

**`slopes` replaces `smooth`.** It makes the report 1.3 to 2.0 times faster on all 9 cases (3, 5 and 10 stocks). At 10 stocks that is
1.8 to 2.0 times, so the prediction of 2 to 4 looks too high.

**Split of paths.** The best share of paths for the correction was 0.08 to 0.13, with no trend in the number of stocks. It is **0.1** for every size, and
**0.15** for `slopes-sobol`, whose first part has less noise and takes longer.

**The hedge is dropped (8 settings).** The holding depended on the steered worst performer, on how far the stock is from the lowest of the
others, and on both weights. Gains were each stock's own moves and their squares. Table: how many times it cut
the vega noise that is left, on paths not used to fit it, *before* the cost of the hedge.

| Hedge | Note 0, 3 stocks | Note 1, 3 stocks | Note 2, 3 stocks | Note 0, 10 stocks | Note 1, 10 stocks |
| --- | --- | --- | --- | --- | --- |
| Own moves, once per observation date | 1.31 | 1.23 | 1.15 | 1.07 | 1.10 |
| Best of 8: also the worst stock's moves, 3 times per date | 1.48 | 1.32 | 1.44 | 1.18 | 1.17 |

The cheapest one takes about 0.25 ms for each stock and date, which is 4% to 20% of the time of `slopes`. That leaves an
estimated 1.07 times on average. The strongest has up to 5 times as many functions and 3 times as many dates, so its cost would
be larger than its gain. This is far below the 20% at which the simpler method is preferred. The prediction of 1.2 to 2 times was too high. It also says
something about G2: with 10 stocks, a simple hedge of a Greek finds little, and most of the noise is still there to remove.

**Sobol points (1 setting).** They drive each stock's total move between observation dates, with the last date first (a Brownian
bridge). The rest of each day's move stays random. Vega noise falls about 2.5 times with 4 dates and 3 stocks, and hardly at all with 12 dates and 10 stocks.
The correction keeps ordinary mirrored paths.

**Two changes to the settings.**
- Sobol uses **256** scrambles of 4,096, not 32. A variance from 32 is off by about 25%, and the report is judged on its worst Greek, so that
  error would count against Sobol.
- The average gap in check 3 is judged for each of five methods, so its limit is 2.58 standard errors (5% over five tests), not 1.96.

The final methods are `pairs`, `plain`, `survive`, `smooth`, `slopes` and `slopes-sobol`, from simplest to least simple.

## Amendment 3: cap extreme slopes

Added 2026-12-30, **after** the main run (files `028-*.json`, verdict in `028.json`), which is kept as it is. This changes a method once its result is known, so it is
tested on new paths. It can only make the rival stronger, and so make G2 harder to pass.

**What was seen.** The main run chose `slopes`. But with 10 stocks it beat `smooth` by only 1.35 times, against 1.8 to 2.0 on the tuning notes.
The correction made up to 74% of its noise. A look at five cases (seed 1023) showed why: 10 out of 98,304 pairs make 39% to 73% of the
correction's variance, and from one block to the next the variance changes by up to 40 times. A few paths have a very steep slope, up to 39 where no bumped
value is above 9. The likely cause is a path close to the knock-in on the first day after an observation date, when there has been little
randomness to smooth it. This also means that an error bar from a few blocks cannot be trusted.

**The fix.** For *any* fixed function `f`,

`average of f(slope), on many paths  +  average of (smooth bump − f(slope)), on a few other paths`

has the same mean as before. So `f` caps each slope at the largest bumped value seen in the first block, which is used for nothing else but the coefficients.
One setting, no tuning. On notes 0 to 2 (5 cases) it cut the total noise 1.1 to 1.6 times, and the largest block variance fell to at most twice
the median.

**The run.** Seed 1024, all 48 cases, `slopes` and `slopes-sobol` with and without the cap on the same paths, and 16 blocks for the correction, not 4. The other
methods, the reference and the timings are those of the main run. A cap takes well under 1% of the time of a block, so it is not timed.

**Rule.** The capped versions replace the others if they pass check 3 and are not slower. The rule for the rival is then applied again.

**Prediction.** With 10 stocks the cap makes the report 1.2 to 1.5 times faster. Sobol still does not win by 20%.
