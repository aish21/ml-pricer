# G0: where is the noise in a risk number?

Written 2026-12-30, before any run of this stage. Results are added below the plan, and the plan is
not edited afterwards. Changes go in a dated amendment.

## Question

Today's network removes most of the noise from a price, but much less from a Greek
([entry 026](../log.md), two hand-picked notes). This stage asks, on 12 notes:

1. Does the network speed up Greeks more or less than prices? **Tests C5.**
2. Which part of the contract makes the noise that is left? **Tests C6.**

Nothing is trained and nothing is made faster here. The answer decides what G1 and G2 build.

## What is measured

A Greek is `(V_up − V_down) / 2h`: the same random numbers, priced with one input moved up by `h` and
then down by `h`.

| Greek | Bump, each way | Which |
| --- | --- | --- |
| Delta | 1% of today's price | Stocks 1 to 3 |
| Vega | 1 point of volatility | Stocks 1 to 3 |
| Correlation | 1 point, all pairs together | One per note. Reported, not judged |
| Rate | 0.1 point | One per note. Reported, not judged |

Stocks are drawn independently, so the first three are a random choice. With one stock there is one delta,
one vega and no correlation.

**Two methods, treated alike.** Both use mirrored pairs and the same helpers.

- **Engine:** the payoff `Y`.
- **Network:** `Y − M`, where `M` is the gain of `models/general.npz`, the audited network. It is run
  again for each bumped market, as a second pricing would do. Its expected squares belong to the bumped
  market too, otherwise the result would be biased.

**Helpers.** Each stock's final price less its known mean, averaged over the up and down markets, and
the difference between the two markets divided by `2h`. Coefficients are fitted on a separate block of paths and
then fixed, because fitting them on the same paths caused the bias in entry 024.

**One stock** has no network, because the network needs a basket. There the exact grid gives the
ideal hedge on the same dates. It shows what a *perfect* hedge would leave.

## Splitting the noise

A path makes three kinds of yes-or-no decision: was it **called**, was a **coupon** due, has it
**knocked in**. Everything else in `Y − M` changes smoothly when an input moves a little.

So the simulator can be run with the prices of one market and the decisions of another. There are four
switches, each set to *up* or *down*:

| Switch | What moves with it |
| --- | --- |
| Smooth | Prices, holdings, discounting |
| Autocall | On which date the path is called |
| Coupon | On which dates a coupon is due |
| Knock-in | From which day the path counts as knocked in |

All switches *up* gives `V_up` and all *down* gives `V_down`. Flipping them one at a time splits the
difference into four parts. The result depends a little on the order, so it is averaged over all 24
orders (the *Shapley* average). The four parts then add up to the Greek exactly, on every path.

The helpers are smooth, so they are taken out of the smooth part. A part's **share** of the noise is
its covariance with the whole, divided by the variance of the whole. Shares add up to 1. A share can be
negative if a part offsets the others.

**What this does not say.** Removing a jump does not remove its whole share. It replaces a yes or no by
a probability, which still varies from path to path. The share is the most there is to gain from it, roughly, and G1
measures the real gain.

## Settings, fixed in advance

| | |
| --- | --- |
| Notes | 12, seed 101, from R1's range. The first 3 are the tuning notes used before. All are now tuning notes |
| Sizes | 1, 3, 5 and 10 stocks |
| Paths for the split | 8 blocks of 8,192 paths (32,768 pairs), after 1 block for the helpers' coefficients |
| Seeds | 1010 with the note, size and block. Timing uses 1011 |
| Limits | Split: up to 5 processes of 1 thread at low priority. Timing: 1 thread, alone. No container |

**Speed-up** is variance × time of the engine over variance × time of the network. Time is the median of
5 alternating rounds, on delta and vega of stock 1 and the price. The generator's time is added
once per 16,384 paths for each market, as in R4.

By construction both methods simulate two markets for a Greek and one for a price, so their time ratios
should be close. C5 is therefore mostly a question about variance.

## Checks that must pass first

1. **Exact answer.** With one stock, delta and vega agree with the same bump on the exact grid, for both methods, on all
   the stored reference contracts. Largest distance under 4 standard errors.
2. **No bias.** The hedge's contribution to every Greek averages zero. The largest distance stays under
   the limit corrected for the number of tests. The *average* distance stays within 1.96
   standard errors of zero.
3. **The split adds up,** on every path, to 1e-9.
4. **The split means what it says.** With a bump 4 times smaller, the variance of a smooth part should
   hardly change and that of a jump should grow about 4 times. On tuning note 0 with 3 stocks, for delta and vega
   of stock 1: smooth under 1.5×, all jumps together over 2.5×.

If a check fails, the run is not used until the cause is known.

## Pass rules

All averages are over the 12 notes, with sizes 3, 5 and 10 and the stocks averaged within a note first. Intervals
are 95% *t* intervals over notes.

- **C5, ML helps Greeks more than prices.** Take each note's Greek speed-up divided by its price speed-up.
  - *Holds* if the lower end of the interval is above 1 for delta **and** for vega.
  - *Refuted* if the average is 1 or less for either of them.
  - *Undecided* otherwise.
- **C6, jumps are most of the noise left in a hedged Greek, and the knock-in is the largest.**
  - *Refuted* if the three jumps together hold under half, on average, for delta **or** for vega.
  - *Holds* if they hold at least half for both, and the knock-in has the largest share of the
    three for both.
  - *Holds in part* if they hold at least half but another jump is larger.

**Smallest effect this can detect.** If notes differ from each other by about 0.4 in the logarithm of the speed-up ratio,
12 notes give an interval of about ±29%. If shares differ by about 15 points between notes, the interval is
about ±10 points. Both spreads are guesses. The planning check found gaps of 5 times and more, so this is
enough for C5. A jump share between 40% and 60% would be too close to call, and will be reported so.

**What happens next.** G1 follows in every case. If C6 is refuted, G2 is redesigned before it starts.

## Predictions

- C5 is refuted. The network's speed-up on delta and vega is under a third of its speed-up on the price.
- C6 holds. Jumps have over 70% of the noise in delta, and the knock-in over half.
- Vega has a larger smooth share than delta.
- With one stock, the ideal hedge leaves almost only jumps, over 90%.
- The autocall comes second. The coupon is small, under 10%.

## Limits known in advance

- Notes come from R1's narrower range, start on their first day and have flat volatility with one correlation. A note close
  to its knock-in, late in its life, would show more knock-in noise than these.
- Three stocks per note are measured, not all ten.
- The engine is not the best method without ML. That is G1's job, so no speed-up here counts towards C9.

## Amendment: time every case in a fresh process

Added 2026-12-30, after the first timing run and before the second.

**What was wrong.** The first run timed all 36 cases in one process. A plain 10-stock Greek took
192 ms on the first note and about 300 ms on the later ones. Repeating three of those notes in a new process
gave 191 to 193 ms each. Storing the random numbers, about 165 MB for 10 stocks, had become slower as the process
aged. The extra 100 ms fell on both methods alike, which hides part of the network's cost and flatters it.

**The change.** Each case gets a new process. Nothing else changes. The first timings are kept as
`results/027-time-first.json`.

**It cannot decide C5.** Before any timing, the network removes 12× of the noise in a price and about 3× in a Greek.

# Results

2026-12-30, [entry 027](../log.md). Raw numbers are in `results/027.json`.

| | Verdict |
| --- | --- |
| **C5.** ML helps Greeks more than prices | **Refuted.** Greeks get about a quarter of the price's speed-up |
| **C6.** Jumps are most of the noise left, the knock-in the largest | **Holds.** Jumps are 85% of it for delta and for vega |

## Checks

| Check | Result |
| --- | --- |
| Exact answer, one stock | Passes on all the stored contracts, with and without the hedge |
| No bias | 372 tests. Largest distance 3.22 standard errors, limit 3.82. 24 beyond 1.96, where 19 are expected. Average distance 0.17 standard errors from zero |
| Parts add up | Passes on every path |
| Bump 4 times smaller | Jump noise 5.0× (delta) and 3.5× (vega). Smooth noise 1.19× and 1.40× |

## C5: speed-up over the engine

Average over 12 notes and 3, 5 and 10 stocks, with the 95% interval.

| | Speed-up | Compared with the price's |
| --- | --- | --- |
| Price | 6.17 (5.39 to 7.06) | |
| Delta | 1.71 (1.47 to 1.99) | 0.28 (0.24 to 0.32) |
| Vega | 1.64 (1.48 to 1.83) | 0.27 (0.22 to 0.32) |

| Stocks | Price, noise removed | Delta | Vega | Price, speed-up | Delta | Vega |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 12.4× | 3.4× | 3.5× | 6.3× | 1.6× | 1.7× |
| 5 | 12.8× | 3.5× | 3.2× | 7.1× | 1.8× | 1.7× |
| 10 | 11.5× | 3.1× | 2.9× | 5.2× | 1.7× | 1.6× |

The network still helps: 210 of 216 Greeks are faster with it. The worst is 0.68× and the best 3.8×.

## C6: what the remaining noise is made of

Share of the noise left after the network's hedge, 3 to 10 stocks, with the 95% interval.

| | Smooth | Autocall | Coupon | Knock-in | All jumps |
| --- | --- | --- | --- | --- | --- |
| Delta | 15% (13 to 18) | 26% (17 to 35) | 10% (4 to 15) | **50%** (39 to 60) | **85%** (82 to 87) |
| Vega | 16% (11 to 20) | 5% (1 to 9) | 12% (6 to 18) | **68%** (59 to 77) | **85%** (80 to 89) |

- **The knock-in is not always first.** For delta it leads on 9 of 12 notes. The autocall leads on 2 and the coupon on 1. For
  vega it leads on all 12.
- **More stocks, fewer jumps.** The jumps' share of delta's noise falls from 90% with 3 stocks to 78% with 10.
- **Even a perfect hedge leaves jumps.** With one stock and the exact hedge, they are 98% of what is left
  for delta and all of it for vega. Better training cannot fix that.
- **Correlation and rate** are almost pure jump noise: at least 97%, mostly knock-in.
- **Without the network,** jumps are 99% of delta's noise and 97% of vega's, and for delta the autocall (49%) is as large as the
  knock-in (46%).

## What the hedge does to each part

How many times smaller the network makes the variance of each part, 3 to 10 stocks. Below 1 means larger.

| | Autocall | Coupon | Knock-in | Smooth |
| --- | --- | --- | --- | --- |
| Delta | 7× to 8× | 1.05× | 2× | **0.10× to 0.18×** |
| Vega | 4× to 6× | 1.05× | 1.8× | **0.12× to 0.18×** |

The knock-in column divides sums over notes, because calm stocks in a basket of 10 never touch the knock-in. The others are
geometric means.

**The hedge adds smooth noise, 5 to 10 times as much as was there.** This was not predicted. Near a barrier the hedge
changes its position quickly, to make up *on average* for a jump that happens or does not. The jump itself stays, so
the two only partly cancel: the correlation between smooth part and jumps is −0.3 to −0.4 for delta and −0.6 to −0.7
for vega.

## What this means for G1 and G2

- **G1 must handle the autocall and the knock-in.** Survival weighting at autocall dates alone leaves
  about half of the plain engine's noise in delta, and most of it in vega.
- **The rival could be very strong.** If its jumps vanished at no cost, the engine's delta would have about 45 to 75 times less noise,
  and vega 17 to 27 times. That is far more than the network's 3 times. The real gain will be smaller, because a
  probability takes the jump's place.
- **Version b of G2 (jumps removed, today's network) may be worse than no network.** The hedge was trained to
  offset jumps. Without them, its extra smooth noise may have nothing to cancel. *Prediction for G2: b is not
  faster than G1's rival, and only a network trained without the jumps can be.*
- **C6 holds, so G2 keeps its design.**

## Predictions, scored

| Prediction | Result |
| --- | --- |
| C5 is refuted, with Greeks under a third of the price's speed-up | Right: 0.28 and 0.27 |
| C6 holds, with jumps over 70% of the noise in delta | Right: 85% |
| The knock-in is over half of the noise in delta | **Wrong,** just: 49.5%, with an interval of 39% to 60% |
| Vega has a larger smooth share than delta | **Wrong:** the same, 15% and 16% |
| One stock with the ideal hedge leaves over 90% jumps | Right: 98% and 100% |
| The autocall comes second | Right for delta. **Wrong** for vega, where the coupon does |
| The coupon is under 10% | Just right for delta (9.5%). **Wrong** for vega (12%) |
| The time ratios of price and Greeks are close | Right: the network takes 1.8 to 2.2 times as long for each |

## Limits

- New notes from the narrower range, with flat volatility and one correlation.
- The three jumps are split by an average over orders. Another rule would move some noise between parts, but not the split
  between smooth and jump that check 4 supports.
- The 10-stock price with the network took 182 to 220 ms in the first timing run and 222 to 244 ms in
  the second. So its speed-up is between about 5× and 6×. C5 does not depend on it.
