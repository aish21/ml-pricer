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
