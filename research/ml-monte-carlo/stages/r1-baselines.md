# R1: the worst-of note and its classical baselines

Plan written 2026-12-23, before any measured run. Findings are added below it.

## Question

What is the best way to price a worst-of Phoenix **without** ML, for 1 to 10
assets? That is what a network has to beat in R2.

## The testbed

`worst_of.py` prices a Phoenix on the worst of several assets. Autocall, coupon,
knock-in and final loss all use the lowest performance. Each asset follows GBM
with its own constant volatility and dividend yield. All pairs share one correlation.

Notes are drawn from a fixed distribution (`sample_note`): one year, 4, 6 or 12
observations, autocall 95–105%, coupon barrier 65–85%, knock-in 50–65%, coupon
1–3% per period, with or without memory, volatilities 15–40%, correlation 0.2–0.8. A
basket of 3 is the first 3 assets of the basket of 10.

## Methods

| Method | How it works |
| --- | --- |
| **Terminal control** (the baseline) | Today's engine extended: antithetic pairs, and each asset's final price as a control |
| **Regression hedge** | A hedge on a few dates, fitted by regression on 65,536 separate paths. The holding is constant within bins of worst performance, knock-in and distance above the worst asset. It also uses antithetic pairs and the final-price controls |
| **Survival conditioning** | Every path is steered past each autocall date and weighted by its chance of getting there. Antithetic pairs, no controls: under steering the final prices no longer have a known mean |
| **Randomised Sobol** | Scrambled Sobol points choose prices on the main dates, largest variance first. A Brownian bridge with ordinary random draws fills in the days |

The hedge does not see the missed-coupon count. That costs it some variance on
memory notes, and never adds bias.

## Settings, fixed in advance

| | |
| --- | --- |
| Tuning | 3 notes (seed 101) at 1, 3 and 10 assets, 6 rounds. Hedge: 12, 24 or 48 dates in all, and 16 or 48 bins. Sobol: about 1 or 3 dates per observation period |
| Tuning rule | One setting per method for every basket size: the highest geometric-mean speed-up |
| Comparison | 6 other notes (seed 202) at 1, 2, 3, 5 and 10 assets, 12 rounds, methods alternating |
| Paths | 16,384 per run. Sobol splits them into 2 separate point sets of 8,192 |
| Reference prices | 1,048,576 paths of the terminal control per case, on separate seeds |
| Limits | 1 thread for timed runs, 2 processes for the reference prices, 2 GB, 10 minutes |

**Amendment, after tuning and before any comparison run.** The tuning run (entry
002) picked 48 dates and 16 bins, the most dates and fewest bins offered. A best
setting at the edge means the baseline may be under-tuned, which would flatter ML
later. So 8 bins and 96 dates are added, on the same tuning notes. The tuning rule
does not change.

**Correction, after the first comparison (entry 004).** That run is not used for the
ranking. Sobol worked in blocks of 8,192 paths and the others in blocks of 16,384.
With 10 assets the larger block falls out of the processor's cache and takes about
twice as long, so the baseline looked slow and Sobol looked fast. The run is repeated
with every method in blocks of 8,192, new path seeds, and 24 rounds, because Sobol's
variance rests on few point sets. Survival conditioning is left out: it lost by
more than 2× at every basket size from 2 up, and this cannot reverse that. Speed-ups
also get a 95% bootstrap interval over the six notes.

Fitting time for the hedge is reported separately and is not in its speed-up.

## Pass rule

R1 passes if:

1. with one asset, payoffs equal the engine's path by path on the five frozen
   notes;
2. every method agrees with the exact grid price on those notes, and perfectly
   correlated assets price like one asset;
3. in the comparison, no method's mean differs from the reference price by more
   than the 5%-overall limit, corrected for all 120 combinations.

Tests 1 and 2 are in `test_r1.py` and passed before this plan was committed.

The best method at each basket size is the one with the highest geometric-mean
speed-up. It becomes the bar for R2.

## Predictions

- The regression hedge is best at 1 asset, by 3× or more.
- Its gain shrinks as assets are added, to below 2× at 10.
- Survival conditioning is slower than the baseline, because it cannot use the
  final-price controls.
- Sobol gives 1.5× to 3× and depends least on the number of assets.

## Findings

Not run yet.
