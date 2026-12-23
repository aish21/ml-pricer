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

**R1 passes. The regression hedge is the bar for R2.** It is 1.7× to 2.3× faster
than the baseline at equal error, and its gain does not fade as assets are added.

Speed-up over the terminal control, geometric mean over 6 notes with a 95%
interval over notes (`results/005.json`, commit `8313196`):

| Assets | Regression hedge | Randomised Sobol | Hedge ÷ Sobol | Time to fit the hedge |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.04 (1.54–2.61) | 1.77 (1.52–2.13) | 1.15 (0.86–1.53) | 0.3 s |
| 2 | 1.70 (1.49–1.95) | 1.66 (1.45–1.95) | 1.02 (0.77–1.32) | 0.8 s |
| 3 | 2.00 (1.86–2.24) | 1.48 (1.26–1.78) | 1.35 (1.22–1.51) | 1.2 s |
| 5 | 2.22 (2.04–2.48) | 1.80 (1.38–2.37) | 1.23 (1.02–1.51) | 2.1 s |
| 10 | 2.28 (2.11–2.49) | 1.29 (1.06–1.57) | 1.77 (1.54–2.01) | 5.2 s |

With 1 and 2 assets the hedge and Sobol cannot be told apart. From 3 assets up the
hedge is ahead. Six notes is a small sample, so the intervals are rough.

Survival conditioning scored 0.91 at 1 asset and 0.35 to 0.43 at 2 to 10
(`results/004.json`), and is dropped.

**Checks.** The path-by-path, exact-grid and perfect-correlation tests pass. The
largest bias statistic was 3.07 of a permitted 3.53 in entry 004, and 2.58 of
3.45 in entry 005.

**A mistake that was caught.** Entry 004 had Sobol winning at 10 assets with 3.6×.
Its smaller blocks fitted the processor's cache and the baseline's did not. With
equal blocks it is 1.3×.

**Predictions**

| Prediction | Outcome |
| --- | --- |
| The hedge is best at 1 asset, by 3× or more | **Wrong on size.** 2.0×, and level with Sobol |
| Its gain falls below 2× at 10 assets | **Wrong.** 2.3× |
| Survival conditioning is slower than the baseline | **Right** |
| Sobol gives 1.5–3× and depends least on basket size | **Mostly wrong.** 1.3–1.8×, lowest at 10 assets |

**What it means for R2**

1. R2 asks for 2× over the best classical method. That is now about 4× to 4.6× over
   the baseline with 3 or more assets.
2. A network's cost matters less in a bigger basket. The small network in R0 took about
   59 ns per path and date, or 2.8 µs a path over 48 dates. The baseline takes about
   1.5 µs a path for 1 asset and 14 µs for 10. A network for 10 assets would need
   more inputs, so this is a rough guide.
3. The hedge is limited by noise in its fit: finer bins and more dates did worse in
   tuning. A smooth model that shares information between bins and dates is
   where a network could gain.
