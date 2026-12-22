# Surrogate versus Monte Carlo: accuracy against cost

[Phase 3](expanded-surrogate-phase3-v1.md) showed that gradient-boosted surrogates pass the original accuracy gates on a sealed audit. Passing a gate does not show that a surrogate is worth using. Monte Carlo can always buy more accuracy with more paths, so the useful question is a trade-off:

**At the same accuracy, how much faster is the surrogate than Monte Carlo?**

The study answers it in two steps:

1. For each product, find the smallest Monte Carlo budget that is as accurate as the surrogate.
2. Compare the time that budget takes with the time the surrogate takes.

This is research only. It changes no serving artifact, registry entry or runtime behaviour.

## Data

The evaluation set for each product is 1,000 fresh cases, drawn with the Phase 2 evaluation mixture (50% core, 50% extended markets). Its seeds come from a new study seed. No case was used to train, select or audit a model.

Each case's **reference price** comes from the Phase 2 teacher with 16 independently scrambled Sobol replications of 4,096 paths: 65,536 paths per case, 16 times the audit labels. The mean reference standard error is reported. It sets a noise floor that every estimator's measured error includes.

## Estimators

All three are priced against the same model as the reference: piecewise GBM on 252 steps plus exact event dates.

| Estimator | What it is | Budgets (paths) |
|---|---|---|
| **Surrogate** | The Phase 3 audited model for each product, run through the production predictor (`SafeTreeModel`). Its exported trees must match the audited checksum, or the study stops. | – |
| **Pseudo-random Monte Carlo** | The production reference pricer: plain pseudo-random paths. Production prices with 2,000 paths by default. | 125, 250, 500, 1,000, 2,000, 4,000, 8,000, 16,000 |
| **Quasi-Monte Carlo** | The teacher's simulation with a single scrambled Sobol set. It is the most efficient Monte Carlo estimator in the repository. | 128, 256, 512, 1,024, 2,048, 4,096, 8,192, 16,384 |

Every Monte Carlo price uses its own seed, derived from the study seed, the product, the estimator, the case and the budget. Its errors are therefore independent of the reference's and of every other budget's.

## Accuracy

For each estimator at each budget:

- the MAE and P95 of absolute error against the reference, with 95% iid percentile-bootstrap intervals (2,000 resamples);
- the **paired MAE difference** from the surrogate, as the mean over cases of (Monte Carlo error − surrogate error), with a 95% bootstrap interval;
- MAE by market regime, to show where each estimator's error comes from.

A paired difference is read as follows:

| Interval of (Monte Carlo − surrogate) | Reading |
|---|---|
| Entirely above zero | The surrogate is more accurate. |
| Entirely below zero | Monte Carlo is more accurate. |
| Contains zero | Not distinguishable. |

## Matched budget

For each Monte Carlo estimator, the **matched budget** is the smallest budget at which Monte Carlo is not significantly less accurate than the surrogate. That is the first budget where the paired interval's lower bound is at or below zero.

The next budget down is, by construction, significantly less accurate than the surrogate. The matched budget is therefore the cheapest Monte Carlo that the data cannot show to be worse. If no budget qualifies, the report says the surrogate is not matched within the grid.

## Cost

Timing uses the first 200 evaluation cases. The cases are in random order, so this is a random sample. All timing:

- runs in one process, after all labelling has finished;
- is single-threaded, including LightGBM (`num_threads=1`);
- follows a warm-up on five cases;
- is reported as the p50 and p95 per case.

| Estimator | What is timed |
|---|---|
| Monte Carlo | One complete pricing call: time grid, shocks, paths, payoff and mean. |
| Surrogate, serving path | Feature computation from the market and contract, then one `SafeTreeModel.predict`. This is how production would serve it. |
| Surrogate, native single row | Feature computation, then LightGBM's compiled predictor on one row. |
| Surrogate, native batch | Features for all 1,000 cases and one LightGBM call over them, divided by 1,000. The median of 3 repeats. This is the cost of pricing a book of trades. |

**Speedup** at the matched budget is the Monte Carlo p50 time divided by the surrogate p50 time, for each surrogate mode.

Timings are from the study machine, not the production host. Ratios between estimators are more portable than the absolute times.

## Pre-registered claim

**C1: the surrogate against production's default.** The paired MAE difference against pseudo-random Monte Carlo at 2,000 paths classifies the surrogate as more accurate, not distinguishable, or less accurate than what production prices today.

## Expectations, written before the run

A short probe on 10 cases, which did not touch the evaluation set, gave these timings:

- pseudo-random Monte Carlo: about 15 ms at 2,000 paths;
- quasi-Monte Carlo: about 9 ms at 128 paths and 24 ms at 1,024;
- surrogate features: under 0.1 ms.

The audit labels' standard error at 4,096 Sobol paths was 0.0010–0.0015. From this I expect:

- quasi-Monte Carlo to match the surrogate at 256–512 paths;
- pseudo-random Monte Carlo to match it at 1,000–4,000 paths;
- the serving-path speedup to be under 10×, because pure-Python tree walking costs about 2–3 ms;
- the native batch speedup to exceed 100×.

These expectations do not change any rule above.

## What this does not measure

- **Model risk.** Every estimator prices the same model, so the study says nothing about whether that model is right.
- **Error bars.** Monte Carlo reports its own standard error, and the surrogate does not. The study compares accuracy, not the ability to report uncertainty.
- **Greeks.** Sensitivities by bumping cost several prices each and are out of scope.

## Reproduce

```powershell
python -m src.final.surrogate_vs_monte_carlo
```

- It needs the Phase 3 models under `data/expanded_surrogate_phase3/`.
- Reference labels are cached under `data/surrogate_vs_monte_carlo/`, which is gitignored.
- The report is written to `final/research_candidates/surrogate_vs_monte_carlo.json`.

## Results

**Run details**

- Ran on 2026-12-21 on a 12-thread AMD desktop (Windows 11).
  - References and Monte Carlo estimates took 1,527 s on 10 processes.
  - Timing and analysis took 310 s in one process.
- Report: `final/research_candidates/surrogate_vs_monte_carlo.json`.
- Figure: `docs/figures/surrogate-vs-monte-carlo.svg`, drawn by `python -m src.final.surrogate_vs_monte_carlo_chart`.
- Both models loaded with exactly their audited tree checksums.
- The reference standard error is 0.00035 (Phoenix) and 0.00022 (reverse convertible). That is under a fifteenth of the surrogate's error.

![Error against cost per price for the surrogate and both Monte Carlo estimators](figures/surrogate-vs-monte-carlo.svg)

### The surrogate's accuracy replicates

| Product | MAE (95% CI) | P95 (95% CI) | Sealed audit MAE |
|---|---|---|---|
| Phoenix | 0.00592 (0.00555–0.00628) | 0.0169 (0.0150–0.0188) | 0.00614 |
| Reverse convertible | 0.00528 (0.00498–0.00559) | 0.0144 (0.0133–0.0157) | 0.00552 |

On 1,000 fresh cases per product, with a reference 16 times more precise than the audit's, the error is within the audit's intervals. It is slightly lower, as expected with less reference noise.

### The surrogate is worth about 500–1,000 pseudo-random paths

The paired MAE difference is (Monte Carlo − surrogate). A positive value means the surrogate is more accurate.

| Product | Estimator | Last budget where the surrogate is better | Matched budget |
|---|---|---|---|
| Phoenix | Pseudo-random | 500: +0.0012 (+0.0007 to +0.0018) | **1,000**: −0.0006 (−0.0011 to −0.0001) |
| Phoenix | Quasi-MC | 128: +0.0027 (+0.0020 to +0.0033) | **256**: −0.0008 (−0.0013 to −0.0003) |
| Reverse convertible | Pseudo-random | 500: +0.0008 (+0.0004 to +0.0013) | **1,000**: −0.0010 (−0.0014 to −0.0006) |
| Reverse convertible | Quasi-MC | none | **128**: +0.0003 (−0.0001 to +0.0008), not distinguishable |

At every pseudo-random matched budget, Monte Carlo is already significantly more accurate. The true crossover therefore lies between 500 and 1,000 paths for both products.

### C1: production's default is more accurate than the surrogate

At 2,000 pseudo-random paths, Monte Carlo is significantly more accurate for both products:

| Product | Monte Carlo MAE / P95 | Surrogate MAE / P95 | Paired difference (95% CI) |
|---|---|---|---|
| Phoenix | 0.0037 / 0.0115 | 0.0059 / 0.0169 | −0.0022 (−0.0027 to −0.0018) |
| Reverse convertible | 0.0031 / 0.0094 | 0.0053 / 0.0144 | −0.0022 (−0.0025 to −0.0018) |

The surrogate is therefore **not** a like-for-like replacement for what production prices today. At its own accuracy it replaces about a quarter to a half of the default budget.

### Speedup at the matched budget

| Product | Estimator (matched budget, p50) | Pure Python, current serving path | Native, single row | Native, batch |
|---|---|---:|---:|---:|
| Phoenix | Pseudo-random (1,000 paths, 7.8 ms) | 3.6× | 34× | 40× |
| Phoenix | Quasi-MC (256 paths, 10.1 ms) | 4.6× | 44× | 51× |
| Reverse convertible | Pseudo-random (1,000 paths, 7.6 ms) | 4.0× | 38× | 46× |
| Reverse convertible | Quasi-MC (128 paths, 8.6 ms) | 4.5× | 43× | 52× |

The surrogate's p50 times are 2.16 / 1.90 ms (pure Python), 0.23 / 0.20 ms (native single row) and 0.20 / 0.17 ms (native batch per case), for Phoenix and the reverse convertible respectively.

Because the pseudo-random crossover lies below 1,000 paths, these speedups are upper bounds for that estimator. At 500 paths, where the surrogate is still more accurate, Monte Carlo takes 4.3 / 4.2 ms. Pseudo-random Monte Carlo between 500 and 1,000 paths is also the cheapest Monte Carlo of equal accuracy, because quasi-MC costs more at this accuracy (see below). Against it, the speedups are:

| Product | Pure Python, current serving path | Native, single row | Native, batch |
|---|---:|---:|---:|
| Phoenix | **2.0–3.6×** | **19–34×** | **22–40×** |
| Reverse convertible | **2.2–4.0×** | **21–38×** | **25–46×** |

The higher quasi-MC speedups in the first table come from quasi-MC's fixed cost, not from the surrogate.

### What explains the numbers

- **Pure-Python tree walking is about 90% of the serving cost.** The same 2,000 trees take about 0.2 ms in LightGBM's compiled predictor, against about 2 ms in `SafeTreeModel`. Feature computation is under 0.05 ms.
- **Batching barely helps.** Each case must traverse every tree, so per-call overhead is not the bottleneck.
- **Quasi-MC has a fixed cost.** Scrambled Sobol generation in about 255 dimensions makes 128 paths cost 8.6 ms, against 2.1 ms for 125 pseudo-random paths. At the surrogate's accuracy, the two Monte Carlo estimators therefore cost about the same.
  - Quasi-MC pulls ahead when more accuracy is wanted. For the reverse convertible at MAE ≈ 0.0011, quasi-MC needs 2,048 paths (35 ms) and pseudo-random needs 16,000 (105 ms).
- **Monte Carlo converges at its textbook rates.**
  - Across a 128× range of budgets, pseudo-random error falls 10.6× (Phoenix) and 11.5× (reverse convertible), against √128 ≈ 11.3.
  - Quasi-MC error falls 14× for both products, about N^−0.54. The gain is modest because these payoffs have barriers and are monitored daily over many steps.
  - The surrogate has no such dial: its accuracy is fixed by its training budget.
- **The errors come from different places.**
  - Monte Carlo error grows with volatility. At 2,000 paths its extended-market error is 1.4–1.6× its core error.
  - The surrogate's weakest slices are where its training data is thin: Phoenix rate-tail (0.0082) and high-dividend (0.0077) markets.

### Expectations against outcomes

| Expectation, written before the run | Outcome |
|---|---|
| Quasi-MC matches at 256–512 paths | Partly: 256 for Phoenix, 128 for the reverse convertible |
| Pseudo-random matches at 1,000–4,000 paths | Yes, at the low end: 1,000, with the crossover below it |
| Serving-path speedup under 10× | Yes: 3.6–4.6× at the matched budget |
| Native batch speedup over 100× | **No: 40–52×.** I assumed per-call overhead dominated, but tree traversal does. |

### Conclusion

**The surrogate matches Monte Carlo, but only cheap Monte Carlo.** Its accuracy equals about 500–1,000 pseudo-random paths or 128–256 Sobol paths. That is less accurate than production's 2,000-path default.

- **On today's serving path,** the surrogate is about 2–4.5× faster than Monte Carlo of the same accuracy. That is too little to justify replacing a 15 ms Monte Carlo call that also reports its own error bar.
- **With a compiled predictor,** the speedup is about 20–40× against the cheapest Monte Carlo of equal accuracy. That would make the surrogate useful where many indicative prices are needed and an error of about 0.005 is acceptable, for example scenario grids or screening.
- **To match production's default as well,** the surrogate needs roughly half its current error. The diagnosis measured error falling about 36–40% for 8× more training cases, roughly cases^−0.2. Extrapolating that rate, which was not measured this far out, halving the error would take about 20× more training cases.

Neither step is taken here. Both would need their own pre-registered study.
