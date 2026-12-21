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
