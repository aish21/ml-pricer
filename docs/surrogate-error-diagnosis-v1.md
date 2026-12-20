# Surrogate error diagnosis

The shadow surrogates miss their accuracy gates: the gate needs MAE ≤ 0.015 and P95 absolute error ≤ 0.040 at the upper end of the 95% confidence interval. The production re-audit measured:

| Product | MAE | P95 error |
|---|---:|---:|
| Phoenix v3 | 0.0147 (95% CI 0.0134–0.0161) | 0.041 |
| Reverse convertible | 0.0147 (95% CI 0.0128–0.0168) | 0.039 |

This study asks *why*, before anyone tries to fix it.

The study is diagnostic. It trains no serving candidate and opens no sealed audit. Its findings decide what the next training round changes.

## What is already ruled out

- **Noise in the evaluation labels.** The re-audit labels have a mean standard error of about 0.0005, roughly 25 times smaller than the model error.
- **Missing term-structure information as the main cause.** Phase 2 added 42 curve and event-state features. They cut validation MAE by only 8–14% (see [Phase 2](expanded-surrogate-phase2-v1.md)), and about 0.013 of error remains.

## Hypotheses

| ID | Hypothesis | What would support it |
|---|---|---|
| H1 | **Too little data.** 4,000 training cases are too few for a function with about 10 inputs and discontinuities at the barriers. | Test error keeps falling as the number of training cases grows. |
| H2 | **Label precision versus case count.** At a fixed Monte Carlo budget, more cases with fewer paths each beat fewer, more precise cases. | Error at (32,000 cases × 128 paths) is below error at (4,000 × 1,024). |
| H3 | **Learner capacity.** The fixed LightGBM configuration underfits once data is plentiful. | A larger model improves error at 32,000 cases. |
| H4 | **The flat summary is a floor.** The gap between flat and curve features grows with more data, because flat features cannot resolve differences that more data would reveal. | The flat − curve MAE gap widens as the number of cases increases. |

## Data

All data come from the Phase 2 sampler and teacher, unchanged:

- piecewise GBM with 252 steps plus the exact event dates;
- replicated scrambled-Sobol labels;
- the Phase 2 market regimes.

Seeds are new and derived from one study seed, so no case overlaps any earlier split.

**Training pool, per product**

- 32,000 cases, generated as 8 chunks of 4,000.
- 65% core markets and 35% extended markets.
- Each label averages 8 independent replications of 128 Sobol paths, so 1,024 paths in total. The 8 replication means are stored.

**Diagnostic test set, per product**

- 2,000 cases: 50% core and 50% extended.
- Each label uses 8 × 512 = 4,096 paths.
- This set is evaluated many times during this study. It is **not** a sealed audit and supports no promotion claim. Any later model must still pass a fresh sealed audit.

## Experiments

Unless an experiment says otherwise:

- Every fit uses the Phase 2 balanced L1 LightGBM parameters with the curve-aware features.
- Each configuration is repeated 3 times. Each repeat uses its own seed for both the training subsample and the model.

**E1, learning curve (H1, H4)**

- Training sizes: n ∈ {1k, 2k, 4k, 8k, 16k, 32k}.
- Each size is trained with both flat and curve features, using 1,024-path labels.
- Reported per fit:
  - test MAE and P95 error, overall and per regime;
  - training MAE.
- A curve MAE(n) = a·n^(−b) + c is fitted to the curve-feature means. It is used only to describe the trend, not as a forecast.

**E2, fixed label budget (H2)**

- Every configuration uses the same 4.1 million paths, split as (n, paths per label):
  - (4,000, 1,024)
  - (8,000, 512)
  - (16,000, 256)
  - (32,000, 128)
- Each label averages the first k replication means. A subset of scrambled-Sobol replications is still an unbiased estimate, so no new Monte Carlo is needed.

**E3, capacity (H3)**

- At n = 32,000, compare three settings:
  - 31 leaves, 1,000 trees (the baseline);
  - 127 leaves, 1,000 trees;
  - 127 leaves, 4,000 trees.

Every comparison between two models uses a paired bootstrap of the per-case difference in absolute error on the shared test set, with 2,000 resamples and 95% confidence. The paired intervals use the first repeat of each configuration.

## Decision rules (fixed before running)

| Rule | Condition |
|---|---|
| H1 supported | At 32,000 cases, curve-feature MAE is at least 15% below its value at 4,000, and the paired 95% CI of the difference excludes zero. |
| H2 supported | (32,000 × 128) beats (4,000 × 1,024) with a paired CI that excludes zero. H2 is *rejected* if (4,000 × 1,024) wins with a CI that excludes zero. Otherwise the result is inconclusive. |
| H3 supported | The better larger model improves MAE by at least 5% over the baseline at 32,000 cases, with a paired CI that excludes zero. |
| H4 supported | Define the relative gap as (flat MAE − curve MAE) / flat MAE, computed for each repeat. H4 is supported if the mean gap at 32,000 cases exceeds the mean gap at 4,000 by more than the larger of the two max − min ranges across repeats. |

What each outcome means for the next training round:

- **H1:** scale up the training set.
- **H2:** spend the Monte Carlo budget on more cases rather than more paths.
- **H3:** tune the learner.
- **H4:** improve the features.
- **None supported:** the error is structural, and the next step is a different target, such as learning a correction to a cheap analytic approximation.

## Reproduce

```powershell
python -m src.final.surrogate_error_diagnosis
```

Labels are cached under `data/surrogate_error_diagnosis/`, which is gitignored. The report is written to `final/research_candidates/surrogate_error_diagnosis.json`.

## Results

To be filled in from the report after the run.
