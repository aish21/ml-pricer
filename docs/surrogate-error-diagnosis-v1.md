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

**Run details**

- Ran on 2026-12-20: 861 s to generate labels on 10 processes, then 252 s of training.
- Report: `final/research_candidates/surrogate_error_diagnosis.json`.
- No sealed audit was opened.

**Sanity check.** At 4,000 cases with curve features, Phoenix test MAE is 0.0132. Phase 2 measured 0.0136 on validation and 0.0134 on its audit. So this pipeline reproduces the earlier result.

**Scope of the numbers.** Every figure below is on the diagnostic test set, averaged over 3 repeats.

- The test set is 50% core and 50% extended markets.
- Its labels carry a mean standard error of 0.0015 (Phoenix) and 0.0010 (reverse convertible). That adds roughly 0.001 to every measured MAE.

### Every hypothesis is supported

| Rule | Phoenix v3 | Reverse convertible |
|---|---|---|
| H1: 32k vs 4k cases | MAE −36% (paired Δ −0.0048, CI −0.0052 to −0.0043) | MAE −40% (Δ −0.0051, CI −0.0056 to −0.0047) |
| H2: 32k × 128 paths vs 4k × 1,024 | supported (Δ −0.0044, CI −0.0049 to −0.0040) | supported (Δ −0.0050, CI −0.0055 to −0.0045) |
| H3: 127 leaves, 4,000 trees vs baseline | MAE −19% (Δ −0.0016, CI −0.0019 to −0.0013) | MAE −18% (Δ −0.0015, CI −0.0018 to −0.0012) |
| H4: flat − curve gap, 4k → 32k | 14.4% → 20.2% (repeat spread 3.4 pts) | 2.9% → 11.6% (repeat spread 5.2 pts) |

### E1: learning curve (curve features, 1,024-path labels)

| Cases | Phoenix MAE | Phoenix P95 | Reverse convertible MAE | Reverse convertible P95 |
|---:|---:|---:|---:|---:|
| 1,000 | 0.0197 | 0.0588 | 0.0202 | 0.0564 |
| 2,000 | 0.0161 | 0.0477 | 0.0165 | 0.0457 |
| 4,000 | 0.0132 | 0.0386 | 0.0130 | 0.0356 |
| 8,000 | 0.0109 | 0.0310 | 0.0103 | 0.0284 |
| 16,000 | 0.0094 | 0.0270 | 0.0088 | 0.0234 |
| 32,000 | 0.0085 | 0.0232 | 0.0078 | 0.0213 |

- Error falls roughly as n^−0.43 for both products and has not levelled off at 32,000 cases.
- The fitted floor c is about 0.005 for Phoenix and 0.004 for the reverse convertible. This describes the baseline learner only; it is not a ceiling on what is achievable.

### E2: one Monte Carlo budget, four splits

| Cases × paths per label | Phoenix MAE | Reverse convertible MAE |
|---|---:|---:|
| 4,000 × 1,024 | 0.0132 | 0.0130 |
| 8,000 × 512 | 0.0109 | 0.0103 |
| 16,000 × 256 | 0.0097 | 0.0089 |
| 32,000 × 128 | **0.0087** | **0.0080** |

All four rows cost the same Monte Carlo budget. Using it on many cheap labels cuts error by about a third compared with Phase 2's few precise labels.

The learner averages label noise across neighbouring cases. It cannot recover shape in parts of the input space it never sees.

### E3: capacity at 32,000 cases

| Leaves, trees | Phoenix MAE / P95 | Reverse convertible MAE / P95 | Phoenix train MAE |
|---|---|---|---:|
| 31, 1,000 (Phase 2) | 0.0085 / 0.0232 | 0.0078 / 0.0213 | 0.0072 |
| 127, 1,000 | 0.0073 / 0.0211 | 0.0068 / 0.0190 | 0.0039 |
| 127, 4,000 | **0.0069 / 0.0195** | **0.0064 / 0.0179** | 0.0024 |

Training error falls faster than test error, so the larger models are starting to overfit. They still generalise better than the baseline at this data size.

### Where the error is

At 32,000 cases the rate-tail / low-volatility regime is still the worst slice:

| Product | Rate-tail / low-vol MAE | Core MAE |
|---|---:|---:|
| Phoenix | 0.0181 | 0.0077 |
| Reverse convertible | 0.0125 | 0.0071 |

It improves with more data, but stays about 2× the core error. This regime is only 3.5% of the development mixture: 10% of the 35% extended share.

This study does not separate the two likely causes:

- the regime is sparsely sampled;
- prices may be harder to learn in low-volatility markets, because barrier outcomes switch more abruptly there.

### What this means

- **The gap to the gates was a training-budget problem, not a limit of the method.**
  - The baseline learner, given more cheap data, falls from 0.013 to 0.008 MAE.
  - A larger learner reaches 0.0064–0.0069 MAE and 0.018–0.020 P95. That is under half of each threshold (0.015 MAE, 0.040 P95).
  - These are diagnostic numbers. Any claim still needs a fresh sealed audit.
- **Phase 2's budget was spent the wrong way round.** The next training set should use many more cases with about 128 paths each.
- **Term-structure features become more valuable as data grows.** The next round should keep them, not revisit the flat schema.
- **The tail regime needs targeted sampling.** More uniform data will not fix it efficiently.
- **The results answer "where to spend effort", not "how good can it get".**
  - The experiments vary one factor at a time, so the combined effect of more cases and more capacity is not measured.
  - Nothing beyond 32,000 cases was tested.
  - The paired intervals resample test cases but not model seeds. Across repeats the spread is at most 0.0005 at 4,000 cases and above, far below the effects reported.
