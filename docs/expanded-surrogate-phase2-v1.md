# Expanded surrogate training: Phase 2

Phase 2 asks two focused questions:

1. Can the models cover the high-volatility and high-dividend markets observed
   in the live research campaign without losing accuracy in the original
   domain?
2. Does exposing the shape of the market term structure improve a
   path-dependent pricing surrogate?

The Phase 1 pricing teacher and balanced LightGBM algorithm remain fixed.
Inverse-variance weights are not used because Phase 1 rejected that hypothesis.
Phase 2 trains a flat-feature control and a curve-aware candidate on exactly
the same contracts, paths, and labels.

This remains research-only work. It cannot package a serving artifact, approve
a model, change shadow traffic, or alter the reference price in the
application.

## The experiment in one picture

```text
same sampled contract + same piecewise market
                       |
        same Phase 1 replicated Sobol label
                       |
              +--------+--------+
              |                 |
       flat averages       quarter buckets,
       used by v2          event-state summaries
              |                 |
        flat control       curve-aware model
              +--------+--------+
                       |
        compare core and extended regimes
```

## Finance lecture: why curve shape can change a note price

The old feature vector gives the learner a maturity-equivalent risk-free rate,
dividend yield, and volatility. These numbers reproduce the total carry and
variance accumulated by maturity.

For a payoff that depends only on the final underlier level, those totals can
contain much of the relevant information under deterministic GBM. A Phoenix or
reverse convertible is path dependent: it checks the underlier before
maturity.

Consider two one-year volatility curves:

```text
Curve A: 20%, 20%, 20%, 20%
Curve B: 10%, 10%, 26.46%, 26.46%
```

Both have 20% maturity-equivalent volatility because their average variance is
the same. They do not imply the same distribution after three months. A
Phoenix with a three-month autocall observation can therefore have different
early-redemption probabilities under the two curves.

The same argument applies to rates and dividends. Early forward carry changes
the risk-neutral distribution at early coupon and autocall dates, while later
carry affects the remaining path.

## ML lecture: lossy features and sufficient information

Feature engineering is a compression problem. The raw market curve contains
many segment values. A learner needs a fixed-length vector, so the curve must
be summarized.

The v2 summary is lossy:

```text
four rate segments       -> one average rate
four dividend segments   -> one average dividend yield
four volatility segments -> one RMS volatility
```

Different curves can map to the same three numbers. The learner sees identical
inputs paired with different prices, which looks like irreducible label noise
even though the missing information exists.

Phase 2 adds 42 common market features:

- Four quarter-bucket rates.
- Four quarter-bucket dividend yields.
- Four quarter-bucket RMS volatilities.
- Back-minus-front slopes for rate, dividend, and volatility.
- Rate, dividend, and volatility accumulated to the first contract event.
- Three pricing-state values at each of the product's eight possible event
  slots: cumulative log drift, cumulative standard deviation, and discount
  factor. Contracts with fewer events repeat their maturity state in the unused
  slots.

At an event time `t`, the extra state is

```text
log_drift(t) = integral[r - q - 0.5 * sigma^2] dt
sqrt_variance(t) = sqrt(integral[sigma^2] dt)
discount_factor(t) = exp(-integral[r] dt).
```

Under deterministic GBM, the first two values describe the risk-neutral log
distribution at that event and the third values its cashflows. They are closer
to economically sufficient features than raw curve points alone.

The bucket and event-state calculations integrate the market object. They
therefore work for the live calibration's arbitrary segment dates, not only
for four-segment training curves. Quarter buckets retain information between
widely spaced events, which is useful for the reverse convertible's monitored
knock-in.

The original flat features remain in the vector. This gives LightGBM both the
global level and the local shape instead of asking a decision tree to
reconstruct every useful average.

## ML lecture: domain shift and stratified sampling

A model is interpolating when it predicts between conditions represented in
training. It is extrapolating when a feature falls outside that domain.
Tree-based models are particularly unreliable extrapolators because a tree's
prediction becomes constant beyond its outermost split.

The earlier domain stopped at 50% volatility and 4% dividend yield. The live
campaign observed higher values, including high-volatility equities and a
high-distribution bond ETF. Phase 2 expands the research market domain:

| Market input | Earlier domain | Phase 2 domain |
|---|---:|---:|
| Risk-free rate | 0%-7% | -1%-10% |
| Dividend yield | 0%-4% | 0%-8% |
| Volatility | 10%-50% | 6%-90% |

Simply sampling the wider box uniformly would waste many examples in unlikely
corners and reduce density in the useful core. Phase 2 uses a mixture:

- Core markets preserve the original range.
- High-volatility markets target volatility extension.
- High-dividend markets target dividend extension.
- Joint-tail markets test both together.
- Rate-tail/low-volatility markets cover the remaining boundary.

Development is 65% core and 35% extended. Validation, development evaluation,
and the fresh audit are split 50/50 so both behaviours are measured with enough
examples. Reports include core, extended, incumbent-domain, expanded-only, and
individual-regime metrics. A good global average cannot conceal a serious tail
failure.

## Controlled experimental design

Both Phase 2 candidates receive:

- The same sampled contracts.
- The same piecewise markets.
- The same Monte Carlo paths and replicated Sobol labels.
- The same development, validation, evaluation, and audit split.
- The same balanced L1 LightGBM parameters.
- No uncertainty sample weighting.

The flat control uses the existing v2 feature schema. The curve-aware candidate
adds the 42 term-structure and event-state features. Their error difference is
therefore a feature ablation. Phoenix grows from 20 to 62 inputs and the
reverse convertible from 14 to 56.

The incumbent v2 model is also evaluated for context. Predictions outside its
declared training domain are explicitly labelled extrapolations; the real
shadow runtime would reject those requests rather than serve them.

| Item | Phase 2 choice |
|---|---|
| Products | Phoenix v3 and barrier reverse convertible v1 |
| Development / validation / evaluation / audit | 4,000 / 600 / 400 / 400 contracts per product |
| Development mixture | 65% core / 35% extended |
| Validation, evaluation, and audit mixture | 50% core / 50% extended |
| Label grid | 252 steps plus exact contract event dates |
| Development/validation label paths | Eight Sobol replications x 128 = 1,024 |
| Evaluation label paths | Eight Sobol replications x 512 = 4,096 |
| Learner | Fixed balanced LightGBM L1 |
| Candidates | Flat control and curve-aware |
| Serving effect | None |

At 4,000 development cases, the 65% core share contains 2,600 examples. That
slightly exceeds Phase 1's 2,500-case development set, so domain expansion does
not obtain its tail coverage by simply removing training density from the
original market region.

## Programming lecture: preventing experiment drift

The production-parity label implementation now lives in
`src/final/expanded_surrogate_labels.py`. Phase 1 and Phase 2 call the same
function for event grids, Sobol seed splitting, path simulation, discounting,
and confidence intervals. Sharing this mechanism prevents two experiments that
claim to use the same teacher from slowly acquiring different implementations.

Other reproducibility controls include:

- Deterministic, exact regime allocation before shuffling.
- Separate dataset and label seeds for every split and product.
- Versioned label, feature, domain, and experiment protocols.
- Serialized contract and market inputs for every label.
- Both flat and curve feature matrices stored beside the labels.
- Checksum-verified label caching that can rebuild a new feature protocol from
  stored contract and market payloads without rerunning Monte Carlo.
- Content-addressed dataset and candidate IDs.
- Immediate persistence of each completed split.
- Atomic JSON and model writes.
- Stable experiment identity that excludes timestamps, latency, and paths.
- A validation-only selection rule followed by a separately seeded audit that
  is marked as unused for selection.
- Explicit `research_only`, `runtime_approved = false`, and
  `runtime_artifact_created = false` fields.

## Deliberate limits

- Phase 2 does not change the product-term domains or add a new payoff.
- It does not model volatility skew, stochastic volatility, jumps, or credit
  risk.
- The expanded ranges are research coverage, not a statement that one model is
  suitable for every equity-like underlier.
- It does not modify the shadow runtime feature extractor or frontend. That
  integration requires a separately accepted model and feature-schema review.
- The development evaluation was used while refining the feature experiment,
  so it is diagnostic rather than sealed promotion evidence. The separately
  seeded audit is the honest final check.

## Run it

A small wiring check:

```powershell
python -m src.final.expanded_surrogate_phase2 `
  --development-samples 16 `
  --validation-samples 12 `
  --evaluation-samples 12 `
  --audit-samples 12 `
  --paths-per-replication 8 `
  --evaluation-paths-per-replication 16 `
  --audit-paths-per-replication 16 `
  --label-replications 2 `
  --trees 5
```

The canonical Phase 2 study:

```powershell
python -m src.final.expanded_surrogate_phase2
```

Generated datasets, candidates, and reports live under
`data/expanded_surrogate_phase2/` and are not committed.

## Measured result

The final run has experiment ID
`sha256:b9179aaa4c0fd9017dbbee91923367436c5e07e79c22bb30536f4c1db35c1b13`.
Generating the original six canonical label splits took 1,032.97 seconds. The
fresh audits took 48.3 seconds for Phoenix and 46.9 seconds for the reverse
convertible; rebuilding event-state features and fitting from cached labels
kept iteration cheap without changing the teacher.

### Validation selected the curve-aware candidate

The predeclared rule required the curve-aware model to match or improve the
flat control's MAE and P95 error on overall, core, extended, and expanded-only
validation slices. Both products passed.

| Product and validation model | MAE | P95 absolute error |
|---|---:|---:|
| Phoenix flat control | 0.01578 | 0.04460 |
| Phoenix curve-aware | **0.01356** | **0.03978** |
| Reverse convertible flat control | 0.01447 | 0.03711 |
| Reverse convertible curve-aware | **0.01323** | **0.03296** |

Curve/event features reduced Phoenix validation MAE by 14.1% and P95 error by
10.8%. They reduced reverse-convertible validation MAE by 8.5% and P95 error by
11.2%.

### Fresh audit

| Product and audit model | MAE | P95 absolute error | R-squared |
|---|---:|---:|---:|
| Phoenix incumbent v2 extrapolation | 0.03417 | 0.11828 | 0.912 |
| Phoenix flat control | 0.01651 | 0.05032 | 0.979 |
| Phoenix curve-aware | **0.01343** | **0.03937** | **0.984** |
| Reverse convertible incumbent v2 extrapolation | 0.03452 | 0.11812 | 0.898 |
| Reverse convertible flat control | 0.01425 | **0.03959** | 0.984 |
| Reverse convertible curve-aware | **0.01358** | 0.04170 | **0.985** |

Phoenix confirmed both improvements on the audit. The reverse convertible
confirmed the MAE improvement, but its P95 error became 0.00212 worse than the
flat control and exceeded the historical 0.040 global threshold.

The aggregate results also conceal a remaining tail problem:

| Selected model audit slice | MAE | P95 absolute error |
|---|---:|---:|
| Phoenix core | 0.01152 | 0.03396 |
| Phoenix extended | 0.01533 | 0.04753 |
| Phoenix rate-tail / low-volatility | 0.03455 | 0.08414 |
| Reverse convertible core | 0.01302 | 0.04438 |
| Reverse convertible extended | 0.01413 | 0.04052 |
| Reverse convertible rate-tail / low-volatility | 0.02241 | 0.06622 |

The correct decision is:

- Keep the curve-aware Phoenix candidate as strong research evidence.
- Do not promote it until the rate-tail/low-volatility slice has enough focused
  data and passes a new audit.
- Reject reverse-convertible promotion in this round because its global P95
  gate and important slices did not pass.
- Keep both runtime and frontend behaviour unchanged.
