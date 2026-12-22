# Expanded surrogate training: Phase 3

The [error diagnosis](surrogate-error-diagnosis-v1.md) found that the Phase 2 surrogates were limited by their training budget, not by the method:

- more cases help, and at a fixed Monte Carlo cost many cheap labels beat a few precise ones;
- a larger learner helps once data is plentiful;
- curve features matter more as the data grows.

It also found that the rate-tail / low-volatility regime stays at about twice the core error.

Phase 3 applies those findings and asks the question the diagnosis could not answer: **does a model trained this way pass the original gates on a fresh sealed audit?**

The gates are MAE ≤ 0.015 and P95 absolute error ≤ 0.040, both judged at the upper end of a 95% bootstrap interval.

This is research only. It changes no serving artifact, registry entry or runtime behaviour. A pass makes a candidate eligible for a separate integration step: runtime curve features, then packaging, then shadow traffic.

## Data

Labels use the Phase 2 teacher: piecewise GBM with 252 steps plus exact event dates, and replicated scrambled-Sobol labels. Seeds are new and derived from one study seed.

| Set (per product) | Cases | Mixture | Paths per label |
|---|---:|---|---|
| Standard training chunks | 8 × 16,000 | 65% core / 35% extended, Phase 2 weights | 2 × 64 = 128 |
| Tail training chunk | 16,000 | rate-tail / low-volatility only | 2 × 64 = 128 |
| Validation | 2,000 | 50% core / 50% extended | 8 × 512 = 4,096 |
| Sealed audit | 2,000 | 50% core / 50% extended | 8 × 512 = 4,096 |

The training data form two arms of 128,000 cases each, at identical Monte Carlo cost:

- **Standard:** all eight standard chunks. About 3.5% of its cases are rate-tail.
- **Tail-enriched:** the first seven standard chunks plus the tail chunk. About 15.6% of its cases are rate-tail, about 4.4 times as many.

The validation and audit sets share the Phase 2 evaluation mixture, so the audit measures the same population the gates have always used.

## Candidates

Each arm is trained at every capacity in this grid, giving 10 fits per product:

| Leaves | Trees |
|---:|---:|
| 31 | 1,000 (Phase 2 baseline) |
| 63 | 2,000 |
| 127 | 1,000 |
| 127 | 2,000 |
| 255 | 1,000 |

Every fit uses:

- the Phase 2 balanced L1 LightGBM settings, apart from leaves and trees;
- the curve-aware features;
- a seed derived from the study seed.

## Serving limits (eligibility)

The diagnosis's best learner was 127 leaves × 4,000 trees, which would not fit the serving path. Production evaluates exported JSON trees in pure Python (`SafeTreeModel`) and refuses tree payloads over 32 MB. A candidate is therefore **eligible** only if both of these hold:

- **Size:** its exported tree payload, in the packager's canonical encoding, is at most 32,000,000 bytes.
- **Latency:** its single-row `SafeTreeModel.predict` p95 latency is at most **3.0 ms**. This is measured over 500 validation rows after a warm-up, on the study machine.

  For reference, the current shadow model measures 1.07 ms at p95 inside a 2.73 ms runtime. The 3.0 ms budget leaves room for that roughly 1.7 ms of overhead under the 5 ms runtime gate.

## Selection (validation only)

1. Drop every ineligible candidate.
2. Select the eligible candidate with the lowest overall validation MAE. A tie goes to the lower latency.

The audit is not consulted for selection.

## Tail enrichment (secondary hypothesis)

At the selected capacity, compare the two arms on validation using a paired bootstrap of per-case absolute error.

**H5:** tail enrichment is supported if both of these hold:

- the rate-tail slice MAE difference (tail-enriched − standard) has a 95% CI entirely below zero;
- overall validation MAE rises by no more than 2%.

H5 is reported whichever arm is selected.

## Sealed audit (the decision)

1. Open the audit once per product, through the audit ledger, for the selected candidate only. The candidate ID hashes the exported trees, the arm and the capacity.
2. Before scoring, check that the exported trees reproduce LightGBM's predictions on 128 audit rows to within 1e-12.
3. Compute 95% iid percentile-bootstrap intervals (2,000 resamples) for audit MAE and P95 error.

| Verdict | Condition |
|---|---|
| **PASS** | Both upper bounds are at or below the thresholds, and the candidate is eligible. |
| **FAIL** | Anything else. A failed audit is not reopened, and a new attempt needs a new sealed audit. |

Core, extended and per-regime audit slices are reported without gates, so a passing average cannot hide a weak regime.

## Reproduce

```powershell
python -m src.final.expanded_surrogate_phase3
```

- Labels and the selected models are cached under `data/expanded_surrogate_phase3/`, which is gitignored.
- The report is written to `final/research_candidates/expanded_surrogate_phase3.json`.
- The ledger entries are appended to `final/research_candidates/audit_ledger.jsonl`.

## Results

**Run details**

- Ran on 2026-12-20: 1,146 s to generate labels on 10 processes, then 312 s for the 20 fits and the two audits.
- Report: `final/research_candidates/expanded_surrogate_phase3.json`.
- Each audit was opened exactly once (first opening, recorded in the ledger).
- The exported trees matched LightGBM to within 0.0 (exactly) on the parity rows.

### Both products pass their sealed audit

| Product | Selected candidate | Audit MAE (95% CI) | Audit P95 (95% CI) | Verdict |
|---|---|---|---|---|
| Phoenix v3 | standard arm, 127 leaves × 2,000 trees | 0.00614 (0.00587–0.00643) | 0.0175 (0.0158–0.0187) | **PASS** |
| Reverse convertible | tail-enriched arm, 255 leaves × 1,000 trees | 0.00552 (0.00531–0.00576) | 0.0157 (0.0143–0.0165) | **PASS** |

Every upper bound clears its gate with room to spare: MAE upper bounds sit at 38–43% of the 0.015 threshold, and P95 upper bounds at 41–47% of 0.040.

The audit mixture includes the extended markets, so it is harder than the core-only production re-audit. For comparison, the Phase 2 curve-aware candidates scored the following on their audits, and the error is now 54–59% lower:

| Product | Phase 2 audit MAE | Phase 2 audit P95 |
|---|---:|---:|
| Phoenix | 0.0134 | 0.039 |
| Reverse convertible | 0.0136 | 0.042 |

Audit MAE is about 4% above validation MAE for both products (Phoenix 0.00590 → 0.00614, reverse convertible 0.00528 → 0.00552). That is the small optimism expected from selecting on validation.

The audit labels carry a mean standard error of 0.0015 (Phoenix) and 0.0010 (reverse convertible), so part of the measured error is teacher noise.

### Audit slices

| Slice | Cases | Phoenix MAE / P95 | Reverse convertible MAE / P95 |
|---|---:|---|---|
| Core | 1,000 | 0.0056 / 0.0157 | 0.0053 / 0.0157 |
| High volatility | 400 | 0.0061 / 0.0154 | 0.0058 / 0.0138 |
| High dividend | 250 | 0.0073 / 0.0213 | 0.0059 / 0.0183 |
| Joint high vol / dividend | 250 | 0.0057 / 0.0143 | 0.0060 / 0.0162 |
| Rate-tail / low volatility | 100 | **0.0102 / 0.0306** | 0.0048 / 0.0160 |

- Every slice of both products is below the gate thresholds.
- Phoenix's rate-tail slice is still about 1.8× its core error. The reverse convertible's is now the best of its slices.

### H5: tail enrichment helped one product

The comparison is at each product's selected capacity, on the validation set's 100 rate-tail cases.

| Product | Rate-tail MAE change (95% CI) | Overall MAE change | H5 |
|---|---|---|---|
| Reverse convertible | −0.0023 (−0.0033 to −0.0013) | −0.8% | **supported** |
| Phoenix | +0.0001 (−0.0011 to +0.0013) | +2.0% | not supported |

For Phoenix, tail enrichment helped the tail at some other capacities, for example 255 × 1,000: rate-tail MAE 0.0061 against 0.0077. It did not help at the selected one. The Phoenix tail error is therefore not explained by sparse sampling alone.

### Serving limits shaped the choice

All 20 candidates fit under the 32 MB payload limit. Two failed the 3.0 ms latency budget:

| Product | Candidate | Predict p95 |
|---|---|---:|
| Phoenix | standard 63 × 2,000 | 3.18 ms |
| Reverse convertible | tail-enriched 127 × 2,000 | 3.14 ms |

Identical model sizes in the other arm measured 2.36 ms and 2.82 ms. Single-machine p95 timing is therefore noisy at the level of about ±0.5 ms near the budget.

### Integration constraints the eligibility rules did not cover

| Property | Selected models | Current shadow artifact |
|---|---|---|
| Phoenix predict p95 | 2.91 ms | 1.07 ms |
| Compressed artifact | 5.9 MB each | 0.68 MB |
| Uncompressed tree payload | 28.7–28.9 MB | – |
| Memory once loaded | about 105 MB each | – |
| JSON load time | about 1.4 s each | – |

- **Latency headroom.** Phoenix's 2.91 ms leaves little room under the budget on this desktop, and the production host is likely slower.
- **Memory.** Running both models adds about 210 MB of resident memory to the API process.

A smaller candidate gives up little accuracy. Phoenix standard 127 × 1,000 reaches validation MAE 0.00616, against the selected model's 0.00590. It measured 2.18 ms with a 14.3 MB payload. It was not audited, so it carries no sealed claim.

### Conclusion

**Yes, with the right training budget, gradient-boosted surrogates match the Monte Carlo teacher within the original gates.** On a fresh sealed audit of 2,000 cases per product, both products clear MAE and P95 with upper bounds below half of each threshold. They run at about 2–3 ms per single-row prediction in pure Python. The [follow-up study](surrogate-vs-monte-carlo-v1.md) measures that speed against Monte Carlo at matched accuracy.

The changes that got there came from the diagnosis:

- 32 times more training cases, at one eighth of the paths per label;
- a larger learner;
- curve features;
- for the reverse convertible, tail-enriched sampling.

Before any serving change, integration still needs:

- runtime curve features in the shadow feature extractor;
- latency and memory measured on the production host;
- a decision between each selected model and a cheaper alternative that would need its own sealed audit.
