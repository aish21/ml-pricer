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

To be filled in from the report after the run.
