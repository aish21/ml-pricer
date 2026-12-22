# Shadow surrogate

The app can run a sealed-audit LightGBM surrogate beside the Monte Carlo
reference for the Phoenix contract. This collects evidence; it is not a
pricing promotion. The API always returns the Monte Carlo price, and no code
path can promote the model automatically.

## Runtime boundary

At the [`research-v1`](https://github.com/aish21/ml-pricer/tree/research-v1)
tag, `python -m src.final.expanded_shadow_artifact` read the trained
`model.joblib`, exported its trees to deterministic compressed JSON, proved
prediction parity, and wrote the pinned registry under
`final/shadow_artifacts/`.

The backend image contains the safe tree export but does not contain the pickle,
joblib, LightGBM, or scikit-learn. At load time it checks the registry pin,
artifact ID, contract version, feature order, tree shape, size limits, runtime
policy, and SHA-256 checksum.

The artifact ID covers the model but not the rest of the manifest, so the
registry (schema `expanded-shadow-registry-v2`) also pins `manifest_checksum`:
the SHA-256 of the manifest's canonical JSON. Editing the feature domain,
schedule policy or audit record without re-pinning makes the artifact
`unavailable`. Canonical JSON keeps the check stable across line-ending
conversion on checkout.

The verification, feature and domain code lives in
`src/final/expanded_shadow_runtime.py`, so the API and the campaign score the
same verified model with the same features.

## Rollout controls

The shadow has a kill switch and a sample rate, both off by default:

```powershell
$env:PHOENIX_V3_SHADOW_ENABLED="true"
$env:PHOENIX_V3_SHADOW_SAMPLE_RATE="0.05"
$env:EXPANDED_SURROGATE_TELEMETRY_ENABLED="true"
```

`EXPANDED_SURROGATE_TIMEOUT_MS` defaults to 25 ms. Sampling is deterministic for
the contract and frozen market ID, so retrying the same request does
not randomly move in and out of the sample.

Inference fails closed. A disabled, unsampled, incompatible, out-of-domain,
corrupt, timed-out, or failed model returns a shadow status only. It does not
fail pricing and does not modify `price`, `pricing_method`, the Monte Carlo
confidence interval, or diagnostics.

## Eligible requests

The shadow runs only beside reference-engine prices, that is, price requests
that send `n_paths` or neither field. Its telemetry compares against the
reference engine's price, error and latency. A request with an accuracy target
(see [accuracy-budgeted pricing](accuracy-budgeted-pricing.md)), which is what
the web app sends, reports the shadow as `disabled`. The evidence campaign
prices with the reference engine and is unaffected.

The model covers USD equity-like underliers (`equity`, `etf`, or `index`)
inside the numeric training ranges recorded in its manifest, with evenly spaced
observations and a linear autocall step-down. Other valid contracts are fully
priced by Monte Carlo and simply excluded from the evidence.

"Evenly spaced" allows each date to sit up to 7 calendar days or 10% of one
period (whichever is smaller) from the even grid, with the last date on
maturity. That admits term-sheet schedules rolled to business days without
admitting a differently shaped schedule.

## Production-teacher re-audit

The pinned artifact was audited in expanded experiment v2 on flat markets
and 64-step labels. The re-audit (`python -m src.final.expanded_shadow_reaudit`
at the `research-v1` tag) scored it on 400 fresh cases: piecewise curves, the 252-step production grid
with exact event dates, 16,384 Sobol paths per label, and the runtime tree
walker. All 400 cases fell inside the runtime domain.

| Product | Original MAE / P95 | Re-audit MAE (95% CI) | Re-audit P95 (95% CI) | Runtime P95 latency |
| --- | --- | --- | --- | --- |
| Phoenix v3 | 0.0141 / 0.0385 | 0.0147 (0.0134-0.0161) | 0.0410 (0.0363-0.0468) | 2.7 ms |

The teacher change costs little in point accuracy, but the artifact does not
clear the 0.015 MAE and 0.040 P95 gates once the interval is counted. It is a
shadow-collection artifact and remains one.

## Evidence and replay

Telemetry is stored in a bounded SQLite database and includes product and
contract versions, artifact ID, symbol, market date, error, latency, domain
utilization, market regime, payoff region, and frozen market/contract inputs.

Read-only endpoints:

- `GET /api/v2/phoenix/shadow/status`
- `GET /api/v2/phoenix/shadow/metrics`
- `GET /api/v2/phoenix/shadow/readiness`

Controlled replay endpoint:

- `POST /api/v2/phoenix/shadow/replay?limit=100`

Replay re-evaluates the currently pinned artifact against stored frozen inputs;
it does not write telemetry or change runtime policy.

## Daily out-of-time campaign

The evidence campaign avoids depending on sporadic website traffic. Interactive
comparisons remain visible for diagnostics, but they never advance the review
gates. The campaign freezes one two-year research-market calibration for each
underlier, then applies the same versioned contract grid to that snapshot:

- 12 Phoenix cases per underlier, covering broad, first-autocall,
  final-autocall, coupon, and knock-in regions; and
- 4,096 Monte Carlo paths per reference label, with the exact seed, snapshot,
  artifact, contract, and campaign IDs recorded.

The fixed universe is SPY, QQQ, GLD, TLT, USO, SMH, MSFT, NVDA, AMZN, TSLA,
META, and COIN. It deliberately mixes lower- and higher-volatility equities and
ETFs whose listed-option horizons can support the two-year calibration. One
complete run records 144 comparisons. Fourteen successful market days produce
2,016. Calibration failures are reported
and skipped rather than replaced with guessed market inputs, and any partial
run fails the workflow instead of being accepted as a complete evidence day.

Preview the immutable plan without using the network:

```powershell
python -m app.jobs.expanded_shadow_campaign --plan-only
```

Run the complete campaign:

```powershell
python -m app.jobs.expanded_shadow_campaign
```

For a smaller operational check, explicitly override the universe:

```powershell
python -m app.jobs.expanded_shadow_campaign `
  --underlier SPY:etf `
  --underlier AAPL:equity
```

The campaign stores immutable market calibrations in
`data/market_snapshots.sqlite3`, comparisons in
`data/expanded_shadow_observations.sqlite3`, and an atomic daily report under
`data/expanded_shadow_campaigns/`. A repeated run restores the frozen snapshots
and skips case IDs already in the evidence database.

The `Expanded shadow evidence` GitHub workflow can also run the campaign
manually. Its weekday schedule remains a no-op until the repository variable
`EXPANDED_SHADOW_CAMPAIGN_ENABLED` is set to `true`. GitHub-hosted runs restore
their prior SQLite state from the Actions cache and publish a portable evidence
artifact. They do not silently write into the deployed backend database. To
show campaign data in a deployed Evidence Lab, run the same command in a job
that shares the backend's persistent `data/` volume.

## Review gates

The evidence must include at least 2,000 observations, including
1,800 successful evaluations backed by at least 4,096 Monte Carlo paths, 10
symbols, 10 market dates spanning 14 days, a single matching pinned artifact,
and at least 100
examples in every required market-regime and payoff-region slice. The upper
bound of a 95% bootstrap interval, resampling whole symbols because rows on the
same underlier are correlated, must be at most 0.015 for live MAE and at most
0.040 for P95 absolute error. A point estimate that passes while its interval
straddles the threshold is reported as `ambiguous` and does not pass. P95
inference latency must be at most 5 ms, mean reference standard error at most
0.010, and the operational failure rate at most 0.5%.

The failure rate counts only requests inside the trained domain that then
timed out or errored. Requests outside the trained domain are reported
separately as `domain_coverage`, which is shown to the reviewer but not gated:
how much of the campaign the model should cover is a product decision, not an
accuracy one. The readiness decision always uses the full 100,000-row evidence
window.

Passing every gate produces only `ready_for_human_review`. It leaves
`runtime_eligible` and `automatic_promotion_permitted` false. A pricing-role
change would require a separate design, independent review, and explicit code
change.
