# Accuracy-budgeted pricing design

Status: approved 2026-12-22. Step 3 of the project direction, after the web app (PR #17).

## Why

Today a caller asks for a number of Monte Carlo paths. Nobody wants paths;
they want a price that is accurate enough, soon enough. A desk asks for "this
note to within a tenth of a cent, in under half a second". This step lets the
caller state that directly: a target accuracy and a deadline. The service
works out how much simulation that takes, stops as soon as the target is met,
and reports the accuracy it actually achieved.

The original plan routed between three engines: the ML surrogate for
indicative prices, adaptive Monte Carlo for firm prices, and the reference
run. Measurement on 2026-12-22 removed the surrogate from the router:

| Engine | Error at the 95th percentile | Time |
| --- | --- | --- |
| LightGBM surrogate (re-audit, `docs/shadow-surrogate.md`) | 0.041 | 2.7 ms |
| Monte Carlo, about 16 paths | 0.04 (95% half-width) | under 1 ms |
| Monte Carlo, 2,000 paths | 0.0036 | 18 ms |
| Monte Carlo, 20,000 paths (today's cap) | 0.0011 | 179 ms |

Monte Carlo reaches the surrogate's accuracy faster than the surrogate runs,
so a cost-based router would never choose it. Including the surrogate would
add code that never runs. It stays shadow-only, and the write-up records
why, with these numbers. This makes the cost study's finding (the surrogate
is worth only 500 to 1,000 paths) operational.

That leaves speed as the lever. Tight targets need many paths: ±0.0005 needs
about 100,000, roughly one second on today's engine and five times the
current cap. A profile at 20,000 paths shows where the time goes:

- 52% generating normal draws with numpy's legacy `RandomState.randn`.
- About 40% building the full path matrix (20,000 × 256 levels, 41 MB) with
  `cumsum` and `exp`, though the payoff only needs observation-date levels
  and the running minimum.

## Goals

1. A price request can carry an accuracy target and a deadline instead of a
   path count. The response states the achieved 95% half-width, the paths
   used, why it stopped, and whether the target was met.
2. A new fast Monte Carlo engine prices the same model and the same payoff
   as the reference engine, several times faster per path. Every speed-up is
   measured on its own.
3. Variance reduction (antithetic paths and a control variate) is kept only
   where it measurably reduces the paths needed.
4. The stopping rule is statistically honest: across many seeds, the true
   price lies within the reported half-width about 95% of the time. This is
   checked, not assumed.
5. CI fails if the fast engine gets slower relative to the reference engine,
   disagrees with it, or loses its coverage.
6. The web app asks for accuracy, not paths.

## Non-goals

- The ML surrogate in the pricing path. It stays shadow-only.
- Moving diagnostics, scenarios or risk to the new engine. They keep the
  reference engine and its common random numbers. The web app already
  labels details that come from a different run.
- Quasi-Monte Carlo (Sobol). Its error estimate needs randomised
  replicates, which complicates sequential stopping. It is a later option
  once the simpler engine is measured.
- GPUs, multiple processes, or a job queue. One request runs in one thread
  inside the existing compute limit (`MAX_CONCURRENT_COMPUTE`, 4 slots).

## Anti-goals

- A reported accuracy that is not real. If the deadline arrives first, the
  response says the target was not met. It never presents a best effort as
  a met target.
- Changing any existing seeded result. Fixed-path requests, the golden file
  `unittests/golden/phoenix-single-v3.json`, diagnostics and risk return
  exactly what they return today.
- Speed claims without a benchmark behind them, or a dependency added for a
  gain the benchmark does not show.
- Letting one request monopolise the shared server.

## Approaches considered

1. **Accuracy-budgeted Monte Carlo, surrogate shadow-only (chosen).** This
   puts the effort into the engine that wins on every target, and the
   honest negative result about the surrogate becomes part of the story.
2. **A three-engine router including the surrogate.** This was rejected by
   measurement: the router would never select the surrogate. It would also
   need a per-request error bound the surrogate cannot give, because only
   its audited error distribution is known.
3. **Replace the reference engine outright.** One engine is simpler, but it
   changes every seeded result, breaks the frozen golden file, and moves
   diagnostics and risk off their common random numbers in the same step.
   Rejected: too much risk for the gain.

## The API

`POST /api/v2/phoenix/price` accepts either `n_paths` (today, unchanged) or
an `accuracy` object, never both:

```json
{ "market": {...}, "contract": {...}, "seed": 42,
  "accuracy": { "half_width": 0.001, "deadline_ms": 500 } }
```

- `half_width` is the target 95% confidence half-width, in price per 1 of
  notional. Bounds: 0.0002 to 0.05.
- `deadline_ms` is the compute budget, measured inside the engine from its
  start. Bounds: 50 to 2,000. The default is 1,000.
- Sending both `n_paths` and `accuracy` returns 422. Sending neither keeps
  today's default, 2,000 reference paths.

An accuracy request uses the new engine. The shadow surrogate runs only
beside reference-engine prices, because its telemetry compares against the
reference engine's price, error and latency. On an adaptive price,
`surrogate_shadow` reports status `disabled`, with a reason saying so.
*(My call: live shadow sampling is off by default, and the campaign
evidence is unaffected.)* The response keeps every existing field, sets `pricing_method` to `monte_carlo_adaptive`, and adds an
`accuracy` block:

```json
"accuracy": { "target_half_width": 0.001, "achieved_half_width": 0.00097,
              "target_met": true, "stopped_by": "target",
              "n_paths": 24576, "batches": 4, "deadline_ms": 500,
              "elapsed_ms": 38, "engine_version": "phoenix-fast-mc-v1" }
```

`stopped_by` is `target`, `deadline` or `path_cap`. The path cap is
2,000,000, and memory stays bounded because paths are simulated in batches.
The top-level `n_paths`, `standard_error` and `confidence_interval` describe
the run that produced the price.

**Reproducibility.** Given the seed, the batch schedule and the stopping
test depend only on the simulated data. A request stopped by its target
therefore returns the same price on any machine. Only a deadline stop
depends on machine speed, and `stopped_by` says so.

## The engine

New module beside the reference engine, `src/final/fast_engine.py`:

- **The same model and payoff.** It uses piecewise GBM with exactly
  integrated carry and variance, the same time grid (252 steps plus
  observation dates), and the same Phoenix rules, including memory coupons,
  seasoned state and discrete knock-in. It reuses `phoenix_contract`,
  `market` and `time_grid` as they are.
- **No full path matrix.** It steps through time for a batch, keeping only
  what the payoff needs: the level at each observation date and the running
  minimum for knock-in.
- **A modern generator.** It uses `numpy.random.Generator` (PCG64) seeded
  from the request seed. Its own seeded results are pinned in a new golden
  file for `phoenix-fast-mc-v1`.
- **Antithetic paths.** Each draw Z is paired with −Z. The estimator and
  its standard error use pair means as the independent samples.
- **A control variate.** It is the discounted underlier level at maturity,
  whose expectation under the model is known exactly. The coefficient is
  estimated on the first batch and then held fixed, so later batches stay
  unbiased.
- **Sequential stopping.**
  1. A first batch of 4,096 paths runs.
  2. Batches then double in size.
  3. After each batch the engine checks 1.96 × standard error against the
     target. The target can stop the run only from the second batch on.
     *(My call: stopping on a lucky small sample makes the interval too
     narrow, and a minimum of two batches limits that bias.)*
  4. Before a batch, it stops if that batch's predicted time (from the
     measured time per path) would overrun the deadline.
  5. The first batch always runs, even if it passes a short deadline.
  `n_paths` counts both paths of each antithetic pair.
- **Compiled kernel: decided by measurement.** Build the numpy version
  first and benchmark it. Add Numba only if a compiled kernel is at least
  2× faster again on the CI runner. The result and the decision go in the
  write-up either way. If Numba is added, compilation is cached at build
  time so the first request does not pay for it.

## Proof and benchmarks

The tests and their fixes are decided now, before any result is seen.
Seeds are never changed to make a test pass. *(My call: this is the same
research discipline as the cost study.)*

- **Agreement.** On a fixed set of k contracts (at least the golden case, a
  seasoned note, and memory coupons on and off), the fast and reference
  engines must agree at high path counts. Each contract is checked at the
  Bonferroni level, 1 − 0.05/k (for k = 4, z ≈ 2.50), so the whole set
  holds at 95% and a correct engine rarely fails one by chance.
- **Coverage.** Price 400 seeds of one contract and compare each result with
  a high-precision reference: about 10 million paths, computed once with the
  reference engine in chunks and stored with its seed.
  - The contract and target are chosen so that a typical run needs at least
    three batches, for example volatility 0.35 at ±0.001. Otherwise the test
    would never exercise the stopping rule.
  - The share of results within their reported half-width must be at least
    0.92, and the Wilson 95% interval is reported.
  - A seeded run makes this deterministic, so it cannot flake.
  - If coverage fails, the pre-agreed fix is to raise the minimum number of
    batches to three. If it still fails, the shortfall is reported in the
    write-up and the question comes back to the user. The threshold is not
    lowered.
- **Speed.** A benchmark script reports paths per second for both engines
  and the paths saved by each variance reduction, one change at a time. The
  CI gate compares the two engines on the same runner, a ratio that does
  not depend on runner speed. The ratio is set from the measured result
  minus a 30% margin.
- **The write-up.** `docs/accuracy-budgeted-pricing.md` covers the method,
  the benchmark tables, the coverage result, the Numba decision, and the
  surrogate exclusion with its numbers.

## The web app

- **Accuracy replaces "Simulation paths".** The choices are ±0.005, ±0.002
  (default), ±0.001 and ±0.0005. The deadline is fixed at 1,000 ms and not
  shown.
- **The price card** shows "± 0.00097 (95%) · 24,576 paths · 38 ms". When
  the target is not met it adds a visible note, for example "Target ±0.0005
  not reached in 1 s; this is the best estimate."
- **Details** request fixed reference runs as today. Diagnostics use
  `min(paths used, 5,000)`. The Risk tab uses `min(paths used, 10,000)`,
  today's maximum, so the Greeks are no noisier than now. *(My call.)* The
  note under the card says the details come from a separate run and gives
  its path count.
- **Reproduce** shows the accuracy request body, as sent.
- The generated API types, msw fixtures and browser-test fixtures are
  updated to match.

## Left to the builder

- The control variate's exact form, if a measurably better one is found. It
  must have a known expectation, and the choice goes in the write-up.
- The first batch size and growth factor, within the reproducibility rule
  above.
- The benchmark script's layout and the exact CI speed ratio, following the
  margin rule above.
- The copy on the price card, within the rules above.
