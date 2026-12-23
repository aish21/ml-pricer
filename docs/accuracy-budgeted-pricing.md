# Accuracy-budgeted pricing

A price request can state how accurate the price must be and how long it may
take, instead of how many Monte Carlo paths to run. The service adds paths until
the target is met, then reports the accuracy it achieved, the paths it used and
why it stopped. A new streaming engine, `src/final/fast_engine.py`, serves these
requests. The reference engine still serves path-count requests, and every
seeded result it returned before this change is unchanged.

Design: [accuracy-budgeted pricing](design/2026-12-22-accuracy-budgeted-pricing.md).
All measurements were taken on 2026-12-22.

## Results at a glance

| Question | Answer |
| --- | --- |
| How much faster is the new engine per path? | 2.64× the reference engine's throughput (2.51–2.85 across runs) |
| How much faster is a ±0.001 price, end to end? | 6.68× and 6.18× faster than the reference engine on two test notes, both engines meeting ±0.001 |
| Does it price the same note? | Yes: the same payoffs, to 1e-12, on the same draws, and agreement with 2,000,000-path references on 4 contracts |
| Is the reported accuracy real? | Yes: a 10,000,000-path reference price fell within the reported 95% half-width in 388 of 400 runs, and in 385 of 400 when stop times vary |
| Was Numba added? | No. The single-threaded kernel was about 2× faster, but a whole request only an estimated 1.46× |
| Does the ML surrogate route any prices? | No. Monte Carlo matches the deployed shadow model's accuracy faster than the model runs |

## The request

`POST /api/v2/phoenix/price` takes either `n_paths` or an `accuracy` object:

```json
{ "market": {...}, "contract": {...}, "seed": 42,
  "accuracy": { "half_width": 0.002, "deadline_ms": 1000 } }
```

- `half_width` is the target 95% confidence half-width, in price per 1 of
  notional, from 0.0002 to 0.05.
- `deadline_ms` is the time allowed from when the request reaches the server,
  including any wait for a compute slot, from 50 to 2,000 ms. It defaults to
  1,000. A request that cannot start in time gets a 503
  ([serving under load](serving-under-load.md)).
- Sending both `n_paths` and `accuracy` returns 422. Sending neither prices
  2,000 reference-engine paths, as before.

The response keeps every existing field, sets `pricing_method` to
`monte_carlo_adaptive`, and adds an `accuracy` block. This one is the web app's
default request on its saved SPY market:

```json
"accuracy": { "target_half_width": 0.002, "achieved_half_width": 0.0007372139759013927,
              "target_met": true, "stopped_by": "target",
              "n_paths": 12288, "batches": 2, "deadline_ms": 1000,
              "queued_ms": 1, "elapsed_ms": 27, "engine_version": "phoenix-fast-mc-v1" }
```

`queued_ms` is the time before computing began and `elapsed_ms` is compute time.
`stopped_by` is exactly one of `target`, `deadline` or `path_cap`.
`target_met` is true only when the run stopped on its target, so a deadline
stop is never presented as a met target. The shadow surrogate does not run on
adaptive prices: its telemetry compares against the reference engine.

## The method

### Same model, no path matrix

The engine prices the same model and payoff as the reference engine:

- piecewise GBM with carry and variance integrated exactly over each step;
- the same time grid, 252 steps plus every observation date;
- the same Phoenix rules: conditional and memory coupons, step-down autocalls,
  seasoned state and discrete knock-in.

The reference engine builds a full path matrix: 20,000 × 256 levels, 41 MB, at
its 20,000-path cap. The payoff needs only the level at each observation date
and the running minimum for knock-in. So the fast engine steps a batch of paths
through time and settles each observation as it is reached. Per path it keeps
the current level, the running minimum, coupon and autocall present values, an
active flag and the memory-coupon balance. Memory grows with the batch size,
not with the number of steps.

A profile of the reference engine at 20,000 paths, taken for the design,
found 52% of its time in numpy's legacy `RandomState.randn`, and about 40% in
building the path matrix. The fast engine removes the matrix and draws from
`numpy.random.Generator` (PCG64), seeded from the request seed. Measured one
change at a time, each makes plain Monte Carlo about 1.6× faster (see
[where the speed-up comes from](#where-the-speed-up-comes-from)).

### Variance reduction

- **Antithetic pairs.** Each batch draws half its normals and reuses them
  negated for the other half. The pair means are the independent samples for
  the estimate and its standard error. `n_paths` counts both paths of a pair.
- **A control variate.** The control is the discounted underlier level at
  maturity, `C = D(0,T) S_T`. Its expectation under the model is known exactly:
  `E[C] = S_0 exp(-∫ q(u) du)` over `[0, T]`. Each sample is
  `Y - β (C - E[C])`. The coefficient `β = cov(Y, C) / var(C)` is estimated on
  the first batch and then held fixed, so every later batch is unbiased; only
  the first batch carries the small bias of a coefficient estimated on its own
  samples. If the control does not vary at all, `β` is 0.

### The stopping rule

1. The first batch runs 4,096 paths.
2. Batches then double in size, up to 262,144 paths a batch.
3. After each batch, the engine pools the batches' means and squared
   deviations and compares the 95% half-width, 1.96 × standard error, with the
   target. The target can stop the run only from the second batch on, so a
   lucky small first sample cannot end it with too narrow an interval.
4. Before each later batch, it predicts that batch's time from the measured
   time per path. If the batch would overrun the deadline, the run stops.
5. The first batch always runs, even past a short deadline.
6. The run stops at 2,000,000 paths whatever happens.

The batch schedule depends only on these constants. In cumulative paths it is
4,096, 12,288, 28,672, 61,440, 126,976, 258,048, 520,192, then 262,144 more
per batch up to 2,000,000. A target stop therefore needs at least 12,288 paths.

### Reproducibility

Given the seed, the batches and the stopping test depend only on the
simulated data, never on the clock. A run stopped by its target or by the path
cap therefore returns the same price on another machine, to floating-point
rounding, unless a slower machine reaches the deadline first; the golden test
below pins it to 1e-12, and passes on Windows and on CI's Linux. A deadline stop depends on how fast the machine is,
and `stopped_by` says so.

The engine's seeded output is pinned in a frozen golden file,
`unittests/golden/phoenix-fast-mc-v1.json`. Seed 42 and target ±0.002 on the
golden-baseline note give price 1.0073901462535269, standard error
0.0004658847027972487, 12,288 paths in 2 batches, stopped by target. The test
checks the price and standard error to 1e-12. A change to any of these values
is a new `engine_version`, not an edit to the file.

## Speed

### Machine

AMD Ryzen 5 7600 (6 cores, 12 threads), 31.1 GB RAM, Windows 11 Pro,
Python 3.12.7, numpy 1.26.4. Each timing covers the whole pricing call and is
the best of 5 after one warm-up. Seed 42.

The two notes are a one-year note with four observations (autocall 1.05,
coupon barrier 1.0, knock-in 0.7, coupon 2%) on a flat market with rate 0.03
and no dividend: the default at volatility 0.20, and the same note at
volatility 0.35.

### Throughput

The reference engine runs 20,000 paths. The fast engine runs a fixed 262,144
paths with both variance reductions on.

| Note | Reference paths/s | Fast paths/s | Fast / reference |
| --- | ---: | ---: | ---: |
| default, vol 0.20 | 150,363 | 396,244 | 2.64 |
| vol 0.35 | 153,166 | 404,309 | 2.64 |

Across four runs of the benchmark the ratio ranged from 2.51 to 2.85, about
±6%. Run it with `python benchmarks/fast_engine.py`.

### Where the speed-up comes from

The fast engine makes two independent changes: the streaming kernel in place
of the path matrix, and PCG64 in place of the legacy generator. The benchmark's
"Speed-up by change" section times each on its own. All three runs are plain
Monte Carlo on 20,000 paths, with no variance reduction, seed 42. The middle
run feeds the streaming kernel the legacy `RandomState.randn` draws the
reference engine uses, so the first step changes everything but the
generator, and the second changes only the generator.

From one run of the full benchmark on 2026-12-22, on the machine above, later
than the tables before it:

| Note | Reference engine | Kernel, legacy draws | Kernel, PCG64 draws | Kernel gain | Generator gain | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default, vol 0.20 | 128.1 ms | 81.1 ms | 51.8 ms | 1.58 | 1.57 | 2.47 |
| vol 0.35 | 129.7 ms | 83.8 ms | 52.8 ms | 1.55 | 1.59 | 2.46 |

The two changes contribute about equally, about 1.6× each and about 2.5×
together. The throughput table's 2.64× is not their product alone: there the
fast engine also runs antithetic pairs, which draw half the normals, on
262,144-path batches.

### Variance reduction, one change at a time

Each row is a fixed 200,000-path run. "Paths needed" scales the run to a
±0.001 half-width: `n_paths × (half-width / 0.001)²`. "Time to target" is paths
needed × time per path.

Default note, vol 0.20:

| Reduction | Half-width | Paths needed | Time per path (µs) | Time to target (ms) | Time cut vs plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain | 0.000351 | 24,695 | 2.810 | 69.4 | 0% |
| antithetic only | 0.000321 | 20,622 | 2.161 | 44.6 | 35.8% |
| control variate only | 0.000302 | 18,258 | 2.797 | 51.1 | 26.4% |
| both | 0.000188 | 7,034 | 2.271 | 16.0 | 77.0% |

Vol 0.35:

| Reduction | Half-width | Paths needed | Time per path (µs) | Time to target (ms) | Time cut vs plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain | 0.000731 | 106,929 | 2.806 | 300.0 | 0% |
| antithetic only | 0.000600 | 72,016 | 2.249 | 162.0 | 46.0% |
| control variate only | 0.000587 | 68,927 | 2.831 | 195.2 | 34.9% |
| both | 0.000416 | 34,602 | 2.244 | 77.7 | 74.1% |

**Decision: keep both.** The bar, set before measuring, was a cut of at least
10% in time to target on both notes. Each reduction clears it on its own, and
each still pays when added on top of the other:

| Added | Default note | Vol 0.35 |
| --- | ---: | ---: |
| antithetic, on top of the control variate | 68.7% | 60.2% |
| control variate, on top of antithetic | 64.1% | 52.0% |

On the default note most of the antithetic gain is speed, not variance. Paths
needed fall only 16.5%, but time per path falls about 23%, because a pair needs
one set of draws. Together the two reductions cut paths needed by 71.5% on the
default note and 67.6% at vol 0.35.

### A ±0.001 price, end to end

The benchmark's last section prices each note to ±0.001 with both engines.
These are direct engine calls, not API requests.

- **Fast engine:** an adaptive run to ±0.001 with no deadline. It has to find
  its own path count.
- **Reference engine:** a 20,000-path pilot (seed 43) measures the payoff's
  standard deviation, and the timed run (seed 42) is given, up front, the path
  count that implies for ±0.001. On the default note that count is beyond the
  API's 20,000-path cap.

Knowing the path count in advance favours the reference engine. Times are the
best of 5 after one warm-up. They come from a later run of the full benchmark
than the tables above, on the same machine; timings vary between runs, the
throughput ratio by about ±6%.

| Note | Reference paths | Reference half-width | Reference time | Fast paths | Fast batches | Fast half-width | Fast time | Reference / fast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default, vol 0.20 | 25,582 | 0.000993 | 166.4 ms | 12,288 | 2 | 0.000766 | 24.9 ms | 6.68 |
| vol 0.35 | 108,692 | 0.000990 | 713.3 ms | 61,440 | 4 | 0.000746 | 115.3 ms | 6.18 |

Both engines met ±0.001 on both notes. The fast engine overshoots the target,
because batches double. At vol 0.35 it needs about 34,600 paths but stops at
the end of the 61,440-path batch. Even so it finishes the price about six
times sooner.

### Numba: measured, not added

The spec allowed a compiled kernel only if it was at least 2× faster again.
A spike in a throwaway environment (numba 0.68.1) rewrote the streaming
kernel in Numba with the same arithmetic, and timed one 262,144-path batch of
255 steps on the same draws. Its payoffs and terminal levels were
bit-identical to the numpy kernel's. Times are the range over the later,
stable runs. The first run (best of 5) is left out whole: its numpy time on the
default note was an outlier, 541.8 ms against 416–423 ms in every later run,
and its single-thread kernels measured 1.73–2.35×. The lowest, 1.73×, was the
step-outer layout at vol 0.35, below the range in the table.

| Kernel | Time for one batch | vs numpy kernel |
| --- | ---: | ---: |
| numpy (`simulate_payoffs`) | 416–423 ms | 1× |
| Numba, one thread, best layout | 209–215 ms | 1.96–2.02× |
| Numba, 12 threads | 36.6–38.0 ms | 11.0–11.5× |

Drawing the batch's normals takes about 240 ms, and Numba does not speed that
up. So for a whole request the serial kernel gives roughly 1.46×. **That figure
is an estimate**: the kernel time plus the measured time for the draws, not a
measured end-to-end run.

Numba was not added, for three reasons:

1. **The parallel kernel breaks the spec.** One request runs in one thread,
   inside the server's shared compute limit of 4 slots.
2. **The serial kernel's gain is too small where it counts.** It sits on the
   2× line for the kernel alone, and gives an estimated 1.46× for a request.
3. **The anti-goal forbids it.** No dependency is added for a gain the
   benchmark does not show.

### The CI speed gate

CI runs `python benchmarks/fast_engine.py --check 1.8` and fails if the fast
engine's throughput falls below 1.8× the reference engine's on either note.
Both engines run on the same runner in the same job, so a slow or busy runner
slows both alike. The gate is the measured 2.64 minus a 30% margin
(2.64 × 0.7 = 1.848, rounded down).

The 2.64 was measured on Windows with Python 3.12. CI runs Linux with
Python 3.11. On the pull request's first CI run (2026-12-22, numpy 1.26.4) the
gate measured 3.96 on the default note and 3.98 at vol 0.35, so it holds there
with a wider margin, and the gate stays at 1.8.

## Correctness

### The same rules on the same draws

The settlement rules exist twice: in the reference ledger (`payoffs.py`) and in
the streaming kernel (`fast_engine.py`). A test feeds both the same normal
draws on 5 contracts and requires identical discounted payoffs and terminal
levels, to an absolute 1e-12:

- the golden-baseline note;
- memory coupons with two coupons unpaid and a seasoned reference level;
- a note already knocked in;
- step-down autocall barriers;
- a two-year note with monthly observations.

### Agreement with high-precision references

Each reference price pools 2,000,000 reference-engine paths, run in chunks of
20,000 with their own seeds. The references are frozen in
`unittests/golden/phoenix-high-precision-reference.json`. The fast engine then
runs 500,000 paths with seed 2026. It must agree with each reference within
z × the combined standard error, where z = 2.4977 is the Bonferroni level for 4
contracts. All 4 agree at once, on a level that holds the whole set at 95%.

| Contract | Reference price | Fast price | Difference | Tolerance | Difference / tolerance |
| --- | ---: | ---: | ---: | ---: | ---: |
| golden baseline | 1.00751 | 1.00738 | 0.00013 | 0.00025 | 0.54 |
| seasoned, memory, 2 unpaid | 0.89802 | 0.89800 | 0.00002 | 0.00037 | 0.04 |
| new issue, memory | 0.99269 | 0.99271 | 0.00002 | 0.00022 | 0.10 |
| knocked in, step-down | 0.97554 | 0.97573 | 0.00019 | 0.00027 | 0.70 |

All four passed on the first run. No seed, z or path count was changed.

### Coverage of the stopping rule

Stopping when an estimate looks accurate enough can make the interval too
narrow: a run that happens to see low variance stops early. So the claim "95%
half-width" was checked, not assumed. Each test prices 400 seeds of one note
(vol 0.35) and counts a run as covered when its price is within its reported
half-width of a 10,000,000-path reference (0.91935102567738, standard error
5.28e-5). The pass mark is a share of at least 0.92, fixed before the first
run.

| Scenario | Target | Seeds | Stops | Covered | Share | Wilson 95% interval |
| --- | --- | --- | --- | ---: | ---: | --- |
| 1 | ±0.001 | 0–399 | all 400 at batch 4 | 388 / 400 | 0.970 | 0.948–0.983 |
| 2 | ±0.0011 | 400–799 | 255 at batch 3, 145 at batch 4 | 385 / 400 | 0.9625 | 0.939–0.977 |

Every run in both scenarios stopped by its target. Neither needed the
pre-agreed fix (raising the minimum to three batches).

- **Scenario 1 barely tests optional stopping.** A pilot on disjoint seeds
  (10,000–10,019) showed a typical run needs at least three batches, as the
  spec required, so it was kept. But every run then stopped at batch 4 with
  61,440 paths. That is close to a fixed-sample test.
- **Scenario 2 makes stop times vary.** It was pre-registered after scenario 1's
  result was seen, and before any of its own. Its target was chosen by a pilot
  on disjoint seeds (20,000–20,039) that looked only at batch counts: ±0.0011
  stopped 22 of 40 pilot runs at batch 3, inside the pre-set window of 30–70%.
  The test also requires at least two distinct stop batches, so it fails loudly
  if an engine change makes stop times uniform again.
- **Runs that stop early lose no visible coverage.** Split by stop batch,
  scenario 2 covered 245 of 255 runs stopped at batch 3 (0.961, Wilson
  0.929–0.979) and 140 of 145 stopped at batch 4 (0.966, Wilson 0.922–0.985).
  This split was computed after the test had passed, so it is an observation,
  not a test.
- **Comparing against an estimated reference is conservative.** The reference
  has its own standard error, about 5e-5. That noise is independent of each
  run's error and adds to it, so it can only make the test harder to pass.

## Why the surrogate is not in the pricing path

The original plan routed between three engines: an ML surrogate for indicative
prices, adaptive Monte Carlo for firm ones, and the reference run. Measurement
removed the surrogate. Two different surrogates appear in this project, and
they should not be confused.

| | Research model ([README](../README.md)) | Shadow model ([Shadow surrogate](shadow-surrogate.md)) |
| --- | --- | --- |
| What it is | The Phase 3 LightGBM model from the cost study | The earlier v2 model, trained on flat markets and a 64-step grid |
| In the app | Not deployed | Runs in shadow, off by default; never changes a price |
| Average error (MAE) | 0.0059, 0.59% of notional | 0.0147 (re-audit) |
| Error at the 95th percentile | Not reported in the README | 0.041 (re-audit) |
| Monte Carlo of equal accuracy | 500–1,000 paths | About 20 paths for its average error, about 16 for its 95th percentile (scaled from the 2,000-path run); about 1 ms |
| Speed against that Monte Carlo | 2.0–3.6× faster in pure Python, 19–34× with the compiled predictor | Slower: 2.7 ms at the 95th percentile |

A router can only choose between engines the app actually runs, so the
argument is about the **shadow model**. Measured against it:

| Engine | Error at the 95th percentile | Time |
| --- | --- | --- |
| LightGBM shadow model (re-audit) | 0.041 | 2.7 ms |
| Monte Carlo, about 16 paths (scaled) | 0.04 (95% half-width) | about 1 ms |
| Monte Carlo, 2,000 paths | 0.0036 | 18 ms |
| Monte Carlo, 20,000 paths (the path-count cap) | 0.0011 | 179 ms |

For Monte Carlo, the error at the 95th percentile is its 95% half-width. The
Monte Carlo rows use the reference engine.

The 16- and 20-path counts were not run for accuracy. They scale the
2,000-path half-width by √n, and for the average error they use the fact that
Monte Carlo's mean absolute error is √(2/π), about 0.8, times its standard
error. Their time is measured: the benchmark's "Small runs" section timed the
reference engine at 1.02–1.04 ms for 16 and 20 paths on both notes (best of 5,
2026-12-22, the machine in [Speed](#machine)).

Monte Carlo reaches the shadow model's accuracy faster than the model runs, so
a cost-based router would never choose it, and including it would add code
that never runs. An accuracy request also needs a bound on each price's error.
A surrogate cannot give one, because only its audited error distribution is
known. The research model is more accurate, and faster than Monte Carlo of
equal accuracy, but it is not integrated: it needs runtime curve features, and
latency and memory measured on the production host. So the surrogate stays
shadow-only.

## In the web app

- An **Accuracy** select replaces "Simulation paths": ±0.005, ±0.002 (the
  default), ±0.001 and ±0.0005. The deadline is fixed at 1,000 ms and not
  shown.
- The price card shows the achieved 95% half-width, the paths used and the time
  taken. When the target is not met it adds a note, for example "Target ±0.0005
  not reached in 1 s; this is the best estimate."
- On the saved SPY market the default request priced 0.97525 with 12,288 paths,
  a half-width of ±0.00074 and 26 ms. It stopped at the two-batch minimum.
- **Reproduce** shows the request body exactly as sent.

## Limits

- **Deadline stops depend on the machine.** The paths a deadline allows depend
  on its speed. Target and path-cap stops do not.
- **Details come from separate reference-engine runs.** Diagnostics, scenarios
  and risk keep the reference engine and its common random numbers. The web app
  runs diagnostics on `min(paths used, 5,000)` paths and risk on
  `min(paths used, 10,000)`, and says the details come from a separate run.
- **The settlement rules are written twice.** The spec required a separate
  engine and froze the reference engine, so the rules live in both `payoffs.py`
  and `fast_engine.py`. The 5-contract equivalence test fails if they drift, but
  a future rule change must be made in both files.
- **Doubling batches overshoots.** A run stops only at the end of a batch, so it
  often finishes well inside its target, at the cost of extra paths.
- **The speed ratio depends on the platform.** It was 2.64 on the Windows
  desktop and 3.96 on CI's Linux runner. The absolute timings in this
  write-up are from the desktop only.
- **Coverage is checked on one note.** Both scenarios use the vol 0.35 note.
  The window of targets where stop times vary is narrow, so a future engine
  change may need a fresh pilot for scenario 2.
- **The coverage tests are slow.** Together they add about 80 s to the test
  suite.

## Reproduce

From the repository root, with the project environment:

```powershell
python benchmarks/fast_engine.py              # throughput, variance-reduction, end-to-end, speed-up-by-change and small-run tables
python benchmarks/fast_engine.py --check 1.8  # the CI speed gate
python -m pytest -q unittests/test_fast_engine.py
```

`benchmarks/reference_values.py` made the high-precision references. It is
kept for provenance; the references are frozen and not regenerated.
