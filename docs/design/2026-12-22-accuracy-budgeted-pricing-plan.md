# Accuracy-Budgeted Pricing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A price request can state a target 95% half-width and a deadline instead of a path count; a new fast Monte Carlo engine meets it, reports what it achieved, and is proven correct, honest and faster in CI.

**Architecture:** A new module `src/final/fast_engine.py` prices the same model and payoff as the reference engine without a path matrix: it steps a batch through time, settling coupons and autocalls at observation dates and tracking the running minimum. It draws from `numpy.random.Generator` (PCG64), uses antithetic pairs and a discounted-terminal-level control variate, and stops sequentially. `price_phoenix` keeps the reference engine for path-count requests; a new service function serves accuracy requests. The web app asks for accuracy; details stay on reference runs.

**Tech Stack:** Python 3.11, numpy 1.26.4, FastAPI, Pydantic v2, pytest; React 19, TypeScript, TanStack Query v5, Vitest, msw, Playwright.

**Spec:** `docs/design/2026-12-22-accuracy-budgeted-pricing.md`

## Global Constraints

- No existing seeded result changes: `unittests/golden/phoenix-single-v3.json`, fixed-path prices, diagnostics, scenarios and risk stay bit-for-bit as today. The golden test must pass untouched after every task.
- Seeds are never changed, and thresholds never loosened, to make a statistical test pass. Pilot runs that pick a contract or target use seeds disjoint from the test's seeds and never look at the tested quantity.
- `accuracy.half_width` bounds 0.0002 to 0.05; `accuracy.deadline_ms` bounds 50 to 2,000, default 1,000; path cap 2,000,000; `engine_version` is `phoenix-fast-mc-v1`.
- Sending both `n_paths` and `accuracy` is a 422; sending neither prices 2,000 reference paths.
- `stopped_by` is exactly one of `target`, `deadline`, `path_cap`. `target_met` is never true unless the achieved half-width is at or below the target.
- No new runtime dependency unless the benchmark shows it pays (Numba: at least 2× over the numpy engine).
- Python checks: `black --check app src unittests benchmarks`, `ruff check app src unittests benchmarks`, `pytest -q`. Web checks: `npm run lint`, `npm run typecheck`, `npm test`, `npm run build`, `npm run e2e`, and generated API types current (`npm run gen:api` leaves no diff).
- Plain, professional copy; no hashes or version strings on the main screen.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A deadline shorter than the first batch** (50 ms on a busy server): the first batch still runs, the response says `stopped_by: "deadline"`, `target_met: false`, and `elapsed_ms` may exceed the deadline. Test in Task 2.
2. **A note whose payoff barely varies** (autocalls at the first date on almost every path): no division by zero in the control-variate coefficient or the standard error; the target is met at the minimum batch count. Test in Task 2.
3. **The tightest target on the longest note** (±0.0002, 2-year monthly, 2,000 ms): no batch exceeds the batch-size cap, and the run stops by deadline or path cap, never by running past either. Test in Task 2.
4. **`"n_paths": null` sent beside `accuracy`**, or `accuracy` with no `deadline_ms`: treated as absent and as 1,000 ms respectively, not as a 422. Test in Task 6.
5. **The accuracy is changed while details are loading:** statistics and Greeks always belong to the run on screen, never to a newer or older one. Test in Task 7.

---

## File Structure

```text
src/final/simulation.py          + interval_log_moments(); simulate_piecewise_gbm_paths uses it
src/final/fast_engine.py         NEW: path plan, streaming payoff kernel, adaptive pricer
src/final/evaluation_stats.py    + wilson_interval()
benchmarks/fast_engine.py        NEW: speed and variance-reduction benchmark, --check gate
benchmarks/reference_values.py   NEW: one-off high-precision reference prices (reference engine, chunked)
unittests/test_fast_engine.py    NEW: kernel equivalence, stopping rules, agreement, golden, coverage
unittests/golden/phoenix-fast-mc-v1.json            NEW, frozen
unittests/golden/phoenix-high-precision-reference.json  NEW, frozen
app/services/pricing_service.py  + price_phoenix_to_accuracy()
app/api/v2.py, app/api/responses.py   accuracy request and response
web/…                            Accuracy select, card, details, reproduce, fixtures
docs/accuracy-budgeted-pricing.md     NEW write-up; README and docs updated
.github/workflows/ci.yml         benchmarks in static checks; speed gate step
```

### Task 1: Streaming payoff kernel

**Files:**
- Modify: `src/final/simulation.py`
- Create: `src/final/fast_engine.py`
- Test: `unittests/test_fast_engine.py`

**Interfaces:**
- Produces: `interval_log_moments(market: EquityMarketTermStructure, time_grid_years: np.ndarray) -> tuple[np.ndarray, np.ndarray]` returning per-interval log drift (`∫r − ∫q − ½∫σ²`) and integrated variance, with the validation `simulate_piecewise_gbm_paths` does today; that function now calls it.
- Produces: `PhoenixPathPlan` (frozen dataclass) and `build_path_plan(contract, market, n_steps: int = DEFAULT_REFERENCE_STEPS) -> PhoenixPathPlan`. The plan holds the grid from `phoenix_time_grid`, drift and standard deviation per interval, observation step indices (`locate_event_indices`), observation and maturity discount factors, the barrier levels, and `control_expectation = spot · exp(−∫₀ᵀ q)`.
- Produces: `simulate_payoffs(plan: PhoenixPathPlan, normals: Callable[[int], np.ndarray], n_paths: int) -> tuple[np.ndarray, np.ndarray]`: discounted payoff per path and discounted terminal level per path. `normals(k)` returns the `(n_paths,)` draws for interval `k`. Memory is O(n_paths): no `(n_paths, steps)` or `(n_paths, observations)` array.

- [ ] **Step 1: Write the failing equivalence test.** `test_streaming_payoffs_match_the_reference_ledger_on_the_same_draws`, parametrized over five contracts: the golden baseline (`phoenix-single-v3.json` case 0); memory coupons with `unpaid_coupon_count=2` and `reference_level=120`; `prior_knock_in_breached=True`; a step-down autocall schedule; a 2-year monthly note. Draw `shocks = standard_normal_shocks(7, 64, steps)`, then:

```python
payoffs, terminal = simulate_payoffs(plan, lambda k: shocks[:, k], 64)
expected = discounted_payoffs(phoenix_ledger(contract, market, plan.time_grid, shocks))
np.testing.assert_allclose(payoffs, expected, rtol=0, atol=1e-12)
paths = simulate_piecewise_gbm_paths(market, plan.time_grid, shocks)
np.testing.assert_allclose(terminal, market.discount_factor(contract.maturity_years) * paths[:, -1], rtol=0, atol=1e-12)
```

- [ ] **Step 2: Run it.** `python -m pytest unittests/test_fast_engine.py -q`. Expected: FAIL, import error.
- [ ] **Step 3: Extract `interval_log_moments`** in `simulation.py` and use it in `simulate_piecewise_gbm_paths`. Run `python -m pytest unittests/test_phoenix_payoff.py -q`: the golden test must pass unchanged.
- [ ] **Step 4: Implement `build_path_plan` and `simulate_payoffs`.** Accumulate the log level step by step from `log(spot)` (same summation order as `cumsum`); the running minimum starts at spot, because the ledger's knock-in test includes the t=0 column. At each observation date apply the ledger's coupon, memory and autocall rules in the ledger's order; at maturity apply its protected and downside rules, with `prior_knock_in_breached` forcing knock-in.
- [ ] **Step 5: Run the tests.** Expected: 5 passed, and the full suite green.
- [ ] **Step 6: Commit** "Add a streaming Phoenix payoff kernel".

### Task 2: Adaptive pricer

**Files:**
- Modify: `src/final/fast_engine.py`
- Test: `unittests/test_fast_engine.py`

**Interfaces:**
- Consumes: Task 1's `build_path_plan`, `simulate_payoffs`.
- Produces constants: `FAST_ENGINE_VERSION = "phoenix-fast-mc-v1"`, `FIRST_BATCH_PATHS = 4096`, `MAX_BATCH_PATHS = 262_144`, `MAX_FAST_PATHS = 2_000_000`, `MIN_TARGET_BATCHES = 2`.
- Produces: `price_phoenix_fast(contract, market, *, seed: int, half_width: float | None, deadline_ms: float | None, max_paths: int = MAX_FAST_PATHS, antithetic: bool = True, control_variate: bool = True, min_target_batches: int = MIN_TARGET_BATCHES, clock: Callable[[], float] = time.perf_counter) -> dict`. Keys: `price`, `standard_error`, `confidence_interval` (`[lo, hi]`), `achieved_half_width`, `target_half_width`, `target_met`, `stopped_by`, `n_paths`, `batches`, `deadline_ms`, `elapsed_ms` (float), `seed`, `n_steps`, `engine_version`, `control_variate_beta` (float or None). `half_width=None` never stops on target; `deadline_ms=None` has no deadline; both None gives a fixed run of `max_paths`.

The rules the tests do not fully pin:
- Draws: one `np.random.Generator(np.random.PCG64(seed))` for the whole run; per batch and interval, `standard_normal(n)` with n the batch's pair count (antithetic: the batch's second half is the negation of its first) or path count.
- Batches: 4,096, then doubling, capped at `MAX_BATCH_PATHS`, the last cut to what remains of `max_paths`; every batch size is even. `n_paths` counts both paths of a pair.
- Samples are pair means when antithetic. With the control variate, the sample is `Y − β(C − control_expectation)`. β is `cov(Y, C)/var(C)` over batch 1's samples (0 if `var(C)` is 0), held fixed afterwards, and also applied to batch 1. Its O(1/n) bias is below any allowed target, and Task 5's coverage test checks the effect.
- Running mean and M2 combine across batches by Chan's parallel formula. `standard_error = sqrt(M2 / (m − 1) / m)` over m samples; `achieved_half_width = 1.96 × standard_error`.
- After each batch: stop `target` if a target is set, at least `min_target_batches` batches have run, and the achieved half-width is at most the target; otherwise stop `path_cap` if `max_paths` is reached. Before the next batch: stop `deadline` if `elapsed + next_batch_paths × elapsed / paths_so_far` exceeds the deadline. Batch 1 always runs.

- [ ] **Step 1: Write the failing tests** (the default test note is `make_contract()`/`make_term_structure()` from `test_pricing_service.py`; move them to `unittests/conftest.py` helpers if both files need them):
  - `test_target_stop_is_deterministic_and_honest`: same seed twice, `half_width=0.002`, no deadline, gives identical dicts except `elapsed_ms`; `stopped_by == "target"`, `target_met` true, `achieved_half_width <= 0.002`, `batches >= 2`.
  - `test_target_never_stops_after_one_batch`: `half_width=0.05` gives `batches == 2`, `n_paths == 4096 + 8192`.
  - `test_first_batch_runs_even_past_the_deadline`: a fake clock that advances 1 s per call, `deadline_ms=50`: `batches == 1`, `n_paths == 4096`, `stopped_by == "deadline"`, `target_met` false.
  - `test_path_cap_stops_a_fixed_run`: `half_width=None, deadline_ms=None, max_paths=20_000` gives `n_paths == 20_000`, `stopped_by == "path_cap"`, batches `4096, 8192, 7712` (3).
  - `test_flat_payoff_is_finite`: coupon barrier and autocall at 1% of reference (every path autocalls at the first date): finite `standard_error`, `target_met` true at `half_width=0.0002`, `batches == 2`.
  - `test_tightest_target_on_long_note_respects_caps`: 2-year monthly note, `half_width=0.0002`, `deadline_ms=2000`, real clock: `n_paths <= 2_000_000`; `target_met == (stopped_by == "target")`; if `target_met`, `achieved_half_width <= 0.0002`; spy on `simulate_payoffs` to assert no call has `n_paths > MAX_BATCH_PATHS`.
  - `test_variance_reduction_flags_are_unbiased`: for each of the four flag combinations at `max_paths=200_000`, a fixed run lies within `2.5 × sqrt(se_a² + se_b²)` of the all-on run.
- [ ] **Step 2: Run them.** Expected: FAIL, `price_phoenix_fast` undefined.
- [ ] **Step 3: Implement `price_phoenix_fast`.**
- [ ] **Step 4: Run the tests.** Expected: all pass; full suite green.
- [ ] **Step 5: Commit** "Add the adaptive fast Monte Carlo pricer".

### Task 3: Benchmark, variance-reduction and Numba decisions, speed gate

**Files:**
- Create: `benchmarks/fast_engine.py`
- Modify: `.github/workflows/ci.yml`; `src/final/fast_engine.py` only if a decision below removes a variance reduction

**Interfaces:**
- Consumes: `price_phoenix_fast`, `price_phoenix_reference`.
- Produces: `python benchmarks/fast_engine.py` prints markdown tables; `python benchmarks/fast_engine.py --check RATIO` exits 1 when the throughput ratio is below RATIO.

- [ ] **Step 1: Write the script.** On the default test note, and on the vol-0.35 variant:
  - **Throughput:** paths per second for each engine. The reference engine runs 20,000 paths; the fast engine runs a fixed 262,144 paths; each takes the best of 5 after one warm-up. Report the ratio fast ÷ reference.
  - **Variance reduction, one change at a time:** plain, antithetic only, control variate only, and both. Each is a fixed 200,000-path run, reporting the paths needed for ±0.001, `n_paths × (achieved_half_width / 0.001)²`, and time per path.
- [ ] **Step 2: Decide the variance reductions.** Keep each one only if it cuts the time to reach ±0.001 (paths needed × time per path) by at least 10% on both notes. Remove any that fails, with its flag, and re-run Task 2's tests. Record the table and the decision in the task report.
- [ ] **Step 3: Measure Numba as a throwaway spike.** Write a compiled kernel in the scratchpad, never in the repo, and time it against `simulate_payoffs` on the same batch. Below 2×: record the numbers and delete the spike. At 2× or more: stop and bring the numbers to the user before adding a dependency.
- [ ] **Step 4: Add the gate.** Set the check ratio to the measured ratio × 0.7, rounded down to one decimal. Add `benchmarks` to the black and ruff lines in `ci.yml`, and a step after the tests in the `test` job: `python benchmarks/fast_engine.py --check <ratio>`. If the first CI run measures a lower ratio, re-set it from CI's number × 0.7. Record that in the report; it is not a loosening.
- [ ] **Step 5: Verify.** `python benchmarks/fast_engine.py --check <ratio>` exits 0; black and ruff are clean on `benchmarks`.
- [ ] **Step 6: Commit** "Benchmark the fast engine and gate its speed in CI".

### Task 4: High-precision references and agreement

**Files:**
- Create: `benchmarks/reference_values.py`, `unittests/golden/phoenix-high-precision-reference.json`
- Test: `unittests/test_fast_engine.py`

**Interfaces:**
- Produces: a reference file with a `cases` list. Each case has `case_id`, `contract`, `market` (spot and one flat segment), `n_paths`, `chunk_paths` (20,000), `first_chunk_seed` (1,000,000), `price` and `standard_error`. The cases are:
  - Four agreement cases at 2,000,000 paths: `golden-baseline`, `seasoned-memory-unpaid` (reference level 120, two unpaid coupons), `new-issue-memory`, and `knocked-in-step-down`.
  - One coverage case at 10,000,000 paths: `coverage`, chosen in Task 5. The script takes `--case` so it can be added then.

- [ ] **Step 1: Write `benchmarks/reference_values.py`.** It prices each case with `price_phoenix_reference` in chunks of 20,000 paths, seeds `first_chunk_seed + i`. It pools chunk means and standard deviations exactly (within-chunk plus between-chunk sum of squares), then writes or updates the JSON. Generate the four agreement cases. The file is frozen once committed, and the script is kept for provenance.
- [ ] **Step 2: Write `test_fast_engine_agrees_with_high_precision_reference`.** Parametrize it over the four cases. Each runs a fixed 500,000-path fast run with `z = NormalDist().inv_cdf(1 - 0.05 / (2 * 4))` (2.4977) and asserts `abs(fast - ref) <= z * hypot(se_fast, se_ref)`.
- [ ] **Step 3: Run it.** Expected: pass. A failure is a bug to find, never a seed or tolerance to change.
- [ ] **Step 4: Commit** "Prove the fast engine agrees with the reference engine".

### Task 5: Coverage of the stopping rule, then the fast golden file

**Files:**
- Create: `unittests/golden/phoenix-fast-mc-v1.json`
- Modify: `src/final/evaluation_stats.py`, `unittests/golden/phoenix-high-precision-reference.json` (adds the `coverage` case)
- Test: `unittests/test_fast_engine.py`, `unittests/test_evaluation_evidence.py`

**Interfaces:**
- Produces: `wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]`.

- [ ] **Step 1: Test `wilson_interval`.** `wilson_interval(380, 400)` ≈ `(0.9240, 0.9674)` to 4 dp; `wilson_interval(0, 10)[0] == 0.0`; invalid counts raise `ValueError`.
- [ ] **Step 2: Implement it**, then run the test. Expected: pass.
- [ ] **Step 3: Pick the coverage contract with a pilot that never looks at coverage.** Start from the default note at volatility 0.35 and target ±0.001. Run seeds 10,000 to 10,019 and look only at `batches`. Keep the contract if the median is at least 3; otherwise raise volatility or tighten the target and repeat. Record the pilot in the report.
- [ ] **Step 4: Add the `coverage` case** at 10,000,000 paths with `benchmarks/reference_values.py --case coverage`.
- [ ] **Step 5: Write `test_stopping_rule_covers_the_true_price`.** Seeds 0 to 399, the chosen target, no deadline. Count runs with `abs(price - ref) <= achieved_half_width`. Assert the share is at least 0.92, and print the share and its Wilson interval (`pytest -s` shows them).
- [ ] **Step 6: Run it once.** If it passes, record the share, the interval and the runtime. If it fails, set `MIN_TARGET_BATCHES = 3`, update the Task 2 tests that pin two batches, and run it once more. If it still fails, stop: report the numbers to the user and change nothing else.
- [ ] **Step 7: Freeze the fast golden case.** Write `test_fast_engine_matches_frozen_golden_case`: the golden baseline, seed 42, `half_width=0.002`, no deadline. It asserts `price` and `standard_error` (abs 1e-12), plus `n_paths`, `batches` and `stopped_by`, from `phoenix-fast-mc-v1.json`. Write that file once from the final engine. Its `description` says it is frozen, never regenerated, and what it pins.
- [ ] **Step 8: Run the suite.** Expected: green. Then commit "Check the stopping rule's coverage and freeze the fast engine's golden case".

### Task 6: API and service

**Files:**
- Modify: `app/services/pricing_service.py`, `app/api/v2.py`, `app/api/responses.py`, `web/openapi.json`, `web/src/api/schema.d.ts` (generated)
- Test: `unittests/test_pricing_service.py`, `unittests/test_pricing_api.py`

**Interfaces:**
- Consumes: `price_phoenix_fast`, `FAST_ENGINE_VERSION`.
- Produces: `price_phoenix_to_accuracy(market, contract, half_width: float, deadline_ms: int, seed: int = DEFAULT_REFERENCE_SEED) -> dict`. It returns the same result shape as `price_phoenix`, but with no `reference` key, `pricing_method: "monte_carlo_adaptive"`, and `accuracy` with exactly the design's keys. `elapsed_ms` and `deadline_ms` are ints. `surrogate_shadow` is `{"status": "disabled", "mode": "shadow-only", "used_for_price": False, "runtime_approved": False, "reason": "the shadow surrogate runs only beside reference-engine prices", "telemetry_status": "disabled"}`. Share the result-building with `price_phoenix`; do not duplicate it.
- Produces: `AccuracyRequest {half_width: float [0.0002, 0.05], deadline_ms: int [50, 2000] = 1000}`. `PhoenixPricingRequest.n_paths: int | None = None` (1 to 20,000) and `accuracy: AccuracyRequest | None = None`, with a model validator rejecting both: "send either n_paths or accuracy, not both".
- Produces: `PriceResult.pricing_method: Literal["monte_carlo_reference", "monte_carlo_adaptive"]` and `accuracy: AccuracyResult | None = None`, with `stopped_by: Literal["target", "deadline", "path_cap"]`.

- [ ] **Step 1: Write the failing tests.**
  - `test_accuracy_request_returns_an_adaptive_price`: `{**PRICE_REQUEST without n_paths, "accuracy": {"half_width": 0.005}}` gives 200, `pricing_method == "monte_carlo_adaptive"`, `accuracy.deadline_ms == 1000`, `accuracy.engine_version == "phoenix-fast-mc-v1"`, `result.n_paths == accuracy.n_paths`, `surrogate_shadow.status == "disabled"`.
  - `test_price_request_rejects_both_paths_and_accuracy`: 422.
  - `test_null_paths_beside_accuracy_is_accepted`: `"n_paths": None` beside `accuracy` gives 200.
  - `test_accuracy_bounds_are_enforced`, parametrized: half-width 0.0001 or 0.06, deadline 49 or 2001, each 422.
  - `test_price_request_without_paths_or_accuracy_prices_2000_reference_paths`: `n_paths == 2000`, `pricing_method == "monte_carlo_reference"`.
  - The existing `test_openapi_describes_every_field_the_web_app_reads` is extended to `accuracy` and `pricing_method`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement it.** Map `MarketDataValidationError` to `InvalidPricingInputError`, as `price_phoenix` does.
- [ ] **Step 4: Regenerate the types.** In `web/`, run `npm run gen:api`, `npm run typecheck` and `npm test`. The web still compiles: `n_paths` only became optional.
- [ ] **Step 5: Run the Python suite and static checks.** Expected: green.
- [ ] **Step 6: Commit** "Accept an accuracy target on the price API".

### Task 7: Web app asks for accuracy

**Files:**
- Modify:
  - `web/src/domain/note.ts`
  - `web/src/components/NoteForm/{formValues.ts,NoteForm.tsx}`
  - `web/src/api/queries.ts`
  - `web/src/pages/{usePricerState.ts,PricerPage.tsx,HowItWorksPage.tsx}`
  - `web/src/components/{PriceCard,ReproducePanel,RiskPanel}/*.tsx`
  - `web/src/domain/format.ts`
  - `web/src/test/{pricing.ts,fixtures.ts}`
  - `web/e2e/fixtures/*.json`
- Test: the matching `*.test.ts(x)` files and `web/e2e/pricer.spec.ts`

**Interfaces:**
- Consumes: the regenerated `PriceRequest`/`PriceResult` types (Task 6).
- Produces:
  - `NoteInputs.accuracy: 0.005 | 0.002 | 0.001 | 0.0005`, default `0.002`; this replaces `paths`.
  - `priceRequest(market, contract, halfWidth)` returns `{market, contract, seed: 42, accuracy: {half_width, deadline_ms: 1000}}`.
  - `diagnosticsRequest(market, contract, pathsUsed)` caps at 5,000; `riskRequest(market, contract, pathsUsed)` caps at 10,000 (`MAX_RISK_PATHS`).
  - `useDiagnostics(run: PricedRun | null)` is keyed by the run on screen, using `run.request.market`, `run.request.contract` and `run.result.n_paths`; disabled while `run` is null. `RiskPanel` requests `min(run.result.n_paths, 10_000)`.
  - `formatHalfWidth(x: number): string`, two significant figures (`0.00097` gives "0.00097", `0.0036` gives "0.0036").

- [ ] **Step 1: Update and write the failing tests.**
  - NoteForm: a combobox named "Accuracy", with options "±0.005", "±0.002", "±0.001", "±0.0005" and "±0.002" selected; no "Simulation paths".
  - queries: `priceRequest` has no `n_paths` and carries `deadline_ms: 1000`; `riskRequest(..., 24_576).n_paths === 10_000`; `diagnosticsRequest(..., 4_096).n_paths === 4_096`.
  - PriceCard:
    - an adaptive result shows "± 0.00097 (95%)" and "24,576 paths · 38 ms" (using `latency_ms`), and the engine label "Adaptive Monte Carlo";
    - with `target_met: false, stopped_by: "deadline"`, a visible note reading "Target ±0.0005 not reached in 1 s; this is the best estimate.";
    - with `stopped_by: "path_cap"`, the note says "within the path limit" in place of "in 1 s".
  - PricerPage:
    - the note under the card says the details come from a separate run and gives its path count (5,000), and the Risk tab's (10,000);
    - Review Focus 5: change the accuracy while diagnostics are in flight; every diagnostics body's `n_paths` equals `min(<the n_paths of the run shown at that moment>, 5000)`, and the stats shown come from the request built from the run on screen.
  - ReproducePanel: lists "Accuracy target ±0.002" and "Deadline 1,000 ms"; the text says a run stopped by its target reproduces exactly, and one stopped by its deadline may not.
  - msw `mockPricingApi`: answers with `pricing_method: "monte_carlo_adaptive"`, `n_paths: 12_288` and an `accuracy` block. Update `makeRun` to match.
- [ ] **Step 2: Run** `npm test`. Expected: the new tests fail.
- [ ] **Step 3: Implement it.** The HowItWorks Monte Carlo paragraph says the pricer runs until the chosen accuracy is reached, within one second. It keeps its surrogate section, plus one sentence: Monte Carlo reaches the surrogate's accuracy faster than the surrogate runs.
- [ ] **Step 4: Re-record the e2e fixtures.** Record `price.json`, `diagnostics.json` and `risk.json` from the local backend, for the app's new default requests.
- [ ] **Step 5: Run every web check.** Lint, typecheck, test, build, e2e. Expected: green.
- [ ] **Step 6: Commit** "Ask for accuracy, not paths, in the web app".

### Task 8: Write-up and docs

**Files:**
- Create: `docs/accuracy-budgeted-pricing.md`
- Modify: `README.md` (the 2,000-path-default passage, the file map), `docs/web-app.md`, `docs/equity-risk-analytics-v1.md` (the price API section)

- [ ] **Step 1: Write the write-up.** It covers:
  - the method: model, streaming payoff, generator, antithetic pairs, the control variate and its expectation, the stopping rule, the batch schedule, reproducibility;
  - the benchmark tables from Task 3, with the machine;
  - the variance-reduction and Numba decisions, with numbers;
  - agreement (Task 4) and coverage, with its share and Wilson interval (Task 5);
  - why the surrogate is not in the pricing path, using the design's table;
  - limits: deadline stops are machine-dependent, and details use reference runs.

  Every number comes from a task report or a re-run; none is estimated.
- [ ] **Step 2: Update README and docs** wherever they describe the price request or the 2,000-path default. Link the write-up.
- [ ] **Step 3: Verify.** Every number in the write-up matches its source; links resolve (`git grep` the paths).
- [ ] **Step 4: Commit** "Write up accuracy-budgeted pricing".
