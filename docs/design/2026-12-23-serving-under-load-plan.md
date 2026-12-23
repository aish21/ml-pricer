# Serving Under Load Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Under many simultaneous requests the service keeps its deadlines, refuses early when full, stops work nobody is waiting for, and has a measured capacity.

**Architecture:** The compute slot moves out of middleware into one async helper, `run_compute`, that every compute endpoint calls after validation. It waits for a slot, runs the work in a thread, watches for a disconnect, and frees the slot when the thread ends. The fast engine gains an optional cancellation check at each time step. A load-test script with a fixed arrival rate measures the result and chooses the slot count.

**Tech Stack:** Python 3.11, FastAPI 0.115, Starlette 0.46, uvicorn 0.30, numpy 1.26.4, httpx 0.27 (test extra), pytest; TypeScript only for regenerated types and fixtures.

**Spec:** `docs/design/2026-12-23-serving-under-load.md`

## Global Constraints

- No seeded price changes, from either engine. Both golden tests pass untouched after every task.
- A slot is never freed while its thread is still computing.
- `deadline_ms` covers queueing and compute, measured from when the request reaches the app. In the response it stays the value requested, and `elapsed_ms` stays compute time.
- An accuracy request may queue until 50 ms of its deadline is left. Other compute requests queue for up to `COMPUTE_QUEUE_TIMEOUT_S` (default 10).
- The 503 body and its `Retry-After: 5` header stay as they are. An abandoned request is recorded as status 499.
- The rate and body limits stay in middleware and do not change.
- No new dependency. `httpx` stays in the test extra.
- No load-test gate in CI. Nothing presents desktop throughput as Railway's capacity.
- Python checks: `black --check app src unittests benchmarks`, `ruff check app src unittests benchmarks`, `pytest -q`, `python benchmarks/fast_engine.py --check 1.8`. Web checks: `npm run lint`, `npm run typecheck`, `npm test`, `npm run build`, `npm run e2e`; `npm run gen:api` leaves no diff.
- Never run a benchmark or load test beside another heavy job.
- Commit messages end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. **A 50 ms deadline on an idle server:** it must price, not be refused because a fraction of a millisecond has already passed. A free slot is always taken; the 50 ms rule only limits waiting. Test in Task 2.
2. **The caller leaves at the moment a slot frees up:** the slot is not leaked. Test in Task 2.
3. **The work raises, or the caller leaves and the work then raises:** the slot is freed; the first maps to its usual error, the second is a 499 with no logged traceback. Test in Task 2.
4. **The time left is zero or negative when the engine starts** (a slow upload): the first batch still runs and the response says `stopped_by: "deadline"`. Test in Task 3.
5. **A burst of abandoned requests while the server is full:** later requests still get slots, and `in_flight` returns to 0. Test in Task 3.

---

## File Structure

```text
app/compute.py                   NEW: ComputeLimiter (moved from middleware), ComputeTicket, run_compute
app/middleware.py                stamps the arrival time; no longer takes a slot
app/api/v2.py                    the six POST endpoints call run_compute; api_errors wraps async endpoints
app/api/responses.py             AccuracyResult gains queued_ms
app/services/pricing_service.py  price_phoenix_to_accuracy takes the time left and the cancellation check
app/services/operations_monitoring.py   p99; percentile() made public
src/final/fast_engine.py         PricingCancelledError and the per-step check
benchmarks/load_test.py          NEW: fixed-rate load test and slot sweep
unittests/test_compute.py        NEW: queueing, refusal, cancellation, slot release
unittests/test_disconnect.py     NEW: dropped connections against a real uvicorn server
web/                             regenerated types and three fixtures
docs/serving-under-load.md       NEW write-up; README and accuracy-budgeted-pricing.md updated
```

---

### Task 1: Cancellation in the fast engine

**Files:**
- Modify: `src/final/fast_engine.py`
- Test: `unittests/test_fast_engine.py`

**Interfaces:**
- Produces: `class PricingCancelledError(Exception)`; `price_phoenix_fast(..., cancelled: Callable[[], bool] | None = None)`, which raises it when `cancelled()` is true at a time step.

- [ ] **Step 1: Write the failing tests**

```python
def test_cancellation_stops_within_one_time_step():
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls == 10

    with pytest.raises(PricingCancelledError):
        fast_price(max_paths=4096, cancelled=cancelled)
    assert calls == 10


def test_a_cancellation_check_that_never_fires_changes_nothing():
    plain = fast_price(half_width=0.002)
    checked = fast_price(half_width=0.002, cancelled=lambda: False)
    plain.pop("elapsed_ms"), checked.pop("elapsed_ms")
    assert checked == plain
```

- [ ] **Step 2: Run them:** `pytest unittests/test_fast_engine.py -k cancel -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement.** Pass `cancelled` to `_batch_samples` and check it at the start of both normal-draw callables, before drawing. `simulate_payoffs` does not change.
- [ ] **Step 4: Run** `pytest unittests/test_fast_engine.py -q` and `python benchmarks/fast_engine.py --check 1.8`, one after the other. Expected: both pass.
- [ ] **Step 5: Commit** `Let a fast-engine run be cancelled between time steps`.

### Task 2: The compute helper

**Files:**
- Create: `app/compute.py`
- Modify: `app/services/operations_monitoring.py`
- Test: `unittests/test_compute.py`, `unittests/test_operations_monitoring.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces, in `app/compute.py`:

```python
MIN_COMPUTE_MS = 50.0

@dataclass(frozen=True)
class ComputeTicket:
    queued_ms: float                  # arrival to slot
    remaining_ms: float | None        # deadline left when the slot was taken; None without a deadline
    cancelled: Callable[[], bool]     # true once the caller has gone

class ComputeLimiter: ...             # moved from middleware; snapshot() also returns
                                      # refused, abandoned, queue_wait_ms {window_size, p50, p99}
compute_limiter = ComputeLimiter()

async def run_compute(
    request: Request, work: Callable[[ComputeTicket], Any], *, deadline_ms: float | None = None
) -> Any                              # work's result, or a 503 or 499 Response
```

- `operations_monitoring.percentile(values, quantile)` (renamed from `_percentile`), and `latency_ms.p99` in the snapshot. `OPERATIONS_MONITORING_VERSION` stays `operations-monitoring-v1`, because the production smoke check asserts it and the change only adds a field.

- [ ] **Step 1: Write the failing tests.** Each uses a stub request whose `receive()` returns `http.disconnect` once an `asyncio.Event` is set, `state.received_at` set by the test, and `threading.Event`s to hold work open. Names and assertions:
  - `test_a_free_slot_is_taken_even_when_the_deadline_is_nearly_spent`: `deadline_ms=50`, arrival 5 ms ago; the work runs.
  - `test_queue_time_comes_out_of_the_deadline`: one slot held about 100 ms, `deadline_ms=1000`; `ticket.queued_ms >= 90`, and `ticket.remaining_ms + ticket.queued_ms == pytest.approx(1000, abs=1)`.
  - `test_a_request_that_cannot_start_in_time_is_refused_before_its_deadline`: slot held, `deadline_ms=200`; status 503, `Retry-After` is `"5"`, returned in under 200 ms, the work never ran, `refused` rose by 1.
  - `test_work_without_a_deadline_waits_for_the_configured_timeout`: slot held, `COMPUTE_QUEUE_TIMEOUT_S=0.05`; 503, and `remaining_ms` is `None` on a second call with the slot free.
  - `test_a_caller_who_leaves_the_queue_never_takes_a_slot`: status 499, the work never ran, `abandoned` rose by 1, and `in_flight` is 0 after the holder ends.
  - `test_the_slot_is_held_until_the_thread_ends`: the caller leaves while the work ignores `cancelled`; `in_flight` is 1 until the work returns, then 0, and the status is 499.
  - `test_an_error_frees_the_slot`: the work raises `RuntimeError`; it propagates and `in_flight` is 0.
  - `test_an_error_after_the_caller_left_is_a_499`: no exception escapes, and `in_flight` is 0.
  - In the monitoring test: `snapshot["latency_ms"]["p99"] == pytest.approx(29.9)`.
- [ ] **Step 2: Run them:** `pytest unittests/test_compute.py unittests/test_operations_monitoring.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Decisions the tests do not fix:
  - Detect the disconnect with a task that awaits `request.receive()` until it returns `http.disconnect`. `request.is_disconnected()` never fires behind this app's middleware. Cancel the task on every exit.
  - Run the work with `starlette.concurrency.run_in_threadpool`, which waits for the thread even if the surrounding scope is cancelled. Release in a `finally` around it.
  - Keep the limiter's existing 20 ms polling, and check for the disconnect on each poll and again after acquiring.
  - Copy `ComputeLimiter` here for now; Task 3 deletes the middleware's copy.
- [ ] **Step 4: Run the same command.** Expected: PASS. Then run it 20 times in a row to look for flakiness.
- [ ] **Step 5: Commit** `Add a compute helper that queues, refuses and cancels by deadline`.

### Task 3: Move the endpoints onto the helper

**Files:**
- Modify: `app/middleware.py`, `app/api/v2.py`, `app/api/responses.py`, `app/services/pricing_service.py`, `app/backend.py`
- Modify tests: `unittests/test_api_protection.py`, `unittests/test_bug_regressions.py`, `unittests/test_pricing_api.py`, `unittests/test_pricing_service.py`
- Create: `unittests/test_disconnect.py`
- Regenerate: `web/openapi.json`, `web/src/api/schema.d.ts`
- Modify fixtures: `web/src/test/pricing.ts`, `web/e2e/fixtures/price.json`, `web/src/components/PriceCard/PriceCard.test.tsx`

**Interfaces:**
- Consumes: `PricingCancelledError` and `cancelled` (Task 1); `run_compute`, `ComputeTicket`, `compute_limiter` (Task 2).
- Produces: `price_phoenix_to_accuracy(market, contract, half_width, deadline_ms, seed=..., *, queued_ms: float = 0.0, remaining_ms: float | None = None, cancelled: Callable[[], bool] | None = None)`. The engine gets `remaining_ms`, or `deadline_ms` when it is `None`. `AccuracyResult.queued_ms: int`. `api_errors` decorates `async` endpoints.

- [ ] **Step 1: Write the failing tests**
  - `test_pricing_api.py`: an accuracy response has `queued_ms >= 0` and `deadline_ms == 1000`.
  - `test_pricing_service.py`: with `deadline_ms=1000, queued_ms=400, remaining_ms=600`, a spy on `price_phoenix_fast` sees `deadline_ms == 600`, and the result reports `deadline_ms == 1000` and `queued_ms == 400`. With `remaining_ms=-5` the real engine returns `stopped_by == "deadline"` and `batches == 1`.
  - `test_api_protection.py`: an invalid body gets 422 while every slot is held (today it gets 503). `test_saturated_compute_capacity_returns_503` keeps its assertions. Import the limiter from `app.compute`.
  - `test_disconnect.py`: start uvicorn on a free port in a thread, with one slot. (a) Send `half_width=0.0002, deadline_ms=2000`, drop the connection after 0.2 s, and poll `/health/metrics` until `in_flight == 0`; it must take under 0.5 s from the drop, and `abandoned` rises by 1. (b) Drop 10 such requests at once, then a normal ±0.005 request succeeds and `in_flight` returns to 0.
- [ ] **Step 2: Run them:** `pytest unittests/test_pricing_api.py unittests/test_pricing_service.py unittests/test_api_protection.py unittests/test_disconnect.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement**
  - `observe_request` sets `request.state.received_at = time.perf_counter()`. `protect_request` drops the slot code, and `protection_status` reads `app.compute.compute_limiter`. Delete the middleware's `ComputeLimiter`.
  - All six POST endpoints become `async`, take `request: Request`, and pass their current body to `run_compute` as the work. Only an accuracy price passes `deadline_ms`. The conversion to domain objects stays inside the work, so its errors map as today.
  - `api_errors` awaits the endpoint. In `test_bug_regressions.py`, `failing` becomes `async def`; its assertions do not change.
  - Update the middleware module docstring, and the comment on the endpoints that says they are plain `def`.
- [ ] **Step 4: Regenerate the types** with the venv's Python first on `PATH`: `cd web && npm run gen:api`. Add `queued_ms: 0` to the three fixtures.
- [ ] **Step 5: Run all Python and web checks** from Global Constraints. Expected: all pass, with golden files unchanged (`git diff --stat unittests/golden` is empty).
- [ ] **Step 6: Commit** `Count queue time against the deadline and stop abandoned requests`.

### Task 4: The load test

**Files:**
- Create: `benchmarks/load_test.py`
- Test: `unittests/test_load_test.py`

**Interfaces:**
- Produces: a script with these options:

```text
--root PATH          checkout to serve (default: this one), so a master worktree can be measured
--image TAG --cpus N serve a container instead, limited to N CPUs
--slots 1,2,3,4,8    values of MAX_CONCURRENT_COMPUTE to try (default: 4)
--rates 10,20,...    arrival rates per second; omitted: 0.5, 0.8, 1.0 and 1.5 times a pilot's capacity
--mix default|mixed  mixed sends ±0.0005 for every fifth request, otherwise ±0.002
--seconds S --runs R (defaults 10 and 3)
--json PATH          raw results
```

- `summarise(samples: list[Sample], seconds: float) -> dict` with `p50_ms`, `p99_ms`, `goodput_per_s`, `refused_share`, `late_share`, `error_share`. `Sample(latency_ms: float, status: int)`.
- `choose_slots(goodput: dict[int, float]) -> int`: the fewest slots within 5% of the best.

- [ ] **Step 1: Write the failing tests**

```python
def test_summary_counts_only_answers_within_the_deadline():
    samples = [Sample(100, 200), Sample(900, 200), Sample(1200, 200), Sample(5, 503)]
    summary = summarise(samples, seconds=2.0)
    assert summary["goodput_per_s"] == 1.0
    assert summary["late_share"] == 0.25
    assert summary["refused_share"] == 0.25
    assert summary["p50_ms"] == 900  # over the 200s only


def test_slot_choice_prefers_fewer_slots_within_five_percent():
    assert choose_slots({1: 40.0, 2: 58.0, 4: 60.0}) == 2
    assert choose_slots({1: 40.0, 2: 50.0, 4: 60.0}) == 4
```

- [ ] **Step 2: Run them:** `pytest unittests/test_load_test.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Decisions the tests do not fix:
  - Latency runs from the **scheduled** send time, so a delay in the generator counts against the server. A refusal is a 503; a timeout or connection error is an error, never dropped.
  - The server is a separate process with `RATE_LIMIT_PER_MINUTE=0`, always stopped in a `finally`. The script stops only the process or container it started.
  - The pilot is 5 seconds of 8 clients sending back to back at 4 slots. Its rates are then fixed for every slot count.
  - Requests use the test-suite contract and market, with a different seed each, and `deadline_ms=1000`.
  - Print the machine, Python version, CPU limit and every setting above the tables.
- [ ] **Step 4: Run the tests, then** `python benchmarks/load_test.py --seconds 3 --runs 1`. Expected: one table, and no server left running.
- [ ] **Step 5: Commit** `Add a fixed-rate load test`.

### Task 5: Measure, choose the slot count and write it up

**Files:**
- Create: `docs/serving-under-load.md`
- Modify: `README.md`, `docs/accuracy-budgeted-pricing.md`; `app/settings.py` and `docker-compose.yml` only if the rule picks a number other than 4

**Interfaces:**
- Consumes: the script from Task 4.

- [ ] **Step 1: Pick the target.** Use the backend image with `--cpus` set to Railway's CPU count if the user has given it and Docker is running. Otherwise run natively, and say in the write-up that the numbers describe that machine only.
- [ ] **Step 2: Before and after,** at 4 slots, both mixes, `--runs 3 --seconds 30`, the same `--rates` for both. `master` is served from a temporary `git worktree`, removed afterwards.
- [ ] **Step 3: Slot sweep** on this branch: `--mix mixed --slots 1,2,3,4,8 --runs 3 --seconds 10`. A slot count's score is the median over the runs of its best goodput across the rates. Apply `choose_slots` once, and report every row whatever it picks.
- [ ] **Step 4: Apply the choice.** If it is not 4, change the default in `max_concurrent_compute()`, `docker-compose.yml` and the README table. Without a CPU-matched container run, leave 4 in place and report the sweep as evidence only, because the best count depends on the CPUs available.
- [ ] **Step 5: Write `docs/serving-under-load.md`:** what changed and why, the disconnect finding, the method (including why the arrival rate is fixed), the tables, the slot decision, and limits: one process, the interpreter lock, reference runs not stopped midway, and the first batch that can overrun a deadline, with its measured late share.
- [ ] **Step 6: Update the other docs.** In `accuracy-budgeted-pricing.md`, `deadline_ms` now includes queueing, and the example gains `queued_ms`. In the README: one measured line in "At a glance", the settings table, the repository map and the specification list.
- [ ] **Step 7: Run all checks, then commit** `Measure serving under load and record the slot decision`.

### After the merge (needs the user's go-ahead)

Merging deploys. Then send one ±0.0002 request with a 2,000 ms deadline to production, drop it after 0.3 s, and check that `abandoned` rises in `/health/metrics`. If it does not, Railway's edge is not passing the disconnect on, and the write-up must say cancellation works only for direct connections.
