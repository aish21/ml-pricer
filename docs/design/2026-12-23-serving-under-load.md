# Serving under load design

Status: direction approved 2026-12-23; this document awaits review. The next step of
the project direction, after the README rewrite (PR #19).

## Why

The service prices one request quickly and honestly. This step makes it behave
well when many arrive at once: keep its deadline promise, stop work nobody is
waiting for, refuse early when it is full, and state its measured capacity.

## What happens today

Checked on 2026-12-23. The timings are single exploratory runs on a 12-thread
Windows desktop, so they set direction and are not results to publish.

| Finding | Evidence |
| --- | --- |
| Queue time is outside the deadline | `deadline_ms` starts inside the engine. A request can first wait up to 10 s (`COMPUTE_QUEUE_TIMEOUT_S`) for a slot |
| Abandoned work runs to the end | In a small app with the same middleware shape, a 1.5 s handler finished in full after its caller left at 0.3 s |
| `request.is_disconnected()` does not help | Behind two `@app.middleware("http")` layers it never reported the disconnect. Awaiting `request.receive()` did, and work stopped within 0.1 s |
| Invalid requests take a compute slot | The limiter runs in middleware, before the body is validated |
| Four slots may be too many | See the next table |
| The rate limit is **not** spoofable in production | After 120 requests, forged `X-Forwarded-For`, `X-Real-IP` and `Forwarded` headers were all still refused with 429. PR #17 listed this as a risk; Railway's edge replaces the headers |

Engine only, no HTTP, by number of threads:

| Request | 1 thread | 2 | 4 (today) | 8 |
| --- | ---: | ---: | ---: | ---: |
| 12,288 paths (the app's default) | 36 req/s, 27 ms | 60 req/s, 33 ms | 49 req/s, 79 ms | 42 req/s, 188 ms |
| 200,000 paths | 2.6 req/s, 380 ms | 4.6 req/s, 431 ms | 7.5 req/s, 543 ms | 8.0 req/s, 970 ms |

Times are medians. The likely cause is Python's global interpreter lock: small
batches spend more of their time in Python between numpy calls.

## Goals

1. `deadline_ms` covers queueing and compute together.
2. A request that cannot start in time gets a 503 before its deadline, not a
   late answer.
3. When the caller leaves, a queued request leaves the queue and a running
   accuracy request stops within one time step.
4. The slot count is chosen by measurement.
5. A load test reports latency, throughput and refusals as load rises.

## Non-goals

- More processes, a job queue or autoscaling. If one process is the limit, the
  write-up says so, with the numbers.
- Changing the rate limiter. The test above removed the reason.
- Stopping reference-engine work midway. Those requests are capped in size.
  They still leave the queue when their caller goes.
- A load-test gate in CI. Shared runners are too noisy for latency limits.

## Anti-goals

- Any change to a seeded price, from either engine.
- Freeing a slot while its thread is still computing. That would let real
  concurrency exceed the limit.
- Presenting desktop throughput as Railway's capacity.

## Approaches considered

1. **Take the slot after validation, inside the endpoint (chosen).** The
   deadline is known by then, invalid requests never use a slot, and
   disconnects can be observed. The compute endpoints become `async` and share
   one helper.
2. **Keep the slot in middleware and pass on the time waited.** A smaller
   change, but middleware cannot see the deadline, so a request could still
   queue long past it.
3. **A separate worker process pool.** It avoids the interpreter lock, but
   adds processes, memory and cross-process cancellation before measurement
   shows a need.

## Design

**Admission.** Rate and body limits stay in middleware. One async helper, used
by every compute endpoint, then waits for a slot, runs the work in a thread,
watches for a disconnect, and frees the slot when the thread ends.

- The clock starts when the request reaches the app.
- An accuracy request may queue until 50 ms of its deadline is left (50 ms is
  the API's smallest deadline), then gets a 503 with `Retry-After`. The engine
  receives the time that remains. A 50 ms request therefore never queues.
- Other compute requests keep today's 10 s queue limit.
- The engine's first batch always runs, as today, so a deadline can still be
  overrun slightly on a slow machine. The load test reports how often.

**Cancellation.** The fast engine accepts an optional "is the caller gone?"
check and calls it at each time step. The largest batch can take about half a
second, so checking only between batches would be too slow. The check does not
touch the random draws. An abandoned request is recorded as status 499.

**Response.** The `accuracy` block gains `queued_ms`. `elapsed_ms` stays
compute time and `deadline_ms` stays the value requested. The API types and
fixtures are regenerated. The web app needs no new behaviour, because it
already shows a busy message for 503.

**Metrics.** `/health/metrics` gains p99 latency, queue-wait percentiles, and
counts of refused and abandoned requests.

## The load test

`benchmarks/load_test.py` runs the server and the load generator as separate
processes, using `httpx`, already a test dependency.

- **Fixed arrival rate.** Requests are sent on schedule whether or not earlier
  ones have returned. A generator that waits for replies slows down with the
  server and hides the worst latencies.
- **Workload.** The web app's default request, then a mix with 20% ±0.0005
  requests. All use a 1,000 ms deadline.
- **Reported.** p50 and p99 latency, requests per second answered within the
  deadline ("goodput"), and the shares refused and late.
- **Before and after.** The same test runs on `master` and on this branch.

**Rule for the slot count, fixed before the results.** Test 1, 2, 3, 4 and 8
slots, three runs each. Choose the highest median goodput on the mixed
workload. If settings are within 5%, choose the fewest slots. If 4 wins, it
stays.

The published run uses the backend container limited to Railway's CPU count.
If that count is unknown, the write-up names the machine and makes no claim
about production.

## Tests

Deterministic, using events instead of timing where possible:

- Queue time reduces the engine's budget, and `queued_ms` reports it.
- A request that cannot start in time gets 503 and never runs.
- A caller who leaves while queued never takes a slot.
- A caller who leaves mid-run stops the engine, and the slot is freed only
  after the thread ends.
- An error in the work still frees the slot.
- An invalid request takes no slot.
- The golden prices of both engines are unchanged.
- The disconnect tests use a real uvicorn server, because the in-process test
  client does not reproduce a dropped connection.

After deployment, one check confirms that a disconnect reaches the backend
through Railway's edge. If it does not, the write-up says cancellation works
only for direct connections.

## Deliverables

One pull request with the code, tests and load test;
`docs/serving-under-load.md` with the method and results; and one measured
line in the README.
