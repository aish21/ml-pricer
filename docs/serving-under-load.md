# Serving under load

What the pricing API does when more requests arrive than it can price, and how
that was measured. Design: [serving under load](design/2026-12-23-serving-under-load.md).
All measurements were taken on 2026-12-23.

## Results at a glance

At 60 requests per second, past what the test desktop can price, with a
1,000 ms deadline on every request:

| | Before | After |
| --- | ---: | ---: |
| p99 latency | 7.0–9.8 s | 1.00–1.03 s |
| Answered after the deadline | 38–51% | 1–7% |
| Refused with a 503 | 0–6% | 13–32% |
| Priced within the deadline, per second | 26–37 | 36–51 |

Ranges are over four alternating pairs of runs. In each pair the new version
priced 30–41% more requests on time.

The old version answered almost everyone, but a large share of those answers
came too late to use. The new one says no early and spends its time on
requests it can still answer.

## What changed

**The deadline covers the queue.** `deadline_ms` used to start inside the
engine, after a wait of up to 10 s for one of 4 compute slots. It now starts
when the request reaches the app. A request waits for a slot only while at
least 50 ms of its deadline would be left, then gets a 503. The engine's
budget is the time that remains, and the response reports `queued_ms`.
Requests without a deadline still wait up to `COMPUTE_QUEUE_TIMEOUT_S`.

**Abandoned work stops.** When a caller disconnects, a queued request leaves
the queue, and a running accuracy request stops at its next time step. The
check does not touch the random draws, so prices are unchanged.

**A slot is held until its thread ends.** Python cannot kill a thread. If a
slot were freed when the caller left, the cap would no longer limit the work
that is really running.

**Validation comes first.** The slot is taken after the body is checked against
the API's schema, so a malformed request no longer waits for one.

`/health/metrics` reports p99 latency, queue-wait percentiles, and counts of
refused and abandoned requests.

### Detecting a disconnect

The usual check, `await request.is_disconnected()`, never fires in this app.
It sits behind two `@app.middleware("http")` layers, and in a small app of the
same shape it kept returning false after the caller had gone. Waiting for the
`http.disconnect` message with `await request.receive()` works through the
same layers. FastAPI's test client never drops a connection, so the tests for
this run a real uvicorn server and close real sockets.

## How it was measured

`benchmarks/load_test.py` runs the server in its own process.

- **Arrivals do not wait for replies.** Requests are sent on a schedule fixed
  in advance. A client that waits for each reply slows down with the server
  and hides the worst latencies. Latency runs from when a request was due.
- **Arrivals are random** (Poisson) with a fixed seed. Real traffic comes in
  bursts, and every configuration sees the same ones.
- **Two workloads.** "Default" sends the web app's ±0.002 target. "Mixed"
  makes every fifth request ±0.0005.
- **Goodput** is prices returned within the deadline, per second.
- **p50 and p99 cover priced requests only.** Refusals are counted separately.

The machine is an AMD Ryzen 5 7600 (6 cores, 12 threads) with Windows 11 and
Python 3.12.7. The load generator shares it with the server.

### Before and after

4 slots, 20 s per rate, median of 3 runs. "Before" is commit `8e800e1`.

| Workload | Offered/s | Version | p50 ms | p99 ms | Goodput/s | Refused | Late |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Default | 20 | before | 49 | 169 | 19.9 | 0.0% | 0.0% |
| | | after | 47 | 134 | 19.9 | 0.0% | 0.0% |
| | 40 | before | 326 | 7,437 | 27.7 | 0.0% | 32.1% |
| | | after | 261 | 996 | 37.6 | 3.6% | 0.9% |
| | 60 | before | 1,457 | 9,961 | 21.1 | 26.1% | 38.6% |
| | | after | 540 | 1,031 | 36.0 | 33.6% | 6.2% |
| Mixed | 20 | before | 62 | 198 | 19.9 | 0.0% | 0.0% |
| | | after | 64 | 193 | 19.9 | 0.0% | 0.0% |
| | 40 | before | 813 | 8,462 | 20.6 | 2.8% | 45.1% |
| | | after | 418 | 1,015 | 32.8 | 17.0% | 2.8% |
| | 60 | before | 1,630 | 10,040 | 17.6 | 35.2% | 35.6% |
| | | after | 621 | 1,030 | 32.3 | 40.1% | 7.3% |

**These blocks overstate the goodput gain.** The desktop's speed drifted: the
same 4-slot mixed run at 60 per second scored 32.3 here and 48.0 in the sweep
below. So the two versions were run again in turn, on the default workload:

| Pair | p99 before | p99 after | Goodput before | Goodput after | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8,686 ms | 997 ms | 35.9 | 50.7 | 41% |
| 2 | 6,987 ms | 1,029 ms | 36.5 | 47.4 | 30% |
| 3 | 9,668 ms | 1,029 ms | 26.7 | 35.9 | 34% |
| 4 | 9,823 ms | 1,024 ms | 26.4 | 36.7 | 39% |

The machine slowed between pairs 2 and 3, and the gain held. These are the
figures quoted at the top.

## How many slots

The rule was fixed before the sweep: take the best median goodput on the mixed
workload, and among slot counts within 5% of it, the fewest. 10 s per rate, 3
runs, with the slot counts taken in turn within each run.

| Slots | p99 at 40/s | p99 at 60/s | Best goodput/s |
| ---: | ---: | ---: | ---: |
| 1 | 1,003 ms | 998 ms | 27.2 |
| 2 | 800 ms | 995 ms | 44.7 |
| 3 | 341 ms | 997 ms | 49.6 |
| 4 (today) | 449 ms | 999 ms | 48.0 |
| 8 | 1,027 ms | 1,067 ms | 38.4 |

On this desktop the rule picks 3, and 4 is 3% behind. **The default stays at
4.** The best count depends on the CPUs available, and this machine is not
production, so the sweep is evidence and not a reason to change it. It does
show that more is not better: 8 slots do worse than 3, probably because the
threads compete for Python's global interpreter lock between numpy calls.

A first look at the engine alone, without HTTP, had 2 slots beating 4. The
sweep did not confirm that.

## Limits

- **These numbers describe one desktop.** Production's CPU count was not known,
  so nothing here is a claim about its capacity.
- **Some answers are still late,** 1–8% at 4 slots past capacity. The engine's first
  batch always runs, even when little time is left, and a busy machine takes
  longer than predicted. The measured p99 overran the deadline by about 30 ms.
- **Reference-engine runs do not stop midway.** Path-count prices, diagnostics,
  scenarios and risk run to the end once started. Their size is capped.
- **The queue is not strictly first come, first served.** Waiting requests poll
  for a slot every 20 ms, so a new arrival can take one first.
- **One process.** Going much further needs more processes or a compiled
  kernel that releases the interpreter lock.

## Reproduce

```powershell
python benchmarks/load_test.py --rates 20,40,60 --seconds 20
python benchmarks/load_test.py --rates 20,40,60 --mix mixed --slots 1,2,3,4,8
python benchmarks/load_test.py --root ../other-checkout --rates 60
```

Run nothing else heavy at the same time. To compare two versions, alternate
them.
