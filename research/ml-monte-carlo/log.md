# Research log: ML inside Monte Carlo

One entry per run, in order. Entries are never rewritten; a correction is a new
entry. The plan is in [README.md](README.md).

## 000 · 2026-12-23 · Programme written

- **Question:** can a learned model make Monte Carlo at least 2× cheaper at the
  same error, and for which notes?
- **Finding before any run:** the app's one-asset note can be priced on a grid,
  so it is a test of correctness and not a case that needs ML. A worst-of note
  on several assets was added as the main testbed.
- **Resources:** reading only.
- **Next:** R0, the ceiling on testbed A.

## 001 · 2026-12-23 · R0, the ceiling on testbed A

- **Question:** how much faster is today's note with a perfect hedge? (C1)
- **Prediction:** 2–6× at 12 to 52 dates, and slower at every step.
- **Command:** `python research/ml-monte-carlo/run_r0.py --out research/ml-monte-carlo/results/001.json`
- **Commit:** `c6be5c6`. Plan: [stages/r0-ceiling.md](stages/r0-ceiling.md).
- **Result:** 9.9× (9.7–10.0) when hedging at every step with a table lookup. With
  the cost of a small network in place of the table, about 2.1× from 52 dates
  on, even if the network were perfect. The prediction was wrong on both counts.
- **Decision:** C1 survives, so R1 goes ahead. The cost of evaluating the model is
  the main obstacle, and a 2× claim should not rest on this note.
- **Before the run:** the first version of the price check failed on all five
  notes, because the test left the observation dates out of the schedule. The
  solver now refuses such a schedule. No timed run had been made.
- **Resources:** native, 1 thread, 4 min 22 s, no container. Memory was not
  measured.
