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

## 002 · 2026-12-23 · R1, tuning the classical methods

- **Question:** which settings suit the regression hedge and Sobol?
- **Command:** `python research/ml-monte-carlo/run_r1.py tune --out …/002.json`
- **Commit:** `70524c3`. Plan: [stages/r1-baselines.md](stages/r1-baselines.md).
- **Result:** hedge 2.16× at 48 dates and 16 bins. Sobol 1.45× with one date per
  observation period.
- **Decision:** the hedge's best setting was at the edge of the grid. Widen it on the
  same tuning notes before comparing anything.
- **Resources:** 1 thread, 3 min 24 s.

## 003 · 2026-12-23 · R1, wider tuning

- **Command:** `python research/ml-monte-carlo/run_r1.py tune --grid wider --out …/003.json`,
  at the commit after `70524c3`.
- **Result:** 48 dates and 16 bins again, at 2.15×. 8 bins and 96 dates were worse.
- **Decision:** settings fixed in commit `654fbcf`.
- **Resources:** 1 thread, 3 min 24 s.

## 004 · 2026-12-23 · R1, first comparison (ranking not used)

- **Question:** which classical method is best at each basket size?
- **Prediction:** the hedge, by 3× or more at 1 asset and below 2× at 10.
- **Command:** `run_r1.py reference` in two halves, then `run_r1.py compare`.
- **Commit:** `654fbcf`.
- **Result:** every method is unbiased. Sobol appeared to win at 10 assets with 3.6×.
- **Problem:** the 10-asset baseline took 4.2 times as long as the 5-asset one for
  twice the work. A timing check found the cause: blocks of 16,384 paths take
  about twice as long as two of 8,192 with 10 assets, and only Sobol used 8,192.
- **Decision:** keep the bias results and reference prices. Repeat the timing with
  equal blocks. Drop survival conditioning.
- **Resources:** reference prices, 2 processes, 3 min 32 s. Comparison, 1 thread,
  5 min 29 s, 572 MB at peak. Timing check, 1 min 7 s.

## 005 · 2026-12-23 · R1, comparison with equal blocks

- **Command:** `run_r1.py compare`, 24 rounds, new path seeds.
- **Commit:** `8313196`.
- **Result:** the regression hedge is 1.7× to 2.3× faster than the baseline and has
  the highest mean at every size. Sobol gives 1.3× to 1.8×, level with the hedge
  at 1 and 2 assets. No bias.
- **Decision:** R1 passes. R2 has to beat the regression hedge by 2×.
- **Resources:** 1 thread, 5 min 57 s.

## 006 · 2026-12-23 · R2, tuning (settings not used)

- **Question:** which network and which long-fitted hedge go into the comparison?
- **Command:** `run_r2.py fit tune` in two shares, then
  `run_r2.py score tune --out …/006.json`.
- **Commit:** `6eec80d`. Plan: [stages/r2-learned-hedge.md](stages/r2-learned-hedge.md).
- **Result:** the 8-8 network on 48 dates gives 1.77×, 2.58× and 3.15× at 1, 3 and 10
  assets. The best long hedge gives 2.45×, 2.17× and 2.56×. So the network leads by
  about 1.2× with a basket and loses with one asset.
- **Problem:** the one-asset networks were far worse than in the trials before the
  plan. Refitting tuning notes found two faults: 600 training steps are too few, and
  every note shared one set of starting weights.
- **Decision:** fix both, give the long hedge more paths too, and tune again on the
  same notes. The comparison notes are still unseen.
- **Resources:** fits, 2 processes of 1 thread, 27 min 48 s in runs under 10 minutes,
  about 1.1 GB in all when checked. Scoring, 1 thread, 1 min 51 s. Diagnosis,
  2 processes, about 5 min.

## 007 · 2026-12-23 · R2, tuning again with longer fits

- **Command:** as entry 006, with 1,200 training steps and 2.2 million paths for the
  long hedge.
- **Commit:** `3acbde6`.
- **Result:** the 8-8 network on 96 dates gives 2.71×, 3.12× and 4.11× at 1, 3 and 10
  assets. The long hedge with 48 bins on 48 dates gives 2.81×, 2.30× and 2.63×.
- **Decision:** those two go into the comparison.
- **Open:** 96 dates is the edge of the grid, and the networks may gain from more dates
  or steps. That needs fits of over 10 minutes at 10 assets, which is above this
  stage's limit. Tuning stops here, so the comparison may understate the network.
- **Resources:** fits, 2 processes of 1 thread, 61 min 18 s in runs under 10 minutes.
  Scoring, 1 thread, 1 min 47 s.

## 008 · 2026-12-23 · R2, first comparison

- **Question:** is one network per note at least 2× faster than the best classical
  method, and does its lead grow with the number of assets (C2)?
- **Prediction:** a lead of 1.2× to 1.6× at every size, so the gate fails. C2 survives.
- **Command:** `run_r2.py fit compare` in two shares, then
  `run_r2.py score compare --rounds 24 --reference …/004-reference-0.json
  …/004-reference-1.json --out …/008.json`.
- **Commit:** `cf76f53`. Plan: [stages/r2-learned-hedge.md](stages/r2-learned-hedge.md).
- **Result:** the network's speed-up over the best classical method is 0.88×, 1.16×,
  1.26×, 1.38× and 1.43× at 1, 2, 3, 5 and 10 assets. The best lower bound is 1.28. No
  bias found.
- **Decision:** the gate fails and C2 survives. The follow-up planned in `dcf3071`,
  before this was scored, goes ahead on new notes.
- **Resources:** fits, 2 processes of 1 thread, 61 min 7 s, no container. Memory was
  not tracked. Fits with 10 assets reached 1.3 to 1.4 GB each when checked separately,
  so two at once may have passed the 2 GB limit. Scoring, 1 thread, 7 min 19 s.

## 009 · 2026-12-23 · R2 follow-up, tuning with a larger budget

- **Question:** do more dates or more training improve the network, and does the long
  hedge gain from twice the paths?
- **Command:** `run_r2.py fit tune` in two shares, `run_r1.py reference --new-notes` in
  two halves, then `run_r2.py score tune --out …/009.json`.
- **Commit:** `4fe434a`. Plan: the follow-up in
  [stages/r2-learned-hedge.md](stages/r2-learned-hedge.md).
- **Result:** the 8-8 network on 96 dates with 3,600 steps gives 3.23×, 3.68× and 5.00×
  at 1, 3 and 10 assets. The long hedge with 48 bins on 96 dates and twice the paths
  gives 3.29×, 2.42× and 2.72×. Tripling the training raised the network's overall
  speed-up by 19%. 192 dates did not pay: 3.60× overall at most, against 3.90×.
- **Decision:** those two go into the confirmation, on 6 new notes. On these 3 tuning
  notes the network leads by 1.84× at 10 assets, but one note gives 2.40× and the other
  two 1.61×, so that figure is not a result.
- **Resources:** fits, 2 processes of 1 thread, 2 h 29 min, longest fit 23 min.
  Reference prices, 2 processes, 3 min 50 s. Scoring, 1 thread, 2 min 59 s. No
  container.
  Memory was not tracked. A 10-asset fit of the larger long hedge was later measured
  at 1.7 GB, and two of them ran at once, so this run probably passed the 2 GB limit.
  The confirmation runs those fits one at a time and records memory.

## 010 · 2026-12-23 · R2 follow-up, confirmation

- **Question:** with a larger training budget, does the network reach 2× the best
  classical method?
- **Prediction:** a lead of 1.6× to 1.9× at 10 assets, so the gate still fails.
- **Command:** the fits of `run_r2.py fit confirm`, then
  `run_r2.py score confirm --rounds 24 --reference …/010-reference-0.json
  …/010-reference-1.json --out …/010.json`.
- **Commit:** `93642c0`. Plan: the follow-up in
  [stages/r2-learned-hedge.md](stages/r2-learned-hedge.md).
- **Result:** the network's speed-up over the best classical method is 1.24×, 1.44×,
  1.60× and 1.79× at 2, 3, 5 and 10 assets. The best lower bound is 1.62. No bias
  found.
- **Check:** all three hedges were low against the reference on note 0 with 2 assets.
  A second reference with seed 404 and 8.4 million paths gave 1.015770 ± 0.000023,
  against 1.015961 ± 0.000064 before. All methods agree with the second. The
  results file keeps the first.
- **Decision:** the gate fails and C2 survives. R2 ends. R3 needs its own plan.
- **Resources:** fits, at most 2 processes of 1 thread, 3 h 12 min, 1.9 GB in all at
  peak, sampled every 15 s. The same fits were run in a different order from
  `fit confirm`, to stay within 2 GB. A first start was stopped after about a minute at
  3.2 GB, and nothing from it was kept. Scoring, 1 thread, 7 min 4 s. Reference check, 1 thread,
  42 s. No container.

## 011 · 2026-12-24 · R3a, leftover variance (stopped, not used)

- **Question:** how much of the variance R2's hedge leaves is out of a hedge's reach?
- **Command:** `run_r3a.py --share 0` and `--share 1`, on the 3 tuning notes.
- **Commit:** `24f1c53`. Plan: [stages/r3a-value-function.md](stages/r3a-value-function.md).
- **Problem:** the plan measured single paths. With one asset the network's leftover was
  0.0161, above the payoff's own 0.0032. A check on 2 tuning notes at 1 and 10 assets
  found why: the network's leftovers on a path and its mirror image have correlations of
  −0.75 to −0.99, so its positions cancel in the pair. R2 trained and scored it on
  pairs, so R2's results are not affected.
- **Decision:** stop, and measure pairs. The amendment in the plan was written before any
  further run.
- **Resources:** 2 processes of 1 thread, about 5 min. No container.

## 012 · 2026-12-24 · R3a, leftover variance of pairs

- **Question:** what kind of variance does each R2 hedge leave in the pair's mean?
- **Prediction:** for the network at 10 assets: curved largest, jumps second, linear under
  a quarter. The long hedge has at least twice the network's linear variance.
- **Command:** `run_r3a.py --share 0 --out …/012-0.json` and `--share 1 --out …/012-1.json`.
- **Commit:** `9920d8f`. Plan: the amendment in
  [stages/r3a-value-function.md](stages/r3a-value-function.md).
- **Result:** at 10 assets the network leaves 20% linear, 49% curved (standard error 5),
  16% jumps and 16% other. The long hedge leaves 52% linear and 35% curved. Jumps were
  not second. The other predictions held.
- **Check:** before the run, the exact grid's perfect hedge failed the linear check. The
  test had looked up its table with the wrong price unit. With that fixed it passes, and
  a test now compares the hedge with the engine path by path.
- **Decision:** build a control for the curved part.
- **Resources:** 2 processes of 1 thread, 16 min 34 s. No container.

## 013 · 2026-12-24 · R3a, can a cheap form reach the curved part?

- **Question:** how much of the network's curved variance could 3 squared or 6 product
  terms remove, instead of all 55?
- **Prediction:** products over 70% at 10 assets, and squares at least 80% of that.
- **Command:** `run_r3a.py --forms --out …/013.json`.
- **Commit:** `20a5692`. Plan: the second measurement in the same file.
- **Result:** at 10 assets, squares 82% to 93% and products 92% to 100%. Squares are 84% to
  94% of products. Both predictions held.
- **Decision:** use the squares.
- **Resources:** 1 process of 1 thread, 6 min 23 s. No container.

## 014 · 2026-12-24 · R3a, cost of the squares (planning only)

- **Question:** how much running time do the squares add?
- **Command:** a throwaway script with random weights for the new outputs, not kept. 24 blocks
  of 8,192 paths, methods alternating, on tuning notes 0 and 1.
- **Result:** 1.00× and 1.01× the time of R2's network at 3 assets, 0.92× and 0.91× at 10. The
  control's mean was 2.7 standard errors from zero in 1 of 4 cases. On new seeds with 8 times
  the pairs, all 4 were within 1.
- **Decision:** cost does not rule the idea out. The real method is timed in the plan's step 2.
- **Resources:** 1 thread for the timing, 2 processes for the check. No container.

## 015 · 2026-12-24 · R3a, tuning

- **Question:** do learned squares beat R2's network by enough to be worth confirming, and
  which network and classical hedge are best?
- **Prediction:** at 10 assets `net-square` 1.5× R2's network, `net-log` under 1.1×, and
  `long-square` under 1.25× `long-log`.
- **Command:** `run_r3.py fit tune` for each family, then `run_r3.py score tune --out …/015.json`
  (8 rounds).
- **Commit:** `bb2828d`. Plan: [stages/r3a-value-function.md](stages/r3a-value-function.md).
- **Result:** speed-up over the terminal control, geometric mean of 3 notes:

  | Assets | R2's network | net-log | net-square | net-square-48 | long-log | long-square |
  | --- | --- | --- | --- | --- | --- | --- |
  | 3 | 3.64 | 4.16 | **6.11** | 5.82 | 2.91 | 2.14 |
  | 10 | 4.59 | 5.86 | **9.00** | 7.27 | 3.17 | 3.19 |

  At 10 assets `net-square` is 1.96× R2's network (1.60 to 2.21 by note). Of that, 1.78× is
  variance and the rest is time. `net-log` is 1.28×, so that prediction was wrong: log moves
  save more time than expected. `long-square` is 1.01× `long-log`, as predicted, but at 3
  assets it is slower, and on one note it leaves 1.4× the variance.
- **Limits of this run:** 3 notes, and the winner was picked on them, so these numbers flatter
  it. Other programs used about 1 of 6 cores during the timing. A method's time on different
  notes agreed within about 5%.
- **Decision:** `net-square` passes the early stop (1.15×) and goes to the confirmation.
  Squares should not make the rival worse, so its fit is checked first; see "After
  tuning" in the plan.
- **Resources:** fits, at most 5 processes of 1 thread and about 8 GB, 1 h 38 min. The last
  4 regression fits were restarted on 4 processes to save time. Scoring, 1 thread,
  1 min 35 s. No container.

## 016 · 2026-12-24 · R3a, is the rival short of data?

- **Question:** how much of the long hedges' variance is noise from too few paths?
- **Prediction:** more than 5% could be cut for `long-square` at both sizes, and for `long-log`
  at neither.
- **Command:** a throwaway script, not kept. It fitted both hedges on half the paths and
  scored them against tuning's fits on the same 196,608 fresh paths per note (seed 707).
- **Commit:** `f44fe83`. Plan: "After tuning" in
  [stages/r3a-value-function.md](stages/r3a-value-function.md).
- **Result:** estimated cut from four times the paths, geometric mean of 3 notes:

  | Assets | long-log | long-square |
  | --- | --- | --- |
  | 3 | 10% | 28% |
  | 10 | 3% | 15% |

  `long-log` at 3 assets was predicted wrongly.
- **What it means for tuning:** entry 015 flattered the network. With this cut and no change in
  running time, its lead over the best classical hedge would be about 1.9× at 3 assets and 2.4× at 10,
  not 2.1× and 2.8×.
- **Decision:** the rule is met, so both long hedges are confirmed on 16.8 million paths.
- **Change to the code:** one pass over the paths now fits both hedges. At tuning's
  size it gave exactly the same coefficients as the separate fits, on 1 note.
- **Resources:** 1 process of 1 thread, about 35 min, beside the confirmation's network fits.
  No container.

## 017 · 2026-12-24 · R3a, leftover variance of the new network

- **Question:** did the squares remove the curved part, as the plan's explanation says?
  (Step 4 of the plan. It decides nothing.)
- **Prediction:** the curved share falls below 30%.
- **Command:** `run_r3a.py --share 2 --out …/017.json`, on the 3 tuning notes.
- **Commit:** `f762060`. Plan: [stages/r3a-value-function.md](stages/r3a-value-function.md).
- **Result:** at 10 assets, mean of 3 notes, variance of the pair's mean ×1e-5:

  | | Linear | Curved | Jumps | Other | All |
  | --- | --- | --- | --- | --- | --- |
  | R2's network (012) | 17 | 40 | 13 | 14 | 83 |
  | With squares | 12 | 13 | 13 | 10 | 48 |

  The curved share falls from 49% to 26% (standard error 2), so the prediction held. By
  note it is 14%, 27% and 37%. The curved variance itself falls by 69%, and jumps do not
  change. At 3 assets the curved share falls from 50% to 23%.
- **Caution:** at 3 assets the split is noisy. On note 1 "other" came out at −22%, which a
  variance cannot be.
- **What it suggests:** no part is over 30% now, so no single extra control would gain as
  much again.
- **Resources:** 1 process of 1 thread, 15 min 54 s, beside the confirmation's fits. No
  container.

## 018 · 2026-12-24 · R3a, confirmation

- **Question:** is `net-square` at least 1.3× R2's network at 10 assets (C3), and at least 2×
  the best classical hedge at 3, 5 or 10 (the gate)?
- **Prediction:** 1.5× R2's network at 10 assets (1.3 to 1.7). The gate passes at 10 and fails
  at 3.
- **Command:** `run_r3.py fit confirm` for both families, `run_r3.py reference confirm`, then
  `run_r3.py score confirm --rounds 24 --reference …/018-reference.json --out …/018.json`.
- **Commit:** fits `f44fe83` (networks) and `f762060` (long hedges), scoring `f390a6b`. Plan:
  [stages/r3a-value-function.md](stages/r3a-value-function.md).
- **Result:** on 6 new notes, with 95% intervals:

  | Assets | net-square ÷ R2's network | net-square ÷ best classical |
  | --- | --- | --- |
  | 3 | 1.74 (1.57 to 1.94) | 1.77 (1.70 to 1.85) |
  | 5 | 1.81 (1.68 to 1.96) | 2.03 (1.88 to 2.20) |
  | 10 | 1.74 (1.57 to 1.94) | 2.10 (1.83 to 2.37) |

  The best classical hedge is `long-square` at every size. No bias found: the largest
  distance is 2.80 standard errors, within the limit of 3.45.
- **Correction to entry 010:** R2's network led the best classical hedge by 1.79× there. Against
  this stage's rival, with log moves, squares and 4 times the paths, it leads by 1.20× (1.05 to
  1.40) at 10 assets and by 1.02× (0.93 to 1.13) at 3. Much of that lead was a weak rival.
- **Decision:** C3 passes and the gate fails, so by the plan the control is kept, the stage
  stops, and the result is written up. R4 does not start.
- **Resources:** fits, at most 5 processes of 1 thread and about 9 GB, 4 h 45 min. The
  long hedges were fitted in a different order from `fit confirm`, to use idle cores.
  References, 1 process, 56 min 20 s, beside the fits. Scoring alone, 1 thread, 7 min 45 s.
  No container.
- **Correction to entry 016:** its check took 55 min, not 35.

## 019 · 2026-12-24 · R4, step 0: stop simulating called paths

- **Question:** does it make the engine at least 10% faster to stop simulating an antithetic
  pair once both its paths have been called?
- **Prediction:** yes, by 10% to 30%.
- **Command:** `run_r4.py engine --rounds 16 --models … --out …/019.json`, on the 3 tuning notes.
- **Commit:** `7d7cfa8`. Plan: [stages/r4-one-network.md](stages/r4-one-network.md).
- **Result:** no. Speed against the engine as it is, by variance × time:

  | Assets | Engine, dropping | Network | Network, dropping |
  | --- | --- | --- | --- |
  | 3 | 1.01 | 6.21 | 6.13 |
  | 10 | 0.99 | 8.52 | 8.42 |

- **Why:** when one path of a pair is called, its mirror image usually is not. Only 0% to 4% of
  the simulation could be skipped. Dropping single paths would skip 6% to 30%, but both paths
  share their random draws, which take 44% to 72% of the engine's time. That leaves at most
  about 9% to gain before any overhead, so it was not built.
- **A first run was wrong and is not used.** At `7f1a8a0` dropping looked 1.5× slower, because
  NumPy returned the kept paths in an order that made each step about 17× slower.
  `7d7cfa8` fixed it, and `019.json` is the run after the fix.
- **Decision:** no change to any engine. The code is removed, and stays at `7d7cfa8`.
- **Resources:** 1 process of 1 thread, 1 min 26 s for the run that counts. No container.

## 020 · 2026-12-24 · R4, step 1: one network for many notes, 3 stocks

- **Question:** does one network, on notes it never saw, keep at least 50% of the speed-up of
  networks trained on each of those notes?
- **Prediction:** 60%.
- **Command:** `run_r4.py train full|offsets|linear --models …`, then
  `run_r4.py score --models … --per-note … --rounds 24 --out …/020.json`, on the 3 tuning notes.
- **Commit:** `4cb649a`. Plan: [stages/r4-one-network.md](stages/r4-one-network.md).
- **Result:** yes, 109%. Speed-up over the engine, generator time counted:

  | Method | Speed-up | Share kept | Training loss at the end |
  | --- | --- | --- | --- |
  | Network trained per note | 6.25 | | |
  | One network, all weights generated | 6.85 | 109% | 0.060 |
  | One network, only offsets generated | 2.97 | 47% | 0.139 |
  | All weights, no hidden layers | 1.40 | 22% | 0.350 |

- **How sure:** three notes. By note the full version keeps 122%, 89% and 122%, so this says
  "about as good as per-note networks", not "better". The rule needed 50%.
- **The prediction was far too low.** One possible reason is that it trained on 7 times the paths
  of one per-note fit. That was not tested.
- **Checked because it looked too good:** the generator reads only a note's terms, and the
  training notes come from another seed. Prices were compared with separate engine runs of
  8.4 million paths per note. The largest distance over 15 cases is 1.8 standard errors.
- **What it says about the design:** both parts are needed. The note has to set all the weights,
  and the hidden layers do most of the work.
- **Decision:** passes. Step 2 trains the full version on the wide range.
- **Resources:** training, 3 processes of 1 thread and about 0.9 GB each, 1 h 49 min. Scoring
  alone, 1 thread, 42 s. No container.

## 021 · 2026-12-25 · R4, step 2: train on the wide range and choose the size

- **Question:** which small network should the general network write, 8-8 (`full`) or 16-16
  (`full-16`)?
- **Rule, set before training:** the higher mean speed-up over the engine on 12 new wide-range
  notes at 3, 5 and 10 stocks.
- **Command:** `run_r4.py train wide full|full-16 --models …`, then
  `run_r4.py score wide range --models … --rounds 24 --out …/021.json`. The older tuning notes:
  `run_r4.py score wide tune --models … --per-note … --rounds 24 --out …/021-tune.json`.
- **Commit:** `3e420f9`. Plan: [stages/r4-one-network.md](stages/r4-one-network.md).
- **Result:** 8-8, narrowly. Speed-up over the engine on the 12 new notes, generator time counted:

  | Stocks | 8-8 | 16-16 |
  | --- | --- | --- |
  | 3 | 7.71 | 7.01 |
  | 5 | 6.56 | 6.44 |
  | 10 | 5.65 | 5.78 |
  | All | 6.59 | 6.39 |

- **How sure:** the two are 3% apart, and 16-16 is ahead at 10 stocks. Its training loss is lower
  (0.073 against 0.085), but it costs more time per path. 8-8 was slower than the engine on none
  of the 36 cases; its lowest speed-up was 3.86.
- **On the 3 older tuning notes,** the 8-8 network keeps 78% of the per-note speed-up at 3 stocks
  and 77% at 10. At 3 stocks that is 4.82 against 6.17. Step 1's network, trained only on 3 stocks
  and the narrow range, reached 6.85 on the same notes, so the wide training looks worse there.
  Its weakest case is note 1 at 3 stocks, 2.55 against 5.15.
- **Decision:** the 8-8 network is frozen. C4 is tested next, on notes not used so far in R4.
- **Resources:** training, 2 processes of 2 threads, below-normal priority, 7 h 32 min and
  8 h 9 min. Scoring alone, 1 thread, 10 min 50 s and 2 min 24 s. No container.

## 022 · 2026-12-25 · R4, step 2: test of C4 on notes it never saw

- **Question:** does one network for many notes keep at least 70% of the speed-up over the engine
  that networks trained on each note get, at 3, 5 and 10 stocks?
- **Prediction:** 75%, lowest at 10 stocks.
- **Command:** `run_r4.py score wide confirm --models … --per-note … --reference …/018-reference.json
  --rounds 24 --out …/022.json`, on R3a's 6 confirmation notes.
- **Commit:** `ce1a71a`. Plan: [stages/r4-one-network.md](stages/r4-one-network.md).
- **Result:** yes at every size, so C4 survives. Generator time counted:

  | Stocks | Per note | One network | Share kept | 95% interval over notes |
  | --- | --- | --- | --- | --- |
  | 3 | 6.67 | 6.07 | 91% | 80% to 99% |
  | 5 | 7.25 | 6.02 | 83% | 73% to 90% |
  | 10 | 7.10 | 5.79 | 82% | 76% to 87% |

- **How sure:** the interval's lower end is above 70% at every size, but there are only six notes.
  They come from R1's narrow range, where the per-note networks exist. Note 4 is the weakest at
  every size: 62% to 69% kept, and 2.6 times the engine's speed.
- **The other size:** 16-16 keeps 83%, 84% and 88%, and its mean speed-up is the same as 8-8's
  (5.94 against 5.96). The choice in entry 021 stands, since these notes were not part of it.
- **Bias:** passed, but only just. Of 72 cases the largest distance is 3.391 standard errors and
  the limit 3.392: `full` on note 2 with 3 stocks. That case was run again with new random
  numbers, 16.8 million paths for the network and 16.8 million for the engine. They differ by 0.6
  standard errors (0.990127 against 0.990104). The 17 other cases, 2.1 million new paths each,
  are all within 1.9 of their references. The near miss was chance. The repeat was a one-off
  script and is not in the repository.
- **Decision:** C4 survives, and step 3, the sealed audit, goes ahead.
- **Resources:** scoring alone, 1 thread, 6 min 42 s. The repeat, 5 processes, 3 min. No container.

## 023 · 2026-12-25 · R5: the sealed audit

- **Question:** on 30 notes nobody has seen, is the one general network at least 2× faster than
  the best alternative, with no bias and honest error bars?
- **Prediction:** yes, by 3× to 5.5×.
- **Command:** `run_r5.py price sealed --workers 5 --out …/023-prices.json`, then
  `run_r5.py time sealed --out …/023-timings.json`, then `run_r5.py verdict … --out …/023.json`.
- **Commit:** `65dddc1`. The network, script and rules were committed before the notes were opened.
  Plan: [stages/r4-one-network.md](stages/r4-one-network.md).
- **Result:** rules 1 to 4 pass. Rule 5 needs the app's code, which does not exist yet.

  | Rule | Needed | Found |
  | --- | --- | --- |
  | 1. Speed over the fastest rival | lower end ≥ 2 at 3, 5 and 10 stocks, both targets | lowest lower end 2.71 |
  | 2. No bias | largest distance ≤ 3.53 standard errors | 3.16 |
  | 3. Honest error bars | ≥ 92% of 400 runs | 94.75% |
  | 4. Few losers | ≤ 6 of 120 slower than the engine | 2 |

  Speed over the fastest rival, and over the engine alone. Generator and fitting time are counted:

  | Stocks | Rival, ±0.001 | Rival, ±0.0005 | Engine, ±0.001 | Engine, ±0.0005 |
  | --- | --- | --- | --- | --- |
  | 2 (reported, not in rule 1) | 2.44 (2.04 to 2.85) | 2.55 (2.16 to 2.92) | 4.11 | 5.80 |
  | 3 | 3.18 (2.83 to 3.57) | 3.00 (2.71 to 3.30) | 5.17 | 6.48 |
  | 5 | 3.12 (2.78 to 3.51) | 3.10 (2.84 to 3.39) | 4.92 | 6.19 |
  | 10 | 3.19 (2.91 to 3.50) | 3.14 (2.94 to 3.35) | 4.59 | 5.63 |

- **Against the prediction:** it came out at the bottom of the range.
- **The rival** was almost always a quick hedge fitted on 8,192 paths, not the engine: in 115 of
  120 cases at ±0.001 and 118 at ±0.0005. The plan expected the engine to be the usual rival.
- **The two losers** are notes 5 and 17 with 2 stocks. Both are so easy that one or two blocks are
  enough, so the network's extra time per path buys nothing. The worst case is 2.3× slower.
- **Not every note gains 2×.** At ±0.001, 5 of the 90 cases with 3 or more stocks are between 1.7×
  and 2× over the rival, and none is slower than it.
- **In seconds,** 10 stocks at ±0.0005 take a median of 1.2 s with the network, 3.8 s with the best
  rival and 7.1 s with the engine, on one thread of this desktop.
- **The original R5 question,** the best classical hedge with unlimited fitting, on the 6
  confirmation notes: the general network is 1.60× (1.39 to 1.77), 1.69× (1.40 to 1.96) and 1.66×
  (1.33 to 1.98) faster at 3, 5 and 10 stocks. That would not meet the original 2× rule, and
  R3a's miss stands. It is worked out from entries 018 and 022, each relative to its own engine
  timing.
- **A warning inside a pass:** the network's prices are above the engine's in 85 of 120 cases, and
  16 are more than 1.96 standard errors apart, where 6 are expected. Rule 2 looks only at the
  largest distance, so it does not see this. Entry 024 finds the cause.
- **Decision:** build the page, with rule 5 as a test in its first pull request.
- **Resources:** prices, 5 processes, below-normal priority, 44 min. Timing alone, 1 thread, 72 min.
  No container.

## 024 · 2026-12-25 · Why the network's prices sat above the engine's

- **Question:** entry 023 found the network's prices higher than the engine's too often. Which of
  the two is biased, and why? Asked after the audit. It explains the result and changes no
  verdict.
- **Hypothesis:** the engine. `remove_controls` fits the final-price coefficients on a block of
  paths and then corrects the same block. That biases each block slightly, by an amount that
  shrinks with the block's size, so averaging more blocks does not remove it.
- **Command:** `check_control_bias.py …/023-prices.json --workers 5 --out …/024.json`. On the
  audit's 120 cases with new paths, 128 blocks each, it compares a block's own coefficients with
  ones fitted on all the other blocks.
- **Commit:** `4985be3`. A first version ran as a one-off script and gave the same answer.
- **Result:** the hypothesis holds. The mean bias is −0.000044 for the engine and +0.000001 for the
  network, whose hedge has already removed most of what the coefficients could get wrong.

  | Network against engine, 120 cases | Mean distance, in standard errors | Beyond 1.96 | Largest |
  | --- | --- | --- | --- |
  | The audit as it ran | 0.62 | 16 | 3.16 |
  | The audit, with the measured bias removed | 0.00 | 11 | 3.03 |
  | New paths, coefficients from other blocks | 0.06 | 3 | 2.80 |

  About 6 beyond 1.96 are expected.
- **What it affects:** the audit's reference price was low by about 0.00004, against error bars of
  0.001 in rule 3. Rules 1 and 4 use only variance and time. Entries 018 and 022 used references
  with blocks 8 times larger, so there the effect is about 8 times smaller.
- **The app is not affected.** Its engine fits the coefficient on the first small batch and then
  keeps it fixed, which is already documented in `docs/accuracy-budgeted-pricing.md`.
- **Lesson for the next audit:** test the average distance as well as the largest one.
- **Decision:** the worst-of page fixes its coefficients after the first batch, as the app does.
- **Resources:** 5 processes, below-normal priority, 11 min. No container.

## 025 · 2026-12-30 · Rule 5: the app's copy of the network

- **Question:** does the app's NumPy version give the research version's prices on the same random
  numbers? This was the audit's last open rule.
- **Command:** `export_golden.py` freezes the research code's results. In the app's repository,
  `pytest unittests/test_worst_of.py` compares against them (pull request #21).
- **Scope:** 4 notes, one each on 2, 3, 5 and 10 stocks, 8,192 paths each. The network file has the
  audited checksum.
- **Result:** rule 5 passes, so all five rules hold. Payoffs agree to 1e-12, the hedge's gain on
  single paths to 2e-6, and hedged prices to 1e-7. The last two are looser because the network runs in
  32-bit numbers, whose rounding depends on the processor.
- **Also checked,** following the lesson of entry 024: 60 random notes priced in the app with the
  network on and off. The mean distance is −0.001 standard errors (chance gives ±0.13), 4 of 60 are
  beyond 1.96 where 3 are expected, and the largest is 2.29. This was a one-off script.
- **Decision:** the page ships visible.
- **Resources:** a few minutes on the desktop. No container.

## 026 · 2026-12-30 · Planning check: today's network on Greeks

- **Question:** before writing a plan for Greeks, is a hedged Greek unbiased, and how much noise does
  today's network remove from it? A planning check on two hand-picked notes, not a test of C5.
- **Command:** a one-off script on the app's engine (pull request #21), not kept. G0 replaces it.
- **Set-up:** 3 and 10 stocks, volatility 22% to 38%, correlation 0.5, quarterly dates, knock-in 60%.
  First stock's delta (bump 1%) and vega (bump 1 point), same random numbers up and down, mirrored
  pairs, no final-price control. 327,680 and 114,688 paths; the bump-size rows 131,072 and 65,536.
- **Result:** variance of one pair.

  | | 3 stocks, plain | with network | 10 stocks, plain | with network |
  | --- | ---: | ---: | ---: | ---: |
  | Price | 0.0152 | 0.00042 | 0.0152 | 0.00089 |
  | Delta | 0.593 | 0.131 | 0.185 | 0.0491 |
  | Vega | 0.572 | 0.173 | 0.192 | 0.0688 |
  | Delta, bump 0.25% | 2.02 | 0.579 | 0.791 | 0.202 |
  | Delta, bump 4% | 0.161 | 0.0252 | 0.0499 | 0.0111 |
  | Delta, no knock-in | 0.0671 | – | 0.0155 | – |

  Likelihood-ratio delta with the network: 4.1 and 11.9. Vega: 5.8 and 12.1. All hedged values
  agree with the plain ones within their error bars.
- **Reading:** the network cuts price noise 36× and 17×, delta 4.5× and 3.8×, vega 3.3× and 2.8×. The
  variance grows about 4× when the bump shrinks 4×, which is the sign of jumps, and the daily knock-in
  makes most of them. Time is not counted here.
- **Decision:** the plan for Greeks removes jumps before hedging ([programme 2](programme-2.md)).
- **Resources:** 2 processes, under a minute. No container.

## 027 · 2026-12-30 · G0, where the noise in a Greek comes from

- **Question:** does the network speed up Greeks more than prices (C5), and are jumps most of the noise it
  leaves (C6)?
- **Prediction:** C5 refuted, with Greeks under a third of the price's speed-up. C6 holds.
- **Command:** `run_g0.py scale`, `split --workers 5`, `time`, then `verdict`. Files `027-*.json` and `027.json`.
- **Commit:** `bb35147` for the split. The timing was repeated after an amendment, because one long process slowed
  down. The first timings are in `027-time-first.json`. Plan: [stages/g0-greek-noise.md](stages/g0-greek-noise.md).
- **Set-up:** 12 notes (seed 101) on 1, 3, 5 and 10 stocks, 32,768 mirrored pairs each. Delta and vega of three
  stocks, correlation and rate.
- **Result:** all four checks pass. **C5 is refuted:** speed-up 6.17× for the price, 1.71× for delta, 1.64× for vega.
  **C6 holds:** jumps are 85% of the noise left in both, and the knock-in is the largest (50% and 68%).
- **Not expected:** the hedge makes the smooth part of a Greek's noise 5 to 10 times *larger*, while it cuts
  the autocall's 4 to 8 times and the knock-in's 2 times. Three smaller predictions about shares were wrong.
- **Decision:** go on to G1, which must remove both the autocall and the knock-in jumps. G2 keeps its design,
  with a prediction added: today's network on top of jump removal will not beat jump removal alone.
- **Resources:** 5 low-priority processes for the split, then 1 thread for 3 minutes, twice. No container, no training.

## 028 · 2026-12-30 · G1, the fastest risk report without ML

- **Question:** how fast can delta and vega for every stock, the correlation Greek and the rate Greek be made without ML?
  The fastest method becomes the rival for G2.
- **Prediction:** removing the jumps wins, and the stop rule does not fire. Nine predictions are scored in the stage page. Four were wrong.
- **Command:** `run_g1.py variance`, `reference`, `scale`, `time`, `verdict`. Then, for Amendment 3, `again`, `capped`, and `verdict` with each. Files `028-*.json`, `028.json`.
- **Commit:** `1593010` for the main run, `9c5c3a1` for Amendment 3. Plan: [stages/g1-best-without-ml.md](stages/g1-best-without-ml.md).
- **Set-up:** 12 notes (seed 101) on 1, 3, 5 and 10 stocks, 65,536 pairs, a separate reference of 2,097,152 paths for each case. One thread
  and a fresh process for each timing.
- **Result:** all five checks pass. The rival is `slopes`: barriers turned into probabilities, every slope found by one backward pass, and a small
  correction so that the answer is still the bumped Greek. With the cap it is **13.1 times faster than separate pricings** (9.3 to 18.5), and 20
  times with 10 stocks. A 10-stock report still takes 58 times as long as one price from today's network.
- **Not expected:** 10 paths in 98,304 made 39% to 73% of the correction's noise. Capping extreme slopes, with the correction making up for it, is still
  exact and is 1.30 times faster with 10 stocks. This was found after the main verdict, so it was tested on new paths and both verdicts are kept.
- **Also:** a simple regression hedge on top gained almost nothing with 10 stocks (8 settings, tuning notes). Sobol points help with 3 stocks and not with 10.
- **Decision:** the rival is fixed. G2 may start once its own plan is approved.
- **Resources:** 5 low-priority processes for 35 minutes in all, 1 thread for 10 minutes. No container, no training.

## 029 · 2026-12-30 · Planning check: the most any hedge could add to G1's rival

- **Question:** before planning G2, how much of the noise left in the rival could perfect holdings remove, and what would a network cost?
- **Command:** one-off scripts, not kept. G2's code will include the ceiling.
- **Set-up:** tuning notes 0 and 1, seed 1023. From each hedge date, 1,024 paths were restarted from each of 128 to 1,024 random states. The next move,
  its squares and its products are independent with known size, so what they explain is an average and needs no fit.
- **Result, 10 stocks, vega:** perfect holdings with squares and products cut the rival's noise 3.4 times (note 0) and 2.3 times (note 1) with 12 dates, and
  about 8.4 and 3.9 times with 24, where the error is large. With one hedge for each of note 0's 4 observation dates: 1.7 times.
- **Cost:** an untrained shared network takes 4.4 ms for each date, for 8,192 paths and 10 stocks. The rival's main pass takes about 200 ms.
- **Reading:** a report 1.5 times faster needs a network that gets about 80% to 90% of the way to perfect.
- **Decision:** plan G2 with 12 or 24 hedge dates, squares and products, and one version first ([plan](stages/g2-does-ml-add.md)). Nothing is trained before the plan is approved.
- **Resources:** 5 low-priority processes for a few minutes. No container, no training.

## 030 · 2026-12-30 · G2 step 1, a trained hedge on the fastest risk report

- **Question:** does a small network that hedges every delta and vega make G1's rival at least 1.25 times faster on three tuning notes?
- **Prediction:** yes, about 1.35 times (plan) or 1.5 (after the trial), with 24 dates and 8 units the best.
- **Command:** `run_g2.py train 1 --blocks 2200 --workers 6`, then `variance`, `time`, `ceiling` and `verdict`. Files `030-*.json` and `030.json`.
- **Commit:** `a9d93ac` for the training and its rules. Plan: [stages/g2-does-ml-add.md](stages/g2-does-ml-add.md), Amendments 1 and 2.
- **Set-up:** notes 0 to 2 with 10 stocks, 12 networks, 18 million paths for each note. Scored on 16 blocks of 8,192 new paths. Timing on 1 thread, alone, network in NumPy.
- **Result:** **step 1 passes at 1.41 times** (1.61, 1.27, 1.38) with 24 dates and 8 units. The other settings give 1.31 to 1.39. The 95% interval over three notes is wide: 1.05 to 1.91.
- **Checks:** no bias against entry 028's reference, no heavy tails. One average gain, for a setting that was not chosen, was beyond its limit. On eight times more new paths all averages are within 0.9
  standard errors (`030-gain-again.json`, a one-off script).
- **Not expected:** the network explains 42% to 64% of what perfect holdings would, where 75% was predicted.
- **Decision:** go to step 2 with 24 dates and 8 units, on notes 3 to 11.
- **Resources:** the graphics card and 6 low-priority processes for 18 minutes, about 40 short trial runs before that, then a few minutes of scoring. No container.

## 031 · 2026-12-30 · G2 step 2, the test on nine unseen notes

- **Question:** with the setting frozen, is a full risk report at least 1.5 times faster than G1's rival at 5 or 10 stocks, with the lower end of the interval above 1.2?
- **Prediction:** no. About 1.4 times with 10 stocks and 1.3 with 5. A pass was put at one in five.
- **Command:** `run_g2.py train 2 --settings 24x8 --blocks 4400 --workers 6`, then `variance`, `time` and `verdict`. Files `031-*.json` and `031.json`.
- **Commit:** `5dba96f`. Rules: [stages/g2-does-ml-add.md](stages/g2-does-ml-add.md), step 2 and Amendment 3.
- **Set-up:** notes 3 to 11, 18 networks, 36 million paths each. Scored on 16 blocks of 8,192 new paths. Timing on 1 thread, alone.
- **Result:** **G2 passes with 5 stocks: 1.71 times (1.57 to 1.86).** With 10 stocks 1.43 (1.35 to 1.51), a miss. No case is slower than the rival.
- **Checks:** all pass. Largest gap to the reference 3.38 of a limit of 3.78. An extra check of the gains on four times more new paths found no bias (`031-gain-again.json`, a one-off script).
- **Not expected:** the pass itself, and that 5 stocks gain more than 10.
- **Cost of training:** 2.7 minutes for a note with 5 stocks and 4.9 with 10, on the graphics card. It is paid back after about 18 and 26 reports.
- **Decision:** track G goes on. Versions c and b, and G3, each need a plan and an approval first.
- **Resources:** the graphics card and 6 low-priority processes for 69 minutes, then 7 minutes of scoring and checks. No container.

## 032 · 2026-12-30 · Planning G3, what limits a risk report

- **Question:** could a general network reach 2 times, and what stands in the way?
- **Prediction:** none was written. This is a look before planning, and it decides nothing.
- **Command:** a one-off script. Figures in `032-plan.json`. The projections are arithmetic on `031-variance.json` and `031-time.json`.
- **Set-up:** notes 0 to 2 with 5 and 10 stocks, 8 blocks, seed 1099. Path making was timed on 8 random notes from the wide range.
- **Result:** the correction from slopes to bumps takes 38% of a hedged report. Even if it cost nothing, G2's networks would reach 2.19 times with 5 stocks and 1.61 with 10.
  Picking its paths by the size of their slopes needs about 1.6 times less work. The best possible choice needs about 8.5 times less.
- **Not expected:** how much the correction holds the network back. G2 did not look at it.
- **Decision:** the plan of [G3](stages/g3-one-network.md) improves the correction for both sides first, and opens the final exam only if it can be passed.
- **Resources:** 5 low-priority processes for under a minute. No training, no container.

## 033 · 2026-12-30 · G3 step 1, why G2 worked

- **Question:** C7, do removing jumps and hedging help separately? C8, is it better to train on Greeks than on prices?
- **Prediction:** C7 holds, 60%. C8 holds.
- **Command:** `run_g3.py jumps`, `train-price` and `price`. Files `033-*.json`.
- **Commit:** `14afc5a`. Rules: [stages/g3-one-network.md](stages/g3-one-network.md), step 1 and Amendment 1.
- **Set-up:** C7 on notes 0 to 2 with 10 stocks and 3 to 5 with 5. C8 on notes 3 to 5 with both, 6 new networks on G2's paths.
- **Result, C7 holds.** With the jumps left in, even perfect holdings cut the noisiest vega's noise only 1.7 to 2.9 times. Without jumps G2's real networks cut it 1.6 to 4.2 times. The ratio is 1.50 (0.99 to 2.29), and
  0.7 was needed. One case is just under 1. The ceiling's shares are uncertain by about a tenth.
- **Result, C8 holds, narrowly.** A network trained on the price makes the report take 1.35 times as long (1.18 to 1.54), and 1.3 was needed. It was given G2's running time, though it needs more. With one 10-stock note it is worse than no network.
- **Decision:** G3 trains on Greeks only.
- **Resources:** the graphics card and 6 low-priority processes, 25 of 30 minutes of training, and 9 minutes of scoring. No container.

## 034 · 2026-12-30 · G3 step 2a, six ways to pick paths for the correction

- **Question:** which rule without ML picks them best?
- **Prediction:** a rule makes the rival's report 1.15 times faster.
- **Command:** `run_g3.py rules`. File `034-rules.json`. Commit `4454420`, Amendment 2.
- **Set-up:** notes 0 to 2 with 5 and 10 stocks, 16 blocks. Timings are averages of earlier entries, so this only chooses a setting.
- **Result:** picking single paths by the average of the two guesses is best: 1.45 times faster (1.19 to 1.71). By the slopes alone it is 1.43, by the gaps alone 1.23. Picking mirrored pairs together is always worse. A part of the gain comes from sharing
  paths with the slopes.
- **Not expected:** a gain this large.
- **Decision:** that rule goes to the test on notes 3 to 11.
- **Resources:** 6 low-priority processes for under a minute.

## 035 · 2026-12-30 · G3 step 2a, the test on notes 3 to 11

- **Question:** does picking the correction's paths by rule make the rival's report at least 10% faster?
- **Prediction:** 1.15 times faster.
- **Command:** `run_g3.py rule-noise`, `rule-time` (alone) and `rule-verdict`. Files `035-*.json` and `035.json`. The noise file keeps averages over the 16 blocks, because the blocks take 35 MB.
- **Commit:** `53a1197`.
- **Result:** **adopted. The rival's report is 1.26 times faster** (1.20 to 1.32), 1.24 with 5 stocks and 1.28 with 10. No ML is involved.
- **It helps the network more.** With the same rule for both sides, G2's networks are now **2.20 times faster than the stronger rival with 5 stocks** (2.03 to 2.38) and **1.72 with 10** (1.52 to 1.93). Against the old rival that is 2.72 and 2.19.
  A 5-stock report falls from 24.0 to 8.8 seconds, on average.
- **Checks:** picking adds no bias (largest 2.92 of a limit of 3.77, average 0.93). The largest block's noise is at most 2.7 times the median (limit 3). On the same run the old method gives 1.72 and 1.43, as in entry 031.
- **Not expected:** the size of the network's gain. Planning projected 1.77 and 1.47. It assumed that only the correction's work would fall. In fact the correction also shares its paths with the slopes, which saves a second set of slopes. The paths are cheap once the network has
  removed their other noise, so the network corrects about twice the share of paths that the rival does.
- **A caution:** these nine notes have now been used several times, and each has a network of its own. This is not the sealed exam.
- **Decision:** both sides use the rule from now on. Step 2b must beat it.
- **Resources:** 6 low-priority processes for 2 minutes, then 4 minutes of timing alone.

## 036 · 2026-12-30 · G3 step 2b, three choosers of paths on the tuning notes

- **Question:** which size of trained chooser needs the least work for the correction?
- **Prediction:** one chance in three that a chooser passes step 2b (Amendment 2).
- **Command:** `run_chooser.py train`, then `noise tune`, `time tune` and `verdict`. Files `036-*.json` and `036.json`. The noise file keeps averages over the 16 blocks.
- **Commit:** `4bbc093` for the training, `784e475` for the verdict. Rules: Amendment 3.
- **Set-up:** 2,000 random notes with 2 to 10 stocks, 4,096 paths of each. Scored on notes 0 to 2 with 10 stocks.
- **Result:** on new random notes, picking by the chooser wastes 3.3 times (no hidden layer), 5.0 (two of 16) and 5.3 (two of 32) less noise than picking evenly. Against rule 2a the correction's work falls 0.91, 1.15 and 1.16 times.
  A fitted formula is no better than the rule, so what little there is comes from the network.
- **Decision:** two layers of 32 go to the test.
- **Resources:** 6 low-priority processes for 13 minutes to make the examples, 34 seconds on the graphics card.

## 037 · 2026-12-30 · G3 step 2b, the test on notes 3 to 11

- **Question:** does the chooser cut the correction's work at least 1.5 times, its own time included, with 5 and with 10 stocks?
- **Prediction:** probably not (one chance in three).
- **Command:** `run_chooser.py noise test`, `time test` (alone) and `verdict`, with `--settings "two of 32"`. Files `037-*.json` and `037.json`. Commit `493109f`.
- **Result:** **no. 1.11 times with 5 stocks (0.97 to 1.27) and 1.17 with 10 (1.10 to 1.24).** It needs 1.47 and 1.48 times fewer paths, but its own time takes most of that back. The report is 1.05 and 1.07 times faster.
- **Checks:** no bias (largest 2.45 of a limit of 3.77, average 0.75). The largest block's noise is at most 2.4 times the median (limit 3).
- **Reading:** the best possible choice leaves far less noise, but what decides it is not in the numbers that the slopes already give.
- **Decision:** not kept. Both sides use rule 2a.
- **Resources:** 6 low-priority processes for 2 minutes, then a few minutes of timing alone.

## 038 · 2026-12-30 · G3 step 3, one network for every 5-stock note

- **Question:** does one network, trained once, keep at least half of what G2's networks gain above 1, on notes it has never seen?
- **Prediction:** it keeps 65%.
- **Command:** `run_general.py train --steps 45000 --rate 7e-4`, then `noise`, `time` (alone) and `verdict --keep 0.5`. Files `038-*.json` and `038.json`. The noise file keeps averages over the 16 blocks.
- **Commit:** `14d1c89`. Rules: Amendment 4.
- **Set-up:** 45,000 steps of 4 new notes each, from G1's range. Scored on notes 3 to 11 with 5 stocks, beside G2's own networks for them. All sides use rule 2a.
- **Result:** **yes. It is 1.90 times faster than the stronger rival** (1.74 to 2.08), and G2's networks are 2.20 times (1.98 to 2.44) in the same run. So it keeps **75%** of the gain above 1, and 50% was needed.
- A report takes 20.8 seconds for the rival, 9.8 with G2's networks and 10.9 with the general one, on average. Writing the weights for a note takes 0.7 milliseconds. Each of the nine notes is 1.5 to 2.3 times faster than the rival.
  On note 5 the general network beats the one trained for that note.
- **Checks:** the gains average zero (largest 2.41 of a limit of 3.45, average -0.95). Picking adds no bias (largest 2.79 of 3.50, average -1.18). The largest block's noise is at most 1.5 times the median (limit 3).
- **Reading:** the training loss was still falling slowly at the end, from 0.367 to 0.362 over the last quarter.
- **A caution:** notes 3 to 11 have now been used several times. The general network was not trained on them, but G2's design and rule 2a were both judged on them before.
- **Decision:** go on to step 4. The longer diagnosis run is not needed.
- **Resources:** the graphics card and 6 low-priority processes for 61 minutes, after 24 minutes of trials. Scoring took 3 minutes. No container.

## 039 · 2026-12-31 · G3 step 4, the full network, first scoring

- **Question:** does one network for 2 to 10 stocks and the wide range of notes keep at least 70% of G2's gain above 1 with 5 stocks, and beat the rival on average with 10?
- **Prediction:** it keeps 60%, so a miss.
- **Command:** `run_general.py train --wide --assets 2 3 4 5 6 7 8 9 10 --trial 4 --steps 220000 --rate 7e-4`, then `noise`, `time` (alone) and `verdict --keep 0.7`, with 5 and 10 stocks. Files `039-*.json` and `039.json`. The noise file keeps averages over the 16 blocks.
- **Commit:** `7461255` for the training, `4006ba6` for the scoring. Rules: Amendments 4 to 6.
- **Set-up:** 880,000 random notes, 1.8 billion paths. Scored on notes 3 to 11, beside G2's own networks for them.
- **Result:** the marks are reached. With 5 stocks it is 1.86 times faster than the rival (1.74 to 1.99), and G2's networks are 2.20 times (1.99 to 2.43). So it keeps **71.6%**. With 10 stocks it is 1.40 times faster (1.34 to 1.47), and G2's are 1.73 times (1.55 to 1.93).
- **Checks: one fails.** On note 10 with 10 stocks the largest block's noise is 3.14 times the median (limit 3). In the same block G2's network has 3.56 and the rival 2.72, so it comes from picking paths, not from the general network.
  The others pass: the gains average zero (largest 2.84 of a limit of 3.74, average -1.49), and picking adds no bias (largest 3.41 of 3.77, average -0.85).
- **A slip found:** the plan promises 32 blocks for the correction and the script has used 16 since step 2a.
- **Decision:** no verdict yet. Amendment 7 repeats all 18 cases once on eight times the paths, and that decides.
- **Resources:** the graphics card and 6 low-priority processes for 5.2 hours, of 6 allowed. Scoring took 7 minutes. No container.

## 040 · 2026-12-31 · G3 step 4, the repeat that decides

- **Question:** the same as entry 039, on eight times the paths, after its tail check failed. Amendment 7 says this run replaces that one.
- **Command:** `run_general.py noise --repeat`, then `verdict` with entry 039's timings and `--keep 0.7`. Files `040-noise.json` (averages over the blocks) and `040.json`. Commit `b6a8b32`.
- **Result: G3 has not passed.** The marks are reached again: 71.3% kept with 5 stocks (1.86 times, 1.74 to 1.99) and 1.40 times with 10 (1.34 to 1.46). The tail is 1.44 (limit 3). But two checks are over their limits:
  the gains' average is 2.03 (limit 1.96), and the largest distance in picking is 3.82 (limit 3.77).
- **Looked into afterwards:** no bias found. The gains' average changed sign between the runs, and G2's networks moved with it. The picking miss is the rate Greek of note 3 with 5 stocks. The same paths picked 400 more times miss by 0.5 standard errors on average.
  The check's own error was wrong: it is estimated from the picked paths, which makes it too small whenever a rare large path is missed. With the exact error the miss is 1.90, not 3.82.
- **Also:** the smooth bump agrees with a plain bump on the 12 new notes for every Greek (largest 3.66 of 3.89, average 0.15, 64 blocks). File `041-rival.json`.
- **Decision:** the verdict stays. The check is corrected for later runs (Amendment 8), and the 12 new notes are scored with it.
- **Resources:** 6 low-priority processes for 21 minutes, and 4 for a few minutes. No container.

## 041 · 2026-12-31 · G3 step 4, the 12 new notes from the wide range

- **Question:** is the method at least 2.1 times faster than the rival with 3, 5 and 10 stocks, so that G4 is worth opening?
- **Prediction:** no. About 1.6 times with 5 stocks and 1.3 with 10.
- **Command:** `run_general.py noise --new`, `time --new` (alone) and `verdict --new`. Files `041-*.json` and `041.json`. Commit `0e7c555`. Rules: Amendments 6 to 8.
- **Result: no, and worse than predicted.** 1.66 times with 3 stocks (1.35 to 2.04), 1.21 with 5 (0.96 to 1.53) and **0.83 with 10** (0.69 to 1.00).
- **Checks:** two fail. The largest block's noise is 8.2 times the median (limit 3), and the largest distance in picking is 4.75 (limit 3.89), with the exact error. By Amendment 7 the tail asks for one repeat.
- **Also:** entry 040's paths were run again with the exact error of picking. Its largest distance is 3.02 there (limit 3.77), not 3.82. The gains' average is unchanged at 2.03, so that verdict would be the same.
- **Resources:** 6 low-priority processes for 3 minutes, then 6 minutes of timing alone. 13 minutes for the second look at entry 040.

## 042 · 2026-12-31 · G3 step 4, the repeat on the new notes, and why

- **Command:** `run_general.py noise --new --repeat`, then `verdict --new` with entry 041's timings. Files `042-noise.json` and `042.json`. Same commit.
- **Result: G4 stays closed.** 1.66 times with 3 stocks (1.35 to 2.05), 1.23 with 5 (0.97 to 1.55) and 0.83 with 10 (0.68 to 1.00).
- **Checks:** tails 3.75 (limit 3) and the largest gain 3.93 (limit 3.85) fail. Picking passes (2.78 of 3.89).
- **Followed up:** that gain is 0.23 standard errors from zero on 2,048 new blocks (seed 1099), and the largest of the note's 20 gains is 1.81. A second note gives 1.85 on 1,024 blocks. No bias found.
- **Reading:** the correlation Greek decides the length of 10 of the 12 hedged reports with 10 stocks, and of none on notes 3 to 11. The network does not hedge it. Its other cuts remain, but a block takes about 1.6 times as long.
  Arithmetic says that hedging correlation as well as vega would give about 1.17 times with 10 stocks, so it would not open G4.
- **Decision:** C9 is not supported. The sealed notes stay sealed. The network is kept as `models/general-slopes.npz`.
- **Resources:** 6 low-priority processes for 17 minutes, then 4 minutes for the follow-up.

## 043 · 2026-12-31 · M0 step 1, the richer markets are built and checked

- **Question:** does the new code give the old results in the simple market, and exact averages in the richer ones?
- **Command:** `pytest research/ml-monte-carlo/test_m0.py`, `test_m0_scoring.py`, and `test_quotes.py` with the app's environment. New files `markets.py`, `option_quotes.py` and `run_m0.py`. No earlier file changed.
- **Result:** all pass, 22, 11 and 6 tests.
  - Simple market: payoffs equal to 1e-9 and gains to 1e-5 on every path, with 3 and 10 stocks.
  - The expected square agrees with 4 million simulated moves, for unequal pairs, a changing volatility and skew.
  - One stock with skew agrees with the exact grid on three contracts.
  - Simulated one-year options give back their volatility within 0.3 points.
- **Can the checks fail?** Yes. Three deliberate mistakes in the expected square were each caught.
- **Rehearsal:** one note with made-up stocks (seed 1099) puts the full run at about 1.6 hours for prices, 0.4 for noise and 0.9 for timing. The 24 notes were not priced.
- **Resources:** up to 6 low-priority processes for about 2 minutes. No container.

## 044 · 2026-12-31 · M0 steps 2 and 3, run A: each pair has its own correlation

- **Question:** does one average correlation give the wrong price, and does today's network keep half of its speed-up when the pairs differ?
- **Prediction:** the price moves by 0.002 on average, and 85% of the speed-up is kept.
- **Setup:** 24 new notes, 3, 5 and 10 stocks, 144 cases. The page's saved market of 2026-12-30, with only the fields needed kept in `044-market.json`. Rules: the plan with Amendments 1 and 2.
- **Command:** `run_m0.py price` and `noise` with `--markets simple pairs --workers 6`, then `time` alone, then `verdict`. Files `044-*.json` and `044.json`. Commit `1b6484d`.
- **Result, price: it moves, more than predicted.** The average size is 0.0026 with 3 stocks (0.0011 to 0.0042), 0.0087 with 5 (0.0043 to 0.0132) and 0.0160 with 10 (0.0116 to 0.0204).
  The richer price is higher in 16, 19 and 24 of the 24 notes. The largest change is 0.038.
- **Result, speed: the network keeps all of it.** The share kept is 98% at ±0.001 (94% to 102%) and 101% at ±0.0005 (99% to 104%). It is 2.8 to 3.6 times faster than the fastest rival, lowest lower end 2.46.
  No case is slower than the engine. The simple twin has one.
- **Checks:** all pass. Largest distance 3.28 for gains and 2.92 for prices (limit 4.09), averages −0.40 and 0.52 (limit 2.73), largest tail 2.00 (limit 3).
- **Decision:** Pairs meets every condition to be proposed for the site. C10 is not settled: it also needs Skew, in run B.
- **Looked at afterwards, not a test:** the change grows with how unequal the pairs are (its correlation with their spread is 0.44, 0.82 and 0.46 with 3, 5 and 10 stocks).
- **Resources:** 6 low-priority processes for 34 minutes, then 16 minutes of timing alone. No container.

## 045 · 2027-01-01 · M0 steps 0, 2 and 3, runs B and C: skew, and the decision about the site

- **Question:** do a changing volatility and skew move the price, does today's network keep half of its speed-up, and would each pair's own correlation alone bring the page closer to the richest market?
- **Prediction:** Term moves the price by 0.002 and keeps 90%, Skew 0.008 and 70%, All 0.008 and 60%. Run C: yes with 10 stocks, too close to call with 3.
- **Setup:** quotes read once, 2026-12-31 15:30 UTC, all 16 stocks usable. The first fit had the skew upside down, because Yahoo's volatilities ignore the interest rate and the dividend. Fixed before any
  note was priced (Amendment 4). The same 24 notes and seeds as entry 044, 288 cases in run B and 72 in run C.
- **Command:** `run_m0.py calibrate`; `price` and `noise` with `--markets simple term skew all`; `price --markets pairs`; `time` alone; `verdict` and `closer`. Files `045-*.json` and `045.json`. Commit `4ea63bc`.
- **Result, price.** Average change with 3, 5 and 10 stocks:
  - Term: size 0.0006, 0.0005 and 0.0004. **Hardly moves it.**
  - Skew: −0.032, −0.046 and −0.068. **Moves it,** four to eight times more than predicted. Lower in 71 of 72 cases.
  - All: −0.029, −0.037 and −0.051. The page's price is 3%, 4% and 6% too high.
- **Result, speed.** Share kept at ±0.001 and ±0.0005:
  - Term: 102% and 104%. Holds.
  - Skew: 68% (61% to 76%) and 57% (49.3% to 65%). **Undecided:** one lower end is just under 50%.
  - All: 67% (60% to 74%) and 56% (49.6% to 64%). Undecided, for the same reason.
  - In All it is still 1.7 to 2.2 times faster than the fastest rival (lowest lower end 1.61) and 2.4 to 3.3 times faster than the engine. No case is slower than the engine.
- **C10 is undecided.** Pairs holds (entry 044), Skew does not reach the bar.
- **Result, run C: no.** With each pair's own correlation alone the price is *further* from All, by 0.002, 0.008 and 0.017 with 3, 5 and 10 stocks. Today's page is already too high, and the change raises it.
- **Checks:** all pass. Run B: largest distance 3.49 for gains and 2.57 for prices (limit 4.25), averages −0.12 and 0.79 (limit 2.73), largest tail 2.08 (limit 3). Run C: 3.14 and 1.96 (limit 3.92), averages −0.34 and −0.72.
- **Decision:** by the plan's table, Term is dropped, and Skew and All go to M1. The change to the site is not built alone.
- **Looked at afterwards, not a test:**
  - *Is so large an effect believable?* The skew rule is set at 90% and 100% only. It gives back the market's one-year volatilities from 80% to 120% within 0.1 points on average. At 70% it is 0.7 points too low, and at 60% 1.5.
    So real skew is steeper where the knock-in is, and the page's error is probably larger than measured.
  - *Where did the speed go?* The network removes about 10 times the noise in Simple and 5.8 times with skew. A block's time against the engine's hardly changes. The rivals are fitted with the skew, and remove 2.4 times instead of 2.1.
- **Resources:** 6 low-priority processes for 1 hour 43 minutes, then 35 minutes of timing alone. With run A: 2.3 of 4 hours, and 0.9 of 3. No container.

## 046 · 2027-01-01 · Planning M1: what retraining has to win back

- **Question:** how much better must a retrained network be in M0's richest market (All), and where is today's network losing?
- **Setup:** arithmetic on entry 045's saved noise and times, 24 notes with 3, 5 and 10 stocks. Nothing was simulated or trained.
- **Result, where the loss is:** the network removes 5.7 to 5.9 times the noise in All and 10.2 to 10.6 in the simple market, at every size alike. Winning it all back would cut its noise about 1.75 times.
- **Result, what is needed:** the time to a target was worked out again with the network's noise divided by a factor and its running time unchanged. At 1.2 the lowest speed-up over the fastest rival is 2.08, with a lower end of 1.95.
  At 1.3 it is 2.23 and 2.10. So 2 times with the lower end at 2 needs about 1.25.
- **A hint, not a test:** the share of noise removal kept was compared with six properties of a note (rank correlation). Notes with a low coupon (0.58), a low knock-in (0.42) or a strong skew (−0.41) keep less. With six looks at 24 notes, one of these could be chance.
- **Decision:** the plan is [stages/m1-retrain-for-skew.md](stages/m1-retrain-for-skew.md). It waits for approval.
- **Resources:** a few seconds. No container, no training.

## 047 · 2027-01-01 · M1 step 2: a short training in the market with skew

- **Question:** does training in a market with skew and unequal pairs help at all, and does it matter that the network is told about them (C12)?
- **Prediction:** told cuts the noise 1.25 times and untold 1.1, so C12 holds.
- **Setup:** four trainings of 10,000 steps that start from the site's network, on random markets (seed 1070). Scored in All on M0's 24 notes and M0's paths.
- **Command:** `run_m1.py train told-fast|untold-fast|told-slow|untold-slow --steps 10000`, then `noise results/045-market.json` and `trial`. Files `047-noise.json` and `047.json`. Commit `bbb3109`.
- **Result:** noise cut against today's network, averaged over 24 notes:
  - Told: 1.83 times at the fast rate and 1.85 (1.63 to 2.10) at the slow one.
  - Untold: 1.69 and 1.73 (1.54 to 1.94).
  - Told over untold, each at its better rate: 1.07 (1.05 to 1.09). **C12 is refuted:** the bar was 1.1.
- **Too good to believe at once, so it was checked:**
  - Today's network has exactly the noise that entry 045 saved.
  - On 8 of the notes with 3, 5 and 10 stocks, 0.5 million paths each, the gains average zero (largest distance 3.01 and 2.90 of a limit of 3.47 for 24 cases, averages -0.15 and -0.21). The prices agree with M0's long runs (largest 2.02, averages -1.1 and -1.0).
  - The loss fell from 0.18 to 0.14 within about 100 steps, and only to 0.12 in the other 9,900. So today's network lacked something simple. What it is was not tested.
- **Decision:** by the rule *untold* goes on, at the slow rate. Step 3 trains it for 100,000 steps.
- **Resources:** the graphics card and 6 low-priority processes for 24 minutes, then a few minutes of scoring. No container.

## 048 · 2027-01-01 · M1 step 3: the full training

- **Question:** does the chosen network, *untold*, cut the noise at least 1.2 times after the full training, so that the exam may open?
- **Prediction:** 1.4 times.
- **Setup:** 100,000 steps from the site's network: 400,000 random notes and 0.4 billion paths, seed 1070. Scored in All on M0's 24 notes and M0's paths.
- **Command:** `run_m1.py train untold-slow --steps 100000`, then `noise results/045-market.json`. File `048-noise.json`. Commit `5ccf4b2`.
- **Result:** 1.73 times (1.54 to 1.94), between 1.06 and 2.82 by note. It removes 11.2, 10.0 and 9.0 times the noise with 3, 5 and 10 stocks. **The exam opens.**
- **Ten times more training added nothing.** Against the short trial's network it leaves the same noise (1.000 times).
- **Decision:** the network is frozen as `models/general-skew.npz`. The exam's notes are opened next.
- **Resources:** the graphics card and 6 low-priority processes for 56 minutes of 6 hours allowed, then a few minutes of scoring. No container.

## 049 · 2027-01-01 · M1 step 4: the exam

- **Question:** on 30 new notes in All, does the new network pass the site's own bar, and is it at least 1.2 times faster than today's (C11)?
- **Prediction:** 60% that it passes, 55% that C11 holds, 1.35 times today's speed. 5% slower than today's in the simple market.
- **Setup:** 90 cases in All and 90 in the simple market, seeds 1071 to 1076. Network `models/general-skew.npz`, frozen in `9c15cbc` before the notes were opened.
- **Command:** `run_m1.py exam` for `bars`, `noise`, `prices`, `times` and `noise --repeat`, then `verdict`. Files `049-*.json` and `049.json`.
- **Result: passed, all four rules.** At least 2.68 times faster than the fastest rival in every combination of size and accuracy, lowest lower end 2.51. No bias (largest distance 2.67 of 3.98). Error bars hold in 94.2% of 450 runs. No case is slower than the engine.
- **C11 holds:** 1.55 times faster than today's network (1.41 to 1.71).
- **A check failed first.** One simple hedge, `square-12`, had a long tail in one simple-market case (3.75, limit 3). By the rule the noise was measured again on 4 times the paths. The tails are then clean, and no number above moved by more than 1.5%. The first run would have passed too.
- **Wrong prediction:** in the simple market the new network is not 5% slower than today's but 38% slower (0.62 times the speed, 0.56 to 0.68). It removes 5.1 to 5.5 times the noise there, against 9.8 to 10.1.
- **Decision:** the new network is the one to propose, together with skew and pairs, once step 5 agrees. Not for the simple market.
- **Resources:** 6 low-priority processes for 60 minutes and 55 more for the repeat, and 24 minutes of timing alone. OneDrive was syncing just before the timing, so it was started only after the processor was quiet. No container.

## 050 · 2027-01-01 · M1 amendment 3: does telling matter without skew?

- **Question:** is one network that is *told* about the skew good enough in the simple market too (C13)? And is not being told the reason that the new network is worse there?
- **Prediction:** told cuts the noise 0.8 times against today's network and untold 0.55. 30% that C13 holds.
- **Setup:** the trial's four networks from entry 047, unchanged, in the simple market on M0's 24 notes and M0's paths. Nothing was trained.
- **Command:** `run_m1.py noise results/045-market.json --scored-in simple`, then `trial`. File `050-noise.json`. Commit `1087568`. The `trial` command also prints a verdict on C12. It does not apply here: C12 is about All.
- **Result, C13: refuted, narrowly.** Told cuts 0.894 times (0.872 to 0.916), so it leaves 12% more noise than today's. The bar was an average of 0.9. The fast rate gives 0.897, which also misses.
- **Result, the reason: supported.** Untold cuts 0.51 (0.44 to 0.58). Told over untold, both at the slow rate, is 1.76 times; the `trial` command, which takes each one's better rate, gives 1.77 (1.57 to 2.00).
- **Noise removed in the simple market,** with 3, 5 and 10 stocks: today's 10.6, 10.3 and 10.2, told 9.6, 9.2 and 9.0, untold 5.2, 5.2 and 5.3.
- **Checks:** today's network has exactly the noise that entry 045 saved. Bias and time were not measured here.
- **Decision:** by the rule, the site would use today's network wherever there is no skew. No exam is proposed for a told network.
- **Resources:** 6 low-priority processes for 7 minutes. No container.

## 051 · 2027-01-02 · Reading: how much of the method was known already?

- **Question:** which parts of the learned hedge are new, and which were published before? The README claimed that no learned control variate had been tested on an autocallable.
- **Setup:** the papers' own text, downloaded and searched, and the parts on method, tests and limits read. Papers [2], [3], [4] and [5] of the README, the tensor paper of programme 2, and a companion of [2] that was not on the list: arXiv 2011.10630. Seven web searches. Nothing was run.
- **Result: the claim was wrong.** The companion paper trains a hedge for an autocallable and uses it as a control variate. It has one stock with random volatility, two call dates, no coupons and no knock-in. The correlation of the hedge's gains with the payoff is 0.948.
  By 1 / (1 − 0.948²) that would cut the variance about 10 times. No running time is given, and no classical rival.
- **Already published:** a learned hedge that cannot bias the price [2]; one network trained for a range of markets [2, 5]; such a hedge on an autocallable with one stock.
- **Not found:** several stocks with a daily knock-in; a generator that writes a very small network for each note; learned squares on such a note; a comparison by running time with a fitted classical hedge, in a sealed exam.
- **Not read:** Ech-Chafiq et al. [6], because the archive blocks automated downloads. Yu and De Col and Kuppinger were not opened. Alm et al. and the two papers on Greeks were only searched for key words. None may be cited as read.
- **Decision:** the README is corrected. The contribution is described as putting known ideas together, making them fast enough, and testing them strictly on a harder note. Novelty is not claimed.

## 052 · 2027-01-02 · M2: does the plan for the site survive random volatility?

- **Question:** is the skew rule planned for the site close enough to a market where volatility moves by itself (C14)? Is M1's network still at least 2 times faster than the fastest rival there, and unbiased (C15)?
- **Prediction:** C14 holds (75%), C15 holds (55%). Matched above All by 0.003, real-together below Matched by 0.004, the link moves prices by 0.003. The network loses about a fifth of its speed-up.
- **Setup:** 24 new notes with 3, 5 and 10 stocks, seeds 1080 to 1085. All 16 stocks could be fitted to their one-year options at 70%, 90% and 100%. Network `models/general-skew.npz`, frozen. Nothing was trained.
- **Command:** `run_m2.py fit`, `prices`, `noise`, `times`, `noise --repeat`, then `verdict` on the repeat. Files `052-*.json` and `052.json`. Commits `1535907`, `ff48864`, `cf17524`.
- **Result, C14 holds.** Average error, as a share of the amount invested:

  | Market taken as the truth | Simple, the page today | All, the planned page |
  | --- | --- | --- |
  | Real, volatilities separate (link 0) | 0.049 | 0.015 (0.012 to 0.017) |
  | Real, volatilities together (link 0.8) | 0.034 | 0.006 (0.005 to 0.008) |

  All's error less half of Simple's: −0.010 (−0.012 to −0.008) and −0.011 (−0.015 to −0.007). With link 0 and 10 stocks, All is still 0.028 too high on average.
- **Result, C15 is refuted.** Speed-up over the fastest rival: 1.65 (1.54 to 1.77) with link 0 and 1.71 (1.60 to 1.83) with link 0.8, against 3.10 in All. It falls from 1.7–2.0 with 3 stocks to 1.4–1.5 with 10. The lowest lower end is 1.29. No case is slower than the engine.
- **Result, no bias.** Gains: largest distance 2.90 of 4.18, average −0.55 of 2.50. Prices: 3.20 and −1.41, same limits.
- **Where the speed goes:** the network removes 10.3 times the noise in All, and 5.5 and 5.0 times here. The quick hedges remove about the same as before (2.0 to 2.4 times in All, 2.1 to 2.8 here). The likely reason is that holding stocks cannot cancel volatility's own moves. That was not tested.
- **A check failed first.** The quick hedge `square-12` had long tails in two cases (4.13 and 3.95, limit 3). By the rule the noise was measured again on 4 times the paths, and those numbers are used above. The tails are then clean, and no speed-up moved by more than 1.5%. C15 was refuted by the first run too.
- **Wrong predictions:** Matched is *below* All, by 0.001. Real-together is not below Matched (+0.002, −0.001 to 0.005). The link moves prices by 0.015, five times more than predicted, and by 0.030 with 10 stocks. The network lost about 45% of its speed-up, not a fifth. C15.
- **Decision:** by the plan's table, the site's design goes on with skew, pairs and the new network, and states the error that is left. "At least 2 times faster" is claimed for the skew market only; the speed-up found here is stated beside it. M1's step 5 still has to agree first.
- **Resources:** 6 low-priority processes for 70 minutes (prices), 29 (noise) and 109 (repeat), and 42 minutes of timing alone. No container, no download.
