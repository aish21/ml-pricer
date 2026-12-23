# R2: a learned hedge

Plan written 2026-12-23, before any formal run. Findings are added below it.

## Question

Does a small network, trained for one note, price it faster than the best
classical method, and does its advantage grow with the number of assets (C2)?

## The network

- It sees the worst performance, whether the note has knocked in, the
  missed-coupon count, and how close each asset is to the worst one.
- It has two small hidden layers. Its weights change smoothly with the date. They
  are worked out once per date after training, so the date costs nothing when
  pricing.
- It gives three numbers per path. Each says how much money to hold in assets within a
  given distance of the worst. With one asset it gives the holding itself.
- It is trained in PyTorch on fresh antithetic paths, to minimise the variance of
  what the engine averages. It runs in plain NumPy, inside the same estimator as
  the regression hedge.

**How this shape was chosen.** By trial on one tuning note, before this plan. Networks
of 32 units removed more variance but cost too much. One hidden layer was too weak.
A network fed raw gaps for 10 assets barely matched the regression hedge, because it
had to learn which asset was worst. In these trials the final shape was 1.4 to 1.6
times as fast as R1's regression hedge. They are not evidence: one note, short runs
and two processes at once.

## The bar

R1's regression hedge was fitted on 65,536 paths. The network trains on about 2.5
million, so part of any gain could be data rather than the model. A **long-fitted
hedge** is added: the same bins, fitted on 589,824 paths, with finer bins allowed.
The network has to beat the better of the two at each basket size.

## Settings, fixed in advance

| | |
| --- | --- |
| Training | 600 steps of 2,048 antithetic pairs |
| Tuning | R1's 3 tuning notes at 1, 3 and 10 assets, 8 rounds. Networks: 8-8 units on 48 or 96 dates, 16-16 on 48. Long hedge: 16 or 48 bins on 48 dates, 48 bins on 96 |
| Tuning rule | One setting per method for every size: highest geometric-mean speed-up |
| Comparison | R1's 6 comparison notes, which no network has seen, at 1, 2, 3, 5 and 10 assets. 24 rounds of two 8,192-path blocks, new seeds |
| Reference prices | Those of entry 004 |
| Limits | Fits: two processes of one thread each, in runs under 10 minutes. Scoring: one thread, alone |

**Amendment after the first tuning run (entry 006), before any comparison note was
used.** That run used the settings above and exposed two faults:

- 600 steps is too few. On one 1-asset tuning note, going from 600 to 1,000 steps
  halved the loss (2.95e-4 to 1.56e-4).
- Every note started from the same random weights, so one poor draw could spoil them
  all. Starting weights alone moved the final loss by up to 37%.

The tuning is repeated on the same notes with 1,200 steps and a separate start for each
note. The long hedge gets the same chance: 2.2 million paths instead of 589,824,
because its finer bins also looked short of data. The candidates, tuning rule,
decision rules and predictions do not change. A smaller network is not tried: with 10
assets the 8-8 one already costs only about 5% more time than the table.

## Decision rules

- **Gate:** at 3, 5 or 10 assets, the network's speed-up over the best classical method
  has a lower 95% bound of at least 2.
- **C2 is refuted** if that ratio at 5 and at 10 assets is no larger than at 2.
- **Bias:** no mean differs from the reference by more than the 5%-overall limit.
- Training time is reported with the amount of pricing needed to pay it back.

If the gate fails, the programme says R3 still tries the learned value function.

## Predictions

- The network beats the best classical method at every size, by 1.2× to 1.6×.
- **The gate fails.** 2× needs more than a hedge on 48 to 96 dates can give.
- The long fit improves the regression hedge by 10% to 25%.
- C2 survives weakly: the ratio is larger at 10 assets than at 2.

## Follow-up: larger training budget

Written while the comparison networks were training, before any of them was scored.

- **Why:** the chosen network sits at the edge of the date grid, and doubling its
  training helped a lot (entry 007). The 10-minute limit stopped the tuning. The
  limit has since been lifted for training.
- **Question:** with more dates and steps, does the network reach 2× the best
  classical method?
- **Tuning:** the same 3 tuning notes at 1, 3 and 10 assets. Networks of 8-8 units:
  192 dates with 1,200 steps, 96 dates with 3,600, 192 dates with 2,400. The long hedge
  gets twice its paths, with 48 bins on 48 or 96 dates. The settings of entry 007
  stay in as candidates, and the tuning rule is the same.
- **Confirmation:** 6 **new** notes from a new seed, with new reference prices, at 2, 3,
  5 and 10 assets. The first comparison's notes are not reused, because its result
  will be known by then.
- **Rules:** the gate, the C2 rule and the bias limit are unchanged. The first
  comparison is reported whatever this shows. This is the last round of tuning in R2.
- **Prediction:** the ratio rises at 10 assets, to between 1.6× and 1.9×, and the gate
  still fails. More dates cost pricing time that the lower variance has to repay.
- **Limits:** 2 processes of 1 thread, 2 GB, no fit over an hour, no container.

## Findings: first comparison

Entry 008, on 6 notes no network had seen. Speed-ups are over the terminal control.

| Assets | R1's hedge | Long-fitted hedge | Network | Network ÷ best classical (95%) |
| --- | --- | --- | --- | --- |
| 1 | 2.07× | 2.76× | 2.42× | 0.88 (0.79–0.98) |
| 2 | 1.70× | 2.30× | 2.68× | 1.16 (1.08–1.23) |
| 3 | 2.01× | 2.44× | 3.07× | 1.26 (1.16–1.37) |
| 5 | 2.23× | 2.62× | 3.61× | 1.38 (1.24–1.49) |
| 10 | 2.30× | 2.61× | 3.72× | 1.43 (1.28–1.58) |

- **The gate fails.** The best lower bound is 1.28, against the 2 it needs.
- **C2 survives.** The ratio is larger at 5 and 10 assets than at 2, and that also
  holds on each of the 6 notes. The interval at 10 assets still overlaps the one at 5,
  so growth beyond 5 is not shown.
- **No bias found.** The largest distance from the reference is 3.14 standard errors,
  within the limit of 3.53. It belongs to the terminal control, not a hedge. The same
  note and method gave −0.33 in entry 005, so it looks like chance.

**Why it falls short.** With 10 assets the network cuts variance 6.8×, against 3.6× for
the long hedge. It also costs 1.83× the terminal control's time, against 1.37×. Had it
cost no more than the table, its lead would be about 1.9×. So a cheaper network is not
enough on its own: 2× also needs less variance left over. This split was worked out
after the run, and is not a test.

**Training time.** Each fit is for one note. Prices needed before the network's extra
training pays off, at a 95% half-width of ±0.001 (medians over notes):

| Assets | Network fit | Time per price: long hedge, network | Prices to repay, against the long hedge | Against the terminal control |
| --- | --- | --- | --- | --- |
| 1 | 38 s | 4.8 ms, 5.9 ms | never | 4,762 |
| 2 | 109 s | 21 ms, 18 ms | 25,096 | 3,284 |
| 3 | 134 s | 60 ms, 47 ms | 7,743 | 1,267 |
| 5 | 184 s | 135 ms, 96 ms | 3,022 | 721 |
| 10 | 470 s | 386 ms, 246 ms | 2,286 | 655 |

At ±0.0005 these counts are 4 times smaller. The fits ran two at a time, so their times
are slightly high. One network per note therefore only suits a note priced thousands
of times. This is what C4 has to change.

**Predictions.** The failed gate and C2's survival were predicted. Two were wrong: the
network loses with one asset instead of winning everywhere, and the long fit helped by
33% and 35% at 1 and 2 assets, above the predicted 10% to 25%.

## Findings: follow-up

Entry 010, on 6 new notes. The chosen network has 8-8 units on 96 dates and 3,600
training steps. The long hedge has 48 bins on 96 dates and 4.3 million paths.

| Assets | R1's hedge | Long-fitted hedge | Network | Network ÷ best classical (95%) |
| --- | --- | --- | --- | --- |
| 2 | 2.51× | 3.60× | 4.47× | 1.24 (1.12–1.39) |
| 3 | 2.56× | 3.39× | 4.86× | 1.44 (1.32–1.58) |
| 5 | 2.56× | 3.19× | 5.09× | 1.60 (1.51–1.70) |
| 10 | 2.47× | 2.82× | 5.07× | 1.79 (1.62–1.93) |

- **The gate fails again.** The best lower bound is 1.62, against the 2 it needs. With
  10 assets the upper bound is also below 2.
- **C2 survives again**, and on each of the 6 notes. The ratio at 10 assets is now also
  above the one at 5, by 1.12× (1.05–1.20). That last comparison was not planned.
- **The pattern:** the long hedge fades as assets are added, from 3.60× to 2.82×. The
  network holds, at 4.5× to 5.1×.
- **No bias found.** The largest distance is 3.22 standard errors, within the limit of
  3.47. All three hedges sat 2.3 to 3.2 below the reference on the same note, so that
  reference was computed again with a new seed and 8 times the paths. Every method is
  within 1.5 standard errors of the new price. The old reference is 2.8 away, so it
  was the outlier.

**What is missing.** With 10 assets the network cuts variance 9.4×, against 4.9×, and
costs nearly the same time: 1.85× the terminal control's, against 1.74×. At equal cost
its lead would still be about 1.9×. So the shortfall is variance the network leaves
behind, not its speed.

**Training time**, measured as in the first comparison:

| Assets | Network fit | Time per price: long hedge, network | Prices to repay, against the long hedge | Against the terminal control |
| --- | --- | --- | --- | --- |
| 2 | 322 s | 23 ms, 16 ms | 39,550 | 4,496 |
| 3 | 386 s | 52 ms, 38 ms | 21,768 | 2,524 |
| 5 | 554 s | 122 ms, 79 ms | 9,521 | 1,935 |
| 10 | 1,401 s | 357 ms, 200 ms | 6,786 | 1,728 |

The larger budget prices faster, but with 3 or more assets it takes about 3 times as
many prices to repay as the first network did. The two comparisons use different notes, so the gap between them is
not all due to training. On the same tuning notes, longer training gave 19%.

**Predictions.** Both held: the ratio at 10 assets is within 1.6 to 1.9, and the gate
fails.

## Decision

A learned hedge of this kind is worth 1.2 to 1.8 times the best classical method, and
more with more assets. It does not reach 2×. R2 stops here, as planned. R3 tries the
learned value function, which can also remove the risk a hedge leaves between dates.
