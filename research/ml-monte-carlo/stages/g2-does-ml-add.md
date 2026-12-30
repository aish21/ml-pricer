# G2: does a network add anything once the jumps are gone?

Written 2026-12-30, before any training. Status: **approved the same day, with Amendment 1. Step 2 passed at 1.71 times with 5 stocks, and at 1.43 with 10 it missed.** Results are added below. Changes go in a dated amendment.

## Question

[G1](g1-best-without-ml.md) built the fastest risk report without ML. Its noise is now smooth, and most of it is in vega.
**Can a trained hedge make that report at least 1.5 times faster?**

If not, track G stops, and the finding is "remove the jumps, and ML is not needed".

## What was measured before planning

Entry 029. No training. Tuning notes 0 and 1 only.

### A ceiling for any network

A hedge holds amounts of each stock, decided from the past, over one step. Suppose the holdings were *perfect*. How much noise would be
left? This can be measured by restarting many paths from the same point and seeing how much of what follows is explained by the
next move. It needs no network, and no network of this kind can do better.

How many times less vega noise than the rival, 10 stocks, with holdings of each stock and of squares and products of moves:

| Hedge dates in the year | Note 0, 4 observations | Note 1, 12 observations |
| ---: | --- | --- |
| 4 | 1.7 | |
| 12 | 3.4 (2.9 to 3.9) | 2.3 (2.1 to 2.6) |
| 24 | 8.4 (4.9 to 28) | 3.9 (2.5 to 9.0) |

Average of the five noisiest vegas, except for 4 dates, which is the noisiest one. Range: two standard errors. The bottom row is rough.

- **How often the hedge acts matters most.** One hedge per observation date, as in G1's regression hedge, could never have won with 4 dates.
- **Holdings alone are not enough.** Without squares and products the cuts at 12 dates are 2.0 and 1.7.

### What the network costs

An untrained network of the shape below takes 4.4 ms for each hedge date, for 8,192 paths and 10 stocks. The rival's main pass takes about
200 ms. So 24 dates add about half.

### What that allows

Speed-up of a whole report on 10 stocks, with the correction's noise and time included. "Gets 80%" means that the network removes 80% of what perfect holdings
would.

| Hedge dates | Note | Perfect | Gets 90% | Gets 80% | Gets 60% |
| ---: | --- | ---: | ---: | ---: | ---: |
| 12 | 0 | 1.94 | 1.69 | 1.51 | 1.25 |
| 24 | 0 | 2.91 | 2.13 | 1.71 | 1.25 |
| 12 | 1 | 1.46 | 1.36 | 1.28 | 1.14 |
| 24 | 1 | 1.77 | 1.54 | 1.37 | 1.13 |

**This is a close call.** A pass needs a network that gets roughly 80% to 90% of the way to perfect. It also makes C9, 2 times faster on a sealed exam, look unlikely in
this form.

## The design

```mermaid
flowchart LR
  P["Path so far<br/>steered levels, weights,<br/>gaps to the worst stock"] --> N["Small network<br/>the same one for every stock"]
  N --> H["Holdings for<br/>every delta and vega"]
  M["Next move<br/>as first drawn, not steered"] --> G["Gain<br/>averages zero"]
  H --> G
  G --> R["Slope minus gain"]
  S["Slope of the path<br/>from G1, capped"] --> R
```

**One small network, shared by all stocks.** For stock `i` it reads the stock's gap to the worst, its volatility and the common state: both weights, both
steered levels, expected missed coupons and time left. It returns a few numbers for each stock. The gain taken off the vega of stock `i` is

`own part (i's move and its square)  +  Σ_r f_r(i) × (Σ_j g_r(j) × move of j)`

The second part lets every stock's move help every stock's Greek, at a cost that grows with `n` and not with `n²`. Products of moves
enter in the same way. Four terms `r`. Delta has its own outputs. Correlation and rate are not hedged, because they are far from
deciding the report.

**No bias.** The state uses only the past. The gain is earned on the moves as they were first drawn, before any steering, and
those average zero whatever happened before. Squares and products have their known averages taken off. So every gain
averages zero for any weights. The correction of G1 is unchanged.

**Trained on the noise of Greeks directly.** The backward pass gives every path's slopes, so they are the labels. The loss is
the leftover variance of pair means, summed over all deltas and vegas in units of the accuracy each needs. New paths are drawn for every step, so
nothing can be memorised.

## Change to the programme's plan

The programme lists four versions. This one is **d**: jumps removed, trained on Greeks. It goes first, because it alone
decides the stage. The others explain *why* it works, so they run only if it passes:

- **c**, the same network without jump removal, for C7;
- **b**, a network trained on the noise of the price, whose gain is then differentiated, for C8;
- **a**, today's network, is known from G0.

## Steps

### Step 1. Cheap check, notes 0 to 2

3 and 10 stocks, one network for each note. Four settings: 12 or 24 hedge dates, 8 or 16 units in each of two layers. No others.

- **Go on if** the best setting makes the 10-stock report at least 1.25 times faster (geometric mean of three notes).
- Otherwise one diagnosis is allowed: train one case 4 times longer. If its speed-up is still under 1.25, G2 stops.

### Step 2. The test, notes 3 to 11

The best setting is frozen. 5 and 10 stocks, 18 new networks, on notes that chose nothing in this stage. The rival runs beside it on the same paths and in the same
timing session, with its own best split of paths.

- **Pass:** at least **1.5 times** faster than the rival (geometric mean over 9 notes) with 5 *or* with 10 stocks, and the lower end of that
  95% interval is above 1.2. The second part is new. It guards against two chances to pass.
- **Fail:** track G stops.

These notes chose the rival in G1, which helps the rival slightly. That is the safe direction.

## Checks that must pass first

1. **Exact answer.** One stock, untrained and trained weights: price, delta and vega match the grid within 4 standard errors.
2. **Only the past.** Changing a path's later moves does not change its earlier holdings.
3. **Average gain is zero,** for every Greek in every case. Largest under the limit for the number of tests, average within 1.96 standard errors.
4. **No bias** against entry 028's reference, by the same two rules.
5. **Tails.** The largest variance of 16 blocks is at most 3 times the median. G1 showed why this is needed.

## Settings, fixed in advance

| | |
| --- | --- |
| Scoring | Time to a full report, as in G1. Same accuracy |
| Variance | 16 blocks of 8,192 paths, 16 for the correction, coefficients from a separate one |
| Timing | 1 thread, alone, a fresh process for each case, median of 5 alternating rounds |
| Seeds | 1030 training, 1031 variance, 1032 timing, 1033 step 1 scoring |
| Training time | Not in the score, but reported with the number of reports that pays it back |

## Resources

| | Limit |
| --- | --- |
| Step 1 | 24 networks, at most 30 minutes each, 5 at a time: at most 2.5 hours |
| Step 2 | 18 networks, at most 60 minutes each, 5 at a time: at most 4 hours |
| Computer | 5 low-priority processes with 1 thread each, about 2 GB each. Timing runs alone afterwards |
| Other | No container, no downloads, nothing on the site. The PyTorch environment from R2 |

A short timed trial comes first. If a network cannot see at least 8 million paths within its limit, that is recorded before step 1.

## Predictions

1. Step 1 passes, at about 1.35 times. 24 dates beat 12, and 8 units beat 16.
2. The network gets about 75% of the way to perfect holdings.
3. With 10 stocks step 2 gives about 1.35 times, so **G2 is more likely to fail its 1.5 bar than to pass.** I put a pass at about one in three.
4. The gain is smaller on notes with 12 observation dates.

## If it fails

The result is still useful: a report 13 times faster with no ML, and a measured reason why ML has little left to add. Track M, realistic markets, starts either way.

One idea is kept out of this stage on purpose. A gain can also be an *option-like* function of a move whose average is known by formula. That
raises the ceiling at the same number of dates, but costs more per date. It would need its own plan.

## Amendment 1: less training time

Added 2026-12-30, approved with the plan and before any training. No pass rule, note or timing rule changes.

1. **Training runs on the graphics card** (GTX 1660 Super), and up to 6 low-priority processes make the paths. On an untrained stand-in, training steps took
   about 70% of the time on the processor. A short trial comes first. If the card does not help, 10 processes on the processor are used.
2. **Step 1 trains on 10 stocks only,** because its rule uses only 10 stocks. That is 12 networks, not 24.
3. **The four settings of a note learn from the same paths,** which saves work and makes their comparison fairer.

| | Limit with the card | Limit without it |
| --- | --- | --- |
| Step 1 | 20 minutes | 50 minutes |
| Step 2 | 70 minutes | 2 hours 40 minutes |

The final timing is still 1 processor thread, alone, with the network in NumPy as it would be served. PyTorch with card support goes in a separate environment.

## Amendment 2: what the trial changed

Added 2026-12-30, after the trial and before step 1. No pass rule, note, setting, seed or timing rule changes.

The trial was about 40 short training runs, **all on note 0** with 10 stocks and seed 1099, which nothing else uses. They were compared by leftover noise on fresh paths.

**The first version cut the worst Greek's noise 1.4 to 1.7 times, where perfect holdings reach about 3.4.** A network four times larger barely helped. Comparing its
holdings with perfect ones, date by date, showed two reasons.

1. **It could not see what a stock had already done to a path.** A Greek is a sum of two factors: what a stock's price has done so far to the path's weight and shift, and
   what the note is still worth. The first factor is known by a hedge date. It is now worked out by running the chain rule forward, and the network only learns the second.
   Without this, some deltas could not be hedged at all.
2. **It learned too slowly.** The holdings had the right pattern at half the right size. Four times more paths helped far more than a larger network.

| Change | Leftover noise, 300 blocks |
| --- | --- |
| First version | 0.64 |
| What each stock did to the path, and the shift's own direction | 0.58 |
| Higher learning rate | 0.52 |
| All dates share a part of their weights | 0.48 |
| Learning rate falls in a straight line, not exponentially | 0.46 |
| Products of the shared sums removed from each stock: cheaper, no loss | 0.46 |

With 1,200 blocks the last version cut the worst Greek's noise 2.6 times (12 dates, 16 units).

- **A mistake worth recording.** One variant showed a cut of 4.7 times, more than perfect holdings allow. It had dropped a sum but kept its known average, so its gain did not average zero.
  The ceiling made the error obvious. Check 3 would also have caught it.
- **A weakness.** The design was improved on note 0, and note 0 is in step 1. So step 1 is slightly favourable. Step 2 uses notes that were never looked at.
- **Cost.** A pass with the hedge takes 1.35 (12 dates, 8 units) to 1.65 (24 dates, 8 units) times the rival's main pass.
- **The card helps.** It trains all four settings at 6 blocks a second, so a note sees 18 million paths in step 1, above the 8 million required.
- **Training, frozen now:** Adam, learning rate 0.01 falling to zero, 8,192 paths a step, 2,200 steps in step 1.

**New prediction for step 1:** about 1.5 times, with 24 dates and 8 units the best. The first prediction (1.35) still stands for scoring.

## Result of step 1

2026-12-30, entry 030. **Step 1 passes: 24 dates with 8 units makes the 10-stock report 1.41 times faster.** The rule needed 1.25.

| Setting | Note 0 | Note 1 | Note 2 | Average |
| --- | ---: | ---: | ---: | ---: |
| 12 dates, 8 units | 1.47 | 1.15 | 1.37 | 1.32 |
| 12 dates, 16 units | 1.43 | 1.14 | 1.39 | 1.31 |
| **24 dates, 8 units** | **1.61** | **1.27** | **1.38** | **1.41** |
| 24 dates, 16 units | 1.53 | 1.23 | 1.44 | 1.39 |

- Three notes say little about the average: the 95% interval of the best setting is 1.05 to 1.91. That is what step 2 is for.
- For the best setting the worst Greek's noise falls 3.2, 2.4 and 2.0 times. A pass costs 1.6 times as much. The correction is unchanged and takes a part of the gain back.
- **Share of perfect:** on single paths the network explains 64%, 42% and 62% of the vega noise that perfect holdings would (24 dates, 8 units). The ceiling itself is uncertain by about a tenth.
  No network is above it by more than 0.5 standard errors.
- Training took 18 minutes for the 12 networks, 18 million paths for each note.

**One check failed, and was repeated.** For 12 dates and 8 units the average gain was 3.99 standard errors from zero, with a limit of 1.96. That error comes from the spread of only three
notes, where 4.30 would be the right limit. On eight times more new paths (seed 1035), with the error taken from the paths, the four averages are −0.27, −0.89, −0.49 and −0.80. No single gain
is beyond the limit in either run. The chosen setting passed all checks both times.

## Amendment 3: fixed for step 2

Added 2026-12-30, after step 1 and before step 2's training.

1. The setting is **24 dates, 8 units**. Training is 4,400 steps, 36 million paths, which fits the 70 minutes.
2. If an *average* in check 3 or 4 is beyond 1.96, it is repeated once on eight times more new paths, with the error taken from the paths. That repeat decides.
3. The code, inputs and serving are frozen as they are in the commit of this amendment.

**Prediction:** about 1.4 times with 10 stocks and 1.3 with 5. So **I expect step 2 to miss its bar of 1.5.** I put a pass at one in five.

## Result of step 2

2026-12-30, entry 031. **G2 passes. On nine notes that chose nothing in this stage, the network makes a full 5-stock risk report 1.71 times faster than the best method without ML.**
With 10 stocks it is 1.43 times faster, which is under the bar.

| Stocks | Speed-up | 95% interval | Slowest and fastest note | Rule: 1.5, lower end over 1.2 |
| ---: | ---: | --- | --- | --- |
| **5** | **1.71** | 1.57 to 1.86 | 1.43 to 1.99 | **Pass** |
| 10 | 1.43 | 1.35 to 1.51 | 1.30 to 1.64 | Miss |

The rule asked for either size, which gives two chances. With an interval widened for that, the 5-stock result is 1.54 to 1.89, so it still passes. All 18 cases are faster than the rival.

| Average over nine notes | 5 stocks | 10 stocks |
| --- | ---: | ---: |
| Seconds to a report, rival | 22.5 | 38.4 |
| Seconds to a report, with the network | 13.2 | 26.9 |
| Noise of the worst vega, cut | 3.6 times | 2.7 times |
| Noise of the worst delta, cut | 3.4 times | 2.7 times |
| Cost of a pass | 1.58 times | 1.58 times |
| Training for each note | 2.7 minutes | 4.9 minutes |
| Reports that pay the training back | 18 | 26 |

- **Why 5 stocks gain more.** A pass costs the same in proportion, but more noise is removed. The network was not made larger for 10 stocks, and it has more to follow there. Which of these matters was not tested.
- **The gain fell with more stocks.** For prices it grew. This was not a conjecture here, but it is a warning for G3.
- **Training is a real cost.** It used the graphics card and 6 processes, and the reports use one thread, so 18 and 26 are optimistic. A network for each note only helps a note whose risk is run many times. One network for all notes is G3's
  question.
- **Checks.** All pass: bias largest 3.38 (limit 3.78) and average −0.91, gains largest 2.77 (limit 3.74) and average −0.23, tail 2.18 (limit 3).
- **An extra check, not in the plan.** In the case with the 3.38, the rival was only 0.97 away on the same paths. A biased gain could cause that. On four times more new paths (seed 1036), that note's
  largest distance is 1.8, and over all 18 cases the largest is 2.82 and the average 0.08. There is no sign of bias.

### Predictions

| Prediction | Outcome |
| --- | --- |
| Step 1 passes at about 1.35 | Right: 1.41 |
| 24 dates beat 12, and 8 units beat 16 | Right, the second only narrowly |
| About 75% of the way to perfect holdings | Too high: 42% to 64% in step 1. Not measured in step 2 |
| Step 2 fails: 1.4 with 10 stocks, 1.3 with 5 | **Wrong.** 1.43 with 10 was right. 5 stocks gave 1.71, and I had put a pass at one in five |

I guessed 5 stocks without measuring them, because step 1 had only 10.

### What this does and does not show

- It shows that ML still adds something after the jumps are gone, on top of a strong rival, with no bias found.
- It does not reach C9's 2 times, and these nine notes had helped choose the rival. They are not a sealed exam.
- Versions c and b, which explain why it works (C7, C8), have not been run. The training time approved for this stage is used up: 87 of 90 minutes.
