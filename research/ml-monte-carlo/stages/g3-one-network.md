# G3: one network for every note's risk report

Written 2026-12-30, before any training. Status: **approved the same day. Steps 1 to 3 are done, step 4 reached its speed marks but two checks failed, so G3 has not passed. On 12 notes from the wide range the network is not faster than the rival with 10 stocks, so G4 stays closed.** Results are added below. Changes go in a dated amendment.

## Question

[G2](g2-does-ml-add.md) trained one network for each note. With 5 stocks that made the best risk report without ML 1.71 times faster, and with 10 stocks 1.43 times. It takes
3 to 5 minutes of training for each note.
**Can one network, trained once, do this for a note it has never seen? And is 2 times faster still within reach?**

## What was measured before planning

No training. Entry 032, and arithmetic on the files of entry 031.

### The network alone cannot reach 2 times

A report has two parts: many paths for the slopes, and a few paths for the correction from slopes to bumps. G2's network helps only the first.
In a hedged report the correction takes 38% of the time.

| Speed-up over the rival, average of nine notes | 5 stocks | 10 stocks |
| --- | ---: | ---: |
| G2 as it is | 1.71 | 1.43 |
| The network costs half as much time | 1.93 | 1.61 |
| The correction costs nothing, for both sides | 2.19 | 1.61 |

**So the final exam, G4, could not be passed with G2's design.** It asks for 2 times with 3, 5 and 10 stocks. A general network usually does a little worse than one per note, not better.

### The correction wastes most of its paths

The ten largest of 32,768 pairs make 22% to 44% of its noise. So paths should not be picked evenly. If every path is picked with a known chance, and counted
as one over that chance, the average stays exactly right. The best chance is in proportion to the size of the path's correction, which is not known before it is worked out.

| How paths are picked | Less work, 5 stocks | Less work, 10 stocks |
| --- | ---: | ---: |
| Evenly, as now | 1 | 1 |
| By the size of the slopes, which are already known. No ML | 1.7 times (1.2 to 2.1) | 1.5 times (1.2 to 1.9) |
| By the true size of the correction, the best possible | 8.7 times (6.8 to 12.4) | 8.4 times (7.3 to 10.7) |

Tuning notes 0 to 2, 8 blocks each, so this is a guide. **The gap between 1.6 and 8.5 is a new job for ML:** guess which paths need the correction. A bad guess costs
time and never adds bias.

### What both together could give

The rival gets the rule without ML. These are projections, not results.

| | 5 stocks | 10 stocks |
| --- | ---: | ---: |
| Rule without ML for both sides, G2's networks | 1.77 | 1.47 |
| A learned choice that needs 3 times less work than now | 2.13 | 1.77 |
| The same, and a general network that leaves 25% more noise | 1.80 | 1.50 |
| A learned choice that needs 5 times less work, G2's networks | 2.40 | 1.99 |

2 times is possible with 5 stocks and very unlikely with 10.

### Paths are quick to make

One process makes 28,000 to 46,000 paths a second when each new note gets 2,048 paths. So 6 processes may make several hundred million paths an hour. R4's general network for prices used
410 million in all.

## The design

```mermaid
flowchart LR
  T["Note's terms<br/>barriers, rate, each<br/>stock's volatility"] -->|"once per note"| G["Generator<br/>larger network"]
  G -->|"writes weights"| H["Hedge<br/>G2's small network"]
  P["Many paths"] --> H --> S["Slopes with<br/>less noise"]
  P --> C["Chooser<br/>tiny network"]
  C -->|"picks few paths"| B["Bump minus slope,<br/>divided by its chance"]
  S --> R(("Full<br/>report"))
  B --> R
```

- **The hedge** keeps G2's form, with 24 dates and 8 units. Its weights are now written by a generator that reads the note's terms, as in [R4](r4-one-network.md). The weights of a
  stock come from that stock's own terms, so one network serves 2 to 10 stocks in any order.
- **The chooser** is one tiny network for all notes. It runs once for each path, after the backward pass, and reads what the path has already shown: the size of its slopes, and how close
  it came to each barrier. Every path keeps a smallest chance, so no path can count too much.
- **No bias.** The hedge's proof is unchanged, because the weights depend on the note and never on the paths. The chooser's chance is known exactly for each path, and dividing by it gives the right average.
- **Training** draws new notes and new paths at every step. The loss is each note's leftover noise over its noise without a hedge.

## Change to the programme's plan

1. **The price is left out of the training.** The programme wanted one network for price and Greeks. But when a hedged report is finished, its price is already good to about ±0.0003, and at worst ±0.00043.
   The site asks for ±0.0005. So a report needs no help with its price, and today's price network keeps serving the price page.
2. **"Keeps 70% of G2's gain"** is made exact: 70% of the gain above 1. With 5 stocks that is 70% of 0.71, so a speed-up of **1.50**.
3. **G4 is opened only if it can be passed.** See step 4.

## Steps

### Step 1. Two checks left over from G2

They explain why G2 worked, and tell G3 what to train on. Speed is not measured here.

**C7: do removing jumps and hedging help separately?** Refuted if the two together cut less than 70% of the two cuts multiplied. That is the same as asking whether the hedge cuts at least 0.7 times
as much noise *without* jumps as it would *with* them. No training is needed for a first answer. The most any hedge could cut with the jumps left in can be measured, as in
entry 029.

- **C7 holds** if G2's networks cut at least 0.7 times that ceiling. Otherwise it stays open, and is not chased.
- Notes 0 to 2 with 10 stocks and 3 to 5 with 5 stocks, for which networks exist. Vega, on single paths.

**C8: is it better to train on Greeks than on prices?** Train G2's network on the noise of the *price*, on the same paths, then differentiate its gain with small bumps.

- **C8 holds** if the network trained on Greeks makes the report at least 1.3 times faster. The other one is charged the same running time, though it would need more. That favours it, so a pass is safe.
- If it does not hold, G3 may train on both, and an amendment says how.
- Notes 3 to 5, 5 and 10 stocks, 6 networks.

### Step 2. A better correction, for both sides

**2a, no ML.** The rule by size of slopes. At most 6 settings on notes 0 to 2, then one test on notes 3 to 11. If it makes the rival's report at least 10% faster, the
rival keeps it, and every later comparison uses the stronger rival.

**2b, the chooser.** One network, trained on many random notes. At most 6 settings on notes 0 to 2.

- **Keep it if**, on notes 3 to 11, the correction needs at least 1.5 times less work than with rule 2a, its own time included, with 5 *and* 10 stocks.
- Otherwise both sides use 2a and G3 goes on.

### Step 3. Cheap check of one network

5 stocks, G1's range of notes, at most 1.5 hours of training. Then notes 3 to 11, which it has never seen, beside G2's own networks for them. Both use the
same correction, 2a.

- **Go on if** it keeps at least half of the gain above 1.
- Otherwise one diagnosis is allowed: train 3 times longer. If that also fails, track G ends with G2's result.

### Step 4. The full network

2 to 10 stocks and R4's wide range of notes, which the site needs. At most 6 hours of training. Everything is then frozen.

- **G3 passes if**, with 5 stocks on notes 3 to 11, it keeps at least 70% of G2's gain above 1, and is faster than the rival on average with 10. The generator's time counts.
- **Then G4 is worth opening only if** the whole ML method, chooser included, averages at least **2.1 times** at each of 3, 5 and 10 stocks on 12 new notes from the wide range. If not, the sealed notes stay sealed. C9
  is recorded as not supported, and the result is the smaller speed-up that was measured. G4's own rule does not change.

The parts are reported one by one: rule 2a, the chooser, the hedge, and all of them. ML must not get credit for rule 2a.

## Checks that must pass first

G2's five checks hold, with Amendment 3's repeat rule. Four more:

1. **The chooser adds no bias.** Its correction agrees with an evenly picked one on new paths, for every Greek, by the usual two rules.
2. **Weights stay bounded.** No path counts more than 20 times as much as an average one.
3. **Order and number of stocks.** Shuffling the stocks shuffles the answer. One set of weights serves 2, 3, 5 and 10.
4. **Training equals serving.** The generator's hedge gives the same gains in PyTorch and in NumPy.

## Settings, fixed in advance

| | |
| --- | --- |
| Scoring | Time to a full report, as in G1 and G2. 1 thread, alone, a fresh process for each case |
| Variance | 16 blocks of 8,192 paths, 32 for the correction, because its noise has a heavy tail |
| Generator | R4's: two networks with two layers of 128 units. Trial: at most 8 short runs, scored on random notes from the training seed |
| Seeds | 1040 to 1042 step 1, 1043 and 1044 rule 2a, 1045 and 1046 chooser, 1050 training of steps 3 and 4, 1051 scoring, 1052 timing, 113 the 12 new notes |

**Smallest effect this can detect.** In G2 the speed-up varied between notes by about 0.11 in logarithm. With nine notes, averages that differ by about 9% can be told apart.

## Resources

| | Limit |
| --- | --- |
| Step 1 | 30 minutes of training |
| Step 2 | 30 minutes of training |
| Step 3 | 1.5 hours of training, or 4.5 more for the diagnosis |
| Step 4 | 6 hours of training, best overnight |
| Computer | The graphics card and 6 low-priority processes, about 1 GB each. Progress is saved, so a run can stop and carry on. Timing runs alone afterwards |
| Other | No container, no downloads, nothing on the site |

## Predictions

1. C7 holds or stays open: 60% that it holds. C8 holds.
2. Rule 2a makes the correction 1.5 times cheaper and the rival's report 1.15 times faster.
3. The chooser needs 1.6 times less work than rule 2a. I put a pass at a little over one in two.
4. One network keeps 65% of G2's gain with 5 stocks in step 3, and 60% in step 4. So **G3 is slightly more likely to miss its 70% than to reach it.**
5. The whole method is 1.8 times faster than the stronger rival with 5 stocks and 1.45 with 10. **I expect G4 to stay closed,** with one chance in ten that it opens.

## Why do it, if 2 times is unlikely

- A network that works at once on any note is what makes the result usable. For prices this was the step that mattered.
- The better correction makes *everyone's* report faster, with or without ML.
- Learning which paths deserve the expensive calculation is a second use of ML with no risk of bias. It may help other products too.
- If it falls short, the honest finding is a limit: how much ML adds on top of a strong method, and why.

**What it will not give yet.** A 5-stock report takes about 13 seconds on one thread at the present accuracy, and the site answers in 2. A risk table on the site would need a looser accuracy, which is a product decision for later.

## Risks

| Risk | Response |
| --- | --- |
| One network does not fit such different notes | Step 3 finds out in 1.5 hours |
| The rival gets stronger and the lead shrinks | That is the point of doing 2a first |
| A chooser that misses a rare, large correction | The smallest chance for every path, the bound on weights, and the tail check |
| The wide range has notes where the rival itself behaves badly | The rival is checked on the 12 new notes against plain bumping before anything is timed |
| Many steps, many chances to pass | Each step has one rule, and only step 4 decides G3 |

## Amendment 1: how step 1 is worked out

Added 2026-12-30, after approval and before any run of this stage. No rule changes.

**C7.** For each case, the *cut* is the noise of the noisiest vega before the hedge, over that of the noisiest one after it.

- Ceiling with jumps: plain bumping. From each of the 24 hedge dates, 8 states are each started again 1,024 times, in 16 blocks. What the next move, its squares and its products explain is what perfect holdings would remove.
- G2's hedge without jumps: its own cut, on 16 blocks.
- C7 holds if the second over the first averages at least 0.7 (geometric mean of six cases).

**C8.** The six networks use G2's settings, 4,400 steps, and the *same* paths as G2's networks for these notes, so the training seed is G2's 1030 and not 1041. The price's gain has the same parts as a Greek's: own moves, squares, and learned sums
with their squares. Its derivative comes from bumps of 0.1%. It also gets the best size for each Greek, fitted on the block that fits the controls. G2's hedge gets no such help.

The report time uses entry 031's correction and timings. C8 holds if the price-trained network's report takes at least 1.3 times as long (geometric mean of six cases).

## Amendment 2: step 2a's six settings

Added 2026-12-30, before any of them was scored.

**A stronger rule than the plan had.** When a barrier is a chance `Φ(z)`, a bump gives a difference of two `Φ`s and a slope gives the density. Both are known for every path at no real cost.
Their gap, at each date and barrier, times what the crossing is roughly worth, is a guess of that path's correction. This needs no ML, so the rival may use it. It leaves less for the
chooser to win, and the prediction for step 2b falls to one in three.

**The slopes and the correction now share their paths.** The main paths already have slopes, so only the bumps have to be worked out for the picked ones.

| | |
| --- | --- |
| Guess | size of the slopes, the gaps, or the two averaged |
| Picked | single paths, or mirrored pairs together |
| Floor | a path's chance is `(guess / average guess + 0.25) / 1.25` times the share. So none counts more than 5 times an average one |
| Share of paths | the best one, as before |

All six are scored on notes 0 to 2 with 5 and 10 stocks, seed 1043, by the time to a report. The best goes to the test on notes 3 to 11, with seed 1044 and measured times.

## Result of step 1

2026-12-30, entry 033. **C7 and C8 both hold.**

- **C7.** With the jumps left in, even perfect holdings cut the noisiest vega's noise only 1.7 to 2.9 times. Without them, G2's real networks cut it 1.6 to 4.2 times. The ratio averages 1.50 (0.99 to 2.29), and the rule needed 0.7.
  So removing jumps does not only help beside the hedge. It is what makes the hedge work.
- **C8.** Training on the price makes the report take 1.35 times as long as training on Greeks (1.18 to 1.54). The rule needed 1.3, so this is narrow. The price's network was given G2's running time, though it needs more.

## Result of step 2a

2026-12-30, entries 034 and 035. **Adopted.** The best of the six settings picks single paths by the average of the two guesses. On notes 3 to 11 it makes the rival's report **1.26 times faster** (1.20 to 1.32), without ML.

| Average of nine notes | 5 stocks | 10 stocks |
| --- | ---: | ---: |
| Report, old rival | 24.0 s | 39.4 s |
| Report, new rival, no ML | 19.4 s | 30.8 s |
| Report, G2's networks with the new correction | 8.8 s | 18.0 s |
| **Networks over the new rival** | **2.20** (2.03 to 2.38) | **1.72** (1.52 to 1.93) |

The same rule for both sides made the network's lead *larger*, from 1.71 and 1.43. Planning projected only 1.77 and 1.47. It missed that the correction can now share the main paths, which matters more when the network has made those paths quiet.

## Amendment 3: the chooser of step 2b

Added 2026-12-30, before any training of it.

**Room.** On notes 0 to 2, a perfect guess leaves 6 to 20 times less of the correction's noise than rule 2a, at the same share of paths (seed 1099, 8 blocks).

**What it reads,** for each path: the size of its slopes, the gaps at the knock-in, the call and the coupon, how close the payoff's last kink is, and how close the *second worst* stock came at those moments. A bump can change which stock is the worst, and
rule 2a does not see that. Also five numbers of the note. All of it is known after the backward pass.

**Training.** 2,000 random notes with 2 to 10 stocks, half from G1's range and half from the wide one, 4,096 paths kept from each. The loss is the noise that picking adds, times the paths it picks, as a logarithm for each note. So it learns the noise itself and not the size of a correction.

**Three settings,** scored on notes 0 to 2 with 10 stocks, which are the tuning notes that have a G2 network, by the seconds of correction defined below (seed 1043): no hidden layer, two layers of 16, two layers of 32. The first one tells whether a *network* is needed or a fitted formula is enough. All three count as ML, because all are trained.

**The rule, made exact.** For G2's hedged report on notes 3 to 11 (seed 1046), find the share of paths at which the chooser reaches the noise that rule 2a reaches at its own best share. Compare the seconds spent on the correction, guess included. **Keep the chooser if** they are at least 1.5 times fewer with 5
*and* with 10 stocks (geometric means), and picking adds no bias.

## Amendment 4: steps 3 and 4 with the new correction

Added 2026-12-30, before any training of the general network.

**The marks move with the correction.** Rule 2a made G2's networks 2.20 times faster than the stronger rival with 5 stocks, not 1.71. The marks stay shares of G2's gain above 1, now measured in the same run and with rule 2a for all three:

- Step 3 needs half of it, about **1.60 times**.
- Step 4 needs 70% of it, about **1.84 times**. This is harder than the 1.50 written in the plan.
- The chooser is not used for these marks, so that they measure the hedge alone.

**The network.** The small network of G2 with 24 dates and 8 units, unchanged. Its weights come from R4's generator: the note's terms and the date write all weights that stocks share, and each stock's own terms add an offset to its units in the first layer. Every number
of observations (2, 4, 6 or 12) gives 24 dates, so notes of all kinds train together.
One more rule: until some day in a period has come near the knock-in, no stock has "the easiest knock-in", and that gain is off. G2's code gave it to the first stock in the list, which cannot bias an answer but breaks check 3.

**Training.** Each step takes 4 new notes with 2,048 new paths each. The loss is each note's noise with the hedge over its noise without, averaged. The cap on slopes comes from bumping the 32 steepest paths. No note comes back later, so the running loss is already a test on new notes. (Changed the same day, before the trial: the card was idle two thirds of the time, so each batch is learned from once more, 8 steps later. The loss is still taken on first use.)

**Trial.** At most 8 runs of at most 3 minutes, on 5 stocks and G1's range: the learning rate, 8 or 16 units, 4 or 8 notes in a step. The lowest loss over the last tenth wins, unless 16 units win by less than their extra running time costs. The trial counts towards step 3's 1.5 hours.

**The new prediction for G4.** G2's own networks now reach 1.72 times with 10 stocks, and a general network will do worse. So 2.1 at 10 stocks needs a chooser that saves a great deal. I still expect G4 to stay closed.

## Result of step 2b

2026-12-30, entries 036 and 037. **Not kept.** The best chooser, two layers of 32, needs 1.5 times fewer corrected paths than rule 2a. But its own running time takes most of that back:

| Notes 3 to 11 | 5 stocks | 10 stocks | Needed |
| --- | ---: | ---: | ---: |
| Fewer paths to correct | 1.47 times | 1.48 times | |
| **Less work for the correction, its own time included** | **1.11** (0.97 to 1.27) | **1.17** (1.10 to 1.24) | 1.5 |
| A faster report | 1.05 | 1.07 | |

It adds no bias, so nothing is wrong with the idea itself. The rule without ML had already taken most of what can be known cheaply. Both sides keep rule 2a.

## Result of the trial

2026-12-30. Eight runs of 2.2 to 3.4 minutes (one ran past the limit of 3). The figures are the noise left on the same 400 new notes. **Chosen: 4 notes in a step, 8 units, a learning rate of 0.0007.**

| Setting | Steps | Noise left |
| --- | ---: | ---: |
| 4 notes, rate 0.002 | 2,000 | 0.411 |
| 8 notes, rate 0.002 | 1,350 | 0.413 |
| 8 notes, rate 0.0007 | 1,350 | 0.409 |
| 4 notes, rate 0.002, 16 units | 1,600 | 0.388 |
| **4 notes, rate 0.0007** | 2,000 | **0.401** |

- The other three runs were scored by their running loss only. A rate of 0.006 was worse than 0.002 (0.449 against 0.422).
- By the running loss, 8 notes in a step looked much better (0.397 against 0.419). On the same notes that lead is gone. With half the paths, a note's cap on slopes is lower, and so is its loss.
- 16 units leave 6% less noise and make the main paths 16% slower, so they do not pay.
- G2's own networks leave 0.31 on average on notes 3 to 11 with 5 stocks, by their training loss.

Step 3 trains for 45,000 steps, about 63 minutes. With the trial that is within 1.5 hours.

## Result of step 3

2026-12-30, entry 038. **Passed. One network keeps 75% of G2's gain** on notes it has never seen, and 50% was needed.

| Notes 3 to 11, 5 stocks | Report | Over the rival |
| --- | ---: | ---: |
| Rival, no ML | 20.8 s | |
| G2, one network for each note | 9.8 s | 2.20 (1.98 to 2.44) |
| **One network for every note** | **10.9 s** | **1.90** (1.74 to 2.08) |

A new note needs 0.7 milliseconds to get its weights. With G2 it needed 3 to 5 minutes of training.

## Amendment 5: the training of step 4

Added 2026-12-30, before the run. No rule changes.

- 220,000 steps, about 5.7 hours. A speed run of 1,000 steps took 92 milliseconds a step, and it counts towards the 6 hours.
- 2 to 10 stocks, each number equally often, and the wide range of notes. One number of stocks in each step.
- All other settings are step 3's. The network starts from new random weights, with seed (1050, 4), so it does not see step 3's notes again.
- Notes 3 to 11 come from G1's narrower range, which the wide one covers. The network now has nine numbers of stocks and a wider range to learn, with under 6 times the time. So a lower share than step 3's 75% is likely. **The prediction stays 60%, and the mark stays 70%.**
- How the 12 new notes are scored goes in a further amendment, before this network is scored on anything.

## Amendment 6: how step 4 is scored

Added 2026-12-30, while the full network trains and before it is scored on anything. No mark changes.

**G3's own test** is the plan's: notes 3 to 11 with 5 and 10 stocks, G2's networks in the same run, `--keep 0.7`.

**The 12 new notes** decide only whether G4 is worth opening.

| | |
| --- | --- |
| Notes | 12 from the wide range, seed 113, each with 3, 5 and 10 stocks. In the code they are numbers 100 to 111 |
| First, without the network | The corrected slopes average exactly what the smooth bump does. So the smooth bump is checked against a plain bump on the same paths, for every Greek, on 64 blocks. If it disagrees, the rival is wrong there, and nothing is timed until that is understood |
| Then | Noise on 16 blocks (seed 1051), timing alone (seed 1052), rule 2a for both sides |
| Mark | The geometric mean of the speed-up is at least 2.1 with 3, with 5 *and* with 10 stocks, and all checks pass |

If an *average* in a check is beyond 1.96, G2's repeat rule holds: once more on eight times the paths, and that decides.

**From a dry run on throwaway notes** (seed 1099, 5 cases): step 3's network, which knows only G1's range, makes the report 3 to 6 times *slower* on 3 of 5 notes from the wide range, still without bias. One network is only as good as the range it was trained on.
Notes from the wide range can also take much longer for everyone, up to about 3 minutes for one report.

## Amendment 7: step 4 is measured once more, on more paths

Added 2026-12-31, **after** the first scoring of step 4 (entry 039) and before the repeat. This one was written knowing a result, so here is that result in full.

- The marks were reached: 71.6% of G2's gain kept with 5 stocks (70% needed), and 1.40 times faster than the rival with 10.
- **Check 5, tails, failed.** On note 10 with 10 stocks, the largest of 16 blocks has 3.14 times the median noise, and the limit is 3. All other checks pass.
- It is not the general network's doing. In the same block G2's own network has 3.56 and the rival 2.72. With every path corrected all three are near 1.5. So it comes from picking few paths for the correction, which all sides do in the same way.
- **A slip of mine.** The settings above promise 32 blocks for the correction, because its noise has a heavy tail. The script has used 16 in steps 2a, 2b, 3 and 4.

The checks must pass before a result counts, and the repeat rule covers averages only. So G3 has not passed yet. The rule from here:

1. **All 18 cases** are measured once more with new paths (seed 1053) and eight times as many. The same 16 blocks are kept, each now of 65,536 paths. The timings stay.
2. **The repeat replaces the first run for everything:** the share kept, 10 stocks, and all checks with unchanged limits. If the share comes out under 70%, or a check fails, G3 has not passed.
3. There is no second repeat.
4. The 12 new notes, not scored yet, get the same rule: if a tail or an average is over its limit, one repeat on eight times the paths decides.

## Result of step 4

2026-12-31, entries 039 and 040. **G3 has not passed.** The repeat of Amendment 7 confirms the speed, but two bias checks came out just over their limits, and the rule allows no third try.

| Notes 3 to 11, the repeat | 5 stocks | 10 stocks | Needed |
| --- | ---: | ---: | --- |
| Report: rival, one network for each note, **one for all** | 20.2, 9.5, **10.8 s** | 31.2, 18.3, **22.0 s** | |
| G2's networks over the rival | 2.20 (2.00 to 2.43) | 1.72 (1.54 to 1.91) | |
| **One network over the rival** | **1.86** (1.74 to 1.99) | **1.40** (1.34 to 1.46) | |
| **Share of G2's gain kept** | **71.3%** | | 70% with 5, faster with 10. **Reached** |

| Check | First run | Repeat | Limit |
| --- | ---: | ---: | ---: |
| Tails | **3.14** | 1.44 | 3 |
| The hedge's gains, average | -1.49 | **2.03** | 1.96 |
| The hedge's gains, largest | 2.84 | 2.81 | 3.74 |
| Picking, average | -0.85 | 0.75 | 1.96 |
| Picking, largest | 3.41 | **3.82** | 3.77 |

**Is there a bias?** Looked at after the verdict, and it does not change it. I found none.

- **Gains.** A real bias keeps its sign and would be 2.8 times more visible on eight times the paths. This one changed sign. G2's networks moved in the same way (-1.17, then 1.86). With 18 cases, a correct method crosses 1.96 about one time in fifteen.
- **Picking.** The miss is the rate Greek of note 3 with 5 stocks, and it had the same sign in both runs (-2.01, then -3.82). So it was looked into. The same paths were picked again 400 times: the average miss is 0.5 standard errors from zero.
  **The check itself was wrong.** It took its error from the picked paths. When a rare large path is missed, the average comes out low and the error comes out small too. Here the exact error is known, because the correction is worked out for every path. With it, -3.82 is -1.90 and -2.01 is -0.86.

**What it means.** One network, trained once, keeps most of the gain. That is measured twice. It is not a formal pass, because rules written first count only if they also count when they hurt.

## Amendment 8: the picking check, for the 12 new notes

Added 2026-12-31, before the network is scored on any of them. The rival check of Amendment 6 has passed: smooth and plain bumps agree for every Greek (largest 3.66 of a limit of 3.89, average 0.15).

- The picking check uses the exact error of picking. The limits stay.
- Nothing else changes. The mark is 2.1 times with 3, 5 and 10 stocks, and Amendment 7's one repeat applies if an average or a tail is over its limit.
- G3 has not passed, so these notes cannot open G4 by themselves. They are scored because they show how the network does on the wide range, which the site would need. They are not the sealed notes.
- **Prediction:** about 1.6 times with 5 stocks and 1.3 with 10, below the mark.

## Result on the 12 new notes

2026-12-31, entries 041 and 042. **G4 stays closed.** The mark was 2.1 times at every size. My prediction, 1.6 with 5 stocks and 1.3 with 10, was too high as well.

| 12 notes from the wide range, the repeat | 3 stocks | 5 stocks | 10 stocks |
| --- | ---: | ---: | ---: |
| Report, rival and one network | 11.9 and 7.3 s | 31.4 and 23.5 s | 48.4 and 56.4 s |
| **Speed-up** | **1.66** (1.35 to 2.05) | **1.23** (0.97 to 1.55) | **0.83** (0.68 to 1.00) |
| Notes that are faster | 11 of 12 | 8 of 12 | 3 of 12 |

**Checks.** The first run failed on tails (8.2, limit 3) and on picking (4.75, limit 3.89). The repeat failed on tails (3.75) and on the largest gain (3.93, limit 3.85). So this run is not sound by its own rules either.
The two picking misses did not come back (-4.75 became 0.34, 4.01 became -0.69). The gain was tested on 16 times the repeat's paths: 0.23 standard errors from zero, and the largest of that note's 20 gains is 1.81. No bias found.

### Why: the network does not hedge the number that decides

A report is finished when its *worst* number is good enough. The network was trained on deltas and vegas. G2 left the correlation Greek out because it was far from the limit on its notes, and G3 kept that choice.

| Which Greek decides the length of the hedged report | Delta or vega | Correlation |
| --- | ---: | ---: |
| Notes 3 to 11, 5 and 10 stocks | 18 of 18 | 0 |
| New notes, 3 stocks | 10 of 12 | 2 |
| New notes, 5 stocks | 6 of 12 | 6 |
| **New notes, 10 stocks** | 2 of 12 | **10** |

The hedge itself still works out there. In every case it cuts the noise of the middle delta 1.5 times or more, and of the middle vega 1.3 times or more, typically 2.4 and 2.1. But it cuts the noise of the correlation Greek 1.0 times and makes a block take about 1.6 times as long.
So a report that waits for correlation only gets slower.

**What could be won.** Arithmetic on the repeat's files, made after seeing the result. These are guides, not results.

| | 3 stocks | 5 stocks | 10 stocks |
| --- | ---: | ---: | ---: |
| As measured | 1.66 | 1.23 | 0.83 |
| Use the network only where it helps, if that were known for free | 1.72 | 1.33 | 1.08 |
| Correlation cut as much as the middle vega | 1.74 | 1.48 | 1.17 |
| Correlation left out of the report | 1.93 | 1.55 | 1.26 |

Even the best of these is far from 2.1 with 10 stocks. **So the correlation Greek explains the loss, but fixing it would not open G4.**

## What G3 found

1. **One network can serve every note.** It keeps 71% of what a network for each note gains, on notes like those of G1 and G2. New notes need 0.8 milliseconds instead of minutes of training. Measured twice.
2. **It is not a formal pass.** One check of each kind was just over its limit in the deciding run. No miss that was followed up showed a bias.
3. **It does not carry over to the wide range as it is.** The number that is worst there was never in the training.
4. **C9 is not supported.** A learned method that is 2 times faster at 3, 5 and 10 stocks was not found, and the arithmetic above says this design cannot be it.
5. **The better rule without ML is a gain for everyone.** Rule 2a makes the rival 1.26 times faster.

**Lesson.** Notes 3 to 11 come from a narrower range than the site needs, and they hid the problem from G0 to G3. The wide notes should have been looked at when the targets of the training were chosen.
