# M1: retrain the network for a market with skew

Written 2027-01-01, before any code or run. Status: **approved 2027-01-01. The exam is passed. Step 5, another day's market, waits for the US market to open on 2027-01-04.** Changes go in a dated amendment.

## Question

[M0](m0-realistic-markets.md) found two things. The site's simple market makes prices 3% to 6% too high, mostly because it leaves out
*skew*: volatility that rises when a stock falls. And the network, which was never told about skew, keeps only 56% to 68% of its speed-up there.

**If the network is trained in the richer market, and told about it, how much of the lost speed comes back?**

```mermaid
flowchart LR
  S1["Step 1<br/>Build and check"] --> S2["Step 2<br/>Short trial:<br/>does it help at all?"] --> S3["Step 3<br/>Full training"] --> S4["Step 4<br/>Exam on 30<br/>new notes"] --> S5["Step 5<br/>Another day's<br/>market"]
  S2 -->|"no"| F["Keep today's network"]
  S3 -->|"no"| F
  S4 --> D["Propose the site change:<br/>skew, pairs and<br/>the better network"]
  F --> D
```

## What was looked at before planning

Only M0's saved results. Nothing was simulated. Details are in [entry 046](../log.md).

**All the loss is accuracy.** Everything here is in **All**, M0's market with pairs, a changing volatility and skew.

| | 3 stocks | 5 stocks | 10 stocks |
| --- | ---: | ---: | ---: |
| Noise removed, simple market | 10.6× | 10.3× | 10.2× |
| Noise removed, All | 5.9× | 5.8× | 5.7× |
| Over the fastest rival, All, at ±0.001 / ±0.0005 | 2.2 / 2.0 | 2.2 / 2.0 | 1.9 / 1.7 |

**How much is needed.** If a new network left less noise at the same running time, M0's 24 notes would give:

| Noise cut by | Lowest speed-up over the fastest rival | Lower end of its 95% interval |
| --- | ---: | ---: |
| 1.1× | 1.9 | 1.8 |
| 1.2× | 2.1 | 1.95 |
| **1.3×** | **2.2** | **2.1** |
| 1.5× | 2.5 | 2.3 |

So the site's original bar, 2 times with the lower end at 2, needs a cut of about **1.25 times**. Getting all the lost accuracy back would be about 1.75 times.

**Where the loss is largest.** Notes with a low coupon, a low knock-in barrier or a strong skew lose more. The last two fit the idea that skew matters in deep falls. I have no
explanation for the coupon. Six things were looked at on 24 notes, so these are hints.

## Conjectures

| | Conjecture | Holds if | Refuted if |
| --- | --- | --- | --- |
| **C11** | Retraining makes the network at least 1.2 times faster than today's in All | The lower end of the 95% interval is at least 1.2 | The average is under 1.2 |
| **C12** | *Telling* it about the market matters, not only training in it | The told version leaves at least 1.1 times less noise than the untold one, and the lower end is above 1 | The average is under 1.1 |

Anything else is undecided. C11 is judged in step 4, on both accuracies and the three sizes averaged within a note, in logarithms. C12 is judged in step 2.

If C12 fails, the simpler network is enough. The simulation itself needs the skew and the pairs either way.

## The idea

Only the generator changes. It reads five more numbers on each date. The small network that runs on every path keeps its shape, so a path should cost the same.

| New input | For |
| --- | --- |
| Skew strength, average and largest | The note |
| How much the pairs' correlations differ (standard deviation) | The note |
| Its own skew strength | Each stock |
| Its average correlation with the others, less the note's average | Each stock |

**Skew strength** is `b × volatility`, with M0's `b`. It says how far volatility rises for a given fall. It is 0.12 to 0.32 for the 16 stocks. It is steadier across stocks than `b` itself, which runs from 0.3 to 1.2.

**Training starts from today's network.** The new inputs start with zero weights, so before the first step the new network is exactly the one on the site. Whatever it gains is then due to the training.

**No bias, by M0's proof.** The expected squares always use the true market. The weights depend on the terms and the market, never on the paths being priced.

### The training market

Every note is new and random, as in R4. **The 16 real stocks are never used for training.** Only the ranges are wider than what they show.

| | Range | Seen in the 16 stocks |
| --- | --- | --- |
| Contract terms, rate, dividends, volatility, 2 to 10 stocks | R4's wide range | Inside it |
| Skew strength, each stock | 0 to 0.5, with `b` at most 2.5 | 0.12 to 0.32 |
| Pairs | A mix of one shared correlation (0 to 0.9) and a random matrix, in random proportions | −0.29 to 0.63 |
| First month's volatility over the year's | 0.7 to 1.3, fading evenly to the year's level by month 12, then rescaled to keep the year's volatility | 0.80 to 1.14 |

Skew starts at 0, so the simple market stays inside the range. That matters if a stock has no usable option prices.

## Steps

### Step 1. Build and check

Two new files: one for the inputs, the random markets and the starting weights, and one for training. Training uses the graphics card, with paths made by other processes, as in G3. M0's files and all earlier
files stay as they are. Tests come first, and each must be seen to fail. All must pass before any training:

1. **The start is today's network.** Before training, the gains equal those of M0's hedge on every path, to 1e-5.
2. **Training equals serving.** PyTorch and NumPy give the same gains, squares included, to 1e-4.
3. **The random markets are valid.** All 10,000 sampled ones have a usable correlation matrix, and the values stay in the table's ranges.
4. **Order does not matter.** Shuffling the stocks leaves every gain unchanged. One set of weights serves 2, 3, 5 and 10.
5. **Gains average zero** with random weights in All, within 4 standard errors. This is the check that can catch a wrong expected square.

### Step 2. A short trial

Four short trainings of 10,000 steps, a tenth of the full one: **told** and **untold**, each at starting rates of 2e-3 and 5e-4. Untold has today's inputs and the same training notes and paths. For each version the rate with less noise is kept.

**Scored** on M0's 24 notes in All, as noise left against today's network, on M0's paths (seed 1062). Those notes have been seen, so they may choose but not decide.

- **Go on if** the better version cuts the noise at least **1.15 times** on average. **If not, stop.** The likely meaning is that the small network cannot follow skew, whatever it is trained on.
- **C12 is judged here.** If it holds, *told* goes on. If not, *untold* goes on, because it is simpler.
- The speed of training is measured too. If 100,000 steps would take more than 6 hours, the number of steps is lowered to fit, in an amendment before step 3.

### Step 3. Full training

One run of 100,000 steps, as many as R4's. Progress is saved, so it can stop and carry on. There is no second training with other settings.

**Open the exam if** it cuts the noise at least 1.2 times on M0's 24 notes. If not, the exam stays closed, C11 is recorded as not supported, and today's network stays.

### Step 4. The exam

30 new notes with 3, 5 and 10 stocks, so 90 cases, in All and in the simple market. Opened once, after the network, the code and the scoring script are committed.

**Pass: the same bar as the network on the site.** All four must hold in All:

1. **Speed.** At ±0.001 and ±0.0005 and at each size, at least 2 times faster than the fastest rival on average, with the lower end of the 95% interval at 2 or more.
2. **No bias.** The checks below.
3. **Honest error bars.** They hold the long-run price in at least 92% of 450 runs at ±0.001: 5 for each case.
4. **Few losers.** At most 5% of cases are slower than the engine.

The **rivals** are M0's: the engine and the three quick hedges, fitted in the richer market with fitting time counted, the fastest picked after the fact. Today's network runs beside them, for C11.

Also reported, without a rule: the share of the simple market's speed-up that is now kept, which M0 put at 56% to 67%, and whether the new network is slower than today's in the simple market.

### Step 5. Another day's market

A network tested on one day's market may only be good for that day. So the 16 stocks' option prices are read once more, at least one trading day later. The exam's 30 notes are then scored again for noise, with the new prices.

**It agrees if** the noise removed is within 15% of the exam's, on average. This does not change the exam's verdict. It must agree before anything is *proposed for the site*. If it does not, stop and find out why.
It can be done as soon as the market opens, before or after the other steps, because nothing is chosen from it.

## What happens next

| Result | The network to propose for the site, with skew and pairs |
| --- | --- |
| The exam is passed | **The new one** |
| Not passed, but rules 2 to 4 hold, and it beats today's network and the fastest rival with both lower ends above 1 | **The new one,** with its smaller speed-up stated. The 2× claim is not made for this market |
| Anything else, or stopped at step 2 or 3 | **Today's.** M0 showed that it is still 1.7 to 2.2 times faster than the fastest rival there, and never slower than the engine |

**So the site's prices can be corrected whatever happens here.** M1 only decides how fast the corrected page is. The change itself needs a design of its own, which must say where live skew comes from and what happens without it. It needs
its own yes.

If bias is found in any step, nothing is proposed until the cause is known.

## Settings, fixed in advance

| | |
| --- | --- |
| Market for scoring | `results/045-market.json`, 2026-12-31 |
| Seeds | 1070 training, 1071 the exam's notes, 1072 prices, 1073 noise, 1074 time, 1075 error bars, 1076 a repeat |
| Training step | 16 notes, 128 mirrored pairs of each, R4's loss. The rate falls 100 times over the run |
| Prices, noise and time | M0's: 2,097,152 paths for each method, 32 blocks of 8,192, and 5 alternating rounds on one thread with a new process for each case |
| Final-price helpers | Fitted on a separate block, then fixed |

**Smallest effect this can detect.** With a spread of 0.25 in the logarithm between notes, as M0 found for the noise removed, 30 notes give an interval of about ±10%. So C11 can hold only if the true gain is about 1.32 or more.

### Checks on the exam

The new network, in both markets: 180 cases. The 5% of false alarms is shared by the four checks on bias.

| Check | Limit |
| --- | --- |
| The gain averages zero: largest distance | 3.98 standard errors |
| The same, average distance, each note and size counted once | 2.50 |
| Network and engine give the same price: largest distance | 3.98 |
| The same, average distance | 2.50 |
| Tails: the largest block's noise over the median block's, for every method | 3 |

A failed bias check is repeated **once**, for all cases, on 4 times the paths and new random numbers, and the repeat decides. A failed tail check means that the noise is measured again on 4 times the paths, and the new numbers are used.

## Predictions

| | Guess |
| --- | --- |
| Step 2 | Told cuts the noise 1.25 times and untold 1.1. C12 holds |
| Step 3 | 1.4 times, so the exam opens |
| C11 | The average is 1.35, so it is close to the limit of what can be detected. 55% that it holds |
| Exam | 60% that it passes. 10 stocks at ±0.0005 is the hardest case |
| Simple market | The new network is 5% slower than today's |

I do not expect everything back. With skew, a stock's risk changes along the path in a way that the small network sees only through the worst level and the gaps.

## What it needs

| | Limit |
| --- | --- |
| Step 2 | 2 hours on the graphics card, with 6 low-priority processes |
| Step 3 | 6 hours of the same. Best overnight |
| Step 4 | 3 hours on 6 low-priority processes, then 1.5 hours of timing alone |
| Step 5 | One more download of public option prices for the 16 stocks. 30 minutes |
| A repeat, if a check asks for one | Up to 6 hours more |
| Other | No container, no change to the site |

The limits come from earlier runs. R4's training used 0.4 billion paths, and G3 made 1.8 billion in 5.2 hours on this set-up, with more work for each path. M0's run B priced 288 cases and measured their noise in 1.7 hours, and timed them in 0.6. If a limit is reached, stop and ask.

**Records:** one log entry per run, raw results in `results/`, the network in `models/`, and the teaching and interview notes at the end.

## Risks

| Risk | Response |
| --- | --- |
| The small network cannot follow skew, whatever it is trained on | Step 2 finds out within 2 hours |
| Better with skew, worse without | The simple market is in the training range, and the exam reports it |
| The exam uses the 16 stocks that M0 used | Training never sees them, the contracts and baskets are new, and step 5 uses another day |
| One more try after a near miss | There is one full training and one exam. A miss is recorded as a miss |
| The skew rule is itself too simple | Known from M0: it is too mild below 80% of today's price. Random volatility is M0's step 4, and comes after this |

## Amendment 1: details of training and of the trial

Added 2027-01-01, after step 1's tests and before any training. No rule, seed or limit changes.

- **Volatility over the year, corrected.** The plan let it fade to the year's level and then rescaled it. Rescaling would have squeezed the first month's ratio to about 0.82 to 1.13, which is narrower than the real stocks.
  Now it follows a straight line whose mean square is the year's, and the ratio really runs from 0.7 to 1.3. The line crosses the year's level near the middle of the year.
- **Paths come in pools** of 32 notes with the same number of stocks and 1,024 paths each. A pool gives 8 training steps and is then thrown away.
- **How the trial is scored.** A network's cut is today's variance over its own, after the final-price helpers, as in M0. It is averaged over the three sizes within a note, then over the 24 notes, in logarithms, with a 95% interval over notes.
- **If C12 does not hold,** *untold* goes on, also when it is undecided. The 1.15 is asked of the better of the two.

## Amendment 2: how the exam is worked out

Added 2027-01-01, after the trial and before the full training. No exam note has been opened. No rule, seed or limit changes.

- **M0's scoring functions now accept any network,** so the exam uses the same code. This changes `run_m0.py`, which the plan had left alone. Its tests pass, and it still gives M0's saved prices and noise.
- **Today's network is never a rival.** It is only what C11 compares with.
- **The long-run price** of rule 3 is the new network's own 2-million-path run, on other random numbers.
- **The share kept** is the speed-up over the fastest rival in All, over *today's* network's speed-up in the simple market.
- **"Both lower ends above 1"** in the table of decisions means: over today's network on average, and over the fastest rival in each of the six combinations of size and accuracy.

## Amendment 3: does telling matter in a market without skew?

Added 2027-01-01, after the exam and before this run. It is an extra question that the exam raised. It changes no verdict, and nothing goes to the site because of it.

- **Why.** The new network is 38% slower than today's without skew. If a *told* network is good in both markets, the site needs only one network.
- **What runs.** The trial's four networks, trained in step 2 and not changed, in the simple market, on M0's 24 notes and M0's paths (seed 1062). Nothing is trained. Those notes have been seen, so the result may suggest and not decide.
- **C13: one told network is enough.** The one judged is *told* at the slow rate, which was the better told network in All. "Cut" is today's noise over its own, averaged as in the trial. It **holds** if the lower end of the 95% interval is at least 0.9, is **refuted** if the average is under 0.9, and is undecided otherwise.
- **Also reported:** told over untold in the simple market, which tests the reason given in step 4. The reason is supported if told leaves at least 1.1 times less noise, with the lower end above 1.
- **Prediction:** told cuts 0.8 and untold 0.55. So telling matters, but one network is not enough. 30% that C13 holds.
- **If it holds,** a told network may be proposed for an exam of its own. **If not,** the site uses today's network wherever there is no skew.
- **Needs:** a few minutes on 6 low-priority processes.

# Results

## Step 1: built and checked

2027-01-01. All five checks pass, with 27 tests. To see that they can fail, the code was broken on purpose in eight ways, among them a wrong expected square, new inputs that start with an effect, and a rule that depends on the order of the stocks. Each was caught.

## Step 2: training helps far more than expected, and telling it hardly matters

2027-01-01, [entry 047](../log.md).

| Noise left by today's network, over its own, in All | Average | 95% interval |
| --- | ---: | ---: |
| Told | 1.85× | 1.63 to 2.10 |
| Untold | 1.73× | 1.54 to 1.94 |
| **Told over untold** | **1.07×** | 1.05 to 1.09 |

- **It goes on.** The bar was 1.15 times.
- **C12 is refuted.** Being told helps, and that is certain, but by 7% and not 10%. By the rule the simpler network, *untold*, goes on.
- **Six minutes of training win back nearly all the lost accuracy.** The untold network removes 11.1, 10.0 and 9.1 times the noise with 3, 5 and 10 stocks. Today's removes 5.7 to 5.9 here, and 10.2 to 10.6 in the simple market.
- **The prediction was far too low,** at 1.25 and 1.1 times. Because of that, the result was checked before it was believed. Today's noise is exactly M0's, no bias was found, and most of the fall in the training loss came within the first 100 steps.
- **The gain is very uneven.** It runs from 1.05 to 2.95 times between notes.

## Step 3: ten times more training adds nothing

2027-01-01, [entry 048](../log.md). On M0's 24 notes the fully trained network cuts the noise **1.73 times** (1.54 to 1.94). The bar was 1.2, so the exam opens.

That is the same as after the short trial: the two differ by less than 0.1% on average. So about 10,000 steps are enough, and the limit is now the small network or what it sees, not the training. The prediction was 1.4 times.

The network is `models/general-skew.npz`.

## Step 4: the exam is passed

2027-01-01, [entry 049](../log.md). 30 new notes, 90 cases in each market.

**How many times faster than the fastest rival, in All:**

| | ±0.001 | ±0.0005 | Today's network, for comparison |
| --- | ---: | ---: | ---: |
| 3 stocks | 3.2 (2.9 to 3.5) | 3.3 (3.0 to 3.6) | 1.9 / 1.8 |
| 5 stocks | 3.3 (3.0 to 3.6) | 3.2 (3.0 to 3.4) | 2.4 / 2.0 |
| 10 stocks | 2.7 (2.5 to 2.9) | 2.7 (2.6 to 2.8) | 1.9 / 1.8 |

| Rule | Result | Needed |
| --- | --- | --- |
| Speed | 2.68 or more, lowest lower end 2.51 | 2, and 2 |
| No bias | Largest distance 2.67, averages −0.05 and −0.83 | 3.98 and 2.50 |
| Honest error bars | 94.2% of 450 runs | 92% |
| Few losers | 0 of 90 | 5% |

- **C11 holds.** It is 1.55 times faster than today's network in All (1.41 to 1.71), and between 1.05 and 2.40 by note.
- **The loss from skew is made good.** Its speed-up over the fastest rival is 1.05 times (0.99 to 1.12) what today's network has in the simple market. Today's network keeps 0.68.
- **The noise was measured twice.** One of the simple hedges failed the tail check in one case, so the repeat was made and its numbers are used here. They barely moved.

**It is worse in the simple market, and I had that wrong.** I predicted 5% slower. It is 38% slower than today's network there, and removes about half as much noise. So it must only be used with skew. If a stock has no usable option
prices, today's network is the better one.

**A possible reason, tested afterwards in amendment 3:** this network is never told how strong the skew is. It has to use one compromise for weak and strong skew. C12 asked whether telling matters in All, where every stock has skew. It did not ask about a market
without any, and that is where telling may matter more.

**What this does not show.** The exam uses the same 16 stocks and the same day's market as M0, one skew rule, and one computer. Step 5 covers the day.

## Amendment 3: telling matters a lot without skew, but one network is not quite enough

2027-01-01, [entry 050](../log.md). The trial's networks in the simple market, on M0's 24 notes.

| | Noise left by today's network, over its own | Noise removed with 3 / 5 / 10 stocks |
| --- | ---: | ---: |
| Today's network | 1 | 10.6× / 10.3× / 10.2× |
| Told | 0.89× (0.87 to 0.92) | 9.6× / 9.2× / 9.0× |
| Untold | 0.51× (0.44 to 0.58) | 5.2× / 5.2× / 5.3× |

- **C13 is refuted, narrowly.** The average had to be at least 0.9 and is 0.894. The bar was set before the run, so it is a miss.
- **The reason given in step 4 is supported.** Told leaves about 1.8 times less noise than untold here, and only 1.07 times less in All. A network that is not told must use one compromise for all strengths of skew. In All every stock has skew, so the compromise costs little.
- **C12 stays refuted.** It was about All. Its lesson was too narrow: telling looked unimportant because it was only tested where every stock has skew.
- **Not measured here:** bias and time of the told network. It has passed no exam.

## What was decided

By the table above, **the new network is the one to propose for the site, with skew and pairs,** if step 5 agrees. The site change needs its own design and its own yes.

By amendment 3, a stock basket without usable skew is priced with today's network, in the simple market. So the site would hold both networks.
