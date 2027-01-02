# M0: does today's network survive a more realistic market?

Written 2026-12-31, before any run. Status: **steps 0 to 3 are done. C10 is undecided, and M1 comes next.** Step 4 needs its amendment first. Results are added below. Changes go in a
dated amendment.

## Question

The network on the site was trained in a simple market: every pair of stocks has the same correlation, and
volatility never changes. Real markets do neither.

1. **Does the simple market give the wrong price?** If a richer market hardly moves the price, it is not needed.
2. **Does the network still help in the richer market, without retraining?** Tests C10.

Nothing is trained. The network is `models/general.npz`, the one on the site.

```mermaid
flowchart LR
  S0["Step 0<br/>Real market data"] --> S1["Step 1<br/>Build and check<br/>the richer markets"] --> S2["Step 2<br/>How far does<br/>the price move?"] --> S3["Step 3<br/>How much speed<br/>is left? C10"] --> S4["Step 4<br/>Random volatility"]
  S3 --> D["Serve, retrain (M1),<br/>or drop"]
  S4 --> D
```

## What was looked at before planning

Saved files only. No price was simulated.

**Real pairs are far from equal.** The page has 16 stocks with the correlation of every pair over the past year. They run from
−0.29 to 0.63, and 28% are negative. The page gives the network one number, the average.

| Random baskets from the 16 | 3 stocks | 5 stocks | 10 stocks |
| --- | ---: | ---: | ---: |
| Average correlation, typical | 0.14 | 0.14 | 0.13 |
| Lowest pair, typical | −0.01 | −0.14 | −0.26 |
| Highest pair, typical | 0.29 | 0.43 | 0.53 |
| Baskets with an average below 0, which the page raises to 0 | 15% | 2% | 0% |

**Notes differ a lot in speed.** In the last exam (entry 023) the logarithm of the speed-up over the fastest rival had a spread of 0.19 to
0.34 between notes. That sets the number of notes below.

**The usual rivals are known.** In that exam, at ±0.0005 and 3 to 10 stocks, three quick hedges were the fastest rival in 89 of 90 cases.

## The markets

Each richer market is compared with its **simple twin**: the same note and stocks, priced as the page would
today, with the one-year at-the-money volatility and the average correlation, kept within 0 to 0.9.

| Market | What changes | From |
| --- | --- | --- |
| **Simple** | Nothing | The twin |
| **Pairs** | Each pair has its own correlation | The page's saved table |
| **Term** | Volatility differs over the year, in four parts: to 1, 3, 6 and 12 months | At-the-money options |
| **Skew** | Volatility rises when a stock falls and drops when it rises | One-year options with strikes from 80% to 120% |
| **All** | The three together | |
| **Random** | Volatility also moves by itself (step 4) | See step 4 |

Each change is tried alone, so that its effect is not mixed with the others. **All** is the one that matters for the site.

**Skew** is a rule for each stock: `volatility = level(time) × clip(1 − b × log(price / start), 0.5, 2)`. `b` and the level are
set so that one-year options at 90% and 100% are priced at their market volatility. The rule is refreshed every day of the simulation.

## Why it still cannot be biased

The hedge earns two things between two hedge dates: a holding times the basket's move `m`, and a second holding times `m²` less its
expected value. Both must average zero.

- **The move.** Each day's move less its expected value is a fair game in every market here, because the day's volatility is known when the day
  starts. So any holding chosen earlier earns zero on average.
- **The square.** Its expected value has a simple formula only if volatility does not depend on the path. With skew it does. The programme listed this as a
  known difficulty, to be paid for with day-by-day work.

**A cheaper way.** For the square, use the move the basket *would* have made if the skew's effect had stayed as it was on the
hedge date `t`. With `ε_s` the day's correlated random numbers, `R` the correlations, `a_i` the holding weights and `v_i(s)`
the volatility scheduled for day `s`, times the skew factor on date `t`:

`f = Σ_s Σ_i a_i v_i(s) √dt ε_is`,  so  `E[f² | past] = Σ_s dt · u(s)ᵀ R u(s)`,  with `u_i(s) = a_i v_i(s)`.

Everything in `u` is known on date `t`, so the formula is exact and `f² − E[f²]` averages zero. It needs one more running sum per stock each day. The
hedge dates are 2 or 3 days apart, so `f` should stay close to the true move. If it does not, that costs speed and never accuracy. The same formula covers different pairs and a
changing volatility.

## What the network is told

It has inputs for one correlation and one volatility per stock. They are fixed now, and no other choice will be tried after seeing results:

- **Correlation:** the average over the pairs, kept within 0 to 0.9.
- **Volatility:** on each hedge date, the average scheduled for the *rest* of the note's life. The network already reads the date, so this needs no training.
- **Skew:** not told.

Its expected squares always use the true market. Otherwise the price would be biased.

## The rivals

The engine, and the three quick hedges that won before: `log` and `square` with 12 dates and 8,192 paths, and `log` with 48 dates and 8,192 paths. They are fitted
**in the richer market**, and get the cheaper square as well. The fastest in each case is the rival, picked after the fact, which favours it. Fitting time
counts, as it did in the last exam.

## Steps

### Step 0. Real market data

Read option quotes for the 16 stocks once, from the public source the app already uses, while the US market is open. Fit each stock's term and skew. Only the fitted numbers are
kept in git.

- Quotes need both a bid and an ask. If total variance falls from one maturity to the next, the earlier of the two is left out.
- A stock without usable quotes gets the median shape of the others. **If fewer than 12 of 16 are usable, stop and ask.**

### Step 1. Build and check

New file `markets.py`, with its own simulator and hedge gain. The files behind earlier results are not changed. Tests come first. All must pass before any scoring:

1. **Nothing changes in the simple market.** With equal pairs, constant volatility and no skew, payoffs match the old code on every path to 1e-9, and gains to 1e-5.
2. **The expected square is right,** for unequal pairs, changing volatility and skew, against 4 million simulated moves. Within 4 standard errors.
3. **Exact answer.** With one stock and skew, the price agrees with the grid, once the grid's steps depend on the price. Within 4 standard errors, on three contracts.
4. **The market is the intended one.** Simulated one-year options at 90% and 100% give back their market volatility within 0.3 points.

### Step 2. How far does the price move?

Price every note in every market and in its twin, on the same random numbers.

**A market moves the price if the average size of the change is at least 0.001,** with 3, 5 or 10 stocks. That is the middle of the page's three accuracy
options, ±0.002, ±0.001 and ±0.0005. A smaller change is lost in the error that such a user accepts. The average change with its sign is reported too, because it says whether the page is too high or too low.

### Step 3. How much speed is left?

**Speed-up** is the fastest rival's time to reach a target over the network's, as in the last exam. **The share kept** is the speed-up in the richer market
over the speed-up in the simple twin, note by note. It is averaged over 3, 5 and 10 stocks within a note, then over notes, always in logarithms.

**C10** says that the network keeps at least half. It is judged on **Pairs** and on **Skew**, at both ±0.001 and ±0.0005:

- *Holds* if the lower end of the 95% interval is at least 0.5 in all four.
- *Refuted* if the average is under 0.5 in any of them.
- *Undecided* otherwise.

**Term** and **All** get the same numbers, and use the same rule in the table of decisions. Also reported: each number of stocks, the noise removed, the speed-up over the engine, and the cases slower than the
engine.

### Step 4. Random volatility

Each stock's volatility gets its own random factor, tied to the stock's own moves and to the other stocks' volatilities. De Col and Kuppinger [1] say in their abstract that
the link between volatilities is a first-order input for notes on several stocks. The factor also makes a skew, so it *replaces* the skew rule.

Its strength is set to give the same one-year options at 90% and 100%. Then **Random** and **Skew** agree on those options, and differ only in how volatility moves. The link between
volatilities cannot be read from these options, so it is tried at a low and a high value.

An amendment fixes the numbers and the time limit before this step runs. It uses the same notes, rivals, checks and rules, and is judged beside C10, not as part of it. **It is skipped** if step 3 shows that the network
keeps under half with skew alone, because M1 would then come first.

## Settings, fixed in advance

| | |
| --- | --- |
| Notes | 24 new ones, seed 1060. Contract terms from R4's wide range, stocks drawn at random from the 16, today's rate |
| Sizes | 3, 5 and 10 stocks. The smaller baskets are the first stocks of the larger ones |
| Cases | 72 in each market, 360 in the first five |
| Paths for prices | 2,097,152 for the engine and as many for the network, on different random numbers. Seed 1061 |
| Paths for noise | 32 blocks of 8,192. Seed 1062 |
| Time | Median of 5 alternating rounds, one thread, alone, a new process for each case. Seed 1063 |
| Final-price helpers | Fitted on a separate block, then fixed, because fitting them on the same paths caused a bias before (entry 024) |
| A repeat, if a check asks for one | Seed 1064 |

**Smallest effect this can detect.** If the share kept differs between notes by 0.3 in the logarithm, 24 notes give an interval of about ±13%. So C10 can hold only if the
true share is about 0.57 or more, and a share from 0.50 to 0.57 will probably be undecided. The spread is a guess, from the 0.19 to 0.34 above.

## Checks on every scored run

G3 was closed by two checks just over their limits, with no bias found behind them. Four separate checks at 5% each raise a false alarm in up to 19% of honest runs. So here the 5% is
shared by all of them, and the rule for a repeat is written before the run.

| Check | Limit |
| --- | --- |
| The hedge's gain averages zero in each of 360 cases: largest distance | 4.14 standard errors |
| The same, average distance over all cases | 2.50 |
| Network and engine give the same price: largest distance | 4.14 |
| The same, average distance | 2.50 |
| Tails: the largest block's noise over the median block's | 3 |

- If a check on bias fails, that check is repeated **once**, for all cases, on 4 times the paths and new random numbers. **The repeat decides.** If it fails again, there is no verdict until the cause is known.
- If the tail check fails, the noise is measured again on 4 times the paths, and the new numbers are used.

## What happens next

| | Keeps at least half | Keeps less than half, or undecided |
| --- | --- | --- |
| **Moves the price** | **Propose it for the site.** No training | **M1:** a plan to retrain for this market |
| **Hardly moves it** | Record it and drop it | Record it and drop it |

To be proposed for the site, two more must hold in that market: the lower end of the speed-up over the fastest rival is above 1, and at most 5% of cases are slower than the engine. If either fails, it goes to M1. A
proposal is only that. Any change to the site needs its own yes.

## Predictions

| | Average size of the price change | Share of speed kept |
| --- | --- | --- |
| Pairs | 0.002, moves | 85% |
| Term | 0.002, moves | 90% |
| Skew | 0.008, moves, and most prices fall | 70% |
| All | 0.008 | 60% |
| Random, against Skew | 0.003 | 50% |

So C10 holds, and skew is the one that matters. These are guesses.

## What it needs

- **Computer:** this desktop, no container, no graphics card, no training. At most 6 processes at low priority for prices and noise. Timing runs alone.
- **Limits:** 4 hours for prices and noise, and 3 hours for timing, in steps 1 to 3. The last exam took 0.7 and 1.2 hours for 120 cases, with more paths and more rivals for each case. A repeat may add up to 6 hours. If a limit is
  reached, stop and ask.
- **Outside services:** one download of public option quotes for 16 large US stocks, in step 0. Nothing about the project or the user is sent beyond what any such request shows.
- **Records:** one log entry per run, raw results in `results/`, and the teaching and interview notes at the end.

## Limits known in advance

- Sixteen large US stocks on one date. The past year's correlations are not a forecast.
- The skew rule fits two options per stock, not the whole market.
- Correlation stays constant. In real falls, stocks move together more, which matters for a note on the worst stock.
- Notes are new issues of one year. A note close to its knock-in may react more to skew.
- Two stocks are left out, as in the last exam's main rule.

## Changes from the programme

| Programme 2 said | Here | Why |
| --- | --- | --- |
| One step after another | Each change alone, then all together | Otherwise the effect of skew is mixed with that of the pairs |
| Squares day by day, at a cost | An exact formula from the hedge date | Cheaper, and still exact |
| C10 on "price speed-up" | Over the fastest rival, not the engine | The programme's rule: the best rival, not a convenient one |
| Four steps of equal standing | Random volatility last, with its own amendment | It is a new model, and only useful once skew is understood |

## Source

1. De Col, Kuppinger. The Interplay between Stochastic Volatility and Correlations in Equity Autocallables. [SSRN 3228065](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3228065). Only a search
   extract of the abstract was seen. It must be read in full before step 4 is fixed.

## Amendment 1: details of the scoring

Added 2026-12-31, after step 1 and before any quote was read or any of the 24 notes was priced. No rule changes.

- **Tails are checked for every method,** not only the network. A rival whose noise is badly measured would mislead as much.
- **All markets use the same random numbers for a note,** so that their differences are precise. The five results of one note and size are then not independent. In the
  check of the average distance they count as one, so it rests on 72 cases. The limits stay as they are.
- **Prices of the richer markets are compared through the network's runs,** which are the more precise. The check that network and engine agree covers them.
- **Quotes:** the app's own rules give the volatility at 1, 3 and 6 months. The one-year volatilities at 90% and 100% come from a curve through at least 6 strikes,
  each with a bid-ask gap of at most 5% of the stock's price.

## Amendment 2: Pairs runs first, on the page's saved market

Added 2026-12-31, before any of the 24 notes was priced. The option quotes can only be read after the US market opens. **Pairs** does not need them.

- **Run A, now:** Simple and Pairs. The one-year volatilities, dividends, rate and correlations are those the page saved on 2026-12-30.
- **Run B, after the quotes:** Simple again, Term, Skew and All, with the volatilities from the quotes. Each market is always compared with the twin of its own run.
- **Same as before:** notes, seeds, paths, rivals, limits on time, and the rules for moving the price, for the share kept and for a repeat. Each run follows the repeat rule by itself.
- **C10 still needs both.** Pairs alone can refute it, not confirm it. It holds only if Pairs in run A and Skew in run B both do.
- **The 5% is now shared by eight checks,** four in each run. The limits become 4.09 (largest) and 2.73 (average) in run A, and 4.25 and 2.73 in run B. The averages rest on 72 cases, as before.
- **Nothing is changed for run B after seeing run A.** If a fault in the code is found, both are run again.
- **Cost:** Simple is priced twice, about a fifth more work. The approved limits cover both runs together.

## Amendment 3: run C, for a decision about the site

Added 2026-12-31, after run A and before any quote was read. Approved the same day.

Run A showed that the page's prices are too low. Skew is expected to lower them, so correcting the pairs alone could make the page *less* right. Run C finds out.

- **What:** the Pairs market priced once more, with run B's volatilities, notes, seeds and paths. Prices only, about 15 minutes, inside the approved limits.
- **Question:** is the price in Pairs nearer to the price in All than the price in Simple is? For each note and size, the gain is |All − Simple| − |All − Pairs|.
- **Yes** if the gain, averaged over the three sizes, has a 95% interval above 0, and its average is not negative at any size. Anything else is a no.
- **Checks:** the same four bias checks as run B, on its own 72 cases, with the same share of the 5% for each. A failure is repeated by the same rule.
- **It does not touch run B or C10.** It decides only whether [the change to the site](../../../docs/design/2026-12-31-pair-correlations.md) is built.
- **Guess:** yes with 10 stocks, too close to call with 3.

## Amendment 4: volatilities at 90% and 100% worked out from the prices

Added 2026-12-31, after the quotes were read and before any note was priced with them. No rule, note, seed or limit changes.

- **What was wrong.** Yahoo's own volatilities ignore the interest rate and the dividend, so they are too high for calls and too low for puts. For Apple at today's price they are 0.335 and 0.230,
  and with the rate and dividend 0.282 and 0.286. The curve uses puts below today's price and calls above it, so this turned the skew upside down in 15 of 16 stocks.
- **How it was seen.** The fitted numbers were read before use, as planned. No price had been simulated.
- **Now.** Each stock's forward price comes from the calls and puts at the 5 strikes nearest today's price (median). Each volatility is solved from the middle of the bid and the ask. All 16 stocks are usable and
  have the usual skew: 0.6 to 1.6 points between 90% and 100%.
- **Not changed.** The volatilities at 1, 3 and 6 months follow the app's rule, which averages a call and a put, so most of the error cancels. Against the new method they are 1.0, 0.2 and 0.2 points
  higher on average, and at most 3.0, 0.7 and 0.7.
- **Small error left.** The options can be exercised early, which the formula ignores. That makes puts look slightly more volatile.
- **The predictions stay as they were,** although this skew is milder than I had in mind.

# Results

## Step 1: the richer markets are built and checked

2026-12-31, [entry 043](../log.md). All four checks pass. To see that the checks can fail, the expected square was made wrong on purpose in three ways: one correlation for all pairs, one
volatility for all days, and no skew. The checks caught each one.

**The cheaper square works.** On two example notes the richer code makes a block with the network 0% to 8% slower without skew, and 36% to 53% with it. The engine slows down with skew too.

## Run A: each pair has its own correlation

2026-12-31, [entry 044](../log.md). All checks pass.

**The page's price is too low.** It replaces all pairs by their average. With 10 stocks, all 24 notes are worth more once each pair has its own correlation.

| | 3 stocks | 5 stocks | 10 stocks |
| --- | ---: | ---: | ---: |
| Average size of the change | 0.0026 | 0.0087 | **0.0160** |
| 95% interval | 0.0011 to 0.0042 | 0.0043 to 0.0132 | 0.0116 to 0.0204 |
| Average change with its sign | +0.0022 | +0.0085 | +0.0160 |
| Notes worth more, of 24 | 16 | 19 | 24 |

A likely reason, not tested: with the same average, unequal pairs mean that some stocks move as a group. There are then fewer separate chances for one of them to fall far.

**The network loses no speed,** although it is still told only the average.

| | At ±0.001 | At ±0.0005 |
| --- | ---: | ---: |
| Share of the speed-up kept | 98% (94% to 102%) | 101% (99% to 104%) |
| Over the fastest rival, 3 / 5 / 10 stocks | 2.9 / 3.5 / 2.8 | 3.4 / 3.6 / 3.1 |
| Cases slower than the engine, either accuracy | 0 of 72 | |

**Both predictions were too cautious:** 0.002 for the change, and 85% for the share.

**By the table of decisions, Pairs is proposed for the site.** C10 waits for Skew in run B.

## Runs B and C: a changing volatility, skew, and all together

2027-01-01, [entry 045](../log.md). All checks pass.

**The page's price is too high, because it leaves out skew.**

| Average change of the price | 3 stocks | 5 stocks | 10 stocks |
| --- | ---: | ---: | ---: |
| Term | −0.0001 | −0.0002 | −0.0002 |
| Skew | −0.032 | −0.046 | −0.068 |
| Pairs, with the same volatilities | +0.002 | +0.009 | +0.017 |
| **All** | **−0.029** | **−0.037** | **−0.051** |
| All, against the page's price | −3% | −4% | −6% |

Skew makes a deep fall more likely, and a deep fall is what costs the note its protection. The rule is set with options at 90% and 100% of today's price. It also agrees with real options from 80% to 120%, and is too *mild* at 70% and
below. So the page's error is probably larger than this.

**The network loses speed with skew, which it was never told about.**

| | Term | Skew | All |
| --- | ---: | ---: | ---: |
| Share kept at ±0.001 | 102% (100% to 103%) | 68% (61% to 76%) | 67% (60% to 74%) |
| Share kept at ±0.0005 | 104% (102% to 106%) | 57% (**49.3%** to 65%) | 56% (**49.6%** to 64%) |
| Over the fastest rival, both accuracies | 2.9 to 3.7 | 1.8 to 2.2 | 1.7 to 2.2 |
| Verdict | Holds | Undecided | Undecided |

All of the loss is in accuracy. The network removes about 6 times the noise instead of 10, and its running time against the engine's hardly changes.

**Run C says no.** Correcting the pairs alone would move the page's price *away* from All, by 0.017 with 10 stocks.

| Prediction | Found |
| --- | --- |
| Term moves the price by 0.002 | No, 0.0005 |
| Skew moves it by 0.008, mostly down | Down, but by 0.032 to 0.068 |
| Skew keeps 70%, All 60% | 57% to 68%, and 56% to 67% |
| C10 holds | **Undecided** |
| Run C: yes with 10 stocks | No, and 10 stocks is the worst case |

## What was decided

By the table fixed before the run:

- **Term** is recorded and dropped.
- **Skew and All go to M1,** a plan to retrain the network for this market. The site then gets pairs and skew together.
- **C10 is undecided.** It holds for Pairs. For Skew it missed by less than one point, and it stays a miss.
- **Step 4,** random volatility, is not skipped by the rule, but M1 comes first: skew alone moves the price far more than any accuracy the page offers. *Added 2027-01-02: [M2](m2-random-volatility.md) replaces this step and is finished.*
