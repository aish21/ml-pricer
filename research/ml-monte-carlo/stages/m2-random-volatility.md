# M2: does the plan for the site survive random volatility?

Written 2027-01-02, before any code or run. Status: **finished 2027-01-02.** C14 holds and C15 is refuted: see [Results](#results-2027-01-02). It replaces step 4 of [M0](m0-realistic-markets.md). Changes go in a dated amendment.

## Question

The plan for the site is to add *skew*: a rule that raises a stock's volatility when the stock falls. In that rule volatility never moves by itself. Real volatility does. The rule is also too mild for deep falls, where
these notes lose money ([entry 045](../log.md)).

1. **Is the skew rule close enough to a market with random volatility to be worth putting on the site?**
2. **Is the new network still fast and unbiased there, with no retraining?**

```mermaid
flowchart LR
  P["Simple<br/>the page today"] --> A["All<br/>skew rule, pairs, term<br/>the planned page"]
  A -->|"volatility moves by itself,<br/>same option prices"| M["Matched"]
  M -->|"real option prices<br/>at low strikes too"| R["Real<br/>fitted at 70%, 90%, 100%"]
```

## The market

Each stock's volatility is its schedule times a random factor:

`volatility = schedule(day) × F`, with `log F = ν·Y − ν²·var(Y)`, and `Y` a mean-reverting random walk that starts at 0.

| Setting | Meaning | From |
| --- | --- | --- |
| `ν` (swing) | How strongly volatility moves | Each stock's options |
| `ρ` (tie) | How volatility moves with the stock's own price. Negative means that it rises in a fall | Each stock's options |
| level | Average size | Each stock's options |
| `κ` (speed) | How fast it returns to normal. 2 a year, so half of a shock is gone in 4 months | **Assumed** |
| `λ` (link) | How far the stocks' volatilities move together, beyond what their prices explain | **Assumed:** 0 and 0.8 |

`F` has an average square of 1 and is kept within 0.25 to 4. Pairs and the change over the year are those of **All**. The swing, the tie and the level are set so that one-year options give back three volatilities.

| Market | Its options agree with | What it shows |
| --- | --- | --- |
| **Matched** | All's own, at 70%, 90% and 100% | The effect of volatility moving by itself |
| **Real, separate** (link 0) | The market's, at 70%, 90% and 100% | That, plus real low strikes |
| **Real, together** (link 0.8) | The same | The effect of volatilities moving together. Probably the more realistic one |
| **Real, fast** (speed 6, link 0.8) | The same | How much the assumed speed matters. Prices only |

Matched has link 0.8. So Matched against Real, together differs only in the options.

## Why it still cannot be biased

The proof of M0 needs one thing: each day's volatility is known when the day starts. That holds here. For the squares, the factor is frozen at the hedge date, as with skew, and the same exact formula applies. The network is
told nothing about random volatility.

## Conjectures

| | Conjecture | Holds if | Refuted if |
| --- | --- | --- | --- |
| **C14** | The skew rule removes at least half of the page's error against a market with random volatility | See below, in both Real markets with speed 2 | The average is on the wrong side in either |
| **C15** | The new network is still at least 2 times faster than the fastest rival | At ±0.001 and ±0.0005, at each size and in both of those markets, the average and the lower end of the 95% interval are at least 2 | Any average is under 2 |

Anything else is undecided.

**How C14 is worked out.** For each note and size: the size of (All − Real), less half the size of (Simple − Real). It is averaged over 3, 5 and 10 stocks, then over notes, with a 95% interval. It holds if the upper end is below 0, and is refuted if the average is above 0.

**Predictions.** Matched is *above* All by 0.003: published work on one stock finds that random volatility usually raises the price of such notes [2]. Real, together is below Matched by 0.004, because deep falls are more likely. So the two nearly cancel and
C14 holds (75%). The link moves the price by 0.003. C15 holds (55%): the hedge cannot remove the noise of volatility itself, so the network loses more than the rivals do, about a fifth of its speed-up.

## Steps

1. **Build and check.** A new file for the market. `markets.simulate` changes in one place: where the factor comes from. All M0 and M1 results must come back unchanged. Tests come first, and each must be seen to fail:
   1. The factor's average square is 1 on every date, and its link and tie are the intended ones.
   2. Gains average zero with random weights, in both Real markets, within 4 standard errors. A wrong expected square must be caught.
   3. Options simulated path by path agree with the fast formula used for fitting, within 4 standard errors.
   4. The fitted market gives back the three volatilities within 0.3 points.
2. **Fit** the 16 stocks. At 60%, 80% and 110% the fit is compared with the market, as a check that it was not fitted to. **If more than 4 stocks cannot be fitted, stop.** Up to 4 may use the closest fit, and are named.
3. **Prices,** in Simple, All and the four new markets.
4. **Noise and time,** in All and the two Real markets with speed 2. Time runs alone.

## Settings, fixed in advance

| | |
| --- | --- |
| Option prices | Those read on 2026-12-31. No new download. The 60% to 110% volatilities were saved then, outside git. What is fitted goes into git |
| Network | `models/general-skew.npz`, frozen. Today's runs beside it, and is not a rival |
| Notes | 24 new ones, seed 1080, with 3, 5 and 10 stocks. They are drawn as in M0 |
| Prices | 1,048,576 paths for the engine and as many for the network. Seed 1081 |
| Noise | 32 blocks of 8,192. Seed 1082 |
| Time | M0's rules. Seed 1083 |
| A repeat, if a check asks for one | 4 times the paths, seed 1084 |
| Rivals | M0's: the engine and three quick hedges, fitted in each market with their fitting time counted |
| Checks | M0's for bias and tails. The 5% of false alarms is shared by four checks. The same rule for one repeat |

## What happens next

| Result | Then |
| --- | --- |
| C14 and C15 hold | The site's design goes on with skew, pairs and the new network. It states the error that is left |
| C14 does not hold | The skew rule is not proposed as the cure. The choice is between a page with random volatility and a plain warning, and it goes to the user |
| C15 does not hold, no bias | The 2× claim is made for the skew market only. The speed-up found here is stated |
| Bias | Stop until the cause is known |

Nothing goes to the site from here. Step 5 of [M1](m1-retrain-for-skew.md) still has to agree first.

## What it needs

About 3.5 hours on 6 low-priority processes and 1 hour of timing alone. No container, no download, no training. If a limit is reached, stop and ask.

## What this cannot show

- One day's option prices and 16 large US stocks.
- The speed and the link are assumed, because one-year options do not show them. That is why two values of each are tried.
- Real markets also jump. There are no jumps here, and no extra correlation in a crash.

## Sources

1. De Col, Kuppinger. The Interplay between Stochastic Volatility and Correlations in Equity Autocallables. [SSRN 3228065](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3228065). **Not read:** the site blocks automated
   access. M0 asked for it to be read in full first. Only the abstract's message is used: how volatilities move together matters for notes on several stocks. That is why the link is varied.
2. Pricing autocallables under local-stochastic volatility. [Link](https://www.aimsciences.org/article/doi/10.3934/fmf.2022008). Seen only as a search extract. It is used for a prediction and for nothing else.

## Amendment 1, 2027-01-02: details settled while building, before any fit or price

1. **The network is told the skew rule's numbers for each stock,** as the site would be, and each stock's fitted level. It is told nothing of the swing, the tie, the speed or the link.
2. Volatility draws its random numbers from a stream of its own. Prices therefore move on the same numbers in every market, and differences between markets are precise.
3. The saved option strikes are near 60%, 70%, 80% and 110%, not exactly there. Volatilities are read between them on straight lines. The fit uses 65,536 paths of volatility and seed 1085.
4. The limits on `F` lower its average square by up to about 2%. The fit of the level makes up for it.
5. Simulating random volatility takes about twice the engine's time in the other markets, mostly to draw the extra numbers. Every method pays it, so **the network's own cost weighs less here**. That
   helps its speed-up without any credit to the network. The cut in noise is therefore reported beside the speed-up.

## Results, 2027-01-02

Full record: [entry 052](../log.md). All 16 stocks could be fitted. No bias was found.

### The skew rule is close enough: C14 holds

Average error of a price, as a share of the amount invested:

```mermaid
xychart-beta
  title "Price error in %: first bar of each pair is the page today, second is the planned page"
  x-axis ["separate: today", "separate: planned", "together: today", "together: planned"]
  y-axis "Error, %" 0 --> 6
  bar [4.9, 1.5, 3.4, 0.6]
```

| Market taken as the truth | Page today | Planned page | Planned page, 3 / 5 / 10 stocks |
| --- | --- | --- | --- |
| Real, separate | 0.049 (0.041 to 0.057) | 0.015 (0.012 to 0.017) | 0.005 / 0.012 / 0.028 |
| Real, together | 0.034 (0.026 to 0.042) | 0.006 (0.005 to 0.008) | 0.004 / 0.006 / 0.008 |
| Matched | 0.036 (0.030 to 0.042) | 0.002 (0.001 to 0.002) | |
| Real, fast | 0.034 (0.026 to 0.042) | 0.007 (0.005 to 0.009) | 0.005 / 0.007 / 0.010 |

- **Random volatility alone hardly matters** once the option prices agree: Matched is 0.001 below All.
- **The link matters most.** Going from separate to together raises the price by 0.015, and by 0.030 with 10 stocks. One-year options on single stocks do not show this number, so the page cannot know it.
- **The assumed speed does not matter** here: 0.0000 (−0.0012 to 0.0013) between 2 and 6 a year.

### The network is still the fastest, but not by 2 times: C15 is refuted

Speed-up over the fastest rival, with its 95% interval:

| Stocks | Accuracy | All (skew rule) | Real, separate | Real, together |
| --- | --- | --- | --- | --- |
| 3 | ±0.001 | 3.39 | 1.91 (1.74 to 2.10) | 1.99 (1.81 to 2.19) |
| 3 | ±0.0005 | 3.32 | 1.74 (1.58 to 1.91) | 1.78 (1.62 to 1.96) |
| 5 | ±0.001 | 3.37 | 1.88 (1.73 to 2.05) | 1.91 (1.74 to 2.09) |
| 5 | ±0.0005 | 3.24 | 1.65 (1.55 to 1.76) | 1.71 (1.61 to 1.83) |
| 10 | ±0.001 | 2.65 | 1.45 (1.36 to 1.53) | 1.53 (1.44 to 1.62) |
| 10 | ±0.0005 | 2.72 | 1.36 (1.29 to 1.44) | 1.42 (1.34 to 1.50) |

How many times each method cuts the noise:

| Method | All | Real, separate | Real, together |
| --- | --- | --- | --- |
| New network | 10.3 | 5.5 | 5.0 |
| Today's network | 6.5 | 4.3 | 4.1 |
| Quick hedges | 2.0 to 2.4 | 2.6 to 2.8 | 2.1 to 2.3 |

The network holds stocks, and stocks cannot cancel volatility's own moves. That probably explains the loss, but it was not tested. The engine is also slower here, which makes the network's own cost weigh less (amendment 1). Without that,
the speed-up would be lower still.

### What was predicted wrongly

| Predicted | Found |
| --- | --- |
| Matched is above All by 0.003 | Below, by 0.001 |
| Real, together is below Matched by 0.004 | No clear difference: +0.002 (−0.001 to 0.005) |
| The link moves prices by 0.003 | 0.015 |
| The network loses a fifth of its speed-up | About 45% |
| C15 holds (55%) | Refuted |

### The repeat

One quick hedge, `square-12`, had long tails in two cases. By the rule the noise was measured again on 4 times the paths, and the tables use that run. No speed-up moved by more than 1.5%.

### Decision

By the table above: the design for the site goes on with skew, pairs and the new network, and states the error that is left. "At least 2 times faster" is claimed for the skew market only, with this page's numbers beside it. M1's step 5 comes first.
