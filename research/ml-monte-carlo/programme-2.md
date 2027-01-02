# Programme 2: ML for risk numbers, then for realistic markets

Status: **approved 2026-12-30.** [G0](stages/g0-greek-noise.md) is done: **C5 is refuted and
C6 holds.** [G1](stages/g1-best-without-ml.md) is done: the best method without ML makes a full risk report 13 times
faster than separate pricings. [G2](stages/g2-does-ml-add.md) **passes:** a network makes that report 1.71 times faster with 5 stocks, and 1.43 with 10. [G3](stages/g3-one-network.md) **does not pass:** one network for all notes keeps 71% of that gain on similar notes, but not on a wider range. Results are in [log.md](log.md), from entry 026. The [first programme](README.md) is finished.

## In short

The first programme showed that a network can make a *price* about 3 times faster to compute without
biasing it. A trading desk usually spends far more computing on *risk numbers*: how much the price moves when a stock, a
volatility or a rate moves. Traders call them **Greeks**. This programme asks whether the same idea works
there.

- **It will not work by simply reusing today's network.** On two example notes it cut the
  noise in a price 17 to 36 times, but the noise in a Greek only 3 to 5 times.
- **We know the likely reason.** When a stock is close to a barrier, a tiny move decides whether the
  note pays 100% or 60%. A hedge cannot follow that jump, and Greeks are made of such tiny moves.
- **So the plan is to remove the jumps first, then let the network handle the rest,** and to measure
  honestly whether the network still adds anything once the jumps are gone.
- **Then we test the result in a more realistic market,** where each pair of stocks has its own
  correlation and volatility is not constant.

```mermaid
flowchart LR
  P1["Programme 1, done<br/>ML makes a price about 3x faster"] --> G0
  subgraph G["Track G: risk numbers"]
    G0["G0<br/>Where is the noise?"] --> G1["G1<br/>Best method<br/>without ML"] --> G2["G2<br/>Does ML add<br/>to it?"] --> G3["G3<br/>One network,<br/>full risk report"] --> G4["G4<br/>Sealed exam"]
  end
  subgraph M["Track M: realistic markets"]
    M0["M0<br/>Does today's network<br/>survive?"] --> M1["M1<br/>Retrain for<br/>richer markets"]
  end
  G2 -->|"yes or no"| M0
  G4 --> S["Greeks on the site"]
```

## The question

**Can a learned model produce a full set of risk numbers at least 2× faster than the best method
without ML, at the same honest error, on notes it has never seen?**

A full set, for a note on *n* stocks, is one delta and one vega per stock, plus the sensitivity to
correlation and to the interest rate. With 10 stocks that is 22 numbers. The obvious way, moving
each input up and down and pricing again, takes 44 extra pricings.

| Word | Meaning here |
| --- | --- |
| **Delta** | Change in price when one stock's price moves. The bump is 1% up and 1% down |
| **Vega** | Change in price when one stock's volatility moves. The bump is 1 point up and down |
| **Gamma** | How fast delta itself changes. The hardest one, and only a secondary goal |
| **Bump and reprice** | Price with the input moved up, then down, on the same random numbers, and divide the difference by the size of the move |

The bump sizes are part of the definition. Every method must estimate the same number, so none can
look better by quietly answering an easier question.

## Why this direction

| Direction | For it | Against it | Decision |
| --- | --- | --- | --- |
| **Risk numbers** | The largest use of computing on a real desk. Much noisier than prices. The bias proof carries over. The page has no Greeks today | Strong methods without ML exist for part of the problem | **First** |
| **Realistic markets** | The biggest gap between this work and a bank's. Every later result inherits the simple market | It mostly checks whether a result survives, and there should be a Greeks result to check too | **Second** |
| Better random points (Sobol), or mixing coarse and fine simulations | Cheap, and may multiply the gain | Improves every method, so it says little about ML | A tool inside G1 |
| Other products, longer notes | More useful product | Engineering more than research | Later |
| Future exposure of a whole portfolio | Very large cost at banks | Needs portfolios and credit data that we lack | Out of scope |
| A model that replaces the simulation | Fastest possible answer | Already tested: no error bar, and only as good as 500 to 1,000 paths | Closed |

## What we already know

### It cannot be biased

Let `M_θ` be the hedge's gain when the market is `θ`. For any rule that uses only the past, its average
is zero in *every* market, so also in the two bumped ones. Therefore

`E[(Y − M) at θ+h] − E[(Y − M) at θ−h] = Price(θ+h) − Price(θ−h)`.

The left side is what we simulate and the right side is what we want. As before, a bad network costs
time and never accuracy. The planning check agreed with this: hedged and plain Greeks matched within
their error bars.

### Jumps are the problem (planning check, entry 026)

Two example notes, one with 3 stocks and one with 10. These are variances only. They leave out the
network's running time, so the true gains are smaller.

| Noise removed by today's network | 3 stocks | 10 stocks |
| --- | ---: | ---: |
| Price | 36× | 17× |
| Delta | 4.5× | 3.8× |
| Vega | 3.3× | 2.8× |

Two signs point at jumps:

- **Smaller bumps are noisier.** Each time the bump shrank 4 times, the variance of delta grew about
  4 times. Smooth payoffs do not do that. Jumps do.
- **One barrier dominates.** With the daily knock-in switched off, the variance of delta fell
  8 times with 3 stocks and 13 times with 10.

A second route, which weights each path instead of moving it (the *likelihood ratio* method),
is also unbiased with the hedge. But for delta it left 30 times more noise than bumping with the hedge
with 3 stocks, and over 200 times more with 10. It stays as a comparison, not as the plan.

This is two notes, chosen by hand. It shapes the plan and proves nothing.

### What others have done

| Finding | Source | What it means here |
| --- | --- | --- |
| Making every path survive the autocall date, and weighting it by the chance of surviving, cut the variance of delta more than 500× on a 2-stock note, for under 50% more time | Alm et al. [1] | **The rival to beat,** and it has no ML in it |
| The same idea gives several first-order Greeks from one set of paths, for worst-of autocallables † | Yu [2] | A full report may not need 44 pricings, even without ML |
| A tensor method gives very accurate Greeks on 3 to 5 stocks. Simulation stays over 10× cheaper for deltas at 1% error, and loses at 0.1% ‡ | arXiv 2610.42119 [3] | Aim at 5 to 10 stocks. Do not claim to be best at extreme accuracy on few stocks |
| A network trained on slopes as well as values learns much better slopes, on a worst-of-4 autocallable among others † | Huge, Savine [4] | Supports training for Greeks directly |
| A payoff's known-average helper cuts the noise of the weighting method for delta about 10× † | arXiv 0808.2332 [5] | The combination of helper and Greek is known. The learned version is what is new here |

† Seen only as an abstract or a search extract. ‡ About a third of the paper was read. Both must be read in full
before the write-up cites them.

**The gap we can fill.** The tensor paper checks its protection barrier only at maturity, and the
sections of [1] that were read do not mention a knock-in. Our note checks it *every day*, and that is the
barrier that makes most of the noise. The searches also found no learned hedge used as a control for
Greeks. That is a gap in what was searched, not proof that none exists.

## Conjectures

Each can fail. C5 is the first programme's, unchanged. The others are new.

| | Conjecture | Refuted if | Expectation |
| --- | --- | --- | --- |
| **C5** | ML helps Greeks more than prices | Delta and vega speed-ups are not above the price's | **Refuted** for today's network, entry 027 |
| **C6** | Jumps are most of the noise left in a hedged Greek, and the knock-in is the largest | Jumps are under half of it, on average over the tuning notes | **Holds,** entry 027 |
| **C7** | Removing jumps and hedging help separately, so together they nearly multiply | The combined cut is under 70% of the two cuts multiplied | Unsure. **Holds** (entry 033) |
| **C8** | A network trained on the noise of Greeks beats one trained on the noise of prices | It is not at least 1.3× faster on Greeks | Holds. **Holds, narrowly** (entry 033) |
| **C9** | With jumps removed for both sides, ML is at least 2× faster on a full risk report | The lower end of the 95% interval is under 2 at 3, 5 and 10 stocks | Unsure. This is the real test |
| **C10** | Today's network keeps at least half of its price speed-up in a more realistic market, with no retraining | It keeps less than half | Holds for correlation, unsure for volatility. **Undecided** (entry 045): holds for correlation, just short with skew |

## Track G: risk numbers

### G0. Where is the noise?

- **Do:** build bump-and-reprice Greeks in the research engine, checked against exact values on one
  stock, where the grid gives the answer. Split the noise of each Greek into knock-in, autocall,
  coupon and smooth parts, on the tuning notes at 1, 3, 5 and 10 stocks.
- **Tests:** C5 and C6.
- **Continue if:** always. If C6 fails, G2 is redesigned around what the noise turns out to be.

### G1. The best method without ML

- **Do:** build the strongest rival first, so that ML is never compared with a weak one. Candidates:
  - bump and reprice with today's helpers and mirrored paths;
  - survival weighting at autocall and coupon dates [1, 2];
  - the same idea for the daily knock-in, applied only on paths near the barrier. With about 252 dates it could be
    expensive, and its cost is a main unknown;
  - a hedge fitted by regression, on top of the best of these;
  - Sobol points on top of the winner.
- **Also:** one simulation that returns all the Greeks, against one pair of pricings for each.
- **Continue if:** every method agrees with a long independent run. The fastest one becomes the
  rival, and is fixed before G2.
- **Result:** [done](stages/g1-best-without-ml.md). The rival turns every barrier into a probability, finds all slopes in one backward
  pass, and corrects for the size of the bump. It is 13 times faster than separate pricings, and 20 times with 10 stocks. A regression hedge added
  almost nothing with 10 stocks.

### G2. Does ML add anything?

**Result:** [passed](stages/g2-does-ml-add.md) with version d, 1.71 times (1.57 to 1.86) with 5 stocks. With 10 stocks it is 1.43 times, under the bar. C7 and C8 were tested later, in G3.

- **Do:** one network per note, as in the first programme, because it is the quickest honest test. Four
  versions, so that each idea is tested alone:

  | Version | Jumps removed | Trained on |
  | --- | --- | --- |
  | a | no | noise of the price (today's network) |
  | b | yes | noise of the price |
  | c | no | noise of the Greeks |
  | d | yes | noise of the Greeks |

- **Tests:** C7 and C8.
- **A known difficulty:** survival weighting changes how paths are drawn, so the proof above does not
  carry over by itself. The hedge's gain has to be worked out again on the weighted paths, and checked
  against the grid, before any training.
- **Continue if:** the best version is at least 1.5× faster than G1's rival with 5 or 10 stocks. The bar is below 2
  because G2 is a small test on tuning notes. **If not, track G stops** and the finding is "remove the jumps, and
  ML is not needed". That would be worth publishing on the site too, since G1's method would be the one to serve.

### G3. One network, full risk report

**Plan approved 2026-12-30:** [stages/g3-one-network.md](stages/g3-one-network.md). It changes three points below, and says why.

**So far:** C7 and C8 hold. A rule without ML now picks the paths that get the correction. It makes the rival 1.26 times faster, and G2's networks 2.20 and 1.72 times faster than that stronger rival, with 5 and 10 stocks. A trained chooser of paths did not beat that rule by enough. One network for every 5-stock note is 1.90 times faster than the stronger rival, which keeps 75% of the gain. 

**Result:** [not passed](stages/g3-one-network.md). The full network, for 2 to 10 stocks, reached its speed marks: 1.86 times with 5 stocks, which is 71% of G2's gain, and 1.40 times with 10. But two bias checks were just over their limits in the deciding run. No bias was found when they were followed up. On 12 new notes from the wide range it is 1.66, 1.23 and 0.83 times as fast as the rival with 3, 5 and 10 stocks. There the correlation Greek often decides, and the network does not hedge it.

- **Do:** train one generator for all notes, as in R4, on price and Greeks together. Measure the time
  to a full report: delta and vega for each stock, correlation and rate.
- **Continue if:** it keeps at least 70% of G2's gain on notes it has not seen, and its *price* is no
  more than 10% slower than today's network. Otherwise the two networks stay separate.

### G4. Sealed exam

**Not opened.** G3 did not reach 2.1 times on its new notes, so C9 is not supported and the 30 notes stay sealed.

30 new notes at 2, 3, 5 and 10 stocks, opened once. All must hold:

1. **Speed.** At least 2× faster than the fastest rival on a full report, setup time included. The
   lower end of the 95% interval must reach 2 at 3, 5 and 10 stocks. This tests C9.
2. **No bias.** Both the largest gap and the *average* gap to a long independent run are within chance.
   The average is new: the last exam passed while hiding a small, steady bias.
3. **Honest error bars.** They hold the truth in at least 92% of 400 runs, for each kind of Greek.
4. **Few losers.** At most 5% of cases are slower than the rival.
5. **Same answer in the site's code,** on the same random numbers.

If it passes, the page gets a risk table with the same ML switch.

## Track M: realistic markets

It starts after G2, whichever way G2 goes.

### M0. Does today's network survive?

**Steps 0 to 3 of the plan approved 2026-12-31:** [stages/m0-realistic-markets.md](stages/m0-realistic-markets.md). It changes four points below, and says why.

The network was trained in a simple market: constant volatility and one correlation for every pair. Its hedge
still cannot bias a price in a richer one, as long as each stock is a fair game and the expected
squares are worked out for that market. So it can be tested *without retraining*.

| Step | Market | Why |
| --- | --- | --- |
| 1 | A different correlation for each pair, from real history | Real pairs are far from equal: in the page's saved table, XOM and AMZN moved in *opposite* directions over the past year |
| 2 | Volatility that changes over the year | The one-stock page already has it |
| 3 | Volatility that rises when a stock falls (*skew*) | It changes the chance of a knock-in, which is where the note's risk is |
| 4 | Volatility that is itself random | De Col and Kuppinger [6] find that this matters for notes on several stocks † |

- **Measure:** how far each step moves the *price*, and how much of the speed-up is left. If a step
  hardly moves the price, it is recorded and dropped.
- **Tests:** C10, at steps 1 and 3.
- **A known difficulty:** at steps 3 and 4 the average of a squared move over several days has no simple formula. The
  squares would have to be taken day by day, which costs time.

### M1. Retrain for the richer market

**Plan approved 2027-01-01:** [stages/m1-retrain-for-skew.md](stages/m1-retrain-for-skew.md).

**Exam passed 2027-01-01:** at least 2.7 times faster than the fastest rival with skew, and 1.55 times faster than today's network. C11 holds and C12 is refuted. It is slower than today's without skew. A network that is told about the skew nearly closes that gap, but narrowly misses its bar (amendment 3). Another day's market is still to be checked.

Only for steps that moved the price and lost over half of the speed-up. The generator then reads
the correlations and the shape of volatility as well. It gets its own plan, pass rule and exam.

### M2. Random volatility

**Plan approved 2027-01-02:** [stages/m2-random-volatility.md](stages/m2-random-volatility.md). It replaces M0's step 4. It asks whether the skew rule planned for the site is close enough to a market
where volatility moves by itself (C14), and whether the new network keeps its speed there (C15).

**Finished 2027-01-02.** C14 holds: the planned page would cut the average price error from 3.4–4.9% of the amount invested to 0.6–1.5%. C15 is refuted: the network is 1.65 to 1.71 times faster than the fastest rival there, not 2 times, and still unbiased. How far the stocks' volatilities move together matters most, and single-stock options do not show it.

## How it is judged

The first programme's rules stand: plan and pass rule in git before each run, the best rival rather
than a convenient one, separate notes for training, choosing and the exam, and every failure logged.
Four additions come from its mistakes:

| Rule | The mistake behind it |
| --- | --- |
| Test the average gap as well as the largest | A small, steady bias passed the last exam |
| The rival gets at least as much training data as the network, and every idea the network gets | An early lead of 1.8× shrank to 1.2× when the rival was given both |
| Helpers are fitted on other paths than the ones they correct | That was the cause of the bias |
| Before a stage starts, state the smallest effect its number of notes can detect | The first programme missed its gate with an average above 2× and an interval too wide to settle it |

**Speed-up** is still (variance × time) of the rival over (variance × time) of the method, on one
thread. For a full report the variances are combined by the *worst* Greek of each kind, so a method
cannot hide one bad number behind twenty good ones.

## When we stop

- **After G1,** if a method without ML already makes a full 10-stock report as fast as a price.
- **After G2,** if ML adds less than 1.5×.
- **After G4,** pass or fail. A failed exam is written up and not repeated with more notes.

Every one of these ends with a result that can be explained and used.

## What it needs

- **Computer:** this desktop, no containers. G2 also trained on its graphics card. Up to 5 processes at low priority. Timed runs are
  alone on the machine.
- **Long runs:** G3's training is the only long one. The last network of this kind trained for about 8 hours. The last exam took about 2.
- **Records:** one page per stage in `stages/`, every run in [log.md](log.md), raw results in
  `results/`. The teaching and interview notes are updated at the end of each stage.

## Main risks

| Risk | Response |
| --- | --- |
| Removing jumps does all the work, and ML adds nothing | G1 and G2 are built to find this out early, before any long training |
| Smoothing a daily barrier costs more than it saves | Its time is measured in G1, first on its own |
| Weighted paths break the bias proof | Work it out on paper, then check it against the exact grid on one stock |
| 22 numbers give 22 chances to be fooled | Corrected for multiple tests, and judged by the worst Greek |
| Greeks are accurate but the market model is wrong | Track M, and a plain statement of the model on the page |

## Decisions made

- 2026-12-30: the direction, risk numbers first and then realistic markets, and the start of G0.
- 2026-12-30: the start of G1.
- 2026-12-30: the start of G2, trained on the graphics card. It passed the same day.
- 2026-12-30: the start of G3, with three changes to its plan. On 2026-12-31 it ended without a pass, and G4 stays closed by G3's rule.
- 2026-12-31: the start of M0, steps 0 to 3. Run A the same day: one correlation for each pair moves the price by up to 0.016 on average, and the network keeps its speed-up. C10 still needs run B, with skew.
- 2027-01-01: M0's runs B and C. Skew lowers the price by 0.03 to 0.07, and the network keeps 57% to 68% of its speed-up. C10 is undecided, by less than a point. The table of decisions sends skew to M1.
- 2027-01-01: the start of M1, all steps, with one more download of option quotes.
- 2027-01-01: M1's exam is passed. By its table, the new network is the one to propose for the site, with skew and pairs, if step 5 agrees.
- 2027-01-02: the start of M2, random volatility, run natively.
- 2027-01-02: M2 is finished. By its table, the site's design goes on with skew, pairs and the new network, and states the error that is left. The 2 times claim is for the skew market only.

## Sources

1. Alm, Harrach, Harrach, Keller. A Monte Carlo pricing algorithm for autocallables that allows for stable differentiation. J. Computational Finance 17, 2013. [PDF](https://www.math.uni-frankfurt.de/~harrach/publications/StableDiffs.pdf). Section 2 in part and the variance study read
2. Yu. Path-wise Monte Carlo simulation for Greeks of worst-of-all autocallables under multi-variate Black-Scholes model. Quantitative Finance 22(9), 2022. [Link](https://www.tandfonline.com/doi/full/10.1080/14697688.2022.2076607) †
3. Functional Tensor Trains for High-Order Greeks and Exposure Tails of Multi-Asset Structured Products. [arXiv 2610.42119](https://arxiv.org/abs/2610.42119) ‡
4. Huge, Savine. Differential Machine Learning. [arXiv 2005.02347](https://arxiv.org/abs/2005.02347) †
5. Reducing the Variance of Likelihood Ratio Greeks in Monte Carlo. [arXiv 0808.2332](https://arxiv.org/abs/0808.2332) †
6. De Col, Kuppinger. The Interplay between Stochastic Volatility and Correlations in Equity Autocallables. [SSRN 3228065](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3228065) †
