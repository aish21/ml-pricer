# ML inside Monte Carlo: research programme

Status: finished 2026-12-24, with the 2× gate not met. The best learned hedge
is 2.1× faster than the best classical one with 10 assets (95% interval 1.83 to 2.37), and the
rule needed the lower end to reach 2. It is 6.6× to 7.3× faster than the app's kind of engine.
The [last stage](stages/r3a-value-function.md) has the full result, and [log.md](log.md) has
every run.

**R4 was reopened on 2026-12-24 with a new question and its own pass rule:** can
[one network price notes it has never seen](stages/r4-one-network.md), with no fitting per note?
Yes. It keeps 82% to 91% of the speed-up of networks trained per note (022). In the
[sealed audit](stages/r4-one-network.md) on 30 new notes it was 3.0× to 3.2× faster than the fastest
alternative with 3, 5 and 10 stocks, and passed all five of its rules (023, 025). That audit times a note's first price, fitting included. Against a
classical hedge with unlimited fitting time the lead is 1.6× to 1.7×, so the result above stands.

**What comes next** is [programme 2](programme-2.md): risk numbers, then realistic markets. Its first stage,
[G0](stages/g0-greek-noise.md), found where the noise is. The second, [G1](stages/g1-best-without-ml.md), built the fastest risk report
without ML, 13 times faster than separate pricings. In the third, [G2](stages/g2-does-ml-add.md), a network made that report
1.71 times faster with 5 stocks and 1.43 times with 10. The fourth, [G3](stages/g3-one-network.md), trained one network for every note. It keeps 71% of that gain
on similar notes, but it is not faster on a wider range with 10 stocks, so the last exam stays closed.

**Then realistic markets.** [M0](stages/m0-realistic-markets.md) fitted a richer market to real option prices. The site's simple model
turned out to price 3% to 6% too high, because it leaves out skew: volatility that rises when a stock falls. Its network keeps
about 56% to 67% of its speed-up there. [M1](stages/m1-retrain-for-skew.md) retrained the network for that market, and it passed a new sealed exam: 2.7 to 3.3 times faster than the
fastest alternative, with no bias. Without skew it is slower than the site's network, so the two belong to different markets. A check on
another day's option prices is still to come. [M2](stages/m2-random-volatility.md) then let volatility move by itself. The planned model with skew
still removes most of the site's price error: 3.4% to 4.9% of the amount invested becomes 0.6% to 1.5%. The network stays unbiased, but it is only about 1.7 times faster than the
fastest alternative there, so the 2 times claim holds for the market with skew alone. Nothing from M0, M1 or M2 is on the site yet.

## The question

**Can a learned model make Monte Carlo pricing at least 2× cheaper at the same
honest error, and for which notes?**

Earlier work asked whether ML can *replace* Monte Carlo. Its best model was
worth only 500–1,000 paths, and it could not bound its own error. Here
Monte Carlo still produces the price and the error bar. ML only makes the
simulation more efficient.

## Why the current note is not enough

The app prices one asset under piecewise GBM. In one dimension a grid method
can price such a note almost exactly, with no simulation. Published work does
this for simpler autocallables [1]. A speed-up there is useful to measure, but
it does not show that ML is needed.

Grid cost grows exponentially with the number of assets. Monte Carlo's
convergence rate does not depend on it. So the programme uses two testbeds:

| Testbed | Role |
| --- | --- |
| **A. Today's single-asset Phoenix** | A grid gives the exact price and the ideal hedge, so every method can be checked against the truth |
| **B. A worst-of Phoenix on 2 to 10 correlated assets** | Where Monte Carlo is really needed, and where the claim has to hold |

Testbed B began as research only. Since 2026-12-30 the app serves it too, on its several-stocks page.

## What is known

Read from the papers' HTML text or from search extracts. Items marked † were seen
only in extracts and must be read in full before the final write-up cites them.

| Finding | Source | What it means here |
| --- | --- | --- |
| A learned gradient used as a hedge adds no bias. Variance fell 128–132× on a 2-asset option and 33–130× on a 100-asset one. One network can serve a range of volatilities and rates. Inference cost was not reported | Sabate Vidales, Šiška, Szpruch [2] | The method is sound, and training one network for many cases is not our idea. Its cost is open |
| The same authors built a hedge for an autocallable on **one** stock with random volatility, two call dates and no knock-in. Its gains had a correlation of 0.948 with the payoff, which would cut the variance about 10× by our arithmetic. No running time was reported | Sabate Vidales, Šiška, Szpruch [9] | The closest earlier work. Read 2027-01-02, after this programme's results |
| Hedging every step cut variance 5.5× but lost at equal CPU time (0.52×). At 25 dates a year it won, 1.69×, on one index. On a 4-index basket it won at every frequency tested | Mertz, Pironneau [3] | Hedge rarely. Expect more from baskets |
| Neural controls gave up to 7–43× less total time, training included, on European and call-on-max options in up to 3 dimensions | Hinds, Tretyakov [4] | No barriers or autocalls in the part read |
| A cheap ML predictor can be a control even with unknown mean, by sampling its mean separately. RMSE fell 30–55% at similar cost, training excluded. It is trained once, for a whole range of contracts | Li et al. [5] | A second route, and one that could reuse our surrogate |
| Networks with a closed-form integral can serve as controls † | Ech-Chafiq, Lelong, Reghai [6] | A third route |
| Conditioning on survival removes autocall noise and steadies Greeks † | Alm et al. [7]; Glasserman, Staum [8] | A strong classical baseline |

**Corrected 2027-01-02.** This page used to say that no learned control variate had been tested on an
autocallable. That was wrong: see [9], and [entry 051](log.md).

**What the searches have still not found:** such a control on a note with *several* stocks and a knock-in checked every day;
a generator that writes the weights of a very small network, so that the cost for each path stays low; learned *squares* on such a note;
and a comparison by running time with a fitted classical hedge. That is a gap in what was searched, not proof that none exists.

## What is proven and what is conjectured

**Proven: the network cannot bias the price.** Let `X` be the discounted
asset with dividends reinvested, a martingale under the pricing measure. Fix
dates `t_0 < … < t_n` and let `h_j` be any square-integrable function of the
path up to `t_j`. Let

`M = Σ_j h_j · (X_{t_{j+1}} − X_{t_j})`.

Then `E[M] = Σ_j E[ h_j · E[X_{t_{j+1}} − X_{t_j} | path to t_j] ] = 0`, because
each inner expectation is zero. So `Y − M` has the same mean as the payoff
`Y`, whatever `h` is. A bad network costs speed and nothing else. Two conditions
matter in code: `h_j` uses nothing after `t_j`, and `h` is fitted on paths that
are not used for the price.

**Conjectures.** Each has a prediction that can fail.

| | Conjecture | Refuted if |
| --- | --- | --- |
| **C1** | On testbed A, hedging on a few dates beats today's engine at equal time | The ideal hedge's speed-up is below 2× at every number of dates |
| **C2** | The gain over the best classical method grows with the number of assets | The speed-up at 5 and 10 assets is no larger than at 2 |
| **C3** | A learned value function beats a learned hedge when dates are few, because a hedge cannot remove the risk of jumping across a barrier between dates | It is not at least 1.3× faster than the hedge at equal time |
| **C4** | One network trained over many notes keeps most of the gain of a network trained per note | It keeps less than 70% |
| **C5** | The gain is larger for Greeks than for prices | Delta and Vega speed-ups are not above the price's |

C6 to C10 are in [programme 2](programme-2.md), C11 to C13 in [M1's plan](stages/m1-retrain-for-skew.md), and C14 and C15 in [M2's plan](stages/m2-random-volatility.md).

C3's reason was checked before building anything (entry 012). On 96 dates, jumps are about
16% of the variance R2's network leaves with 10 assets, and curvature is about half. The
test in C3 stands, but R3a aims at curvature first.

**Where they stand.** C1 and C2 survived their tests (entries 001, 010 and 018). C3's test
passed (018), but for a different reason than the one it gave. C4 survived its test (022). C5 is
refuted: the network speeds up Greeks about a quarter as much as prices (027).

"Confirmed" means supported by a pre-registered test on this set-up. Only the
result above is a proof.

## Avenues

In the order they will be tried:

1. **Learned hedge.** A small network gives `h_j`, evaluated on a few dates.
2. **Learned value function.** The control is
   `Σ_j (V(t_{j+1}, S) − E[V(t_{j+1}, S) | S_{t_j}])`, with `V` built from pieces
   whose conditional mean is known in closed form. With the exact `V` on the
   full state, nothing is left to simulate even with few dates, so its ceiling is
   higher than a hedge's.
3. **Surrogate as control.** Method [5], using a cheap price predictor.
4. **Randomised Sobol points with a learned control.** Earlier work here found
   Sobol needed 2–4× fewer paths than random draws at matched accuracy.
5. **Learned importance sampling.** Aimed at rare knock-in losses.
6. **Fewer time steps.** Skip the daily grid and correct for knock-ins between
   dates with their conditional probability. This is classical, and lowers the
   cost of every other avenue.

## How a method is judged

**Speed-up** = (variance × time) of the baseline ÷ (variance × time) of the
method. It is the ratio of times to reach the same error. Time is single-threaded,
covers the whole pricing call, and includes the network. Training time is
reported separately, with the number of prices needed to pay it back.

**Baselines.** A method must beat the best classical one, not plain Monte Carlo:

- today's engine (antithetic pairs and the terminal-price control);
- a hedge fitted by regression, with no network;
- survival conditioning at autocall dates;
- randomised Sobol.

**Rules**, carried over from the earlier studies:

1. The hypothesis, sample sizes, seeds and pass rule are committed before a run.
2. Every method's price is tested for bias against the grid on A, or against a
   long independent run on B, corrected for multiple tests.
3. Reported intervals must cover the truth: at least 92% of 400 runs.
4. Speed-ups carry a 95% bootstrap interval over notes. Gates use its lower end.
5. Training, selection and audit notes are separate. The audit is opened once,
   through the existing ledger.
6. Timed comparisons alternate the methods, because this desktop's speed drifts.
7. Failures are recorded like successes. No gate is loosened.

## Stages

Each ends in a decision, and none starts without the one before it.

| Stage | Work | Continue if |
| --- | --- | --- |
| **R0. Ceiling** ([done](stages/r0-ceiling.md)) | Grid price and ideal hedge for testbed A. Speed-up of the ideal hedge and the exact value function at 4 to 252 dates, on 3 notes | Always go to R1. C1 decides whether testbed A gets a network at all |
| **R1. Testbed B** ([done](stages/r1-baselines.md)) | A worst-of engine for 1 to 10 assets, checked against today's engine at 1 asset. All classical baselines | It matches, and the baselines are unbiased |
| **R2. Does it scale?** ([done](stages/r2-learned-hedge.md)) | Learned hedge, one network per note, at 1, 2, 3, 5 and 10 assets. Tests C2 | At least 2× over the best classical method for some case with 3 or more assets |
| **R3. Avenues** ([R3a done](stages/r3a-value-function.md)) | Avenues 2 to 6, each with its own one-page plan. Tests C3 | An avenue is kept if it adds at least 1.3× |
| **R4. One network, many notes** | Train across contracts, markets and correlations. Tests C4, then C5 | At least 70% of the per-note gain |
| **R5. Sealed audit** | The frozen method on unseen notes, once | Mean speed-up's lower bound is at least 2×, no bias, coverage holds, and at most 5% of notes run slower than the baseline |
| **R6. Decide** | Write-up, and a proposal to serve it or not | – |

If R2 fails, R3 still tries avenue 2, which has the higher ceiling. If that fails
too, the programme stops and the negative result is written up.

## Records

- **[log.md](log.md)**: one entry per run, added in order and never rewritten. Each
  has the question, the prediction, the command, the commit, the result, the
  decision, and the resources used. A correction is a new entry.
- **`results/`**: the raw JSON of every run, named by entry number.
- **`stages/`**: one page per stage, with the plan committed before the run and
  the findings added after it.
- Everything stays on the `research/ml-monte-carlo` branch, tagged at the end
  as the earlier research was. `master` gets the write-up and a line in
  `docs/research-log.md`, plus code only if R6 decides to serve it.

## Resources

- Default limits per run: 2 CPU threads, 2 GB of memory, 10 minutes. No GPU is
  assumed. Since R2, native training may run longer when that gives a better result.
- More threads or memory, and every container, needs the user's yes first, with its
  purpose, limits and longest run time.
- Training needs PyTorch (CPU), kept in a separate research environment. Trained
  networks run in plain NumPy.
- G2 trained on the graphics card, with PyTorch 2.14.1 for CUDA 12.6 in a third environment (approved 2026-12-30). Scoring does not need it.
- R3a's fits may use 5 processes and about 8 GB (approved 2026-12-24).
- Each run removes its own processes, containers and temporary files.

## Main risks

| Risk | Response |
| --- | --- |
| The network costs more than it saves | Time is in the metric from the first run. Few dates, small networks |
| Barriers make the residual rough | C3 tests this directly |
| Knock-in depends on the whole path | The running minimum is part of the network's input |
| Gains hold only on chosen notes | Notes are sampled from a fixed distribution, and the audit is sealed |
| A weak baseline flatters ML | The best classical method is the comparison, tuned with equal care |

## Sources

1. A simple and efficient numerical method for pricing discretely monitored early-exercise options. [arXiv 1905.13407](https://arxiv.org/abs/1905.13407) †
2. Unbiased deep solvers for linear parametric PDEs. [arXiv 1810.05094](https://arxiv.org/abs/1810.05094)
3. Monte Carlo pricing under fast mean-reverting stochastic volatility. [arXiv 2609.32765](https://arxiv.org/abs/2609.32765)
4. Neural variance reduction for stochastic differential equations. [arXiv 2209.12885](https://arxiv.org/abs/2209.12885)
5. Prediction-Enhanced Monte Carlo. [arXiv 2412.11257](https://arxiv.org/abs/2412.11257)
6. Automatic control variates for option pricing using neural networks. [HAL 02891798](https://hal.univ-grenoble-alpes.fr/hal-02891798v1/document) †
7. A Monte Carlo pricing algorithm for autocallables that allows for stable differentiation. [PDF](https://www.math.uni-frankfurt.de/~harrach/publications/StableDiffs.pdf) †
8. Conditioning on one-step survival for barrier option simulations. [PDF](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.32.7666&rep=rep1&type=pdf) †
9. Solving path dependent PDEs with LSTM networks and path signatures. [arXiv 2011.10630](https://arxiv.org/abs/2011.10630)
