# R3a: a learned value function

Part 1 written 2026-12-24, before any run of this stage. Part 2 is written after
Part 1's result and before any training.

## Why this stage

R2's network hedge reached 1.79× the best classical method with 10 assets, and needs
2×. Its running cost is nearly the same as the classical hedge's, so what is missing
is variance. The programme's next idea is a value function, because a hedge cannot
react between its dates. **That reason was never measured.** The leftover variance
could equally come from a hedge that was not learned well, and then a value function
would fix the wrong thing. So this stage measures first and builds second.

## Part 1. Where is the leftover variance?

### The split

Let `Y` be the discounted payoff, `V_j` its expected value given the path up to hedge
date `j`, and `R_j` the assets' returns over the next interval, each with mean zero. The
hedge holds `h_j`. Then

`Y − Σ h_j·R_j − V_0 = Σ_j (V_{j+1} − V_j − h_j·R_j)`.

Each term has mean zero given the past, so terms on different dates are uncorrelated and
their variances add. Within a date, let `h*_j = Cov(R_j)⁻¹ Cov(V_{j+1}, R_j)` be the best
holding. Its error is uncorrelated with `R_j`, so the variance splits again:

`leftover = Σ_j E[Var(V_{j+1} − h*_j·R_j)] + Σ_j E[(h_j − h*_j)' Cov(R_j) (h_j − h*_j)]`.

- The first sum is the **floor**: what a perfect hedge on these dates still leaves. More
  training cannot touch it. A value function can.
- The second is the **fitting error**. A better hedge could remove it.

This is an identity, not an approximation.

### How it is measured, with no training

- **Fitting error.** Many paths share one past up to date `j` and then separate. Their
  covariance between leftover and `R_j` estimates `Cov(R_j)(h*_j − h_j)`. Two
  independent halves are multiplied, so noise does not count as error. `Cov(R_j)`
  is known exactly.
- **Where the floor sits.** Two paths that share a past up to date `j` have a covariance
  equal to the variance settled by then. The rise across an interval is that
  interval's share. Intervals that end on an observation date are compared with the
  rest, because coupons and calls make the value jump there.

### Settings, fixed in advance

| | |
| --- | --- |
| Notes | R1's 3 tuning notes at 1, 3 and 10 assets. No new notes are used |
| Hedges | R2's final network and final long-fitted hedge, as saved. Both trade on the same 96 dates |
| Fitting error | Every date, 8 rounds of 32 pasts with 2 × 128 futures |
| Place of the floor | Both ends of every interval that ends on an observation, 131,072 pairs |
| Seeds | 505, with the note and method |
| Limits | 2 processes of 1 thread, 2 GB, no container. Not timed, so they may run together |

All of it describes single paths, before antithetic pairing and the final-price controls.
The share of variance those two remove is reported beside it.

### Checks that must pass first

1. With one asset, the floor equals the variance left by the exact grid's perfect hedge
   on the same dates, within 5%.
2. The network and the long hedge trade on the same dates, so they must show the same
   floor, within their error.

### Decision rule

The programme keeps an idea if it adds at least 1.3×. At no extra cost, that means removing
23% of the leftover variance. A real method costs something and is imperfect, so the
bar is **35%**, averaged over the 3 notes, at 10 assets:

- if intervals ending on an observation hold at least 35% as floor, build a control for
  those few dates only;
- otherwise, if the whole floor is at least 35%, build a value function on every date;
- otherwise the hedge itself is the problem. A value function is not built, and Part 2
  plans a better hedge instead.

### Predictions

- The floor is over half of the network's leftover at every basket size, and its share
  falls as assets are added.
- Intervals ending on an observation are 4% to 13% of the dates and hold over half of the
  floor.
- The long hedge has at least twice the network's fitting error at 10 assets. That would
  explain why the network's lead grows.

### Amendment: measure pairs, not single paths

Added 2026-12-24, after the first run was stopped (entry 011) and before any result was
used. That run had finished 2 of 18 cases, both with one asset.

**What was wrong.** The plan measured single paths. The network is trained and scored on
antithetic pairs, and it uses that freedom: it takes large positions whose gains cancel
between a path and its mirror image. With 10 assets the leftovers of the two halves have
a correlation of about −0.97. On single paths the network leaves 8 to 22 times more
variance than the pair suggests, so the split above says nothing about its speed.

**The new split.** Everything is now measured on the pair's average, after the final-price
controls. Over one interval the pair is driven by one set of normal draws `Z`. Given the
past, any function of the path splits into uncorrelated parts:

| Part | Instruments | What could remove it |
| --- | --- | --- |
| **Linear** | `Z_i` | A better hedge |
| **Curved** | `Z_i Z_k` and `(Z_i² − 1)/√2` | A second-order control, whose mean is also known exactly |
| **Jumps** | The rest, in intervals ending on an observation | A control built from the barriers on those dates |
| **Other** | The rest, elsewhere | A full value function |

This is the Hermite expansion that regression-based controls for diffusions are built
on [1]. `Z` is the interval's total move, so what happens inside the interval falls in
the last two parts.

The estimators are the same: groups that share a past, two independent halves, and
pairs of runs that separate at each end of an interval.

**Settings that change.** 4 rounds of 8 pasts with 2 × 256 futures on every date. 65,536
independent pairs of runs per interval end. If the decision is within 2 standard errors of its
bar, the run is repeated with more rounds.

**Checks that change.** With one asset, the exact grid's perfect hedge must show a linear
part below 3% of its leftover. On a note that cannot be called, adding an equal holding
everywhere must not change the linear part, because it cancels in the pair. (Once one
half is called it no longer cancels, so this check needs such a note.) The two hedges no longer
have to share a floor, so that check is dropped.

**Decision rule that changes.** The bar stays at 35%, at 10 assets, for the network. Parts
are taken largest first until they reach it, and Part 2 builds controls for those parts.
If the linear part comes first, the hedge is improved before anything is added.

**Predictions that change.** For the network at 10 assets: curved is the largest part,
jumps come second, and linear is under a quarter. The long hedge has at least twice the
network's linear variance.

### Second measurement: can a cheap form reach the curved part?

Added 2026-12-24, before it was run. The first measurement was still running, and its
finished cases had the curved part largest at 10 assets.

With 10 assets there are 55 curved terms per date, too many to pay for. R2's network
already sums the assets into 3 baskets: those very close, fairly close and loosely close
to the worst one. Let `m_1, m_2, m_3` be the baskets' moves over an interval.

- **Squares:** the 3 terms `m_k² − E[m_k²]`.
- **Products:** all 6 terms `m_k m_l − E[m_k m_l]`.

**Measured:** the share of the network's curved variance that each form could remove with
the best coefficients, at 3 and 10 assets. The baskets use R2's trained asset weights, so a
form trained for this job could do better. Each half of a pair has its own baskets.
Settings as above, with 1 fresh stream (seed 506).

**Rule:** at 10 assets, use the squares if they hold at least 80% of what the products
hold. If the better form holds under 50% of the curved part, look for another form
before writing Part 2.

**Prediction:** at 10 assets the products hold over 70%, and the squares pass the 80% rule.

## Findings: where the variance is

Entries 012 and 013, on the 3 tuning notes. No network was trained.

Average share of the variance left in the pair's mean, with standard errors in brackets:

| Assets | Hedge | Linear | Curved | Jumps | Other |
| --- | --- | --- | --- | --- | --- |
| 1 | Network | 7% | 47% (3) | 26% | 20% |
| 3 | Network | 20% | 50% (4) | 19% | 10% |
| 10 | Network | 20% (2) | **49%** (5) | 16% (3) | 16% (4) |
| 10 | Long hedge | 52% (2) | 35% (3) | 5% (2) | 7% (4) |

- **Decision:** curved is the largest part and passes the 35% bar alone, by 2.9 standard
  errors. Part 2 builds a control for it. On each note at 10 assets it is 47% to 50%.
- **The two hedges fail differently.** With 10 assets, half of what the long hedge leaves
  is linear: it holds the wrong amounts. The network's holdings are mostly right.
- **Jumps are not the main problem at 96 dates.** They were the reason given for
  conjecture C3, so that reason is mostly wrong here.

Share of the network's curved variance that each cheap form could remove at 10 assets:

| Note | 3 squares | 6 products |
| --- | --- | --- |
| 0 | 87% | 92% |
| 1 | 93% | 100% |
| 2 | 82% | 98% |

- **Decision:** the squares hold 84% to 94% of what the products hold, so they are used.
- **What it is worth:** removing that share, with all else unchanged, leaves 57% to 59% of
  the variance. That is a cut of 1.7×, if training finds the best coefficients.

**Predictions.** Curved was largest, linear stayed under a quarter, the long hedge had 3
to 10 times the network's linear variance, and the products held over 70%. One was
wrong: jumps are not second at 10 assets. Linear is level with them or ahead.

## Part 2. The method

Status: approved 2026-12-24. The changes made while building it are under
[Before tuning](#before-tuning).

### The control

Over the interval from `t_j` to `t_{j+1}`, let `u_i` be asset `i`'s log move minus its
known drift. Basket `k` has weights `w_ki`, set at `t_j` from the asset's trained weight
and its distance to the worst asset, as in R2. Its move is `m_k = Σ_i w_ki u_i`. The
control is

`M = Σ_j Σ_k [ c_k m_k + g_k (m_k² − v_k) ]`, with `v_k = E[m_k² | path to t_j]`.

The network gives `c_k` and `g_k` from the state at `t_j`: 6 numbers instead of 3. `c`
is the hedge, as before. `g` is new, and removes curvature. In option terms, `c` is a
delta and `g` a gamma.

**No bias.** Given the path to `t_j`, the `u_i` are normal with mean zero and covariance
`C_il = σ_i σ_l ρ_il (t_{j+1} − t_j)`. The weights and the network's outputs are fixed at
`t_j`. So `E[m_k | path] = 0`, and `v_k = Σ_i Σ_l w_ki C_il w_kl` exactly. Every term has mean
zero, so `E[Y − M] = E[Y]` for any network. This is the proof in the README with
one more family of mean-zero terms.

With one correlation `ρ` for all pairs, as on testbed B, and `s_i = w_ki σ_i`:
`v_k = (t_{j+1} − t_j) (ρ (Σ s_i)² + (1 − ρ) Σ s_i²)`, which costs two sums. A general
correlation matrix costs one matrix product per basket.

**How it relates to a value function.** The change of a value function over an interval has
a linear part, a curved part and the rest. This control keeps the first two, which is a
second-order version of avenue 2. With every order, the expansion would be a perfect
control ([1], Theorem 2.1).

**What is known.** Paper [1] fits such terms by polynomial regression, for smooth payoffs
of the final state in up to 5 dimensions. The searches for this plan found delta-only
controls on baskets and learned first-order controls. They found no learned second-order
control on a barrier or autocallable note. Only extracts were seen, apart from [1], so
this is not a claim of novelty.

### Running cost

An untrained prototype was timed, as in R0 (entry 014). Time relative to the terminal
control, on 2 tuning notes:

| Assets | Long hedge | R2's network | With squares |
| --- | --- | --- | --- |
| 3 | 1.85×, 1.86× | 1.93×, 1.96× | 1.95×, 1.98× |
| 10 | 1.90×, 1.97× | 2.15×, 2.14× | 1.93×, 1.93× |

The squares add no time, because log moves avoid one exponential per asset and date.
That saving is open to every hedge, so the rivals get it too. The prototype's control had mean
zero within 1 standard error on 786,432 pairs in all 4 cases.

### What is compared

| Name | What it is | Why |
| --- | --- | --- |
| `net-8-96-longer` | R2's network | What C3 is measured against |
| `net-log` | The same on log moves, retrained | Separates the time saving from the squares |
| `net-square` | `c` and `g`, 96 dates | The method |
| `net-square-48` | The same on 48 dates | With curvature handled, fewer dates may do |
| `long-log` | R2's long hedge on log moves | The best classical method, made faster |
| `long-square` | `long-log` with squares of its 4 distance groups, fitted by regression | **The best classical method gets the same idea** |

Without the last row, a win could come from the squares rather than from learning.
All networks have 8-8 units, 3,600 steps, and R2's data and learning rates.

### Steps

1. **Build and check.** Tests: the control's mean is zero for random weights; `v_k`
   matches a direct simulation; with `g = 0` the gain is that of a log-move hedge; NumPy
   and PyTorch agree.
2. **Tune** on the 3 tuning notes at 3 and 10 assets: 18 network fits and 12 classical.
   Pick the network and the classical method with the best overall speed-up.
3. **Stop early** if the chosen network is below 1.15× R2's at 10 assets. Tuning flatters
   the winner, so a confirmation would then be a waste.
4. **Find out where the rest is.** Run the split again on the chosen network. This decides
   nothing. It tests the explanation: the curved part should have shrunk.
5. **Confirm once** on 6 new notes (seed 606) at 3, 5 and 10 assets, 24 rounds, methods
   alternating, 8,192-path blocks. References use 8 million paths each, because entry
   010 showed that smaller ones mislead.

### Pass rules

Both use the lower end of a 95% bootstrap interval over the 6 notes.

- **C3** survives if the chosen network is at least 1.3× R2's network at 10 assets.
- **The programme's gate** passes if it is at least 2× the best classical method, squares
  included, at 3, 5 or 10 assets.
- **Bias:** every method within the Bonferroni limit of its reference.

| C3 | Gate | Then |
| --- | --- | --- |
| Pass | Pass | R4: one network for many notes |
| Pass | Fail | The control is kept. The programme's rule says stop and write up |
| Fail | Pass | Report both, and go to R4 with whichever network is faster |
| Fail | Fail | Stop, and write up the negative result |

### Predictions

- At 10 assets `net-square` is 1.5× R2's network (range 1.3 to 1.7). Training is expected to
  find about three quarters of the 42% that the squares can remove. The interval's lower
  end is close to 1.3, so C3 could go either way.
- `long-square` gains under 1.25× on `long-log` at 10 assets, because half of its leftover
  is linear.
- The gate passes at 10 assets and fails at 3.
- `net-log` is under 1.1× R2's network.
- In step 4 the curved share falls below 30%.

**What would change my mind.** If `long-square` gains as much as the network does,
the squares are a good classical idea and ML gets no credit for them.

### Cost

Native runs, 2 processes of 1 thread, at most 2 GB in all, no container. From R2's fit
times: tuning about 2.5 hours and confirmation about 4 hours, in the background. The timed scoring runs
alone, for about 15 minutes.

### Before tuning

Written after the build and before any tuning fit. The pass rules and predictions above are
unchanged.

- **How the rival's squares are fitted.** The first recipe made the long hedge worse. On a
  development note used for no result (seed 7, 4 assets, 1 million paths) it left
  2.01 against 2.45 without squares (×1e-3), and on a quarter of the paths 3.09
  against 2.60. The first fit uses few paths, so its squares were mostly noise, which the second
  fit carried between dates. They now start at zero, and the second fit finds them. That
  leaves 1.74. Fitting on mirrored pairs gave 1.72, so it was not worth adding.
- **What that suggests.** Squares cut the rival's variance by 1.4× on that note, more than the
  prediction for `long-square` allows at 10 assets. The prediction stays as written.
- **How the rival is run.** A direct version took 4.4× the terminal control's time at 3
  assets and 2.5× at 10. Shared group sums and one table lookup bring it to 2.2× and 1.95×, against
  2.0× and 1.9× for the network with squares.
- **Both classical hedges are confirmed,** not only the better one in tuning. At each size the
  network must beat whichever of `long-log` and `long-square` is faster there. This can only
  make the gate harder.
- **Resources.** The user allowed more, to save time: 5 processes of 1 thread, about 8 GB in
  all, below normal priority. Timed runs still run alone.

### After tuning

Written after entry 015 and before any confirmation result. Pass rules and predictions are
unchanged.

**The network is `net-square`.** It was the fastest at both sizes.

**The rival may be short of data.** The network trains on 14.7 million paths. The long
hedges are fitted on 4.2 million, the size R2 chose, and `long-square` has twice as many numbers to
fit. At 3 assets the squares made it slower. If that is noise from too few paths, the gate
would reward the network for having more data.

- **Check:** fit both long hedges again on half the paths, on the same notes. The variance
  that noise adds falls in proportion to the paths, so the rise from halving them estimates
  what noise adds now. Four times the paths would remove three quarters of it.
- **Rule:** if that would cut either hedge's variance by 5% or more at 3 or 10 assets
  (geometric mean of the notes), both are confirmed on 16.8 million paths, more than the network
  gets. Otherwise they stay as they are. This can only make the gate harder.
- **Prediction:** `long-square` crosses 5% at both sizes, and `long-log` at neither.

### Limits

- One network per note. R2's 10-asset fit took 23 minutes, and only R4 can remove that.
- The formula for `v_k` needs normal log moves between dates. That holds for GBM and for
  volatility that depends on time. Local or stochastic volatility would need smaller steps
  or another way to get the mean.

## Findings: does it work?

Entries 015 to 018. The confirmation used 6 notes that no fit or choice had seen.

Speed-up over the terminal control:

| Assets | R2's network | long-log | long-square | **net-square** |
| --- | --- | --- | --- | --- |
| 3 | 3.82× | 3.49× | 3.75× | **6.65×** |
| 5 | 3.99× | 3.31× | 3.56× | **7.22×** |
| 10 | 4.21× | 3.16× | 3.50× | **7.33×** |

The ratios the rules are about, with 95% intervals over notes:

| Assets | net-square ÷ R2's network | net-square ÷ best classical | Notes at 2× or more |
| --- | --- | --- | --- |
| 3 | 1.74 (1.57–1.94) | 1.77 (1.70–1.85) | 0 of 6 |
| 5 | 1.81 (1.68–1.96) | 2.03 (1.88–2.20) | 4 of 6 |
| 10 | 1.74 (1.57–1.94) | 2.10 (1.83–2.37) | 4 of 6 |

- **C3's test passes.** The lower end at 10 assets is 1.57, and it needed 1.3. The reason C3
  gave, jumps across barriers, was wrong. The gain comes from curvature.
- **The gate fails.** With 5 and 10 assets the average is just above 2×, but the lower ends are 1.88
  and 1.83. These notes do not show that the true average is above 2×, or that it is below.
- **No bias found.** The largest of 90 distances is 2.80 standard errors, and the limit is 3.45.
- **The squares did what they were built for** (entry 017). They removed 69% of the
  curved variance at 10 assets. No part is over 30% of what is left.

**The rival decided the gate.** Three changes made the classical hedge stronger: log
moves, squares, and as much data as the network has. Against `long-log`, with the same
data but no squares, the lower ends are 2.01 at 5 assets and 2.00 at 10, and the gate
would have passed.

**R2's lead was partly a weak rival.** Entry 010 gave R2's network 1.79× the best classical
hedge at 10 assets. Against this rival it has 1.20× (1.05–1.40), and at 3 assets none:
1.02× (0.93–1.13). The gain still grows with assets for both networks, as C2 says.

**Training time.** Each fit is for one note. The fits ran 5 at a time, so these times are longer
than they would be alone. Medians over notes, at a 95% half-width of ±0.001:

| Assets | Network fit | Long hedges' fit | Time per price: terminal, long-square, net-square | Prices to repay the network, against the terminal control |
| --- | --- | --- | --- | --- |
| 3 | 584 s | 987 s | 248 ms, 63 ms, 36 ms | 2,741 |
| 5 | 824 s | 1,496 s | 524 ms, 146 ms, 68 ms | 1,819 |
| 10 | 2,095 s | 2,993 s | 1192 ms, 360 ms, 174 ms | 1,973 |

With this much data the long hedges take longer to fit than the network. So against them the
network has nothing to repay. Against today's engine, one network per note only pays for
a note that is priced thousands of times.

**Predictions.**

| Prediction | Result |
| --- | --- |
| `net-square` 1.5× R2's network at 10 assets (1.3 to 1.7) | 1.74×. Just above the range |
| `long-square` under 1.25× `long-log` at 10 assets | 1.11×. Right |
| The gate passes at 10 assets and fails at 3 | Fails at both. Half right |
| `net-log` under 1.1× R2's network | 1.28× at 10 assets in tuning. Wrong |
| The curved share falls below 30% | 26%. Right |
| More paths matter for `long-square` at both sizes and for `long-log` at neither | Wrong for `long-log` at 3 assets |

## Decision

By the table above, C3 passes and the gate fails: the control is kept, and the programme
stops here and is written up. R4 does not start. A new run on more notes could narrow the interval at 5 or
10 assets, but choosing that after seeing this result would be loosening the gate.

## Sources

1. Belomestny, Häfner, Nagapetyan, Urusov, Variance reduction for discretised diffusions
   via regression. [arXiv 1510.03141](https://arxiv.org/abs/1510.03141). Sections 1, 2 and
   7 read. The proofs and the complexity analysis were not.
