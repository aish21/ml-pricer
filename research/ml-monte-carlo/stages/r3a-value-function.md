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

## Part 2. The method

Not written yet.

## Sources

1. Belomestny, Häfner, Nagapetyan, Urusov, Variance reduction for discretised diffusions
   via regression. [arXiv 1510.03141](https://arxiv.org/abs/1510.03141) †

† Not yet read in full. It must be before the final write-up cites it.
