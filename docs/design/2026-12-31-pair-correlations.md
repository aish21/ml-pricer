# Each pair's own correlation on the several-stocks page

Written 2026-12-31. Status: **not built. The gate below was not passed** (2027-01-01, entry 045): alone, this change moves the price further from the richest market. It will be planned together with skew.
Nothing on the site has changed.

## Why

The page replaces the correlations of all pairs by their average. [Stage M0](https://github.com/aish21/ml-pricer/blob/research/ml-monte-carlo/research/ml-monte-carlo/stages/m0-realistic-markets.md)
measured what that costs on 24 notes, with real correlations (entry 044):

| | 3 stocks | 5 stocks | 10 stocks |
| --- | ---: | ---: | ---: |
| Average size of the price change | 0.0026 | 0.0087 | 0.0160 |
| Notes the page prices too low, of 24 | 16 | 19 | 24 |

The page's tightest error bar is ±0.0005, so it is precise about the wrong number. Its own examples show it, with the saved
market and the default note (a quick look with 393,216 paths for each price, standard error of the change under 0.0001):

| Example basket | Average | Lowest and highest pair | Price today | With each pair's own | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 technology stocks | 0.37 | 0.22, 0.47 | 0.8867 | 0.8871 | +0.0003 |
| 5 stocks from 5 sectors | 0.13 | −0.07, 0.41 | 0.9530 | 0.9541 | +0.0011 |
| 10 large companies | 0.11 | −0.29, 0.63 | 0.7305 | 0.7476 | **+0.0172** |

The network on the site needs no retraining. It kept 98% to 101% of its speed-up.

## Goals

1. By default the price uses each pair's own correlation, with ML and without.
2. The visitor can still use one number for every pair, and see what difference it makes.
3. A price with one number stays what it is today.

## Non-goals

- Skew, or volatility that changes over the year. They depend on the rest of M0.
- Typing in each pair. Ten stocks have 45, and most sets of 45 numbers cannot all be true at once.
- Retraining, the one-stock page, or Greeks.

**It fails even if it works** when the page claims a more realistic price while a missing effect pushes it further from the truth. The gate is there for that.

## The gate: does this alone bring the price closer?

Skew is expected to *lower* most prices, and this change raises them. Each could hide the other today. So fixing one alone might make the
price worse. "All" in M0 has pairs, changing volatility and skew together, and is the closest to a real market we have.

**One more run, called run C.** After tonight's quotes, price the Pairs market with the same volatilities, notes and random numbers as M0's run B. It has prices only and takes about 15 minutes on 6
low-priority processes, inside M0's approved limits. It is written into M0 as an amendment before run B starts, and does not enter C10.

For each note and size, compare two distances to the price in "All": from today's page (Simple), and from this change (Pairs).

| Result | What happens |
| --- | --- |
| Pairs is closer: averaged over the three sizes, the 95% interval of the gain is above 0, and it is not further on average at any size | Build this |
| Anything else | Do not release it alone. Write one plan for pairs and skew together |
| A bias check fails in run B or C | Wait for the repeat |

**My guess:** closer with 10 stocks, and too close to call with 3.

## Approaches considered

| | For | Against |
| --- | --- | --- |
| **1. Each pair's own by default, or one number (chosen)** | Right by default. One click shows the old price, which is the point worth showing | One more control |
| 2. Each pair's own only | Simplest page | Loses "what if they all moved together?" |
| 3. A table with every pair editable | Full control | 45 boxes, and an edit can make the set impossible |

## What the visitor sees

```
 Correlation     [ Each pair's own  ▾ ]
 45 pairs, from −0.29 to 0.63. Average 0.11.

 Correlation     [ One number for every pair ▾ ]
                 [ 0.11 ]
```

The second choice is today's box, filled with the average, and it keeps its limits of 0 to 0.9. The note underneath becomes: "Correlations are from the past year of daily returns. They
are not a forecast."

## Design

**Note.** `WorstOfNote.correlation` becomes the full matrix, for every caller. One number becomes a matrix of equal pairs where it enters.

**Hedge.** Two places change:

- The network is told the average, kept within 0 to 0.9, as in M0. This affects speed only.
- A squared move's expected value uses the true matrix: with holdings times deviations `w` and `root'root` the matrix, it is the sum of squares of `root w`. **This is what keeps the price
  unbiased.** Using the average here would be a bias, and a test must catch it.

**Price request.** `correlation` takes a number, as today, or a matrix. A page left open during the deploy keeps working. A matrix must

- have one row and column for each stock, in the order of `stocks`,
- be symmetric to 1e-9, with 1 on the diagonal and everything from −1 to 1,
- have no eigenvalue below 0.001. Otherwise the numbers contradict each other, or two stocks are the same one. The message says "these correlations cannot all hold at once".

**Market response.** It gains `correlations`, the matrix. `correlation`, the average, stays.

**Engine version.** It stays `worst-of-mc-v1`, because old requests must give the same prices.

## Constraints

- Black, ruff, the lockfile check and the generated API types are checked in CI.
- No new dependency, and no research code imported by the app.
- CI's speed gate stays at 2×.
- Work happens on a new branch from `master`, in a separate worktree, so the research files stay in place.

## Work plan

Each task starts with its failing test and ends with a commit.

### Task 1. The engine takes a matrix

Files: `src/final/worst_of/note.py`, `network.py`, `unittests/test_worst_of.py`, `unittests/golden/worst-of-pairs-v1.json`, `benchmarks/worst_of.py`

**Produces:** `equal_pairs(n_stocks: int, correlation: float) -> np.ndarray` in `note.py`, `WorstOfNote.correlation: np.ndarray`, `Hedge.correlation_root: np.ndarray` in place of `Hedge.correlation`.

- [ ] Freeze three cases from the research code (`markets.py`, 8,192 paths): 2 stocks with a negative pair, 5 and 10 stocks from the saved table. Same format as `worst-of-network-v1.json`.
- [ ] Test: the app matches them, with the tolerances of the existing golden test.
- [ ] Test: the existing golden file still passes unchanged, through `equal_pairs`. This is goal 3.
- [ ] Test: with 10 real stocks, ML and plain prices are within 3 standard errors, and ML has the smaller error on a quarter of the paths.
- [ ] Test: for fixed holdings, the average squared basket move over 1 million draws is within 4 standard errors of the expected value used. Check once by hand that it fails with the average in place of the matrix.
- [ ] Move the benchmark to the 5-sector basket. `python benchmarks/worst_of.py --check 2` passes.

### Task 2. The API

Files: `app/api/worst_of.py`, `app/api/responses.py`, `app/services/worst_of_service.py`, `unittests/test_worst_of_api.py`, then `npm run gen:api`

**Consumes:** `equal_pairs`. **Produces:** `correlation: number | number[][]` in the request, `correlations: number[][]` in the market.

- [ ] Test: one number and the matrix of equal pairs give the same price for the same seed.
- [ ] Test: each of these is refused with 422 and a message that names the problem: wrong size, not symmetric, diagonal not 1, a value of 1.2, three stocks all at −0.9, two stocks at exactly 1.
- [ ] Test: the market returns every pair in the order asked for, and its average is still `correlation`.
- [ ] Test: a market's matrix can be sent back unchanged and is priced.

### Task 3. The page

Files: `web/src/domain/basket.ts`, `web/src/components/BasketForm/BasketForm.tsx`, their tests, `web/src/pages/WorstOfPage.test.tsx`, `web/e2e/pricer.spec.ts`

**Produces:** in `BasketValues`, `pairs: number[][]` and `samePairs: boolean` (false at the start).

- [ ] Test: the default request sends the saved pairs of exactly the chosen stocks, in order.
- [ ] Test: choosing one number shows the box with the average and sends a number. Going back sends the pairs.
- [ ] Test: an invalid number in the box does not block the price while each pair's own is in use.
- [ ] Test: adding or removing a stock, and live data, replace the pairs. Changing a live basket goes back to saved ones, as now.
- [ ] Test: the line under the choice gives the count, lowest, highest and average, and "1 pair" for two stocks.
- [ ] Browser test: the page passes the accessibility check with either choice, and at phone width.

### Task 4. Words, then release

Files: `docs/web-app.md`, `docs/ml-inside-monte-carlo.md`, `README.md`, the test answers in `web/src/test/worstOf.ts`

- [ ] Replace "one correlation for every pair" in the limits, and add what M0 found. Say plainly what is still missing: skew, and correlation that rises in a crash.
- [ ] Full checks: Python tests, both speed gates, web lint, types, tests, build and browser tests.
- [ ] A fresh review of the whole branch, then a pull request. **Merging deploys the site, so it needs its own yes.**
- [ ] After the deploy, price the three examples with ML on and off. They agree within their combined error, and the times are recorded beside the old ones.

## Review focus

- A stock removed from the middle: rows and columns must both follow.
- Live data that arrives after the basket changed is ignored, as now.
- The largest example at ±0.0005 took 1.54 s of the 2 s limit on the server. In M0 a 10-stock note took 5% longer to reach a fixed error on average, and 23% longer at worst. So
  this example should take about 1.6 s, and 1.9 s in the worst case. If it runs out of time, the page already says that the target was missed.
- Pairs far outside M0's −0.29 to 0.63 are priced without bias, but their speed-up is not proven. The page must not claim one.

## Risks

| Risk | Response |
| --- | --- |
| Skew cancels this change | The gate |
| The expected square is wrong for unequal pairs, which would bias the price | Frozen research cases, the direct test, and ML against plain |
| Page and API deploy minutes apart | Old page with new API works. A new page with the old API gets an error for those minutes. Accepted |
| A visitor sees prices jump by up to 0.02 | The write-up says why, and one click gives the old price |
