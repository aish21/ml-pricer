# Worst-of note page design

Status: approved 2026-12-24. The network passed the sealed audit in
[the research plan](https://github.com/aish21/ml-pricer/blob/research/ml-monte-carlo/research/ml-monte-carlo/stages/r4-one-network.md) on 2026-12-25, so building
can start.

Built 2026-12-30 as one pull request with the page visible, as the owner asked. The audit's last
rule passes as a test in `unittests/test_worst_of.py`.

## Why

The research found that a network can make Monte Carlo several times faster on notes
linked to several stocks, without biasing the price. The site prices a note on one stock, where that
gain is small and the price already takes about 25 ms. So the ML-assisted price needs a page for
the note it is good at.

The page could also do something the plain engine cannot. In a planning measurement on this
desktop, 10 stocks at ±0.0005 took the plain engine about 3.1 s, past the API's longest
deadline of 2 s. R3a's per-note networks took about 0.4 s, before counting their training.

## Goals

1. A visitor prices a one-year note on the worst of 2 to 10 stocks, using ML by default.
2. Every price shows its error bar and how much simulation the network saved.
3. One switch turns ML off and prices the same note the plain way, so the claim can be checked.
4. The same accuracy and deadline promises as the one-stock page.

## Non-goals

- Changing the one-stock page, its engine or its API.
- Notes already in progress, maturities other than one year, or Greeks for this note.
- A different correlation for each pair of stocks, or volatility that changes over time.
- PyTorch in production.

## Anti-goals

- A price that depends on the network being right. ML may only change the speed.
- A saving measured on one note and shown for another.
- A speed claim at settings where the visitor would see no difference.

## Approaches considered

1. **A second page beside the first (proposed).** The one-stock pricer stays as it is. The cost
   is a second product, which reverses the earlier choice to keep only one.
2. **One form that takes one or more stocks.** Neater to look at, but the one-stock engine
   handles volatility that changes over time and notes in progress, and this one does not. The
   form would have to switch options on and off with no obvious reason.
3. **A research demo with fixed notes.** Least work, and the fallback if the audit fails. It
   does not let visitors price their own note.

## What the visitor sees

```
 Pricer   Worst-of   How it works
┌──────────────────────────┬──────────────────────────────────────┐
│ Basket  [3 tech stocks ▾]│  Price              0.9712           │
│  MSFT   vol 24%  div 0.7%│  95% error          ± 0.00049        │
│  AMZN   vol 31%  div 0.0%│                                      │
│  META   vol 34%  div 0.3%│  ML-assisted        [on | off]       │
│  + add a stock           │  Paths used            61,440        │
│ Correlation     0.55     │  Plain engine needs  ~420,000        │
│                          │  Time                  70 ms         │
│ Autocall 100%  Coupon 2% │                                      │
│ Coupon barrier 70%       │  Why ML cannot bias this price  →    │
│ Knock-in 60%  Quarterly  │                                      │
│ Accuracy ±0.0005         │                                      │
└──────────────────────────┴──────────────────────────────────────┘
```

The numbers are made up.

- **Paths the plain engine needs** comes from the visitor's own run. The same paths give both
  estimates, so their variances can be compared at almost no extra cost.
- **Time** is measured. The time saved is shown only once the visitor has run both ways.
- **Presets** are three saved baskets of 3, 5 and 10 stocks, so the page works when market data
  is down.

## Market inputs

- **Volatility and dividend** for each stock come from the market-data service the site already
  uses, flattened to one number for the year. The visitor can edit them.
- **Correlation** is one number for all pairs. The default is the average over the past year of
  daily returns, and the visitor can edit it. The page says that history is not a forecast.

## Design

**API.** `POST /api/v2/worst-of/price` takes the note, the stocks, the correlation, the
accuracy and deadline block that already exists, and `use_ml` (true by default). It returns the
price, the standard error, the accuracy block, the method used, and the paths the plain
engine would have needed. Inputs outside the trained range are refused by validation, with the
allowed range in the message.

**Engine.** The research engine and the network's NumPy code move to `src/final/worst_of/`. The
frozen weights are a small file in the repo, loaded once at start-up and checked against a
stored hash. If they cannot be loaded, the page prices without ML and says so. The final-price
coefficients are fitted on the first batch and then kept fixed, as in the current engine. Fitting
them on every block biased the research engine by about 0.00004 (log entry 024).

**Load.** Requests use the same compute slots, deadline and cancellation as today. Memory and
time at 10 stocks are measured on the server before launch.

**Tests.**

- With one stock and constant volatility, the plain price agrees with the current engine.
- With ML on and off, prices agree within their error bars on a fixed set of notes.
- The production network matches the research network on the same random numbers.
- A deliberately wrong network still gives an unbiased price.
- A speed gate in CI, looser than the audit because shared runners are noisy.

## Order of work

1. Research steps 0 to 3. Stop here if the audit fails.
2. Engine, weights and API, in one pull request with the page hidden.
3. The page, the "How it works" section and the write-up, in a second pull request.
4. A check on the live site: speed, memory, and ML on against off.

Each merge to `master` redeploys the site, so each one waits for a yes.
