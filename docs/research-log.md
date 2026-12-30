# Research log

Every study below, except the last, asked some version of one question: can a machine-learning
model price a Phoenix note as accurately as Monte Carlo? The code, reports and
full write-ups are kept at the
[`research-v1`](https://github.com/aish21/ml-pricer/tree/research-v1) tag, so
that `master` holds only the product. Each link opens the write-up at that
tag.

The studies ran on three contracts. The first surrogate track used the
new-issue Phoenix (`phoenix-single-v1`). The expanded track used the richer
Phoenix (`phoenix-single-v3`, the contract the app now serves) and a barrier
reverse convertible, which the app no longer serves.

## New-issue surrogate track

| Study | What it tested | Outcome |
|---|---|---|
| [Surrogate v2](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-surrogate-v2.md) | A product-focused MLP surrogate | Superseded; never served. |
| [Payoff-aware v3](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-payoff-aware-v3.md) | Supervising cashflow components, not just price, and a sealed audit | Passed: audit MAE 0.0100 against a 0.020 gate. |
| [Live shadow v4](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-live-shadow-v4.md) | Robust candidate selection and live shadow monitoring | The two-replication promotion gate proved unstable. |
| [Uncertainty v5](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-uncertainty-v5.md) | A pre-registered audit on bootstrap upper bounds | One check failed; stayed research-only. |
| [Focused head v6](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-focused-head-v6.md) | An output head aimed at the failed v5 check, gates unchanged | Fixed that check. |
| [Robust selection v7](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-robust-selection-v7.md) | Repeated group-held-out folds for the v6 winner | Confirmed it was not a lucky split; became the baseline. |
| [Event-conditioned](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-event-conditioned-research-v1.md) | Conditioning on aggregate autocall and knock-in events | Did not beat v7. |
| [Observation hazard](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-observation-hazard-research-v1.md), [full run](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-hazard-full-development-v1.md) | Modelling the observation-by-observation event sequence | Did not beat v7 on all 6,144 development cases. |
| [Event-summary hybrid](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-event-summary-hybrid-research-v1.md) | Direct price plus compact event summaries, equal loss weights | Lost to v7: the event losses dominated. |
| [Price-first multi-task](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-price-first-multitask-research-v1.md) | Separate heads with masked, down-weighted event losses | First architecture to beat v7 on the development gate. |
| [Sealed audit](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-price-first-sealed-audit-v1.md) | The frozen price-first model on a fresh, single-use audit | Passed every frozen check. |
| [Shadow artifact](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-price-first-shadow-artifact-v1.md), [promotion readiness](https://github.com/aish21/ml-pricer/blob/research-v1/docs/phoenix-shadow-promotion-readiness-v1.md) | A checksummed pure-NumPy artifact in monitored shadow, and the evidence a promotion would need | Ran in shadow, never promoted; retired when the app moved to one contract. |

## Expanded-product track

| Study | What it tested | Outcome |
|---|---|---|
| [Experiment v1](https://github.com/aish21/ml-pricer/blob/research-v1/docs/expanded-surrogate-experiment-v1.md) | Surrogates for the richer Phoenix and the reverse convertible | Both rejected on MAE and P95 gates. |
| [Experiment v2](https://github.com/aish21/ml-pricer/blob/research-v1/docs/expanded-surrogate-experiment-v2.md) | Boundary-focused sampling, payoff-distance features, validation-only selection | Both passed a fresh sealed audit (Phoenix MAE 0.0141). |
| [Phase 1](https://github.com/aish21/ml-pricer/blob/research-v1/docs/expanded-surrogate-phase1-v1.md) | A cleaner Monte Carlo teacher | Production-grid Sobol labels cut error 3–6%; uncertainty weighting made it 49–59% worse. |
| [Phase 2](https://github.com/aish21/ml-pricer/blob/research-v1/docs/expanded-surrogate-phase2-v1.md) | Quarter-by-quarter term-structure features on wider markets | Error fell 8–14%, but the rate-tail, low-volatility regime stayed up to 3× worse. |
| [Error diagnosis](https://github.com/aish21/ml-pricer/blob/research-v1/docs/surrogate-error-diagnosis-v1.md) | Why the models sat at the edge of the gate | Too little data: error fell as cases^−0.43 with no plateau; many cheap labels beat few precise ones. |
| [Phase 3](https://github.com/aish21/ml-pricer/blob/research-v1/docs/expanded-surrogate-phase3-v1.md) | Training on that finding, then a fresh sealed audit | Passed: audit MAE 0.0061 and 0.0055, 54–59% below Phase 2. |
| [Cost study](https://github.com/aish21/ml-pricer/blob/research-v1/docs/surrogate-vs-monte-carlo-v1.md) | Speed at equal accuracy | Matches 500–1,000 Monte Carlo paths; 2–4× faster as deployed, 20–40× compiled. |

The app runs the Experiment v2 Phoenix model in shadow; see
[Shadow surrogate](shadow-surrogate.md). The Phase 3 models
were trained for the cost study and are not deployed.

## ML inside the simulation

A different question: can ML make Monte Carlo cheaper, instead of replacing it?

| Study | What it tested | Outcome |
|---|---|---|
| [ML inside Monte Carlo](ml-inside-monte-carlo.md) | A network that hedges along each path, on notes on the worst of 2 to 10 stocks | One network for all notes passed a sealed audit: about 3× faster than the fastest rival on a new note with 3 to 10 stocks, with no bias. It serves the several-stocks page. Networks trained per note missed an earlier 2× target against a classical hedge with unlimited fitting time. |
