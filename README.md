# ML Pricer

Monte Carlo pricing for path-dependent structured notes, and a study of where
machine learning helps.

[![CI](https://github.com/aish21/ml-pricer/actions/workflows/ci.yml/badge.svg)](https://github.com/aish21/ml-pricer/actions/workflows/ci.yml)
[![Production smoke](https://github.com/aish21/ml-pricer/actions/workflows/production-smoke.yml/badge.svg)](https://github.com/aish21/ml-pricer/actions/workflows/production-smoke.yml)

ML Pricer prices Phoenix autocallables with a deterministic Monte Carlo engine, served through a FastAPI backend and a
React web app. Alongside the engine runs a research programme that asks
two questions:

- **Can a machine-learning model replace Monte Carlo for these notes?** Not usefully.
- **Can it make Monte Carlo faster without biasing the price?** Yes, about 3× on notes
  on several stocks, and [the app uses it](https://aish-ml-pricer-frontend.up.railway.app/worst-of).

- [Open the web app](https://aish-ml-pricer-frontend.up.railway.app)
- [Check the API](https://aish-ml-pricer-backend.up.railway.app/health/ready)

This is research software, not a trading system, financial advice, or a source
of executable market quotes.

![The web app pricing a one-year Phoenix note on SPY: 0.9753 ± 0.00074 from 12,288 paths](docs/figures/web-app.png)

## At a glance

- **ML that speeds up the simulation and cannot bias it.** On notes on the worst of 3 to 10
  stocks, one small network hedges along every simulated path. In a sealed audit
  on 30 unseen notes it reached the same error about 3× faster than the fastest
  alternative, and about 5× faster than the plain engine. The page has a switch
  that turns ML off, so the claim can be checked on any basket.
  ([Write-up](docs/ml-inside-monte-carlo.md))
- **Prices to a stated accuracy.** A request says how accurate the price must
  be and how long it may take. A streaming Monte Carlo engine adds paths until
  the target is met, then reports the accuracy it achieved. In production the
  default target of ±0.002 is met with 12,288 paths in about 25 ms.
  ([Write-up](docs/accuracy-budgeted-pricing.md))
- **2.6–4× the reference engine's throughput, held in CI.** The engine streams
  paths instead of storing them, and uses antithetic pairs and a control
  variate. A benchmark gate fails the build if the speed-up falls below 1.8×.
- **Keeps its deadlines under load.** Queue time counts against the deadline,
  requests that cannot start in time are refused early, and work stops when
  its caller leaves. Past capacity on a desktop, p99 latency fell from 7–10 s
  to 1.0 s, with 30–41% more prices delivered on time.
  ([Write-up](docs/serving-under-load.md))
- **Error bars that are tested.** A 10,000,000-path reference price fell inside
  the reported 95% interval in 388 of 400 runs.
- **A straight answer on replacing Monte Carlo.** A LightGBM surrogate passes
  a sealed audit at 0.6% average error, but that accuracy is worth only
  500–1,000 Monte Carlo paths. So every price is still simulated
  ([why](#engineering-decisions)).
- **Shipped like a product.** A FastAPI backend and a React + TypeScript app
  deployed on Railway. CI runs 302 Python tests, the web app's unit tests,
  Playwright end-to-end tests and clean container builds before every merge.
  A production smoke check runs every six hours.

## Can ML replace Monte Carlo?

**Partly.** A gradient-boosted tree model (LightGBM) trained on Monte Carlo
prices passes its accuracy gates on a sealed audit, with an average error of
about 0.6% of notional. That accuracy is worth only about 500–1,000 Monte Carlo
paths, though, and the app's default price is far more accurate: it asks for a
95% half-width of ±0.002, and on the saved market it used 12,288 paths to
reach ±0.00074 in 26 ms.

![Error against time per price for the surrogate and two Monte Carlo estimators](docs/figures/surrogate-vs-monte-carlo.svg)

*Average absolute error against time per price, measured on 1,000 fresh cases
per product against 65,536-path reference prices. Lower and further left is
better. Monte Carlo moves down its line as it spends more paths; the surrogate's
accuracy is fixed by its training, and only its speed depends on how it is
served.*

| | Phoenix | Reverse convertible |
|---|---|---|
| Surrogate error, MAE (95% CI) | 0.0059 (0.0056–0.0063) | 0.0053 (0.0050–0.0056) |
| Monte Carlo of equal accuracy | 500–1,000 random paths, or 256 Sobol paths | 500–1,000 random paths, or 128 Sobol paths |
| Monte Carlo at the production default of 2,000 paths | 0.0037 | 0.0031 |
| Speedup over the cheapest Monte Carlo of equal accuracy, pure-Python serving (as deployed) | 2.0–3.6× | 2.2–4.0× |
| The same, with LightGBM's compiled predictor | 19–34× | 21–38× |

Prices are per unit notional, so an error of 0.0059 is 0.59% of notional. The
speedups are ranges because the surrogate's accuracy falls between Monte Carlo
at 500 and at 1,000 paths. The studies also covered a barrier reverse
convertible; the app now serves the Phoenix only.

The 2,000-path default in the table and below was the production default when
the studies ran. The app now prices to an accuracy target instead; see
[accuracy-budgeted pricing](docs/accuracy-budgeted-pricing.md).

What this means:

- **As a replacement for the production price, the surrogate is not worth it.**
  It is less accurate than the 2,000-path default, and only a few times faster
  than Monte Carlo of the same accuracy. Monte Carlo also reports its own
  error bar; the surrogate does not.
- **Served through a compiled predictor, it is about 20–40× faster.** That
  makes it useful where many approximate prices are needed, such as scenario
  grids or screening.
- **Matching the 2,000-path default would need about half the error.**
  Extrapolating the measured learning curve suggests about 20× more training
  data. That has not been tested.

## How the answer was reached

Every earlier study, back to the first surrogate, is summarised in the
[research log](docs/research-log.md).

| Study | Question | Finding |
|---|---|---|
| [Phase 1](https://github.com/aish21/ml-pricer/blob/research-v1/docs/expanded-surrogate-phase1-v1.md) | Does a cleaner Monte Carlo teacher help? | Labels on the production time grid with scrambled Sobol paths cut error by 3–6%. Weighting labels by their uncertainty made error 49–59% worse, so it was dropped. |
| [Phase 2](https://github.com/aish21/ml-pricer/blob/research-v1/docs/expanded-surrogate-phase2-v1.md) | Do quarter-by-quarter term-structure features help on a wider range of markets? | They cut validation error by 8–14%, but error in the rare rate-tail, low-volatility regime stayed up to 3× the core error, and neither product was promoted. |
| [Error diagnosis](https://github.com/aish21/ml-pricer/blob/research-v1/docs/surrogate-error-diagnosis-v1.md) | Why do the shadow models sit at the edge of the 0.015 MAE gate? | Too little data, not a limit of the method. Error fell as cases^−0.43 with no plateau by 32,000 cases. At a fixed Monte Carlo budget, many cheap labels (128 paths each) beat a few precise ones (1,024). |
| [Phase 3](https://github.com/aish21/ml-pricer/blob/research-v1/docs/expanded-surrogate-phase3-v1.md) | Does a model trained that way pass a fresh sealed audit? | Yes, for both products: audit MAE 0.0061 and 0.0055, 54–59% below Phase 2, with every upper bound under half its gate. |
| [Cost study](https://github.com/aish21/ml-pricer/blob/research-v1/docs/surrogate-vs-monte-carlo-v1.md) | At equal accuracy, how much faster is the surrogate than Monte Carlo? | The results above. |

### How the research stays honest

- **Designs come before results.** Each study's hypotheses, decision rules and
  expectations were committed before it ran. Wrong expectations are reported as
  wrong: the cost study expected a 100× batch speedup and measured 40–52×.
- **Sealed audits are single-use.** An audit ledger
  records which candidate opened each audit set, and the code refuses a
  different candidate on an audit set that has already been opened.
- **Gates use the upper bound of a 95% bootstrap interval**, not the point
  estimate.
- **Comparisons are paired.** Competing estimators price the same cases, and
  each difference carries its own confidence interval.
- **Models are pinned by checksum.** The cost study refuses to time a model
  whose trees differ from the audited ones.
- **Every study writes a machine-readable report**, kept with its code at the
  [`research-v1`](https://github.com/aish21/ml-pricer/tree/research-v1/final/research_candidates) tag.

### Reproduce the studies

The study code lives at the [`research-v1`](https://github.com/aish21/ml-pricer/tree/research-v1) tag, so that `master` holds
only the product. Check out the tag and install its `training` extra:

```powershell
git checkout research-v1
python -m pip install -e ".[api,training,test]"
python -m src.final.expanded_surrogate_phase1
python -m src.final.expanded_surrogate_phase2
python -m src.final.surrogate_error_diagnosis
python -m src.final.expanded_surrogate_phase3   # trains the models the cost study uses
python -m src.final.surrogate_vs_monte_carlo
python -m src.final.surrogate_vs_monte_carlo_chart
```

Each study takes about 10–30 minutes on a 12-thread desktop. Labels are cached under
`data/`, which is gitignored.

## Engineering decisions

The calls that shaped the code, each backed by a measurement:

- **Monte Carlo, not the surrogate, serves every price.** The plan was to route
  cheap indicative prices to the ML model. But Monte Carlo reaches the deployed
  model's accuracy with about 16–20 paths in about 1 ms, faster than the
  model's 2.7 ms. Monte Carlo also bounds each price's error, and a surrogate
  cannot.
  ([Measurements](docs/accuracy-budgeted-pricing.md#why-the-surrogate-is-not-in-the-pricing-path))
- **Stream paths instead of storing them.** At its cap the reference engine
  builds a 41 MB path matrix. The payoff needs only the level at each
  observation date and the running minimum. The fast engine keeps just those,
  so its memory grows with the batch size, not the number of time steps.
- **No Numba.** A compiled kernel was about 2× faster on its own. Drawing the
  random numbers dominates a request, though, so the estimated gain end to end
  was only 1.46×. The parallel version would break the one-thread-per-request
  budget. That is too little to justify a new dependency.
  ([Measurements](docs/accuracy-budgeted-pricing.md#numba-measured-not-added))
- **A missed deadline is never reported as a met target.** Every response
  says whether the run stopped on its target, its deadline or the path cap.
  `target_met` is true only for a target stop.
- **Gate speed as a ratio, not a time.** CI times both engines on the same
  runner. A slow or busy runner slows both alike, so the gate does not flake.
- **Two notes, and only what is deployed.** `master` holds the one-stock Phoenix
  and its worst-of version. Unused products and endpoints were removed. The
  research code lives at the `research-v1` tag and on the `research/ml-monte-carlo`
  branch.
- **React instead of Streamlit.** Streamlit's layout limits showed in the app:
  truncated metric cards and overlapping chart labels. A small React app served
  by nginx fixed those and is tested end to end.
  ([Design](docs/design/2026-12-22-web-frontend.md))

## The contract

The one-stock page prices [`phoenix-single-v3`](docs/phoenix-contract.md):
a single-underlier Phoenix autocallable with conditional coupons, optional
coupon memory, step-down autocall barriers and knock-in redemption. It carries
the note's state at valuation, so the same contract prices a new issue (struck
at today's spot) and a seasoned note (with its own reference level, remaining
dates, knock-in history and missed coupons).

The several-stocks page applies the same rules to the worst of 2 to 10 stocks, for new
one-year notes only.

Every price comes from deterministic Monte Carlo with a reported standard
error and 95% confidence interval. A request states either a path count or a
target accuracy with a deadline; for a target, the service adds paths until it
is met and reports the accuracy it achieved
([accuracy-budgeted pricing](docs/accuracy-budgeted-pricing.md)).

## What the project includes

- A FastAPI backend for pricing, scenarios, risk, diagnostics, and model
  evidence.
- Accuracy-budgeted pricing: a streaming Monte Carlo engine with antithetic
  paths and a control variate that stops at a target 95% half-width or a
  deadline, benchmarked against the reference engine and checked for coverage.
- A React web app that opens already priced on a saved market, shows each
  price with its 95% interval, path count and time taken, and charts its
  Greeks and diagnostics.
- Credential-free research data built from Treasury yields and yfinance equity,
  ETF, distribution, and option data.
- Immutable market-calibration snapshots with quality checks and provenance.
- Spot, rate, dividend, volatility, and term-structure scenarios.
- Delta, Gamma, Vega, Rho, and dividend Rho with paired Monte Carlo diagnostics.
- A checksum-verified surrogate that runs in shadow with its own controls.
- Sealed model audits, live error and latency telemetry, drift checks, and
  non-promoting review gates.

The market-data integration is suitable for hobby and research use. yfinance
is an unofficial interface and the resulting data should not be treated as a
licensed production feed.

## Architecture

```mermaid
flowchart TD
    Web["React app, served by nginx"] --> API
    Client["API client"] --> API
    API["FastAPI: validation, rate and concurrency limits"] --> Req["Phoenix contract + frozen market"]
    Req -->|accuracy target + deadline| Fast["Fast engine: streams paths in batches, stops at the target or the deadline"]
    API --> Basket["Worst-of note + basket"]
    Basket --> Worst["Worst-of engine: same stopping rule, with the ML hedge on or off"]
    Req -->|path count| Ref["Reference engine: full path matrix"]
    Ref --> Risk["Diagnostics, scenarios, Greeks"]
    Ref -.->|off by default| Shadow["ML shadow estimate"]
    Shadow -.-> Audit["Audit + telemetry"]
```

The shadow estimate is observational. It runs only beside reference-engine prices
and does not change the served price. The ML hedge does take part in worst-of prices: it
changes how many paths they need, not what they converge to.

## Run locally with Docker

```powershell
docker compose up --build
```

Then open:

- Web app: <http://localhost:8501>
- Backend readiness: <http://localhost:8000/health/ready>
- Operations metrics: <http://localhost:8000/health/metrics>

Stop the stack with:

```powershell
docker compose down
```

Runtime state is stored under `data/`. The shadow package is a
small, safe tree export pinned under `final/shadow_artifacts/`; unsafe training
pickles remain outside Git and the API image.

## Local development

Python 3.11 is the tested version.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[api,test]"
```

`pyproject.toml` holds the direct pins. The container images install from
hash-checked lockfiles in `requirements/`, which CI regenerates and compares on
every run; the regeneration command is at the top of each lockfile.

Run the checks:

```powershell
python -m black --check app src unittests benchmarks
python -m ruff check app src unittests benchmarks
python -m pytest -q
python benchmarks/fast_engine.py --check 1.8
python benchmarks/worst_of.py --check 2
```

Start the services without Docker:

```powershell
# Terminal 1
python -m uvicorn app.backend:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: the Vite dev server proxies /api to the backend
cd web
npm ci
npm run dev
```

The web app's layout, checks and deployment are in [Web app](docs/web-app.md).

## Shadow models in production

The deployed app can run surrogates in shadow mode: they price alongside Monte
Carlo and their error and latency are recorded, but they never change the
served price. Kill switches and sample rates default to off,
`runtime_approved` is false, and promotion is a separate human decision. The
shadow runs only beside reference-engine prices, so accuracy requests, which
the web app sends, report it as `disabled`; the evidence campaign is
unaffected.

The pinned package is the candidate from the earlier v2 experiment, which labelled flat markets on a coarse 64-step grid. Re-audited
on the production teacher, it scores an MAE of 0.0147 with intervals that
cross the gates. The Phase 3 model above would replace it only after
integration work: runtime curve features, plus latency and memory measured on
the production host.

Run the daily out-of-time evidence campaign with:

```powershell
python -m app.jobs.expanded_shadow_campaign --plan-only
python -m app.jobs.expanded_shadow_campaign
```

The campaign freezes research-market snapshots for a fixed 12-underlier
universe and records 4,096-path reference comparisons separately from
interactive traffic. Rerunning the same campaign does not double-count
evidence. The rollout flags, evidence gates, API endpoints, and replay workflow
are in [Shadow surrogate](docs/shadow-surrogate.md).

## Operations and deployment

The API exposes:

- `/health/live` — process liveness
- `/health/ready` — pricing and dependency readiness; returns 503 with the
  failing checks so the platform stops routing to a broken instance
- `/health/metrics` — bounded request, error, latency, queue-wait,
  market-snapshot, and shadow-model status, with counts of refused and
  abandoned requests

The connected Railway environment deploys from `master`. GitHub Actions runs
tests and clean container builds before merge, then checks the deployed frontend
and backend after a successful deployment and every six hours.

Every response carries an `X-Request-ID` (a valid incoming one is reused) that
also appears in the logs. Shadow-model telemetry is written by a bounded
background writer, so a slow telemetry database never delays a price.

Runtime configuration is read in one place, `app/settings.py`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAX_CONCURRENT_COMPUTE` | `4` | Monte Carlo and market-data requests running at once |
| `COMPUTE_QUEUE_TIMEOUT_S` | `10` | Longest wait for a compute slot before returning 503; a request with a deadline waits less |
| `RATE_LIMIT_PER_MINUTE` | `120` | Compute requests per client address; `0` disables |
| `MAX_REQUEST_BODY_BYTES` | `256000` | Larger bodies get 413 |
| `CORS_ALLOWED_ORIGINS` | empty | Comma-separated browser origins allowed to call the API; empty turns CORS off |
| `LOG_LEVEL` | `INFO` | Application log level |

The rate limiter is per process and keyed on the client address, which is why
the backend runs uvicorn with `--proxy-headers`. Market-data and shadow
settings are documented in [Market quotes](docs/market-quotes.md) and
[Shadow surrogate](docs/shadow-surrogate.md).

## API

```text
POST /api/v2/phoenix/price          Monte Carlo price to a target accuracy or a path count
POST /api/v2/phoenix/diagnostics    cashflows, convergence, spot/vol surface
POST /api/v2/phoenix/scenario       paired shocked revaluation
POST /api/v2/phoenix/risk           Delta, Gamma, Vega, Rho, dividend Rho
POST /api/v2/market-data/research-term-structure
GET  /api/v2/phoenix/shadow/{status,metrics,readiness}
POST /api/v2/phoenix/shadow/replay
```

Every pricing request sends a frozen market and the full contract. The
interactive schema is at `/docs` on the backend.

## Repository map

```text
app/
  backend.py                  FastAPI application and health endpoints
  settings.py                 Every environment variable the API reads
  compute.py                  Compute slots: queueing, refusal and cancellation
  middleware.py               Request IDs, logging, rate and body limits
  api/v2.py                   The Phoenix pricing, analytics and shadow API
  services/                   Pricing, market data, storage, and monitoring
  jobs/                       The daily shadow evidence campaign

web/                          React and TypeScript app, served by nginx

src/final/
  phoenix_contract.py         The Phoenix contract and its validation
  market.py                   The piecewise market term structure
  simulation.py               Time grid, shocks and piecewise GBM paths
  payoffs.py                  The Phoenix cashflow ledger
  reference_pricer.py         The Monte Carlo reference price
  fast_engine.py              Streaming Monte Carlo that prices to a target accuracy
  expanded_shadow_runtime.py  Verifies and evaluates pinned shadow artifacts
  evaluation_stats.py         Bootstrap and Wilson intervals for evaluation gates

benchmarks/                   Speed benchmark and CI gate; load test; reference-value script
docs/                         Contract, market, risk and shadow specifications
docs/figures/                 Figures generated from research reports
requirements/                 Hash-checked lockfiles for the container images
final/shadow_artifacts/       Pinned safe tree exports for shadow inference
unittests/                    Unit and integration tests
```

Key specifications:

- [Phoenix contract](docs/phoenix-contract.md)
- [Market term structure](docs/equity-market-term-structure-v1.md)
- [Research market data](docs/equity-research-market-v1.md)
- [Risk analytics](docs/equity-risk-analytics-v1.md)
- [Accuracy-budgeted pricing](docs/accuracy-budgeted-pricing.md)
- [Serving under load](docs/serving-under-load.md)
- [Web app](docs/web-app.md)
- [Shadow surrogate](docs/shadow-surrogate.md)
- [Research log](docs/research-log.md)

## Current boundaries

- No authentication or authorization layer is included. Rate and concurrency
  limits protect capacity, not access.
- Market data is research-grade and can be delayed, incomplete, or unavailable.
- Barrier monitoring is discrete on the simulation grid.
- The reference model uses GBM-style dynamics rather than a calibrated local or
  stochastic-volatility model.
- The several-stocks page leaves out skew: volatility that rises when a stock falls. Measured
  against a market fitted to option prices, that makes its prices about 3–6% too high. The
  error bar covers the noise of the simulation, not this.
  ([Details](docs/ml-inside-monte-carlo.md#limits))
- ML candidates never promote themselves; runtime approval remains a separate
  human decision.
