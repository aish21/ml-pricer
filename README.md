# ML Pricer

Monte Carlo pricing for path-dependent structured notes, and a study of whether
machine learning can match it.

[![CI](https://github.com/aish21/ml-pricer/actions/workflows/ci.yml/badge.svg)](https://github.com/aish21/ml-pricer/actions/workflows/ci.yml)
[![Production smoke](https://github.com/aish21/ml-pricer/actions/workflows/production-smoke.yml/badge.svg)](https://github.com/aish21/ml-pricer/actions/workflows/production-smoke.yml)

ML Pricer prices Phoenix autocallables and barrier reverse convertibles with a
deterministic Monte Carlo engine, served through a FastAPI backend and a
Streamlit workspace. Alongside the engine runs a research programme that asks
one question:

**Can a machine-learning model price these notes as accurately as Monte Carlo,
and is it worth using?**

- [Open the web app](https://aish-ml-pricer-frontend.up.railway.app)
- [Check the API](https://aish-ml-pricer-backend.up.railway.app/health/ready)

This is research software, not a trading system, financial advice, or a source
of executable market quotes.

## The answer

**Partly.** A gradient-boosted tree model (LightGBM) trained on Monte Carlo
prices passes its accuracy gates on a sealed audit, with an average error of
about 0.6% of notional. That accuracy is worth only about 500–1,000 Monte Carlo
paths, though, and the app's default 2,000-path price is significantly more
accurate.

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
at 500 and at 1,000 paths.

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

| Study | Question | Finding |
|---|---|---|
| [Phase 1](docs/expanded-surrogate-phase1-v1.md) | Does a cleaner Monte Carlo teacher help? | Labels on the production time grid with scrambled Sobol paths cut error by 3–6%. Weighting labels by their uncertainty made error 49–59% worse, so it was dropped. |
| [Phase 2](docs/expanded-surrogate-phase2-v1.md) | Do quarter-by-quarter term-structure features help on a wider range of markets? | They cut validation error by 8–14%, but error in the rare rate-tail, low-volatility regime stayed up to 3× the core error, and neither product was promoted. |
| [Error diagnosis](docs/surrogate-error-diagnosis-v1.md) | Why do the shadow models sit at the edge of the 0.015 MAE gate? | Too little data, not a limit of the method. Error fell as cases^−0.43 with no plateau by 32,000 cases. At a fixed Monte Carlo budget, many cheap labels (128 paths each) beat a few precise ones (1,024). |
| [Phase 3](docs/expanded-surrogate-phase3-v1.md) | Does a model trained that way pass a fresh sealed audit? | Yes, for both products: audit MAE 0.0061 and 0.0055, 54–59% below Phase 2, with every upper bound under half its gate. |
| [Cost study](docs/surrogate-vs-monte-carlo-v1.md) | At equal accuracy, how much faster is the surrogate than Monte Carlo? | The results above. |

### How the research stays honest

- **Designs come before results.** Each study's hypotheses, decision rules and
  expectations were committed before it ran. Wrong expectations are reported as
  wrong: the cost study expected a 100× batch speedup and measured 40–52×.
- **Sealed audits are single-use.** `final/research_candidates/audit_ledger.jsonl`
  records which candidate opened each audit set, and the code refuses a
  different candidate on an audit set that has already been opened.
- **Gates use the upper bound of a 95% bootstrap interval**, not the point
  estimate.
- **Comparisons are paired.** Competing estimators price the same cases, and
  each difference carries its own confidence interval.
- **Models are pinned by checksum.** The cost study refuses to time a model
  whose trees differ from the audited ones.
- **Every study writes a machine-readable report** to
  `final/research_candidates/`.

### Reproduce the studies

```powershell
python -m src.final.expanded_surrogate_phase1
python -m src.final.expanded_surrogate_phase2
python -m src.final.surrogate_error_diagnosis
python -m src.final.expanded_surrogate_phase3   # trains the models the cost study uses
python -m src.final.surrogate_vs_monte_carlo
python -m src.final.surrogate_vs_monte_carlo_chart
```

Each study takes about 10–30 minutes on a 12-thread desktop. Labels are cached under
`data/`, which is gitignored.

## Products

| Product | Contract | What is covered |
|---|---|---|
| Phoenix | `phoenix-single-v1` | New-issue autocall, conditional coupons, and knock-in redemption |
| Phoenix | `phoenix-single-v2` | Fixed reference level, remaining schedule, and prior knock-in state |
| Phoenix | `phoenix-single-v3` | Coupon memory, unpaid coupons, and step-down autocall barriers |
| Barrier reverse convertible | `barrier-reverse-convertible-v1` | Fixed coupons and knock-in-linked maturity redemption |

All production-facing prices come from deterministic Monte Carlo with a
reported standard error and 95% confidence interval.

## What the project includes

- A FastAPI backend for pricing, scenarios, risk, diagnostics, run history, and
  model evidence.
- A Streamlit workspace with a direct Quant mode and a beginner-friendly Guided
  mode.
- Credential-free research data built from Treasury yields and yfinance equity,
  ETF, distribution, and option data.
- Immutable market-calibration snapshots with quality checks and provenance.
- Spot, rate, dividend, volatility, and term-structure scenarios.
- Delta, Gamma, Vega, Rho, and dividend Rho with paired Monte Carlo diagnostics.
- Checksum-verified Phoenix v1, Phoenix v3, and reverse-convertible surrogate
  packages with independent shadow controls.
- Sealed model audits, live error and latency telemetry, drift checks, and
  non-promoting review gates.
- A compact server-rendered BlackBerry terminal at `/bb` (off unless
  `BB_TERMINAL_ENABLED=true`).

The market-data integration is suitable for hobby and research use. yfinance
is an unofficial interface and the resulting data should not be treated as a
licensed production feed.

## Architecture

```text
Streamlit / BlackBerry terminal / API client
                    |
                 FastAPI
                    |
       product contract + market snapshot
                    |
      deterministic Monte Carlo reference
          |                     |
    diagnostics/risk       ML shadow estimate
          |                     |
        run store         audit + telemetry
```

The ML estimate is observational. It does not change the served reference
price.

## Run locally with Docker

```powershell
docker compose up --build
```

Then open:

- Frontend: <http://localhost:8501>
- Backend readiness: <http://localhost:8000/health/ready>
- Operations metrics: <http://localhost:8000/health/metrics>
- BlackBerry terminal: <http://localhost:8000/bb> (set `BB_TERMINAL_ENABLED=true`
  first)

Stop the stack with:

```powershell
docker compose down
```

Runtime state is stored under `data/`. The two expanded shadow packages are
small, safe tree exports pinned under `final/shadow_artifacts/`; unsafe training
pickles remain outside Git and the API image.

## Local development

Python 3.11 is the tested version.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[api,frontend,training,test]"
```

`pyproject.toml` holds the direct pins. The container images install from
hash-checked lockfiles in `requirements/`, which CI regenerates and compares on
every run; the regeneration command is at the top of each lockfile.

Run the checks:

```powershell
python -m black --check app src unittests
python -m ruff check app src unittests
python -m pytest -q
```

Start the services without Docker:

```powershell
# Terminal 1
python -m uvicorn app.backend:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 (API_URL defaults to the local backend)
streamlit run app/frontend.py
```

## Shadow models in production

The deployed app can run surrogates in shadow mode: they price alongside Monte
Carlo and their error and latency are recorded, but they never change the
served price. Kill switches and sample rates default to off,
`runtime_approved` is false, and promotion is a separate human decision.

- **Phoenix v1.** The price-first surrogate was selected on development data,
  evaluated once on a sealed audit set, and exported as a pure-NumPy artifact.
- **Phoenix v3 and the reverse convertible.** The pinned packages are the
  candidates from the earlier v2 experiment, which labelled flat markets on a
  coarse 64-step grid. Re-audited on the production teacher, they
  score an MAE of 0.0147 with intervals that cross the gates. The Phase 3
  models above would replace them only after integration work: runtime curve
  features, plus latency and memory measured on the production host.

Re-audit and package the pinned artifacts, and run the daily out-of-time
evidence campaign, with:

```powershell
python -m src.final.expanded_shadow_reaudit
python -m src.final.expanded_shadow_artifact
python -m app.jobs.expanded_shadow_campaign --plan-only
python -m app.jobs.expanded_shadow_campaign
```

The campaign freezes research-market snapshots for a fixed 12-underlier
universe and records 4,096-path reference comparisons separately from
interactive traffic. Rerunning the same campaign does not double-count
evidence. The rollout flags, evidence gates, API endpoints, and replay workflow
are in [Expanded shadow rollout](docs/expanded-shadow-rollout-v1.md).

## Operations and deployment

The API exposes:

- `/health/live` — process liveness
- `/health/ready` — pricing and dependency readiness; returns 503 with the
  failing checks so the platform stops routing to a broken instance
- `/health/metrics` — bounded request, error, latency, market-snapshot, and
  shadow-model status

The connected Railway environment deploys from `master`. GitHub Actions runs
tests and clean container builds before merge, then checks the deployed frontend
and backend after a successful deployment and every six hours.

Every response carries an `X-Request-ID` (a valid incoming one is reused) that
also appears in the logs. Shadow-model telemetry is written by a bounded
background writer, so a slow telemetry database never delays a price.

Runtime configuration is read in one place, `app/settings.py`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `BB_TERMINAL_ENABLED` | `false` | Serve the `/bb` terminal and `/api/bb` |
| `LEGACY_ROUTES_ENABLED` | `false` | Serve `/price/`, `/history`, `/training`, `/payoff_explanation` and `POST /api/v1/price` |
| `MAX_CONCURRENT_COMPUTE` | `4` | Monte Carlo and market-data requests running at once |
| `COMPUTE_QUEUE_TIMEOUT_S` | `10` | Wait for a compute slot before returning 503 |
| `RATE_LIMIT_PER_MINUTE` | `120` | Compute requests per client; `0` disables. The Streamlit frontend counts as one client |
| `MAX_REQUEST_BODY_BYTES` | `256000` | Larger bodies get 413 |
| `MODEL_RUN_STORE_MAX_ROWS` | `10000` | Saved analysis runs kept; older rows are pruned |
| `LOG_LEVEL` | `INFO` | Application log level |
| `PHOENIX_SURROGATE_TIMEOUT_MS` | `25` | Phoenix price-first shadow latency budget |

The rate limiter is per process and keyed on the client address, which is why
the backend runs uvicorn with `--proxy-headers`. Product-specific settings are
documented in:

- [Research market data](docs/equity-research-market-v1.md)
- [Shadow artifact](docs/phoenix-price-first-shadow-artifact-v1.md)
- [Promotion readiness](docs/phoenix-shadow-promotion-readiness-v1.md)
- [Expanded shadow rollout](docs/expanded-shadow-rollout-v1.md)

## Repository map

```text
app/
  backend.py                  FastAPI application and health endpoints
  settings.py                 Every environment variable the API reads
  middleware.py               Request IDs, logging, rate and concurrency limits
  api/v1.py                   Versioned product and analytics API
  services/                   Pricing, market data, storage, and monitoring
  jobs/                       Campaign, replay, and readiness jobs over the services
  ui/                         Streamlit configuration, charts, and results

src/final/
  payoffs.py                  Core payoff rules
  phoenix_contract.py         Versioned active Phoenix contracts
  barrier_reverse_convertible.py
  reference_pricer.py         Monte Carlo reference engines
  expanded_surrogate_phase*.py  Training studies, Phases 1–3
  surrogate_error_diagnosis.py  Why the shadow models missed their gates
  surrogate_vs_monte_carlo*.py  Accuracy-versus-cost study and its chart
  expanded_shadow_artifact.py Packages a research candidate as a shadow artifact
  expanded_shadow_runtime.py  Verifies and evaluates pinned shadow artifacts
  expanded_shadow_reaudit.py  Re-audits pinned artifacts on the production teacher
  audit_ledger.py             Makes each sealed audit single-use
  evaluation_stats.py         Bootstrap intervals for evaluation gates
  surrogate_*                 Training, audit, replay, and artifact tooling

docs/                         Contract and research specifications
docs/figures/                 Figures generated from research reports
requirements/                 Hash-checked lockfiles for the container images
final/research_candidates/    Non-runtime experiment decisions and reports
final/shadow_artifacts/       Pinned safe tree exports for shadow inference
unittests/                    Unit and integration tests
```

Key specifications:

- [Phoenix v1](docs/phoenix-single-v1.md)
- [Phoenix v2](docs/phoenix-single-v2.md)
- [Phoenix v3](docs/phoenix-single-v3.md)
- [Barrier reverse convertible](docs/barrier-reverse-convertible-v1.md)
- [Expanded surrogate experiment](docs/expanded-surrogate-experiment-v2.md)
- [Expanded surrogate training Phase 1](docs/expanded-surrogate-phase1-v1.md)
- [Expanded surrogate training Phase 2](docs/expanded-surrogate-phase2-v1.md)
- [Surrogate error diagnosis](docs/surrogate-error-diagnosis-v1.md)
- [Expanded surrogate training Phase 3](docs/expanded-surrogate-phase3-v1.md)
- [Surrogate versus Monte Carlo](docs/surrogate-vs-monte-carlo-v1.md)
- [Expanded shadow rollout](docs/expanded-shadow-rollout-v1.md)
- [Quant and Guided workspace](docs/quant-workspace-v1.md)

## Current boundaries

- No authentication or authorization layer is included. Rate and concurrency
  limits protect capacity, not access.
- Market data is research-grade and can be delayed, incomplete, or unavailable.
- Barrier monitoring is discrete on the simulation grid.
- The reference model uses GBM-style dynamics rather than a calibrated local or
  stochastic-volatility model.
- ML candidates never promote themselves; runtime approval remains a separate
  human decision.
- The BlackBerry client is a trusted-local-network demo, not a secure public
  interface.
