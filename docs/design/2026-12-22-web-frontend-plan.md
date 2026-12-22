# Web Frontend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Streamlit workspace with a one-screen React and TypeScript app that opens already priced, on the existing `/api/v2` API.

**Architecture:** The backend gains a locked-down CORS allow-list and typed response models, so its OpenAPI schema describes every field the UI reads. A Vite SPA in `web/` holds pure domain logic (contract building, validation, unit conversion), a typed API client with TanStack Query hooks, and small presentational components. It ships as static files from an unprivileged nginx container on the existing Railway frontend service. Streamlit is deleted last.

**Tech Stack:** Python 3.11, FastAPI, Pydantic v2; Node 22, npm, React 19, TypeScript (strict), Vite, TanStack Query v5, React Router, Recharts, CSS modules, Vitest, Testing Library, Playwright, `@axe-core/playwright`, `openapi-typescript`; nginx (`nginxinc/nginx-unprivileged:alpine`).

**Spec:** `docs/design/2026-12-22-web-frontend.md`

## Global Constraints

- Plain, professional copy; no beginner voice ("pretend futures", "computer wobble", "wiggliness" are banned).
- No hashes, JSON or version strings on the main screen; they live behind "Reproduce this run".
- The first price must not wait on Yahoo: the app opens on a bundled saved market.
- Every price is shown with its 95% interval, path count and time taken.
- Greeks are shown as price change for a standard move: spot 1%, volatility 1 point, rates 10 bp, dividends 10 bp.
- Diverging colour scales are centred on a light neutral.
- Every chart has a one-sentence text summary beneath it.
- WCAG AA contrast; every control reachable by keyboard; usable at 390 px width.
- `CORS_ALLOWED_ORIGINS` is empty by default; the production origin is set in `Dockerfile.backend`, mirroring how `Dockerfile.frontend` sets the API URL today.
- Dependencies pinned through `web/package-lock.json`; install with `npm ci`.
- Python checks stay green: `black --check`, `ruff check`, `pytest -q`. Web checks: `npm run lint`, `npm run typecheck`, `npm test`, `npm run build`, `npm run e2e`.
- Before writing any chart code, load the `dataviz` skill and follow it.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **An invalid combination mid-edit** (knock-in above coupon barrier, empty number field): show the field error, send no request, keep the last price visible and marked out of date. Test in Task 6.
2. **A live market that fails or is slow** (Yahoo down, ticker not calibratable): show the error, keep the previous market and its price. Test in Task 6.
3. **Rapid edits with out-of-order responses:** only the newest request's result is ever shown. Test in Task 5.
4. **The API answers 429 or 503:** a plain "The pricing service is busy; try again in a moment" message, no crash, and the form stays usable. Test in Task 5.
5. **Phone width (390 px):** form and price stack vertically, no horizontal scroll, price card above the tabs. Test in Task 9.

---

## File Structure

```text
app/settings.py                      + cors_allowed_origins()
app/backend.py                       + CORSMiddleware
app/api/responses.py                 NEW: response models (extra="allow")
app/api/v2.py                        response_model= on the four UI routes
app/openapi_export.py                NEW: python -m app.openapi_export <path>
web/
  package.json, vite.config.ts, tsconfig*.json, eslint.config.js, index.html
  openapi.json                       generated, checked in
  src/api/schema.d.ts                generated, checked in
  src/api/client.ts                  fetch wrapper, ApiError, base URL
  src/api/queries.ts                 TanStack Query hooks
  src/domain/note.ts                 NoteInputs, defaults, validation, contract builder
  src/domain/underliers.ts           the 12 supported underliers
  src/domain/greeks.ts               standard-move conversion
  src/domain/format.ts               number formatting
  src/fixtures/spy-market.json       saved SPY market (2-year coverage)
  src/styles/tokens.css, global.css
  src/components/…                   one folder per component (tsx + module.css + test)
  src/pages/PricerPage.tsx, HowItWorksPage.tsx
  src/App.tsx, main.tsx
  e2e/*.spec.ts, playwright.config.ts
  nginx/default.conf.template
Dockerfile.frontend                  node build → nginx
```

---

### Task 1: CORS allow-list on the backend

**Files:**
- Modify: `app/settings.py`, `app/backend.py`, `Dockerfile.backend`, `docker-compose.yml`, `README.md` (env table)
- Test: `unittests/test_api_protection.py`

**Interfaces:**
- Produces: `settings.cors_allowed_origins() -> list[str]` (comma-separated env `CORS_ALLOWED_ORIGINS`, trimmed, empty entries dropped, default `[]`).

- [ ] **Step 1: Write the failing tests**

```python
def test_cors_allows_only_configured_origins(monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://web.example, http://localhost:5173")
    client = TestClient(create_app())  # or reload app.backend; see note below
    ok = client.options("/api/v2/phoenix/price", headers={"Origin": "https://web.example", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"})
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == "https://web.example"
    bad = client.options("/api/v2/phoenix/price", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers

def test_cors_is_closed_by_default(monkeypatch):
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    assert settings.cors_allowed_origins() == []
```

Note: settings are read at call time, but middleware is installed at app construction. If `app.backend` builds the app at import, add `create_app() -> FastAPI` and keep `app = create_app()`; the test builds a fresh app.

- [ ] **Step 2: Run** `python -m pytest -q unittests/test_api_protection.py -k cors` — Expected: FAIL.
- [ ] **Step 3: Implement.** `CORSMiddleware(allow_origins=cors_allowed_origins(), allow_methods=["GET", "POST"], allow_headers=["content-type"], expose_headers=["x-request-id"], max_age=600)`, added only when the list is non-empty. In `Dockerfile.backend` add `ENV CORS_ALLOWED_ORIGINS=https://aish-ml-pricer-frontend.up.railway.app`. In `docker-compose.yml` set `CORS_ALLOWED_ORIGINS: http://localhost:8501`. Add the README env-table row.
- [ ] **Step 4: Run** the full Python checks — Expected: PASS.
- [ ] **Step 5: Commit** "Allow the web frontend's origin through CORS".

### Task 2: Typed responses and a reproducible OpenAPI export

**Files:**
- Create: `app/api/responses.py`, `app/openapi_export.py`
- Modify: `app/api/v2.py`
- Test: `unittests/test_pricing_api.py`

**Interfaces:**
- Produces (all `ConfigDict(extra="allow")`, so undeclared fields still pass through):
  - `PriceEnvelope{status: Literal["success"], result: PriceResult}`; `PriceResult{price, standard_error: float; confidence_interval: tuple[float, float]; n_paths, seed, latency_ms: int; contract: ContractEcho; market_term_structure: MarketEcho}`.
  - `ContractEcho` = every `PhoenixContractRequest` field plus `contract_id: str`.
  - `MarketEcho` = every `EquityMarketTermStructureRequest` field with `term_structure_id`, `age_seconds`, `max_time_years` required.
  - `DiagnosticsEnvelope{status, diagnostics: Diagnostics}`; `Diagnostics{diagnostic_id: str; base: Estimate; convergence: list[ConvergencePoint]; cashflows: Cashflows; surface: Surface}`; `Cashflows{components: list[CashflowComponent{component: Literal["coupon_pv","autocall_principal_pv","maturity_protected_pv","maturity_downside_pv"], expected_pv, standard_error}], autocall_probability, downside_probability, expected_coupon_count}`; `ConvergencePoint{n_paths, price, standard_error, confidence_interval_low, confidence_interval_high}`; `Surface{spot_shocks_pct, volatility_shocks_abs: list[float]; cells: list[SurfaceCell{spot_shock_pct, volatility_shock_abs, price, price_change, standard_error}]}`.
  - `RiskEnvelope{status, result: RiskResult{risk_id: str; base_valuation: {price: float}; sensitivities: dict[Literal["delta","gamma","vega","rho","dividend_rho"], Sensitivity{value, standard_error: float; statistically_resolved_95pct: bool; units: str}]}}`.
  - `ResearchMarketEnvelope{status, market_term_structure: MarketEcho, market_calibration: dict}`.
  - `python -m app.openapi_export <path>` writes `app.openapi()` as sorted, indented JSON with a trailing newline.

- [ ] **Step 1: Write the failing test** `test_openapi_describes_every_field_the_web_app_reads`: load `app.openapi()`; assert `PriceResult` has properties `price`, `standard_error`, `confidence_interval`, `latency_ms`, `contract`, `market_term_structure`; assert `Diagnostics` has `cashflows`, `convergence`, `surface`; assert `Sensitivity` has `units`. Add `test_response_models_keep_undeclared_fields`: a price response still contains `reference` and `warnings`.
- [ ] **Step 2: Run** — Expected: FAIL (no component schemas).
- [ ] **Step 3: Implement** the models and pass `response_model=` on `/phoenix/price`, `/phoenix/diagnostics`, `/phoenix/risk`, `/market-data/research-term-structure`. Scenario and shadow routes are unchanged.
- [ ] **Step 4: Run** the full Python checks, then `python -m app.openapi_export /tmp/o.json` twice and `diff` — Expected: PASS, identical files.
- [ ] **Step 5: Commit** "Declare the response shapes the web app reads".

### Task 3: Scaffold `web/`, tokens, shell and CI

**Files:**
- Create: the `web/` tooling files from File Structure, `src/styles/*`, `src/App.tsx`, `src/main.tsx`, `src/pages/*` (placeholders), `src/components/Header/*`
- Modify: `.github/workflows/ci.yml`, `.gitignore` (`web/node_modules`, `web/dist`, `web/test-results`, `web/playwright-report`)

**Interfaces:**
- Produces: routes `/` → `PricerPage`, `/how-it-works` → `HowItWorksPage`; `Header` with the title "ML Pricer", subtitle "Monte Carlo pricing for Phoenix autocallables", and links "How it works" and "GitHub" (`https://github.com/aish21/ml-pricer`); npm scripts `dev`, `build`, `preview`, `lint`, `typecheck`, `test`, `e2e`, `gen:api` (runs `python -m app.openapi_export web/openapi.json` from the repo root, then `openapi-typescript openapi.json -o src/api/schema.d.ts`).
- Tokens (in `tokens.css`): a neutral light surface, one accent, a light-centred diverging pair, a 4 px spacing scale, a system UI font stack, and a tabular-figure monospace for numbers.

- [ ] **Step 1: Write the failing test** `App.test.tsx`: renders the header text and both nav links; navigating to `/how-it-works` renders a heading "How it works".
- [ ] **Step 2: Run** `npm test` — Expected: FAIL.
- [ ] **Step 3: Implement** the scaffold (Vite React-TS template, `strict: true`, `noUncheckedIndexedAccess: true`). The dev server proxies `/api` and `/health` to `http://127.0.0.1:8000`. Run `npm run gen:api` and commit both generated files.
- [ ] **Step 4: Add a CI job `web`** with Node 22: `npm ci`, `npm run gen:api` then `git diff --exit-code web/openapi.json web/src/api/schema.d.ts` (stale types fail), `lint`, `typecheck`, `test`, `build`. It needs Python with `.[api]` installed for `gen:api`.
- [ ] **Step 5: Run** all web scripts locally — Expected: PASS. **Commit** "Scaffold the web app".

### Task 4: Domain logic (pure, fully unit-tested)

**Files:**
- Create: `src/domain/note.ts`, `underliers.ts`, `greeks.ts`, `format.ts` and their `*.test.ts`

**Interfaces:**
- Produces:
  - `type Frequency = "monthly" | "quarterly" | "semiannual" | "annual"` (12, 4, 2, 1 per year).
  - `interface NoteInputs { maturityYears: 0.5 | 1 | 1.5 | 2; frequency: Frequency; autocallPct: number; couponBarrierPct: number; couponRatePct: number; knockInPct: number; seasoned: null | { referenceLevel: number; knockInBreached: boolean; memory: boolean; unpaidCoupons: number; finalAutocallPct: number } ; paths: 1000 | 2000 | 5000 | 10000 }`.
  - `DEFAULT_NOTE: NoteInputs` = 1 year, quarterly, autocall 105, coupon barrier 100, coupon 2.0, knock-in 70, not seasoned, 2,000 paths.
  - `validateNote(n): Record<string, string>` (field → message; empty = valid). Rules: every number finite; `0 < knockIn ≤ couponBarrier ≤ autocall ≤ 200`; coupon rate 0–20; seasoned: reference > 0, `couponBarrier ≤ finalAutocall ≤ autocall`, unpaid integer 0–12, unpaid > 0 requires memory.
  - `observationTimes(maturity, frequency): number[]` — evenly spaced, last equals maturity, count = max(1, round(maturity × perYear)).
  - `buildContract(n, spot): ContractInput` — reference = spot for a new issue, else `seasoned.referenceLevel`; autocall fractions flat, or linear from `autocallPct` to `finalAutocallPct` when seasoned; percentages ÷ 100. `ContractInput` is the generated request type.
  - `toMarketInput(m: MarketEcho): MarketInput` — strips `term_structure_id`, `age_seconds`, `max_time_years`.
  - `UNDERLIERS`: SPY, QQQ, SMH, GLD, TLT, USO (etf); MSFT, NVDA, AMZN, META, TSLA, COIN (equity), each `{symbol, name, type}`. This is the shadow campaign's universe, known to calibrate at 2 years.
  - `standardMoves(s: Sensitivities, spot: number): Row[]` with `Row {name, label, value, standardError, resolved}`: delta × spot × 0.01 ("Spot +1%"); gamma × (spot × 0.01)² ("Spot +1%, second order"); vega × 1 ("Volatility +1 pt"); rho × 0.1 ("Rates +10 bp"); dividend_rho × 0.1 ("Dividends +10 bp"). Standard errors scale by the same factor. Throws if a `units` string differs from the expected one, so a backend unit change cannot silently mis-scale.
  - `formatPrice(x)` 4 dp; `formatPct(x)` 1 dp; `formatMs(ms)` "19 ms" / "1.2 s".

- [ ] **Step 1: Write failing tests**, including: default note is valid; knock-in 80 > coupon 70 gives an error on `knockInPct`; `NaN` gives "Enter a number"; quarterly over 1.5 years gives `[0.25, 0.5, …, 1.5]` (6 values); a monthly 0.5-year schedule ends exactly at 0.5; a seasoned step-down 105 → 95 over 4 dates gives `[1.05, 1.0166…, 0.9833…, 0.95]`; delta 0.0039, spot 100 → 0.0039; an unexpected units string throws.
- [ ] **Step 2: Run** — Expected: FAIL. **Step 3: Implement.** **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** "Add the note model, validation and unit conversion".

### Task 5: API client and query hooks

**Files:**
- Create: `src/api/client.ts`, `src/api/queries.ts`, tests with `msw` request mocks

**Interfaces:**
- Consumes: generated types; `NoteInputs`, `buildContract`, `toMarketInput` (Task 4).
- Produces:
  - `class ApiError extends Error { status: number }`; messages: 422 → the body's `message`, or the first `detail[].msg`; 429 and 503 → "The pricing service is busy; try again in a moment."; network failure → "The pricing service could not be reached."; anything else → "The pricing request failed."
  - `apiPost<T>(path, body, signal): Promise<T>`, base `import.meta.env.VITE_API_URL ?? ""`.
  - `usePrice(market, contract, paths)`, `useDiagnostics(...)` (`n_paths = min(paths, 5000)`, `spot_shocks_pct [-20, -10, 0, 10, 20]`, `volatility_shocks_abs [-0.05, 0, 0.05]`, `enabled` flag), `useRisk(...)` (`enabled` flag), `useResearchMarket(symbol, type)` (`maturity_years: 2`, `staleTime: Infinity`, `enabled` only when not the saved market). Query keys include the full request body; `placeholderData: keepPreviousData`; requests take the query's `AbortSignal`; seed fixed at 42.

- [ ] **Step 1: Write failing tests:** 422 maps to the body message; 429 and 503 map to the busy message (Review Focus 4); two quick `usePrice` calls where the first response arrives last show only the second result (Review Focus 3).
- [ ] **Step 2: Run** — Expected: FAIL. **Step 3: Implement.** **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** "Add the typed API client".

### Task 6: The pricing screen

**Files:**
- Create: `src/fixtures/spy-market.json`, `src/components/NoteForm/*`, `src/components/PriceCard/*`, `src/components/MarketLabel/*`; fill `src/pages/PricerPage.tsx`

**Interfaces:**
- Consumes: Tasks 4 and 5.
- Produces: `PricerPage` state `{ note: NoteInputs; underlier: string; market: MarketEcho }`; the debounced note (300 ms) drives `usePrice`.
- Layout: two columns over 900 px (form 320 px, results fluid), stacked below. The price card shows: price (large, tabular), "± {1.96 × SE} (95%)", "{paths} paths · {latency}", then three stats: chance of autocall, chance of a loss at maturity, expected coupons paid (from diagnostics when loaded; a skeleton until then). A slot reserved for step 3's engine line holds the text "Monte Carlo reference".
- Market label: "SPY · saved market from {date}" or "SPY · live market built {time}"; while building, "Building today's market for NVDA…".

- [ ] **Step 1: Create the fixture.** `curl -s -X POST https://aish-ml-pricer-backend.up.railway.app/api/v2/market-data/research-term-structure -H 'content-type: application/json' -d '{"market":{"symbol":"SPY","underlier_type":"etf"},"maturity_years":2}'` and save its `market_term_structure` to `spy-market.json`. Check `max_time_years >= 2`.
- [ ] **Step 2: Write failing component tests** (msw): opens priced on the saved market with no request to `research-term-structure`; changing the coupon rate re-prices once after the debounce; knock-in above the coupon barrier shows the field error, sends nothing, and dims the old price with "Out of date" (Review Focus 1); picking NVDA when the market build returns 503 shows the error and keeps the SPY price (Review Focus 2); "Seasoned trade" is collapsed by default and, when opened, sends a contract with the entered reference level.
- [ ] **Step 3: Run** — Expected: FAIL. **Step 4: Implement.** Use native form controls with visible labels; number inputs show units (%, years).
- [ ] **Step 5: Run** — Expected: PASS. **Commit** "Build the pricing screen".

### Task 7: Detail tabs

**Files:**
- Create: `src/components/DetailTabs/*`, `ValueBreakdown/*`, `Convergence/*`, `RiskPanel/*`, `SpotVolGrid/*`

**Interfaces:**
- Consumes: `useDiagnostics`, `useRisk`, `standardMoves`, formatters.
- Behaviour: an accessible tablist (arrow keys move focus). Diagnostics load when the first tab opens (it opens by default); risk loads only when the Risk tab opens.
  - Value breakdown: horizontal bars of expected PV for "Coupons", "Early redemption", "Protected maturity", "Loss at maturity", each labelled with its value; summary: "{largest} contributes {share}% of the price."
  - Convergence: the estimate as a line with its 95% band against paths (log x-axis); summary: "The estimate moves by {Δ} between {first} and {last} paths."
  - Risk: a table with Move · Price change · Std. error · Resolved (✓, or "within noise"), then the spot/volatility grid. The grid is hand-built SVG: price in each cell, colour = change against the base price on a light-centred diverging scale, rows −5 / 0 / +5 vol points, columns −20 … +20% spot.

- [ ] **Step 1: Load the `dataviz` skill.** **Step 2: Write failing tests:** the four component labels render with values from a fixture; the Risk tab makes no risk request until it is opened; the grid's centre cell, at zero change, uses the neutral colour token; each chart renders its summary sentence.
- [ ] **Step 3: Run** — Expected: FAIL. **Step 4: Implement.** **Step 5: Run** — Expected: PASS. **Commit** "Add value, convergence and risk views".

### Task 8: Reproduce this run, and How it works

**Files:**
- Create: `src/components/ReproducePanel/*`; fill `src/pages/HowItWorksPage.tsx`; copy `docs/figures/surrogate-vs-monte-carlo.svg` to `web/public/`

**Interfaces:**
- `ReproducePanel`: a small link under the price card. It opens a dialog showing contract id, market id, seed and paths, and a "Download JSON" button. The file holds the exact request body and the response, named `ml-pricer-{contract_id prefix 12}.json`.
- How it works: three short sections, under 400 words in total.
  1. **The note:** what a Phoenix pays, with a small static SVG of the barrier ladder.
  2. **Monte Carlo:** simulate paths, apply the rules, average, report the error.
  3. **Can ML do it faster?** The cost-study chart and a two-sentence finding taken from the README.
  - A "Back to the pricer" link.

- [ ] **Step 1: Write failing tests:** the dialog shows the contract id from the response; the downloaded blob parses as JSON and contains `request` and `response`; the How it works page contains all three section headings and the figure's alt text.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS. **Commit** "Add run reproduction and the How it works page".

### Task 9: Browser tests

**Files:**
- Create: `web/playwright.config.ts`, `web/e2e/pricer.spec.ts`, `web/e2e/fixtures/*.json`
- Modify: the CI `web` job runs `npx playwright install --with-deps chromium` and `npm run e2e`

**Interfaces:**
- Playwright serves `vite preview` and mocks the API with `page.route` using recorded fixtures.

- [ ] **Step 1: Write the tests:**
  - the first load shows a price, "± … (95%)" and "paths" within 3 s;
  - the Risk tab shows five rows;
  - an axe scan of `/` and `/how-it-works` reports no serious or critical violations;
  - at 390 × 844 the page has no horizontal scroll (`scrollWidth <= clientWidth`) and the price card sits above the tabs (Review Focus 5);
  - a 503 on price shows the busy message.
- [ ] **Step 2: Run** `npm run e2e` — Expected: PASS once Tasks 6–8 are in (fix any failures found).
- [ ] **Step 3: Commit** "Add browser tests for the pricer".

### Task 10: Container, Compose and deployment checks

**Files:**
- Rewrite: `Dockerfile.frontend`; create `web/nginx/default.conf.template`
- Modify: `docker-compose.yml`, `.github/workflows/ci.yml` (containers job), `.github/workflows/production-smoke.yml`, `.dockerignore`

**Interfaces:**
- `Dockerfile.frontend`:
  - stage 1 is `node:22-alpine`, with `ARG VITE_API_URL=https://aish-ml-pricer-backend.up.railway.app`, then `npm ci` and `npm run build`;
  - stage 2 is `nginxinc/nginx-unprivileged:alpine`, which copies `dist/` and sets `ENV PORT=8501` and `ENV API_ORIGIN=https://aish-ml-pricer-backend.up.railway.app`. The template uses `listen ${PORT};`. envsubst has no defaults syntax, and Railway overrides `PORT`. It substitutes only defined variables, so nginx's own `$uri` is untouched;
  - a `HEALTHCHECK` on `/`.
- nginx:
  - SPA fallback `try_files $uri /index.html`;
  - `Cache-Control: public, max-age=31536000, immutable` for `/assets/`, `no-cache` for `index.html`;
  - headers `Content-Security-Policy: default-src 'self'; connect-src 'self' ${API_ORIGIN}; img-src 'self' data:; style-src 'self' 'unsafe-inline'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`.
- Compose: the frontend builds with `VITE_API_URL=http://localhost:8000` and `API_ORIGIN=http://localhost:8000`.

- [ ] **Step 1:** `docker compose build && docker compose up -d`, then check that `curl -s localhost:8501/` returns the app shell, `curl -sI localhost:8501/how-it-works` returns 200, and the browser at `http://localhost:8501` prices. If Docker cannot run locally, rely on the CI containers job and say so.
- [ ] **Step 2:** In the CI containers job, replace the Streamlit health probe with `curl -fsS http://localhost:8501/ | grep -q 'id="root"'` after `docker compose up -d`. In production smoke, replace the `streamlit` body check with the same root-element check, plus a CORS preflight to the backend from the frontend origin that expects `access-control-allow-origin`.
- [ ] **Step 3: Commit** "Serve the web app from nginx".

### Task 11: Remove Streamlit and update the docs

**Files:**
- Delete: `app/ui/`, `app/frontend.py`, `app/frontend_support.py`, `.streamlit/`, `requirements/frontend.lock`, `unittests/test_frontend_*.py`, `docs/quant-workspace-v1.md`
- Modify: `pyproject.toml` (drop the `frontend` extra), `requirements.txt`, the `ci.yml` lockfile loop and install line, `README.md` (architecture, run locally, repo map, spec list), `docs/DOCKER_WINDOWS.md`; create `docs/web-app.md` (layout, local dev, tests, deployment)

- [ ] **Step 1:** `git grep -n "streamlit\|app\.ui\|frontend_support\|\[frontend\]\|frontend.lock"` — Expected: no hits outside deleted files once done.
- [ ] **Step 2:** Run all Python and web checks — Expected: PASS.
- [ ] **Step 3: Commit** "Remove the Streamlit workspace".
