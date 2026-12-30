# Web app

A single-page React and TypeScript app in `web/`. Both pricing pages open already
priced on a saved market, then call the FastAPI `/api/v2` API directly from the
browser. Design: [web frontend spec](design/2026-12-22-web-frontend.md).

## Layout

```text
web/
  src/api/         typed fetch client, TanStack Query hooks, generated schema.d.ts
  src/domain/      pure logic: note inputs and validation, contract building,
                   underliers, Greek standard moves, number formatting
  src/components/  one folder per component (tsx, module.css, test)
  src/pages/       PricerPage, WorstOfPage and HowItWorksPage
  src/fixtures/    the saved SPY market, and 16 stocks with their correlations
  e2e/             Playwright specs, including accessibility and 390 px checks
  nginx/           default.conf.template for the production container
  openapi.json     API schema exported from the backend, checked in
```

## Price requests

The form asks for an accuracy, not a path count: ±0.005, ±0.002 (the default),
±0.001 or ±0.0005, the target 95% half-width. The app sends it as
`accuracy: {half_width, deadline_ms: 1000}` with seed 42; the deadline is fixed
and not shown. The price card shows the achieved half-width, the paths used and
the time taken, and adds a note when the target was not met. Reproduce shows
the request body exactly as sent. How the service meets the target is in
[accuracy-budgeted pricing](accuracy-budgeted-pricing.md).

Statistics and the detail tabs come from separate reference-engine runs on the
same market and contract, keyed to the run on screen: diagnostics use
`min(paths used, 5,000)` paths and the Risk tab `min(paths used, 10,000)`.

## The several-stocks page

`/worst-of` sends `POST /api/v2/worst-of/price` with a 2-second deadline and `use_ml`. Only the way
the switch shows is run. The other keeps its answer if it already ran for exactly the
same terms, so the page compares two runs of one note and claims no speed-up before both exist.
"Use live market data" calls `POST /api/v2/worst-of/market` for volatilities, dividends, the rate and
the average past-year correlation.

## Run locally

With Docker, from the repository root:

```powershell
docker compose up --build
```

Open <http://localhost:8501>. The API is on <http://localhost:8000>.

With the dev server (Node 22), in two terminals:

```powershell
python -m uvicorn app.backend:app --reload --host 127.0.0.1 --port 8000

cd web
npm ci
npm run dev
```

The dev server proxies `/api` and `/health` to `127.0.0.1:8000`, so
`VITE_API_URL` is left unset and no CORS setting is needed.

## Checks

Run from `web/`:

```powershell
npm run lint
npm run typecheck
npm test          # Vitest and Testing Library, API mocked with msw
npm run build
npm run e2e       # Playwright and axe
```

`npm run gen:api` exports the OpenAPI schema with `python -m app.openapi_export`
and regenerates `src/api/schema.d.ts`. CI runs it and fails if `openapi.json`
or `schema.d.ts` differ from what is checked in, so rerun it and commit the
result whenever a response model changes.

## Refreshing the saved market

`src/fixtures/spy-market.json` is the `market_term_structure` field of a live
research-market response. Check that `max_time_years` is at least 2.

```bash
curl -s -X POST https://aish-ml-pricer-backend.up.railway.app/api/v2/market-data/research-term-structure \
  -H 'content-type: application/json' \
  -d '{"market":{"symbol":"SPY","underlier_type":"etf"},"maturity_years":2}' \
  | python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['market_term_structure'], indent=2))" \
  > web/src/fixtures/spy-market.json
```

## Deployment

Railway builds the frontend service from `Dockerfile.frontend`: a Node build
stage, then unprivileged nginx serving `dist/` with security headers.

| Setting | Where | Purpose |
| --- | --- | --- |
| `VITE_API_URL` | build arg | API origin baked into the bundle |
| `API_ORIGIN` | runtime env | Same origin, allowed in the CSP `connect-src` |
| `PORT` | runtime env | nginx listen port; defaults to 8501 |
| `CORS_ALLOWED_ORIGINS` | backend env | The web app's origin; empty disables CORS |

`VITE_API_URL` and `API_ORIGIN` must name the same origin. `Dockerfile.frontend`
defaults both to the production backend, and `Dockerfile.backend` sets
`CORS_ALLOWED_ORIGINS` to the production frontend. `docker-compose.yml`
overrides all three for `localhost`.
