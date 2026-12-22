# Web frontend design

Approved 2026-12-22. Replaces the Streamlit workspace with a React and
TypeScript single-page app on the existing `/api/v2` API.

## Why

The Streamlit app does too much: two modes, a five-step lesson, five result
tabs, and internals on the main screen. A first-time visitor, often a
recruiter with a minute to spare, cannot tell what the product does. It also
hits Streamlit's limits: truncated metric cards, overlapping chart labels,
toolbars over titles, and 1,372 lines of CSS overrides.

Success is a 30-second visit that shows two things: what the product does
(prices a path-dependent note, with an honest error bar), and that it is
well engineered.

## Goals

- One screen that opens already priced, with the price and its uncertainty
  first.
- Simple, clean and professional; plain language, no beginner voice.
- A typed, tested frontend that reads as real frontend engineering.
- Room for step 3 (accuracy-budgeted pricing): the price card will later
  show the requested tolerance, the engine that answered and its achieved
  error.

## Non-goals

- Accounts, saved runs, authentication.
- A separate learning mode. Teaching moves to one short page.
- New pricing features. The UI uses the API as it stands.

## Anti-goals

- Waiting on Yahoo before the first price appears.
- Internals (hashes, JSON, version strings) on the main screen.
- Charts that compare quantities in different units.

## Approaches considered

| Approach | Trade-off | Decision |
| --- | --- | --- |
| Simplify the Streamlit app | Quickest, but keeps Streamlit's layout limits and shows little frontend engineering | Rejected |
| Server-rendered pages from FastAPI | One deployable, but weak interactivity for live re-pricing and charts | Rejected |
| React + TypeScript SPA on `/api/v2` | More work; typed client, components, tests, and the best base for step 3 | **Chosen** |

## The screen

```text
ML Pricer — Monte Carlo pricing for Phoenix autocallables       [How it works] [GitHub]
┌ Note ───────────────┐  ┌ Price ────────────────────────────────────────┐
│ Underlier  [SPY ▾]  │  │  0.9820  ± 0.0036 (95%)   2,000 paths · 0.4 s │
│ Maturity   [1y ▾]   │  │  Autocall 66%   Loss 6%   Coupons paid 1.3    │
│ Checks     [6 ▾]    │  ├───────────────────────────────────────────────┤
│ Autocall   105%     │  │ [Value breakdown] [Convergence] [Risk]        │
│ Coupon     100% 2%  │  │   one chart per tab, one sentence beneath it  │
│ Knock-in    70%     │  └───────────────────────────────────────────────┘
│ ▸ Seasoned trade    │
└─────────────────────┘
```

- **Opens priced.** A frozen market snapshot ships with the app, so the first
  price needs one fast API call and nothing from Yahoo. The market label says
  it is a saved market and its date.
- **Live market on demand.** Picking an underlier builds today's market
  through `POST /api/v2/market-data/research-term-structure` (about 5 s), with
  a loading state. If it fails, the error says so and the previous market
  stays.
- **Re-prices as you edit**, debounced, with stale requests cancelled. The
  price card shows the price, its 95% interval, paths, and time taken.
- **Seasoned trade** is collapsed by default: reference level, prior knock-in,
  coupon memory with missed coupons, and a final autocall barrier for a
  step-down.
- **Tabs** load their data when opened:
  - Value breakdown: expected present value of coupons, early redemption,
    protected maturity, and downside redemption.
  - Convergence: the estimate and its band as paths grow.
  - Risk: Greeks as the price change for a standard move (spot 1%,
    volatility 1 point, rates 10 bp, dividends 10 bp) with standard errors,
    plus the spot/volatility price grid on a light-centred diverging scale.
- **Reproduce this run** is a small link that opens the contract id, market
  id and seed, with a JSON download.
- **How it works** is a separate short page: the payoff in one picture, Monte
  Carlo in one paragraph, and the ML cost-study finding in one chart.

## How it is built

- React, TypeScript (strict) and Vite, in `web/`.
- API types generated from the backend's OpenAPI schema; CI fails if the
  checked-in types are stale.
- TanStack Query for requests: caching, cancellation, and loading states.
- CSS modules on a small set of design tokens; no UI kit.
- A small charting library for the charts; every chart has a text summary.
- Vitest and Testing Library for units; Playwright for browser tests against
  a mocked API in CI.
- Responsive down to phone width; WCAG AA contrast; keyboard reachable.
- Served as static files from a small web-server container on the existing
  Railway frontend service.
- The backend allows cross-origin calls from configured origins only
  (`CORS_ALLOWED_ORIGINS`, empty by default). Rate limits now apply per
  visitor, since browsers call the API directly.
- When the new app covers the old one, the Streamlit code, its tests,
  lockfile and dependencies are deleted.

## Left to the builder

Component structure, the charting library, the web server, debounce timing,
and copy, within the rules above.
