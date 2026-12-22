import { QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import { delay, http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { describe, expect, it } from "vitest";
import { buildContract, DEFAULT_NOTE } from "../domain/note";
import { server } from "../test/server";
import { createQueryClient } from "./queryClient";
import {
  diagnosticsRequest,
  priceRequest,
  researchMarketRequest,
  riskRequest,
  useDiagnostics,
  usePrice,
  useResearchMarket,
  useRisk,
} from "./queries";
import type { PricedRun } from "../pages/usePricerState";
import type { MarketInput, PriceRequest, PriceResult } from "./types";

const market: MarketInput = {
  schema_version: "equity-market-term-structure-v1",
  symbol: "SPY",
  underlier_type: "etf",
  currency: "USD",
  valuation_time: "2026-01-02T00:00:00Z",
  market_data_time: "2026-01-02T00:00:00Z",
  spot: 100,
  segments: [{ end_time_years: 2, risk_free_rate: 0.04, dividend_yield: 0.01, volatility: 0.2 }],
  calendar: "NYSE",
  day_count: "ACT/365",
  source: "test",
};
const contract = buildContract(DEFAULT_NOTE, 100);
const BUSY = "The pricing service is busy; try again in a moment.";

function makeWrapper() {
  const client = createQueryClient();
  return function Wrapper({ children }: { children: ReactNode }) {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
  };
}

function priceBody(price: number) {
  return { status: "success", result: { price, latency_ms: 12 } };
}

/** A run at the default accuracy that used `pathsUsed` paths. */
function runOf(pathsUsed: number): PricedRun {
  return {
    request: priceRequest(market, contract, 0.002),
    result: { price: 1, n_paths: pathsUsed } as PriceResult,
  };
}

describe("request builders", () => {
  it("builds the price body from the accuracy, with the fixed seed and a 1 s deadline", () => {
    const body = priceRequest(market, contract, 0.002);
    expect(body).toEqual({
      market,
      contract,
      seed: 42,
      accuracy: { half_width: 0.002, deadline_ms: 1000 },
    });
    expect("n_paths" in body).toBe(false);
  });

  it("caps diagnostics paths at 5000 and adds the shock grids", () => {
    const body = diagnosticsRequest(market, contract, 10000);
    expect(body.n_paths).toBe(5000);
    expect(body.spot_shocks_pct).toEqual([-20, -10, 0, 10, 20]);
    expect(body.volatility_shocks_abs).toEqual([-0.05, 0, 0.05]);
    expect(diagnosticsRequest(market, contract, 4_096).n_paths).toBe(4_096);
  });

  it("caps risk paths at 10,000 and omits bumps", () => {
    const body = riskRequest(market, contract, 2000);
    expect(body).toEqual({ market, contract, n_paths: 2000, seed: 42 });
    expect("bumps" in body).toBe(false);
    expect(riskRequest(market, contract, 24_576).n_paths).toBe(10_000);
  });

  it("builds the research market body for a two-year term structure", () => {
    expect(researchMarketRequest("AAPL", "equity")).toEqual({
      market: { symbol: "AAPL", underlier_type: "equity", currency: "USD" },
      maturity_years: 2,
    });
  });
});

describe("usePrice", () => {
  it("returns the result, including the time taken, and sends the builder's body", async () => {
    let sent: unknown;
    server.use(
      http.post("http://api.test/api/v2/phoenix/price", async ({ request }) => {
        sent = await request.json();
        return HttpResponse.json(priceBody(98.5));
      }),
    );
    const { result } = renderHook(() => usePrice(market, contract, 0.002), {
      wrapper: makeWrapper(),
    });
    await waitFor(() => expect(result.current.data).toBeDefined());
    expect(result.current.data).toMatchObject({ price: 98.5, latency_ms: 12 });
    expect(sent).toEqual(priceRequest(market, contract, 0.002));
  });

  it("shows only the newest result when responses arrive out of order", async () => {
    let firstAborted = false;
    server.use(
      http.post("http://api.test/api/v2/phoenix/price", async ({ request }) => {
        const body = (await request.json()) as PriceRequest;
        if (body.accuracy?.half_width === 0.005) {
          request.signal.addEventListener("abort", () => {
            firstAborted = true;
          });
          await delay(250);
          return HttpResponse.json(priceBody(1));
        }
        return HttpResponse.json(priceBody(2));
      }),
    );
    const { result, rerender } = renderHook(
      ({ halfWidth }) => usePrice(market, contract, halfWidth),
      { wrapper: makeWrapper(), initialProps: { halfWidth: 0.005 } },
    );
    // Let the slow first request leave before the inputs change.
    await new Promise((r) => setTimeout(r, 50));
    rerender({ halfWidth: 0.002 });

    await waitFor(() => expect(result.current.data?.price).toBe(2));
    // Wait until the first response would have arrived.
    await new Promise((r) => setTimeout(r, 400));
    expect(result.current.data?.price).toBe(2);
    expect(firstAborted).toBe(true);
  });

  it("keeps the previous result while the next one loads", async () => {
    server.use(
      http.post("http://api.test/api/v2/phoenix/price", async ({ request }) => {
        const body = (await request.json()) as PriceRequest;
        const loose = body.accuracy?.half_width === 0.005;
        if (!loose) await delay(100);
        return HttpResponse.json(priceBody(loose ? 1 : 2));
      }),
    );
    const { result, rerender } = renderHook(
      ({ halfWidth }) => usePrice(market, contract, halfWidth),
      { wrapper: makeWrapper(), initialProps: { halfWidth: 0.005 } },
    );
    await waitFor(() => expect(result.current.data?.price).toBe(1));
    rerender({ halfWidth: 0.002 });
    expect(result.current.data?.price).toBe(1);
    expect(result.current.isPlaceholderData).toBe(true);
    await waitFor(() => expect(result.current.data?.price).toBe(2));
  });
});

describe("usePrice errors", () => {
  function renderPrice() {
    return renderHook(() => usePrice(market, contract, 0.002), { wrapper: makeWrapper() });
  }

  it("surfaces the 422 body message", async () => {
    server.use(
      http.post("http://api.test/api/v2/phoenix/price", () =>
        HttpResponse.json({ status: "error", message: "Bad contract" }, { status: 422 }),
      ),
    );
    const { result } = renderPrice();
    await waitFor(() => expect(result.current.isError).toBe(true));
    expect(result.current.error).toMatchObject({ status: 422, message: "Bad contract" });
  });

  it("surfaces the first detail message of a 422", async () => {
    server.use(
      http.post("http://api.test/api/v2/phoenix/price", () =>
        HttpResponse.json({ detail: [{ msg: "Field required" }] }, { status: 422 }),
      ),
    );
    const { result } = renderPrice();
    await waitFor(() => expect(result.current.isError).toBe(true));
    expect(result.current.error?.message).toBe("Field required");
  });

  it.each([429, 503])("shows the busy message for %i without retrying", async (status) => {
    let calls = 0;
    server.use(
      http.post("http://api.test/api/v2/phoenix/price", () => {
        calls += 1;
        return HttpResponse.json({}, { status });
      }),
    );
    const { result } = renderPrice();
    await waitFor(() => expect(result.current.isError).toBe(true), { timeout: 4000 });
    expect(result.current.error?.message).toBe(BUSY);
    expect(calls).toBe(1);
  });

  it("reports a network failure", async () => {
    server.use(http.post("http://api.test/api/v2/phoenix/price", () => HttpResponse.error()));
    const { result } = renderPrice();
    await waitFor(() => expect(result.current.isError).toBe(true), { timeout: 4000 });
    expect(result.current.error).toMatchObject({
      status: 0,
      message: "The pricing service could not be reached.",
    });
  });

  it("retries a 500 once, then reports it generically", async () => {
    let calls = 0;
    server.use(
      http.post("http://api.test/api/v2/phoenix/price", () => {
        calls += 1;
        return HttpResponse.json({ status: "error", message: "boom" }, { status: 500 });
      }),
    );
    const { result } = renderPrice();
    await waitFor(() => expect(result.current.isError).toBe(true), { timeout: 4000 });
    expect(result.current.error).toMatchObject({
      status: 500,
      message: "The pricing request failed.",
    });
    expect(calls).toBe(2);
  });

  it("does not retry a 422", async () => {
    let calls = 0;
    server.use(
      http.post("http://api.test/api/v2/phoenix/price", () => {
        calls += 1;
        return HttpResponse.json({ status: "error", message: "x" }, { status: 422 });
      }),
    );
    const { result } = renderPrice();
    await waitFor(() => expect(result.current.isError).toBe(true));
    await new Promise((r) => setTimeout(r, 1200));
    expect(calls).toBe(1);
  });
});

describe("useDiagnostics and useRisk", () => {
  it("asks for nothing until a run is on screen, then for that run's diagnostics", async () => {
    const bodies: unknown[] = [];
    server.use(
      http.post("http://api.test/api/v2/phoenix/diagnostics", async ({ request }) => {
        bodies.push(await request.json());
        return HttpResponse.json({ status: "success", diagnostics: { marker: "d" } });
      }),
    );
    const { result, rerender } = renderHook(
      ({ run }: { run: PricedRun | null }) => useDiagnostics(run),
      { wrapper: makeWrapper(), initialProps: { run: null as PricedRun | null } },
    );
    await new Promise((r) => setTimeout(r, 50));
    expect(bodies).toEqual([]);
    rerender({ run: runOf(4_096) });
    await waitFor(() => expect(result.current.data).toEqual({ marker: "d" }));
    expect(bodies).toEqual([diagnosticsRequest(market, contract, 4_096)]);
  });

  it("keeps the last run's diagnostics, marked as placeholder, while the next run's load", async () => {
    server.use(
      http.post("http://api.test/api/v2/phoenix/diagnostics", async ({ request }) => {
        const body = (await request.json()) as { n_paths: number };
        if (body.n_paths === 5000) await delay(100);
        return HttpResponse.json({ status: "success", diagnostics: { paths: body.n_paths } });
      }),
    );
    const { result, rerender } = renderHook(({ run }) => useDiagnostics(run), {
      wrapper: makeWrapper(),
      initialProps: { run: runOf(4_096) },
    });
    await waitFor(() => expect(result.current.data).toEqual({ paths: 4_096 }));
    rerender({ run: runOf(12_288) });
    expect(result.current.data).toEqual({ paths: 4_096 });
    expect(result.current.isPlaceholderData).toBe(true);
    await waitFor(() => expect(result.current.data).toEqual({ paths: 5000 }));
    expect(result.current.isPlaceholderData).toBe(false);
  });

  it("unwraps the risk envelope and respects enabled", async () => {
    let calls = 0;
    server.use(
      http.post("http://api.test/api/v2/phoenix/risk", () => {
        calls += 1;
        return HttpResponse.json({ status: "success", result: { risk_id: "r" } });
      }),
    );
    const { result, rerender } = renderHook(
      ({ on }) => useRisk(market, contract, 2000, on),
      { wrapper: makeWrapper(), initialProps: { on: false } },
    );
    await new Promise((r) => setTimeout(r, 50));
    expect(calls).toBe(0);
    rerender({ on: true });
    await waitFor(() => expect(result.current.data).toMatchObject({ risk_id: "r" }));
  });
});

describe("useResearchMarket", () => {
  it("fetches nothing for the saved market, and returns the market echo otherwise", async () => {
    let calls = 0;
    server.use(
      http.post("http://api.test/api/v2/market-data/research-term-structure", () => {
        calls += 1;
        return HttpResponse.json({
          status: "success",
          market_calibration: {},
          market_term_structure: { symbol: "AAPL" },
        });
      }),
    );
    const { result, rerender } = renderHook(
      ({ symbol }: { symbol: string | null }) => useResearchMarket(symbol, "equity"),
      { wrapper: makeWrapper(), initialProps: { symbol: null as string | null } },
    );
    await new Promise((r) => setTimeout(r, 50));
    expect(calls).toBe(0);
    rerender({ symbol: "AAPL" });
    await waitFor(() => expect(result.current.data).toMatchObject({ symbol: "AAPL" }));
    expect(calls).toBe(1);
    rerender({ symbol: null });
    expect(result.current.data).toBeUndefined();
    expect(result.current.isPlaceholderData).toBe(false);
    expect(calls).toBe(1);
  });
});
