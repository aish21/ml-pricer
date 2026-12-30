import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import type { PricedRun } from "../pages/usePricerState";
import { apiPost } from "./client";
import type {
  BasketMarket,
  ContractInput,
  Diagnostics,
  DiagnosticsRequest,
  MarketEcho,
  MarketInput,
  PriceRequest,
  PriceResult,
  ResearchMarketRequest,
  RiskRequest,
  RiskResult,
  UnderlierType,
  WorstOfRequest,
  WorstOfResult,
} from "./types";

const SEED = 42;
/** The compute budget of an accuracy request; fixed, and not shown. */
const DEADLINE_MS = 1000;
const MAX_DIAGNOSTIC_PATHS = 5000;
/** Today's largest risk run, so the Greeks are no noisier than before. */
const MAX_RISK_PATHS = 10_000;
const RESEARCH_MATURITY_YEARS = 2;
const SPOT_SHOCKS_PCT = [-20, -10, 0, 10, 20];
const VOLATILITY_SHOCKS_ABS = [-0.05, 0, 0.05];

// Each builder returns the exact body that is sent, and the query key holds it.

/** Asks for a price to within `halfWidth` (95%), not for a path count. */
export function priceRequest(
  market: MarketInput,
  contract: ContractInput,
  halfWidth: number,
): PriceRequest {
  return {
    market,
    contract,
    seed: SEED,
    accuracy: { half_width: halfWidth, deadline_ms: DEADLINE_MS },
  };
}

/** `pathsUsed` is the paths the price on screen took; details run on a capped reference run. */
export function diagnosticsRequest(
  market: MarketInput,
  contract: ContractInput,
  pathsUsed: number,
): DiagnosticsRequest {
  return {
    market,
    contract,
    n_paths: Math.min(pathsUsed, MAX_DIAGNOSTIC_PATHS),
    seed: SEED,
    spot_shocks_pct: SPOT_SHOCKS_PCT,
    volatility_shocks_abs: VOLATILITY_SHOCKS_ABS,
  };
}

/** The server's default bumps are the standard moves, so none are sent. */
export function riskRequest(
  market: MarketInput,
  contract: ContractInput,
  pathsUsed: number,
): RiskRequest {
  return { market, contract, n_paths: Math.min(pathsUsed, MAX_RISK_PATHS), seed: SEED };
}

export function researchMarketRequest(
  symbol: string,
  type: UnderlierType,
): ResearchMarketRequest {
  return {
    market: { symbol, underlier_type: type, currency: "USD" },
    maturity_years: RESEARCH_MATURITY_YEARS,
  };
}

export function usePrice(market: MarketInput, contract: ContractInput, halfWidth: number) {
  const request = priceRequest(market, contract, halfWidth);
  return useQuery({
    queryKey: ["price", request],
    queryFn: async ({ signal }) =>
      (await apiPost<{ result: PriceResult }>("/api/v2/phoenix/price", request, signal)).result,
    // A fixed seed makes the answer final: coming back to the page reuses it.
    staleTime: Infinity,
    placeholderData: keepPreviousData,
  });
}

/**
 * Diagnostics for the run on screen, keyed by its request and the paths it used, so
 * the statistics never belong to a newer or older run. Nothing is fetched while
 * `run` is null. The last run's diagnostics stay, as placeholder data, while the
 * next run's load.
 */
export function useDiagnostics(run: PricedRun | null) {
  const request =
    run === null
      ? null
      : diagnosticsRequest(run.request.market, run.request.contract, run.result.n_paths);
  return useQuery({
    queryKey: ["diagnostics", request],
    queryFn: async ({ signal }) =>
      (
        await apiPost<{ diagnostics: Diagnostics }>(
          "/api/v2/phoenix/diagnostics",
          request,
          signal,
        )
      ).diagnostics,
    staleTime: Infinity,
    placeholderData: keepPreviousData,
    enabled: request !== null,
  });
}

export function useRisk(
  market: MarketInput,
  contract: ContractInput,
  pathsUsed: number,
  enabled: boolean,
) {
  const request = riskRequest(market, contract, pathsUsed);
  return useQuery({
    queryKey: ["risk", request],
    queryFn: async ({ signal }) =>
      (await apiPost<{ result: RiskResult }>("/api/v2/phoenix/risk", request, signal)).result,
    // No placeholder: Greeks for another run must never sit beside this run's price.
    // A fixed seed makes the answer final: reopening the Risk tab reuses it.
    staleTime: Infinity,
    enabled,
  });
}

/**
 * `symbol` is null while the bundled saved market is selected; nothing is fetched
 * and no data is returned. No placeholder: a market switch shows loading, not
 * the previous symbol's market.
 */
export function useResearchMarket(symbol: string | null, type: UnderlierType) {
  const request = symbol === null ? null : researchMarketRequest(symbol, type);
  return useQuery({
    queryKey: ["research-market", request],
    queryFn: async ({ signal }) =>
      (
        await apiPost<{ market_term_structure: MarketEcho }>(
          "/api/v2/market-data/research-term-structure",
          request,
          signal,
        )
      ).market_term_structure,
    staleTime: Infinity,
    enabled: request !== null,
  });
}

export const WORST_OF_PRICE = "worst-of-price";

/** While disabled it still returns this request's answer if there is one. */
export function useWorstOfPrice(request: WorstOfRequest, enabled: boolean) {
  return useQuery({
    queryKey: [WORST_OF_PRICE, request],
    queryFn: async ({ signal }) =>
      (await apiPost<{ result: WorstOfResult }>("/api/v2/worst-of/price", request, signal)).result,
    staleTime: Infinity,
    enabled,
  });
}

/** Live volatilities, dividends, rate and average correlation, fetched when asked for. */
export function useBasketMarket(onBuilt: (market: BasketMarket) => void) {
  return useMutation({
    mutationFn: async (symbols: string[]) =>
      (
        await apiPost<{ market: BasketMarket }>(
          "/api/v2/worst-of/market",
          { symbols },
          new AbortController().signal,
        )
      ).market,
    onSuccess: onBuilt,
  });
}
