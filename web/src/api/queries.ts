import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { apiPost } from "./client";
import type {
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
} from "./types";

const SEED = 42;
const MAX_DIAGNOSTIC_PATHS = 5000;
const RESEARCH_MATURITY_YEARS = 2;
const SPOT_SHOCKS_PCT = [-20, -10, 0, 10, 20];
const VOLATILITY_SHOCKS_ABS = [-0.05, 0, 0.05];

// Each builder returns the exact body that is sent, and the query key holds it.

export function priceRequest(
  market: MarketInput,
  contract: ContractInput,
  paths: number,
): PriceRequest & { n_paths: number } {
  return { market, contract, n_paths: paths, seed: SEED };
}

export function diagnosticsRequest(
  market: MarketInput,
  contract: ContractInput,
  paths: number,
): DiagnosticsRequest {
  return {
    market,
    contract,
    n_paths: Math.min(paths, MAX_DIAGNOSTIC_PATHS),
    seed: SEED,
    spot_shocks_pct: SPOT_SHOCKS_PCT,
    volatility_shocks_abs: VOLATILITY_SHOCKS_ABS,
  };
}

/** The server's default bumps are the standard moves, so none are sent. */
export function riskRequest(
  market: MarketInput,
  contract: ContractInput,
  paths: number,
): RiskRequest {
  return { market, contract, n_paths: paths, seed: SEED };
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

export function usePrice(market: MarketInput, contract: ContractInput, paths: number) {
  const request = priceRequest(market, contract, paths);
  return useQuery({
    queryKey: ["price", request],
    queryFn: async ({ signal }) =>
      (await apiPost<{ result: PriceResult }>("/api/v2/phoenix/price", request, signal)).result,
    // A fixed seed makes the answer final: coming back to the page reuses it.
    staleTime: Infinity,
    placeholderData: keepPreviousData,
  });
}

export function useDiagnostics(
  market: MarketInput,
  contract: ContractInput,
  paths: number,
  enabled: boolean,
) {
  const request = diagnosticsRequest(market, contract, paths);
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
    enabled,
  });
}

export function useRisk(
  market: MarketInput,
  contract: ContractInput,
  paths: number,
  enabled: boolean,
) {
  const request = riskRequest(market, contract, paths);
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
