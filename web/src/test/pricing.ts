import { http, HttpResponse } from "msw";
import type { PriceRequest, PriceResult } from "../api/types";
import { server } from "./server";

export const API = "http://api.test/api/v2";

export const PRICE = 0.982;
/** 1.96 × this is 0.0019, the interval half-width the card shows: inside the ±0.002 default. */
export const STANDARD_ERROR = 0.00097;
export const LATENCY_MS = 412;
export const PATHS_USED = 12_288;

interface Outcome {
  price?: number;
  n_paths?: number;
  standard_error?: number;
  stopped_by?: "target" | "deadline" | "path_cap";
}

/** The adaptive engine's answer to `body`; by default it meets the target on 12,288 paths. */
export function adaptiveResult(body: PriceRequest, outcome: Outcome = {}): PriceResult {
  const {
    price = PRICE,
    n_paths = PATHS_USED,
    standard_error = STANDARD_ERROR,
    stopped_by = "target",
  } = outcome;
  const halfWidth = 1.96 * standard_error;
  const target = body.accuracy!.half_width;
  return {
    pricing_method: "monte_carlo_adaptive",
    price,
    standard_error,
    confidence_interval: [price - halfWidth, price + halfWidth],
    n_paths,
    latency_ms: LATENCY_MS,
    seed: body.seed,
    contract: body.contract as PriceResult["contract"],
    market_term_structure: body.market as PriceResult["market_term_structure"],
    accuracy: {
      target_half_width: target,
      achieved_half_width: halfWidth,
      target_met: halfWidth <= target,
      stopped_by,
      n_paths,
      batches: 3,
      deadline_ms: body.accuracy!.deadline_ms,
      queued_ms: 0,
      elapsed_ms: LATENCY_MS - 2,
      engine_version: "phoenix-fast-mc-v1",
    },
  };
}

export interface PricingCalls {
  price: PriceRequest[];
  diagnostics: number;
}

/** Answers price and diagnostics requests and records the price bodies. */
export function mockPricingApi(): PricingCalls {
  const calls: PricingCalls = { price: [], diagnostics: 0 };
  server.use(
    http.post(`${API}/phoenix/price`, async ({ request }) => {
      const body = (await request.json()) as PriceRequest;
      calls.price.push(body);
      return HttpResponse.json({ status: "success", result: adaptiveResult(body) });
    }),
    http.post(`${API}/phoenix/diagnostics`, () => {
      calls.diagnostics += 1;
      return HttpResponse.json({ status: "success", diagnostics: diagnosticsBody(0.66) });
    }),
  );
  return calls;
}

/** A diagnostics answer whose chance of autocall tells one run's statistics from another's. */
export function diagnosticsBody(autocallProbability: number) {
  return {
    diagnostic_id: "test",
    base: { price: PRICE, standard_error: STANDARD_ERROR },
    cashflows: {
      autocall_probability: autocallProbability,
      downside_probability: 0.06,
      expected_coupon_count: 1.3,
      components: [],
    },
    convergence: [],
    surface: { cells: [], spot_shocks_pct: [], volatility_shocks_abs: [] },
  };
}
