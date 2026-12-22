import { http, HttpResponse } from "msw";
import type { PriceRequest } from "../api/types";
import { server } from "./server";

export const API = "http://api.test/api/v2";

export const PRICE = 0.982;
/** 1.96 × this is 0.0036, the interval half-width the card shows. */
export const STANDARD_ERROR = 0.0018367;
export const LATENCY_MS = 412;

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
      return HttpResponse.json({
        status: "success",
        result: {
          price: PRICE,
          standard_error: STANDARD_ERROR,
          confidence_interval: [PRICE - 1.96 * STANDARD_ERROR, PRICE + 1.96 * STANDARD_ERROR],
          n_paths: body.n_paths,
          latency_ms: LATENCY_MS,
          seed: body.seed,
          contract: body.contract,
          market_term_structure: body.market,
        },
      });
    }),
    http.post(`${API}/phoenix/diagnostics`, () => {
      calls.diagnostics += 1;
      return HttpResponse.json({
        status: "success",
        diagnostics: {
          diagnostic_id: "test",
          base: { price: PRICE, standard_error: STANDARD_ERROR },
          cashflows: {
            autocall_probability: 0.66,
            downside_probability: 0.06,
            expected_coupon_count: 1.3,
            components: [],
          },
          convergence: [],
          surface: { cells: [], spot_shocks_pct: [], volatility_shocks_abs: [] },
        },
      });
    }),
  );
  return calls;
}
