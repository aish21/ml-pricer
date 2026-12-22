import { priceRequest } from "../api/queries";
import type { Diagnostics, MarketInput, PriceResult, RiskResult } from "../api/types";
import { buildContract, DEFAULT_NOTE } from "../domain/note";
import type { PricedRun } from "../pages/usePricerState";

// Rounded from the API's answer for the default note on the saved SPY market.

export const BASE_PRICE = 1.079;

const SURFACE_ROWS: Record<number, number[][]> = {
  // vol shock: [price, price_change, standard_error] for spot -20, -10, 0, +10, +20%
  [-0.05]: [
    [1.0956, 0.0166, 0.0043],
    [1.1312, 0.0522, 0.0026],
    [1.1009, 0.0219, 0.0017],
    [1.0686, -0.0104, 0.0009],
    [1.0577, -0.0213, 0.0004],
  ],
  0: [
    [1.0171, -0.0619, 0.0055],
    [1.0717, -0.0073, 0.0035],
    [1.079, 0, 0.0026],
    [1.0702, -0.0088, 0.0016],
    [1.0615, -0.0175, 0.0009],
  ],
  0.05: [
    [0.948, -0.131, 0.0068],
    [1.0164, -0.0626, 0.0049],
    [1.0449, -0.0341, 0.0036],
    [1.0578, -0.0212, 0.0025],
    [1.0584, -0.0206, 0.0016],
  ],
};

const SPOT_SHOCKS = [-20, -10, 0, 10, 20];
const VOL_SHOCKS = [-0.05, 0, 0.05];

export const DIAGNOSTICS: Diagnostics = {
  diagnostic_id: "test",
  base: {
    price: BASE_PRICE,
    standard_error: 0.0026,
    confidence_interval_low: BASE_PRICE - 1.96 * 0.0026,
    confidence_interval_high: BASE_PRICE + 1.96 * 0.0026,
  },
  cashflows: {
    autocall_probability: 0.766,
    downside_probability: 0.0625,
    expected_coupon_count: 1.9455,
    components: [
      { component: "coupon_pv", expected_pv: 0.1491, standard_error: 0.0019 },
      { component: "autocall_principal_pv", expected_pv: 0.7389, standard_error: 0.0091 },
      { component: "maturity_protected_pv", expected_pv: 0.1558, standard_error: 0.0077 },
      { component: "maturity_downside_pv", expected_pv: 0.0352, standard_error: 0.0031 },
    ],
  },
  convergence: [
    [100, 1.0915, 0.0104],
    [250, 1.083, 0.0072],
    [500, 1.0821, 0.0049],
    [1000, 1.0809, 0.0036],
    [2000, 1.079, 0.0026],
  ].map(([n_paths, price, standard_error]) => ({
    n_paths: n_paths!,
    price: price!,
    standard_error: standard_error!,
    confidence_interval_low: price! - 1.96 * standard_error!,
    confidence_interval_high: price! + 1.96 * standard_error!,
  })),
  surface: {
    spot_shocks_pct: SPOT_SHOCKS,
    volatility_shocks_abs: VOL_SHOCKS,
    cells: VOL_SHOCKS.flatMap((vol) =>
      SURFACE_ROWS[vol]!.map(([price, price_change, standard_error], i) => ({
        spot_shock_pct: SPOT_SHOCKS[i]!,
        volatility_shock_abs: vol,
        price: price!,
        price_change: price_change!,
        standard_error: standard_error!,
      })),
    ),
  },
};

function sensitivity(value: number, standardError: number, resolved: boolean, units: string) {
  return { value, standard_error: standardError, statistically_resolved_95pct: resolved, units };
}

/** On a spot of 100: delta 0.01 per unit is +0.0100 for a 1% move. */
export const RISK: RiskResult = {
  risk_id: "test",
  base_valuation: { price: BASE_PRICE, standard_error: 0.0026 },
  sensitivities: {
    delta: sensitivity(-0.001, 0.0002, true, "price per 1 currency unit of spot"),
    gamma: sensitivity(0.00002, 0.0001, false, "price per squared currency unit of spot"),
    vega: sensitivity(-0.0059, 0.0007, true, "price change per 1 volatility point"),
    rho: sensitivity(-0.0112, 0.0012, true, "price change per 100 basis points of rates"),
    dividend_rho: sensitivity(
      0.0003,
      0.0012,
      false,
      "price change per 100 basis points of dividend yield",
    ),
  },
} as RiskResult;

const MARKET: MarketInput = {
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

/**
 * An adaptive run at the default accuracy on a spot of 100, so a 1% spot move is one unit of
 * spot. `pathsUsed` is the paths the engine took to reach the target.
 */
export function makeRun(pathsUsed = 12_288): PricedRun {
  const request = priceRequest(MARKET, buildContract(DEFAULT_NOTE, 100), DEFAULT_NOTE.accuracy);
  return {
    request,
    result: {
      pricing_method: "monte_carlo_adaptive",
      price: BASE_PRICE,
      n_paths: pathsUsed,
    } as PriceResult,
  };
}
