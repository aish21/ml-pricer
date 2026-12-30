import market from "./basket-market.json";

export interface SavedStock {
  symbol: string;
  name: string;
  /** One-year implied volatility, and the past year's dividends over spot. */
  volatility: number;
  dividend_yield: number;
}

/**
 * Sixteen stocks as the market endpoint built them, with every pair's correlation over
 * the past year of daily returns. The page prices on them until live data is asked for.
 */
export const SAVED_BASKET_MARKET: {
  as_of: string;
  risk_free_rate: number;
  stocks: SavedStock[];
  /** In the order of `stocks`. */
  correlations: number[][];
} = market;
