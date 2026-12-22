export interface Underlier {
  symbol: string;
  name: string;
  type: "etf" | "equity";
}

/** The shadow campaign's universe, known to calibrate at two years. */
export const UNDERLIERS: readonly Underlier[] = [
  { symbol: "SPY", name: "SPDR S&P 500 ETF", type: "etf" },
  { symbol: "QQQ", name: "Invesco QQQ Trust", type: "etf" },
  { symbol: "SMH", name: "VanEck Semiconductor ETF", type: "etf" },
  { symbol: "GLD", name: "SPDR Gold Shares", type: "etf" },
  { symbol: "TLT", name: "iShares 20+ Year Treasury Bond ETF", type: "etf" },
  { symbol: "USO", name: "United States Oil Fund", type: "etf" },
  { symbol: "MSFT", name: "Microsoft", type: "equity" },
  { symbol: "NVDA", name: "NVIDIA", type: "equity" },
  { symbol: "AMZN", name: "Amazon", type: "equity" },
  { symbol: "META", name: "Meta Platforms", type: "equity" },
  { symbol: "TSLA", name: "Tesla", type: "equity" },
  { symbol: "COIN", name: "Coinbase", type: "equity" },
];
