import type { BasketMarket, WorstOfRequest } from "../api/types";
import { SAVED_BASKET_MARKET } from "../fixtures/basketMarket";

export type Observations = WorstOfRequest["note"]["observations"];
export type BasketAccuracy = 0.002 | 0.001 | 0.0005;

/** Typed fields stay raw text, so a field can be cleared and retyped. */
interface StockFields {
  symbol: string;
  volPct: string;
  dividendPct: string;
}

export interface BasketValues {
  observations: Observations;
  autocallPct: string;
  couponBarrierPct: string;
  couponRatePct: string;
  knockInPct: string;
  memory: boolean;
  stocks: StockFields[];
  correlation: string;
  ratePct: string;
  accuracy: BasketAccuracy;
  /** When the live market in use was built; null on the saved one. */
  liveAsOf: string | null;
}

export type BasketNumber =
  | "autocallPct"
  | "couponBarrierPct"
  | "couponRatePct"
  | "knockInPct"
  | "correlation"
  | "ratePct";

export interface BasketInputs {
  observations: Observations;
  memory: boolean;
  accuracy: BasketAccuracy;
  numbers: Record<BasketNumber, number>;
  stocks: { symbol: string; volPct: number; dividendPct: number }[];
}

export const MIN_STOCKS = 2;
export const MAX_STOCKS = 10;
const SEED = 42;
/** The API's longest. The plain engine needs it on large baskets. */
export const DEADLINE_MS = 2000;

export const PRESETS: { label: string; symbols: string[] }[] = [
  { label: "3 technology stocks", symbols: ["MSFT", "AMZN", "META"] },
  { label: "5 stocks from 5 sectors", symbols: ["AAPL", "JPM", "XOM", "JNJ", "WMT"] },
  {
    label: "10 large companies",
    symbols: ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "JPM", "XOM", "JNJ", "WMT", "DIS"],
  },
];

/** A fraction as percent text, without floating-point tails ("35.1"). */
const toPct = (fraction: number, digits: number) => String(+(fraction * 100).toFixed(digits));

function savedStock(symbol: string): StockFields {
  const stock = SAVED_BASKET_MARKET.stocks.find((s) => s.symbol === symbol)!;
  return {
    symbol,
    volPct: toPct(stock.volatility, 1),
    dividendPct: toPct(stock.dividend_yield, 2),
  };
}

/** The mean over all pairs, from the saved table. */
export function averageCorrelation(symbols: string[]): number {
  const at = symbols.map((s) => SAVED_BASKET_MARKET.stocks.findIndex((x) => x.symbol === s));
  const pairs = at.flatMap((i, n) =>
    at.slice(n + 1).map((j) => SAVED_BASKET_MARKET.correlations[i]![j]!),
  );
  return pairs.reduce((sum, c) => sum + c, 0) / pairs.length;
}

/** The model takes 0 to 0.9, so a basket whose stocks moved apart starts at 0. */
const correlationText = (value: number) => String(+Math.min(0.9, Math.max(0, value)).toFixed(2));

/** The same note on these stocks, all at their saved numbers. */
export function startBasket(values: BasketValues, symbols: string[]): BasketValues {
  return {
    ...values,
    stocks: symbols.map(savedStock),
    correlation: correlationText(averageCorrelation(symbols)),
    ratePct: toPct(SAVED_BASKET_MARKET.risk_free_rate, 2),
    liveAsOf: null,
  };
}

/** Live and saved numbers are never mixed: changing a live basket goes back to saved ones. */
function withStocks(values: BasketValues, stocks: StockFields[]): BasketValues {
  const symbols = stocks.map((s) => s.symbol);
  if (values.liveAsOf) return startBasket(values, symbols);
  return { ...values, stocks, correlation: correlationText(averageCorrelation(symbols)) };
}

export function addStock(values: BasketValues, symbol: string): BasketValues {
  return withStocks(values, [...values.stocks, savedStock(symbol)]);
}

export function removeStock(values: BasketValues, symbol: string): BasketValues {
  return withStocks(
    values,
    values.stocks.filter((s) => s.symbol !== symbol),
  );
}

export function applyMarket(values: BasketValues, market: BasketMarket): BasketValues {
  return {
    ...values,
    stocks: market.stocks.map((s) => ({
      symbol: s.symbol,
      volPct: toPct(s.volatility, 1),
      dividendPct: toPct(s.dividend_yield, 2),
    })),
    correlation: correlationText(market.correlation),
    ratePct: toPct(market.risk_free_rate, 2),
    liveAsOf: market.as_of,
  };
}

export const DEFAULT_BASKET: BasketValues = startBasket(
  {
    observations: 4,
    autocallPct: "100",
    couponBarrierPct: "70",
    couponRatePct: "3",
    knockInPct: "60",
    memory: true,
    stocks: [],
    correlation: "",
    ratePct: "",
    accuracy: 0.0005,
    liveAsOf: null,
  },
  PRESETS[0]!.symbols,
);

/** Empty text is NaN, not 0, so validation asks for a number. */
const toNumber = (raw: string) => (raw.trim() === "" ? NaN : Number(raw));

export function parseBasket(v: BasketValues): BasketInputs {
  return {
    observations: v.observations,
    memory: v.memory,
    accuracy: v.accuracy,
    numbers: {
      autocallPct: toNumber(v.autocallPct),
      couponBarrierPct: toNumber(v.couponBarrierPct),
      couponRatePct: toNumber(v.couponRatePct),
      knockInPct: toNumber(v.knockInPct),
      correlation: toNumber(v.correlation),
      ratePct: toNumber(v.ratePct),
    },
    stocks: v.stocks.map((s) => ({
      symbol: s.symbol,
      volPct: toNumber(s.volPct),
      dividendPct: toNumber(s.dividendPct),
    })),
  };
}

/** What the network was trained and audited on. The server refuses anything outside. */
const RANGES = {
  autocallPct: [90, 110],
  couponBarrierPct: [50, 100],
  couponRatePct: [0.5, 5],
  knockInPct: [40, 80],
  ratePct: [0, 6],
  correlation: [0, 0.9],
  volPct: [10, 80],
  dividendPct: [0, 5],
} as const;

function outside(field: keyof typeof RANGES, value: number): string | null {
  const [low, high] = RANGES[field];
  if (!Number.isFinite(value)) return "Enter a number";
  if (value >= low && value <= high) return null;
  const unit = field === "correlation" ? "" : "%";
  return `Must be ${low}${unit} to ${high}${unit}`;
}

/** Field name to message; a stock's fields are "MSFT-volPct". Empty means valid. */
export function validateBasket({ numbers, stocks }: BasketInputs): Record<string, string> {
  const errors: Record<string, string> = {};
  const check = (key: string, field: keyof typeof RANGES, value: number) => {
    const message = outside(field, value);
    if (message) errors[key] = message;
  };
  for (const [field, value] of Object.entries(numbers)) {
    check(field, field as keyof typeof RANGES, value);
  }
  for (const stock of stocks) {
    check(`${stock.symbol}-volPct`, "volPct", stock.volPct);
    check(`${stock.symbol}-dividendPct`, "dividendPct", stock.dividendPct);
  }
  if (!errors.couponBarrierPct && numbers.couponBarrierPct > numbers.autocallPct) {
    errors.couponBarrierPct = "Must be at or below the autocall level";
  }
  if (!errors.knockInPct && numbers.knockInPct > numbers.couponBarrierPct) {
    errors.knockInPct = "Must be at or below the coupon barrier";
  }
  return errors;
}

/** Percent to fraction, without tails such as 0.35100000000000003. */
const fraction = (pct: number) => +(pct / 100).toFixed(8);

/** The exact body sent. Only `use_ml` differs between a note's two runs. */
export function worstOfRequest(b: BasketInputs, useMl: boolean): WorstOfRequest {
  return {
    note: {
      observations: b.observations,
      autocall_barrier_frac: fraction(b.numbers.autocallPct),
      coupon_barrier_frac: fraction(b.numbers.couponBarrierPct),
      coupon_rate: fraction(b.numbers.couponRatePct),
      knock_in_frac: fraction(b.numbers.knockInPct),
      memory_coupon: b.memory,
    },
    stocks: b.stocks.map((s) => ({
      symbol: s.symbol,
      volatility: fraction(s.volPct),
      dividend_yield: fraction(s.dividendPct),
    })),
    correlation: b.numbers.correlation,
    risk_free_rate: fraction(b.numbers.ratePct),
    accuracy: { half_width: b.accuracy, deadline_ms: DEADLINE_MS },
    use_ml: useMl,
    seed: SEED,
  };
}
