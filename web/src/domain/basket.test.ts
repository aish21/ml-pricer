import { describe, expect, it } from "vitest";
import { SAVED_BASKET_MARKET } from "../fixtures/basketMarket";
import {
  addStock,
  applyMarket,
  averageCorrelation,
  DEFAULT_BASKET,
  parseBasket,
  PRESETS,
  removeStock,
  startBasket,
  validateBasket,
  worstOfRequest,
} from "./basket";

const symbols = (values: typeof DEFAULT_BASKET) => values.stocks.map((s) => s.symbol);
const errorsOf = (patch: Partial<typeof DEFAULT_BASKET>) =>
  validateBasket(parseBasket({ ...DEFAULT_BASKET, ...patch }));

describe("saved baskets", () => {
  it("has 3, 5 and 10 stocks, each valid as it stands", () => {
    expect(PRESETS.map((p) => p.symbols.length)).toEqual([3, 5, 10]);
    for (const preset of PRESETS) {
      const basket = startBasket(DEFAULT_BASKET, preset.symbols);
      expect(symbols(basket)).toEqual(preset.symbols);
      expect(validateBasket(parseBasket(basket))).toEqual({});
    }
  });

  it("averages the correlation over the pairs in the basket, not the whole table", () => {
    const at = (s: string) => SAVED_BASKET_MARKET.stocks.findIndex((x) => x.symbol === s);
    const c = SAVED_BASKET_MARKET.correlations;
    const [a, b, d] = [at("MSFT"), at("AMZN"), at("META")];
    expect(averageCorrelation(["MSFT", "AMZN", "META"])).toBeCloseTo(
      (c[a]![b]! + c[a]![d]! + c[b]![d]!) / 3,
    );
  });

  it("starts a basket that moved apart at zero correlation, the lowest allowed", () => {
    expect(averageCorrelation(["NVDA", "PG"])).toBeLessThan(0);
    expect(startBasket(DEFAULT_BASKET, ["NVDA", "PG"]).correlation).toBe("0");
  });
});

describe("changing the basket", () => {
  it("adds a stock at its saved numbers, keeps edits to the others, and resets correlation", () => {
    const edited = {
      ...DEFAULT_BASKET,
      correlation: "0.8",
      stocks: DEFAULT_BASKET.stocks.map((s, i) => (i ? s : { ...s, volPct: "55" })),
    };
    const added = addStock(edited, "JPM");
    expect(symbols(added)).toEqual(["MSFT", "AMZN", "META", "JPM"]);
    expect(added.stocks[0]!.volPct).toBe("55");
    expect(added.stocks[3]!.volPct).toBe("26.2");
    expect(added.correlation).toBe("0.3");
    expect(symbols(removeStock(added, "AMZN"))).toEqual(["MSFT", "META", "JPM"]);
  });

  it("goes back to saved numbers for every stock when a live basket changes", () => {
    const live = applyMarket(DEFAULT_BASKET, {
      as_of: "2027-01-04T15:00:00Z",
      correlation: 0.61234,
      risk_free_rate: 0.0312,
      stocks: DEFAULT_BASKET.stocks.map((s) => ({
        symbol: s.symbol,
        volatility: 0.5,
        dividend_yield: 0.01,
      })),
    });
    expect(live).toMatchObject({ correlation: "0.61", ratePct: "3.12" });
    expect(live.liveAsOf).toBe("2027-01-04T15:00:00Z");
    expect(live.stocks[0]).toEqual({ symbol: "MSFT", volPct: "50", dividendPct: "1" });

    const changed = addStock(live, "JPM");
    expect(changed.liveAsOf).toBeNull();
    expect(changed.stocks[0]!.volPct).toBe("35.1");
  });
});

describe("validateBasket", () => {
  it("accepts the default", () => {
    expect(errorsOf({})).toEqual({});
  });

  it.each([
    [{ autocallPct: "120" }, "autocallPct", "Must be 90% to 110%"],
    [{ couponRatePct: "6" }, "couponRatePct", "Must be 0.5% to 5%"],
    [{ couponBarrierPct: "" }, "couponBarrierPct", "Enter a number"],
    [
      { autocallPct: "95", couponBarrierPct: "98" },
      "couponBarrierPct",
      "Must be at or below the autocall level",
    ],
    [{ knockInPct: "75" }, "knockInPct", "Must be at or below the coupon barrier"],
    [{ correlation: "0.95" }, "correlation", "Must be 0 to 0.9"],
    [{ ratePct: "7" }, "ratePct", "Must be 0% to 6%"],
  ])("%o", (patch, field, message) => {
    expect(errorsOf(patch)).toEqual({ [field]: message });
  });

  it("names the stock whose number is out of range", () => {
    const stocks = DEFAULT_BASKET.stocks.map((s, i) => (i === 1 ? { ...s, volPct: "95" } : s));
    expect(errorsOf({ stocks })).toEqual({ "AMZN-volPct": "Must be 10% to 80%" });
  });
});

it("builds the request in fractions", () => {
  expect(worstOfRequest(parseBasket(DEFAULT_BASKET), false)).toEqual({
    note: {
      observations: 4,
      autocall_barrier_frac: 1,
      coupon_barrier_frac: 0.7,
      coupon_rate: 0.03,
      knock_in_frac: 0.6,
      memory_coupon: true,
    },
    stocks: [
      { symbol: "MSFT", volatility: 0.351, dividend_yield: 0.008 },
      { symbol: "AMZN", volatility: 0.367, dividend_yield: 0 },
      { symbol: "META", volatility: 0.413, dividend_yield: 0.0029 },
    ],
    correlation: 0.37,
    risk_free_rate: 0.0469,
    accuracy: { half_width: 0.0005, deadline_ms: 2000 },
    use_ml: false,
    seed: 42,
  });
});
