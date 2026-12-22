import { describe, expect, it } from "vitest";
import type { Sensitivities } from "../api/types";
import { standardMoves } from "./greeks";

const UNITS = {
  delta: "price per 1 currency unit of spot",
  gamma: "price per squared currency unit of spot",
  vega: "price change per 1 volatility point",
  rho: "price change per 100 basis points of rates",
  dividend_rho: "price change per 100 basis points of dividend yield",
};

function sens(): Sensitivities {
  const make = (key: keyof typeof UNITS, value: number, standard_error: number) => ({
    value,
    standard_error,
    statistically_resolved_95pct: key !== "rho",
    units: UNITS[key],
  });
  return {
    delta: make("delta", 0.0039, 0.0002),
    gamma: make("gamma", 0.002, 0.0001),
    vega: make("vega", 0.05, 0.01),
    rho: make("rho", 0.3, 0.1),
    dividend_rho: make("dividend_rho", -0.2, 0.05),
  };
}

describe("standardMoves", () => {
  it("converts each Greek to a price change for a standard move", () => {
    const rows = standardMoves(sens(), 100);
    expect(rows.map((r) => r.name)).toEqual(["delta", "gamma", "vega", "rho", "dividend_rho"]);
    expect(rows.map((r) => r.label)).toEqual([
      "Spot +1%",
      "Spot +1%, second-order term",
      "Volatility +1 pt",
      "Rates +10 bp",
      "Dividends +10 bp",
    ]);
    const [delta, gamma, vega, rho, div] = rows;
    expect(delta?.value).toBeCloseTo(0.0039, 10);
    expect(delta?.standardError).toBeCloseTo(0.0002, 10);
    expect(gamma?.value).toBeCloseTo(0.001, 10);
    expect(vega?.value).toBeCloseTo(0.05, 10);
    expect(rho?.value).toBeCloseTo(0.03, 10);
    expect(rho?.standardError).toBeCloseTo(0.01, 10);
    expect(div?.value).toBeCloseTo(-0.02, 10);
  });

  it("scales delta and gamma with spot", () => {
    const rows = standardMoves(sens(), 400);
    expect(rows[0]?.value).toBeCloseTo(0.0039 * 4, 10);
    expect(rows[1]?.value).toBeCloseTo(0.001 * 16, 10);
    expect(rows[1]?.standardError).toBeCloseTo(0.00005 * 16, 10);
  });

  it("carries the resolved flag through", () => {
    const rows = standardMoves(sens(), 100);
    expect(rows.map((r) => r.resolved)).toEqual([true, true, true, false, true]);
  });

  it("throws when a units string is not the expected one", () => {
    const s = sens();
    s.vega = { ...s.vega!, units: "price change per 1 volatility fraction" };
    expect(() => standardMoves(s, 100)).toThrow(/vega/);
  });

  it("throws when a sensitivity is missing", () => {
    const s = sens();
    delete s.rho;
    expect(() => standardMoves(s, 100)).toThrow(/rho/);
  });
});
