import { describe, expect, it } from "vitest";
import type { MarketEcho } from "../api/types";
import {
  buildContract,
  DEFAULT_NOTE,
  observationTimes,
  toMarketInput,
  validateNote,
  type NoteInputs,
} from "./note";

const SEASONED = {
  referenceLevel: 480,
  knockInBreached: false,
  memory: true,
  unpaidCoupons: 1,
  finalAutocallPct: 100,
};

function note(patch: Partial<NoteInputs> = {}): NoteInputs {
  return { ...DEFAULT_NOTE, ...patch };
}

describe("DEFAULT_NOTE", () => {
  it("is a one-year quarterly 105/100/2.0/70 note priced to ±0.002", () => {
    expect(DEFAULT_NOTE).toEqual({
      maturityYears: 1,
      frequency: "quarterly",
      autocallPct: 105,
      couponBarrierPct: 100,
      couponRatePct: 2.0,
      knockInPct: 70,
      seasoned: null,
      accuracy: 0.002,
    });
  });

  it("is valid", () => {
    expect(validateNote(DEFAULT_NOTE)).toEqual({});
  });
});

describe("validateNote", () => {
  it("flags knock-in above the coupon barrier", () => {
    const errors = validateNote(note({ couponBarrierPct: 70, knockInPct: 80 }));
    expect(errors.knockInPct).toBe("Knock-in must be at or below the coupon barrier");
  });

  it("flags knock-in above 100 even when the barriers allow it", () => {
    const errors = validateNote(note({ knockInPct: 101, couponBarrierPct: 110, autocallPct: 120 }));
    expect(errors.knockInPct).toBeDefined();
    expect(validateNote(note({ knockInPct: 100 })).knockInPct).toBeUndefined();
  });

  it("flags NaN and infinity as not a number", () => {
    expect(validateNote(note({ knockInPct: NaN })).knockInPct).toBe("Enter a number");
    expect(validateNote(note({ couponRatePct: Infinity })).couponRatePct).toBe("Enter a number");
    expect(validateNote(note({ autocallPct: NaN })).autocallPct).toBe("Enter a number");
    expect(validateNote(note({ couponBarrierPct: NaN })).couponBarrierPct).toBe("Enter a number");
  });

  it("flags a non-positive knock-in", () => {
    expect(validateNote(note({ knockInPct: 0 })).knockInPct).toBeDefined();
  });

  it("flags a coupon barrier above the autocall level", () => {
    const errors = validateNote(note({ couponBarrierPct: 110, autocallPct: 105 }));
    expect(errors.couponBarrierPct).toBeDefined();
  });

  it("flags an autocall level above 200", () => {
    expect(validateNote(note({ autocallPct: 201 })).autocallPct).toBeDefined();
    expect(validateNote(note({ autocallPct: 200 })).autocallPct).toBeUndefined();
  });

  it("limits the coupon rate to 0-20", () => {
    expect(validateNote(note({ couponRatePct: -0.1 })).couponRatePct).toBeDefined();
    expect(validateNote(note({ couponRatePct: 20.1 })).couponRatePct).toBeDefined();
    expect(validateNote(note({ couponRatePct: 0 })).couponRatePct).toBeUndefined();
    expect(validateNote(note({ couponRatePct: 20 })).couponRatePct).toBeUndefined();
  });

  it("accepts a valid seasoned note", () => {
    expect(validateNote(note({ seasoned: SEASONED }))).toEqual({});
  });

  it("validates the seasoned reference level", () => {
    const bad = (referenceLevel: number) =>
      validateNote(note({ seasoned: { ...SEASONED, referenceLevel } })).referenceLevel;
    expect(bad(0)).toBeDefined();
    expect(bad(-5)).toBeDefined();
    expect(bad(NaN)).toBe("Enter a number");
    expect(bad(2e9)).toBeDefined();
  });

  it("keeps the final autocall between the coupon barrier and the autocall level", () => {
    const err = (finalAutocallPct: number) =>
      validateNote(note({ seasoned: { ...SEASONED, finalAutocallPct } })).finalAutocallPct;
    expect(err(99)).toBeDefined();
    expect(err(106)).toBeDefined();
    expect(err(NaN)).toBe("Enter a number");
    expect(err(100)).toBeUndefined();
    expect(err(105)).toBeUndefined();
  });

  it("requires unpaid coupons to be an integer from 0 to 12", () => {
    const err = (unpaidCoupons: number) =>
      validateNote(note({ seasoned: { ...SEASONED, unpaidCoupons } })).unpaidCoupons;
    expect(err(1.5)).toBeDefined();
    expect(err(-1)).toBeDefined();
    expect(err(13)).toBeDefined();
    expect(err(NaN)).toBe("Enter a number");
    expect(err(12)).toBeUndefined();
    expect(err(0)).toBeUndefined();
  });

  it("requires memory when coupons are unpaid", () => {
    const errors = validateNote(
      note({ seasoned: { ...SEASONED, memory: false, unpaidCoupons: 2 } }),
    );
    expect(errors.unpaidCoupons).toBeDefined();
    expect(
      validateNote(note({ seasoned: { ...SEASONED, memory: false, unpaidCoupons: 0 } })),
    ).toEqual({});
  });
});

describe("observationTimes", () => {
  it("is quarterly over 1.5 years: six dates ending at 1.5", () => {
    const times = observationTimes(1.5, "quarterly");
    expect(times).toHaveLength(6);
    [0.25, 0.5, 0.75, 1.0, 1.25, 1.5].forEach((t, i) => expect(times[i]).toBeCloseTo(t, 12));
  });

  it("ends exactly at maturity for a monthly half-year schedule", () => {
    const times = observationTimes(0.5, "monthly");
    expect(times).toHaveLength(6);
    expect(times[5]).toBe(0.5);
  });

  it("ends exactly at maturity for every supported combination", () => {
    for (const m of [0.5, 1, 1.5, 2] as const) {
      for (const f of ["monthly", "quarterly", "semiannual", "annual"] as const) {
        const times = observationTimes(m, f);
        expect(times[times.length - 1]).toBe(m);
        expect(times.every((t, i) => i === 0 || t > (times[i - 1] ?? 0))).toBe(true);
      }
    }
  });

  it("has at least one date when the maturity is shorter than a period", () => {
    expect(observationTimes(0.5, "annual")).toEqual([0.5]);
  });
});

describe("buildContract", () => {
  const market = 480;

  it("builds a new issue at the market spot with flat autocall barriers", () => {
    const c = buildContract(DEFAULT_NOTE, market);
    expect(c.reference_level).toBe(480);
    expect(c.maturity_years).toBe(1);
    expect(c.observation_times_years).toEqual([0.25, 0.5, 0.75, 1]);
    expect(c.autocall_barrier_fracs).toEqual([1.05, 1.05, 1.05, 1.05]);
    expect(c.coupon_barrier_frac).toBeCloseTo(1.0, 12);
    expect(c.coupon_rate).toBeCloseTo(0.02, 12);
    expect(c.knock_in_frac).toBeCloseTo(0.7, 12);
    expect(c.prior_knock_in_breached).toBe(false);
    expect(c.memory_coupon).toBe(false);
    expect(c.unpaid_coupon_count).toBe(0);
  });

  it("uses the seasoned reference level and steps the autocall barrier down", () => {
    const c = buildContract(
      note({ seasoned: { ...SEASONED, referenceLevel: 450, finalAutocallPct: 95, knockInBreached: true } }),
      market,
    );
    expect(c.reference_level).toBe(450);
    expect(c.prior_knock_in_breached).toBe(true);
    expect(c.memory_coupon).toBe(true);
    expect(c.unpaid_coupon_count).toBe(1);
    const fracs = c.autocall_barrier_fracs;
    expect(fracs).toHaveLength(4);
    [1.05, 1.0166666666666666, 0.9833333333333333, 0.95].forEach((v, i) =>
      expect(fracs[i]).toBeCloseTo(v, 12),
    );
    expect(fracs[3]).toBe(0.95);
  });

  it("uses the final autocall level for a single-date schedule", () => {
    const c = buildContract(
      note({ maturityYears: 0.5, frequency: "annual", seasoned: { ...SEASONED, finalAutocallPct: 100 } }),
      market,
    );
    expect(c.autocall_barrier_fracs).toEqual([1.0]);
  });
});

describe("toMarketInput", () => {
  const echo: MarketEcho = {
    schema_version: "equity-market-term-structure-v1",
    symbol: "SPY",
    underlier_type: "etf",
    currency: "USD",
    valuation_time: "2026-12-22T00:00:00Z",
    market_data_time: "2026-12-21T21:00:00Z",
    spot: 480,
    segments: [
      { end_time_years: 1, risk_free_rate: 0.04, dividend_yield: 0.013, volatility: 0.16 },
      { end_time_years: 2, risk_free_rate: 0.041, dividend_yield: 0.013, volatility: 0.17 },
    ],
    calendar: "NYSE",
    day_count: "ACT/365F",
    source: "yahoo",
    term_structure_id: "sha256:" + "a".repeat(64),
    age_seconds: 12,
    max_time_years: 2,
  };

  it("drops the three server-computed keys", () => {
    const m = toMarketInput(echo);
    expect(m).not.toHaveProperty("term_structure_id");
    expect(m).not.toHaveProperty("age_seconds");
    expect(m).not.toHaveProperty("max_time_years");
    expect(m.symbol).toBe("SPY");
    expect(m.spot).toBe(480);
    expect(m.segments).toEqual(echo.segments);
    expect(m.schema_version).toBe("equity-market-term-structure-v1");
  });

  it("drops unknown extra keys on the echo and on segments", () => {
    const withExtras = {
      ...echo,
      future_field: "x",
      segments: [{ ...echo.segments[0]!, forward: 1.2 }],
    } as MarketEcho;
    const m = toMarketInput(withExtras);
    expect(m).not.toHaveProperty("future_field");
    expect(m.segments[0]).toEqual(echo.segments[0]);
    expect(Object.keys(m.segments[0]!).sort()).toEqual(
      ["dividend_yield", "end_time_years", "risk_free_rate", "volatility"],
    );
  });
});
