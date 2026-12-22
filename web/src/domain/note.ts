import type { ContractInput, MarketEcho, MarketInput } from "../api/types";

export type Frequency = "monthly" | "quarterly" | "semiannual" | "annual";

export interface SeasonedInputs {
  referenceLevel: number;
  knockInBreached: boolean;
  memory: boolean;
  unpaidCoupons: number;
  finalAutocallPct: number;
}

/** Percent fields are percents of the reference level (105 means 105%). */
export interface NoteInputs {
  maturityYears: 0.5 | 1 | 1.5 | 2;
  frequency: Frequency;
  autocallPct: number;
  couponBarrierPct: number;
  couponRatePct: number;
  knockInPct: number;
  seasoned: null | SeasonedInputs;
  /** The target 95% half-width, in price per 1 of notional. */
  accuracy: 0.005 | 0.002 | 0.001 | 0.0005;
}

export const DEFAULT_NOTE: NoteInputs = {
  maturityYears: 1,
  frequency: "quarterly",
  autocallPct: 105,
  couponBarrierPct: 100,
  couponRatePct: 2.0,
  knockInPct: 70,
  seasoned: null,
  accuracy: 0.002,
};

const PER_YEAR: Record<Frequency, number> = {
  monthly: 12,
  quarterly: 4,
  semiannual: 2,
  annual: 1,
};

const NOT_A_NUMBER = "Enter a number";
const MAX_BARRIER_PCT = 200;
const MAX_REFERENCE_LEVEL = 1e9;

/**
 * Field name to message; empty means valid. Rules mirror the server's, so
 * nothing that passes here is rejected by it.
 */
export function validateNote(n: NoteInputs): Record<string, string> {
  const errors: Record<string, string> = {};
  const finite = (key: string, value: number): boolean => {
    if (Number.isFinite(value)) return true;
    errors[key] = NOT_A_NUMBER;
    return false;
  };

  const autocallOk = finite("autocallPct", n.autocallPct);
  const barrierOk = finite("couponBarrierPct", n.couponBarrierPct);
  const knockInOk = finite("knockInPct", n.knockInPct);
  const couponOk = finite("couponRatePct", n.couponRatePct);

  if (couponOk && (n.couponRatePct < 0 || n.couponRatePct > 20)) {
    errors.couponRatePct = "Coupon rate must be between 0% and 20%";
  }
  if (autocallOk && n.autocallPct > MAX_BARRIER_PCT) {
    errors.autocallPct = "Autocall level must be at most 200%";
  }
  if (barrierOk && n.couponBarrierPct <= 0) {
    errors.couponBarrierPct = "Coupon barrier must be above 0%";
  } else if (barrierOk && autocallOk && n.couponBarrierPct > n.autocallPct) {
    errors.couponBarrierPct = "Coupon barrier must be at or below the autocall level";
  }
  if (knockInOk) {
    if (n.knockInPct <= 0) {
      errors.knockInPct = "Knock-in must be above 0%";
    } else if (n.knockInPct > 100) {
      errors.knockInPct = "Knock-in must be at most 100%";
    } else if (barrierOk && n.knockInPct > n.couponBarrierPct) {
      errors.knockInPct = "Knock-in must be at or below the coupon barrier";
    }
  }

  const s = n.seasoned;
  if (s) {
    if (finite("referenceLevel", s.referenceLevel)) {
      if (s.referenceLevel <= 0) {
        errors.referenceLevel = "Reference level must be above 0";
      } else if (s.referenceLevel > MAX_REFERENCE_LEVEL) {
        errors.referenceLevel = "Reference level is too large";
      }
    }
    if (finite("finalAutocallPct", s.finalAutocallPct)) {
      if (barrierOk && s.finalAutocallPct < n.couponBarrierPct) {
        errors.finalAutocallPct = "Final autocall level must be at or above the coupon barrier";
      } else if (autocallOk && s.finalAutocallPct > n.autocallPct) {
        errors.finalAutocallPct = "Final autocall level must be at or below the autocall level";
      }
    }
    if (finite("unpaidCoupons", s.unpaidCoupons)) {
      if (!Number.isInteger(s.unpaidCoupons) || s.unpaidCoupons < 0 || s.unpaidCoupons > 12) {
        errors.unpaidCoupons = "Unpaid coupons must be a whole number from 0 to 12";
      } else if (s.unpaidCoupons > 0 && !s.memory) {
        errors.unpaidCoupons = "Unpaid coupons require the memory feature";
      }
    }
  }
  return errors;
}

/** Evenly spaced observation dates in years; the last equals the maturity exactly. */
export function observationTimes(maturity: number, frequency: Frequency): number[] {
  const count = Math.max(1, Math.round(maturity * PER_YEAR[frequency]));
  return Array.from({ length: count }, (_, i) =>
    i === count - 1 ? maturity : ((i + 1) * maturity) / count,
  );
}

export function buildContract(n: NoteInputs, spot: number): ContractInput {
  const times = observationTimes(n.maturityYears, n.frequency);
  const s = n.seasoned;
  const last = times.length - 1;
  const autocallPct = (i: number): number => {
    if (!s) return n.autocallPct;
    if (i === last) return s.finalAutocallPct;
    return n.autocallPct + ((s.finalAutocallPct - n.autocallPct) * i) / last;
  };
  return {
    contract_version: "phoenix-single-v3",
    reference_level: s ? s.referenceLevel : spot,
    maturity_years: n.maturityYears,
    observation_times_years: times,
    autocall_barrier_fracs: times.map((_, i) => autocallPct(i) / 100),
    coupon_barrier_frac: n.couponBarrierPct / 100,
    coupon_rate: n.couponRatePct / 100,
    knock_in_frac: n.knockInPct / 100,
    prior_knock_in_breached: s ? s.knockInBreached : false,
    memory_coupon: s ? s.memory : false,
    unpaid_coupon_count: s ? s.unpaidCoupons : 0,
  };
}

/**
 * The echo allows extra keys and the request forbids them, so the request is
 * built from an explicit whitelist: a key the server adds later cannot cause a 422.
 */
export function toMarketInput(m: MarketEcho): MarketInput {
  return {
    schema_version: m.schema_version,
    symbol: m.symbol,
    underlier_type: m.underlier_type,
    currency: m.currency,
    valuation_time: m.valuation_time,
    market_data_time: m.market_data_time,
    spot: m.spot,
    segments: m.segments.map((s) => ({
      end_time_years: s.end_time_years,
      risk_free_rate: s.risk_free_rate,
      dividend_yield: s.dividend_yield,
      volatility: s.volatility,
    })),
    calendar: m.calendar,
    day_count: m.day_count,
    source: m.source,
  };
}
