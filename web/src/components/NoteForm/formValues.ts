import { DEFAULT_NOTE, type Frequency, type NoteInputs } from "../../domain/note";

/** Typed fields stay raw text, so a field can be cleared and retyped. */
export interface NoteFormValues {
  maturityYears: NoteInputs["maturityYears"];
  frequency: Frequency;
  accuracy: NoteInputs["accuracy"];
  autocallPct: string;
  couponBarrierPct: string;
  couponRatePct: string;
  knockInPct: string;
  seasoned: boolean;
  referenceLevel: string;
  knockInBreached: boolean;
  memory: boolean;
  unpaidCoupons: string;
  finalAutocallPct: string;
}

export const INITIAL_VALUES: NoteFormValues = {
  maturityYears: DEFAULT_NOTE.maturityYears,
  frequency: DEFAULT_NOTE.frequency,
  accuracy: DEFAULT_NOTE.accuracy,
  autocallPct: String(DEFAULT_NOTE.autocallPct),
  couponBarrierPct: String(DEFAULT_NOTE.couponBarrierPct),
  couponRatePct: String(DEFAULT_NOTE.couponRatePct),
  knockInPct: String(DEFAULT_NOTE.knockInPct),
  seasoned: false,
  referenceLevel: "",
  knockInBreached: false,
  memory: false,
  unpaidCoupons: "0",
  finalAutocallPct: "",
};

/** Empty text is NaN, not 0, so validation asks for a number. */
function toNumber(raw: string): number {
  return raw.trim() === "" ? NaN : Number(raw);
}

export function parseNote(v: NoteFormValues): NoteInputs {
  return {
    maturityYears: v.maturityYears,
    frequency: v.frequency,
    autocallPct: toNumber(v.autocallPct),
    couponBarrierPct: toNumber(v.couponBarrierPct),
    couponRatePct: toNumber(v.couponRatePct),
    knockInPct: toNumber(v.knockInPct),
    accuracy: v.accuracy,
    seasoned: v.seasoned
      ? {
          referenceLevel: toNumber(v.referenceLevel),
          knockInBreached: v.knockInBreached,
          memory: v.memory,
          unpaidCoupons: toNumber(v.unpaidCoupons),
          finalAutocallPct: toNumber(v.finalAutocallPct),
        }
      : null,
  };
}

/** A seasoned trade starts as a new issue: today's spot and a flat autocall level. */
export function openSeasoned(v: NoteFormValues, spot: number): NoteFormValues {
  return {
    ...v,
    seasoned: true,
    referenceLevel: v.referenceLevel || spot.toFixed(2),
    finalAutocallPct: v.finalAutocallPct || v.autocallPct,
  };
}
