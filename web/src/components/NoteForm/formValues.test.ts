import { describe, expect, it } from "vitest";
import { DEFAULT_NOTE } from "../../domain/note";
import { INITIAL_VALUES, openSeasoned, parseNote } from "./formValues";

describe("form values", () => {
  it("parse to the default note", () => {
    expect(parseNote(INITIAL_VALUES)).toEqual(DEFAULT_NOTE);
  });

  it("parse an empty or non-numeric field to NaN", () => {
    expect(parseNote({ ...INITIAL_VALUES, autocallPct: "" }).autocallPct).toBeNaN();
    expect(parseNote({ ...INITIAL_VALUES, knockInPct: "  " }).knockInPct).toBeNaN();
    expect(parseNote({ ...INITIAL_VALUES, couponRatePct: "2,5" }).couponRatePct).toBeNaN();
    expect(parseNote({ ...INITIAL_VALUES, couponRatePct: "2.5" }).couponRatePct).toBe(2.5);
  });

  it("start a seasoned trade from today's spot and a flat autocall schedule", () => {
    const values = openSeasoned(INITIAL_VALUES, 731.549);
    expect(values.seasoned).toBe(true);
    expect(parseNote(values).seasoned).toEqual({
      referenceLevel: 731.55,
      knockInBreached: false,
      memory: false,
      unpaidCoupons: 0,
      finalAutocallPct: 105,
    });
  });

  it("keep seasoned entries when the section is reopened", () => {
    const values = openSeasoned({ ...INITIAL_VALUES, referenceLevel: "700", finalAutocallPct: "100" }, 731.549);
    expect(values.referenceLevel).toBe("700");
    expect(values.finalAutocallPct).toBe("100");
  });
});
