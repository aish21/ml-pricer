import { describe, expect, it } from "vitest";
import { worstOfResult } from "../../test/worstOf";
import { comparePrices, compareSpeed } from "./comparison";

const ml = worstOfResult(true);

describe("compareSpeed", () => {
  it("states the times when both met the target", () => {
    expect(compareSpeed(ml, worstOfResult(false))).toBe(
      "ML met the target 5.8× faster: 194 ms instead of 1.1 s.",
    );
  });

  it("claims no multiple when the plain run missed the target", () => {
    const plain = worstOfResult(false, {
      target_met: false,
      half_width: 0.00084,
    });
    expect(compareSpeed(ml, plain)).toBe(
      "Without ML the run used its whole time limit and still missed the target, stopping at ±0.00084. With ML it was met in 194 ms.",
    );
  });

  it("says so when ML saved nothing", () => {
    expect(compareSpeed(ml, worstOfResult(false, { latency_ms: 90 }))).toMatch(/saved no time/);
  });

  it("claims nothing when the ML run missed the target", () => {
    const missed = worstOfResult(true, { target_met: false });
    expect(compareSpeed(missed, worstOfResult(false))).toBe(
      "The ML run stopped before reaching the target, so these times cannot be compared.",
    );
  });
});

describe("compareSpeed after a wait for a busy server", () => {
  const busy = {
    target_met: false,
    half_width: 0.00069,
    latency_ms: 564,
    queued_ms: 1429,
  };

  it("does not blame either method for time spent queueing", () => {
    expect(compareSpeed(ml, worstOfResult(false, busy))).toBe(
      "The run without ML waited 1.4 s for a busy server and had less time to price, so these times cannot be compared. Run it again.",
    );
    expect(compareSpeed(worstOfResult(true, busy), worstOfResult(false))).toMatch(
      /^The run with ML waited 1.4 s/,
    );
  });

  it("still compares runs that met the target, whose times leave the wait out", () => {
    expect(compareSpeed(ml, worstOfResult(false, { queued_ms: 700 }))).toMatch(/5.8× faster/);
  });
});

describe("comparePrices", () => {
  it("says when the prices agree, and when they do not", () => {
    expect(comparePrices(ml, worstOfResult(false))).toBe(
      "The prices differ by 0.0005, within their combined error of 0.00065.",
    );
    expect(comparePrices(ml, worstOfResult(false, { price: 0.8886 }))).toMatch(
      /more than their combined error of 0.00065. Chance alone does this about 1 time in 20/,
    );
  });
});
