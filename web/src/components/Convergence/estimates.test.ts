import { describe, expect, it } from "vitest";
import { DIAGNOSTICS } from "../../test/fixtures";
import { convergenceSummary, priceAxis, toEstimates } from "./estimates";

describe("convergenceSummary", () => {
  it("gives the move between the first and last path counts", () => {
    expect(convergenceSummary(DIAGNOSTICS.convergence)).toBe(
      "The estimate moves by 0.0125 between 100 and 2,000 paths.",
    );
  });

  it("is null with fewer than two points", () => {
    expect(convergenceSummary(DIAGNOSTICS.convergence.slice(0, 1))).toBeNull();
  });
});

describe("priceAxis", () => {
  it("spans every band with round ticks at a 1, 2, 2.5 or 5 step", () => {
    expect(priceAxis(toEstimates(DIAGNOSTICS.convergence))).toEqual({
      ticks: [1.06, 1.08, 1.1, 1.12],
      decimals: 2,
    });
  });

  it("keeps enough decimals for a quarter step", () => {
    const axis = priceAxis([{ paths: 100, price: 1.0, band: [0.9995, 1.0094] }]);
    expect(axis.ticks).toEqual([0.9975, 1, 1.0025, 1.005, 1.0075, 1.01]);
    expect(axis.decimals).toBe(4);
  });
});
