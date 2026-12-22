import { describe, expect, it } from "vitest";
import { DIAGNOSTICS } from "../../test/fixtures";
import { cellFill, gridRows, gridSummary, NEUTRAL_FILL, spotLabel, volLabel } from "./grid";

describe("cellFill", () => {
  it("uses the neutral token at zero change, and for a flat grid", () => {
    expect(cellFill(0, 0.13)).toBe(NEUTRAL_FILL);
    expect(cellFill(0, 0)).toBe(NEUTRAL_FILL);
    expect(NEUTRAL_FILL).toBe("var(--color-diverging-mid)");
  });

  it("mixes towards the start pole for a rise and the end pole for a fall, by share of the largest change", () => {
    expect(cellFill(0.065, 0.13)).toBe(
      "color-mix(in oklab, var(--color-diverging-start) 50%, var(--color-diverging-mid))",
    );
    expect(cellFill(-0.13, 0.13)).toBe(
      "color-mix(in oklab, var(--color-diverging-end) 100%, var(--color-diverging-mid))",
    );
  });
});

describe("axis labels", () => {
  it("signs spot shocks with a true minus", () => {
    expect([-20, -10, 0, 10, 20].map(spotLabel)).toEqual(["−20%", "−10%", "0%", "+10%", "+20%"]);
  });

  it("gives volatility shocks in points", () => {
    expect([-0.05, 0, 0.05].map(volLabel)).toEqual(["−5 pt", "0", "+5 pt"]);
  });
});

describe("gridRows", () => {
  it("puts the highest volatility first and orders each row by spot", () => {
    const rows = gridRows(DIAGNOSTICS.surface);
    expect(rows.map((r) => r.volatilityShock)).toEqual([0.05, 0, -0.05]);
    expect(rows[0]!.cells.map((c) => c.spot_shock_pct)).toEqual([-20, -10, 0, 10, 20]);
    expect(rows[0]!.cells[0]!.price).toBe(0.948);
  });
});

describe("gridSummary", () => {
  it("describes the largest spot fall and volatility rise", () => {
    expect(gridSummary(DIAGNOSTICS.surface)).toBe(
      "A 20% fall in spot lowers the price by 0.0619; a 5-point rise in volatility lowers it by 0.0341.",
    );
  });

  it("is null when the grid has no shocks to describe", () => {
    expect(gridSummary({ cells: [], spot_shocks_pct: [], volatility_shocks_abs: [] })).toBeNull();
  });
});
