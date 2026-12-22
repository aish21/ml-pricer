import { describe, expect, it } from "vitest";
import { DIAGNOSTICS } from "../../test/fixtures";
import { breakdownRows, breakdownSummary } from "./breakdown";

const { components } = DIAGNOSTICS.cashflows;

describe("breakdownRows", () => {
  it("labels the four components in the note's lifecycle order, with shares of the price", () => {
    const shuffled = [components[3]!, components[1]!, components[0]!, components[2]!];
    const rows = breakdownRows(shuffled, 1.079);
    expect(rows.map((r) => r.label)).toEqual([
      "Coupons",
      "Early redemption",
      "Protected maturity",
      "Downside redemption",
    ]);
    expect(rows[1]).toMatchObject({ value: 0.7389, standardError: 0.0091 });
    expect(rows[1]!.share).toBeCloseTo((0.7389 / 1.079) * 100, 10);
  });
});

describe("breakdownSummary", () => {
  it("names the largest component and its share of the price", () => {
    const rows = breakdownRows(components, 1.079);
    expect(breakdownSummary(rows)).toBe("Early redemption contributes 68.5% of the price.");
  });

  it("is null with no components", () => {
    expect(breakdownSummary([])).toBeNull();
  });
});
