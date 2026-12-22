import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { BASE_PRICE, DIAGNOSTICS } from "../../test/fixtures";
import { VALUE_BREAKDOWN_HEIGHT } from "./breakdown";
import { ValueBreakdown } from "./ValueBreakdown";

describe("ValueBreakdown", () => {
  it("lists the four components with their expected values", () => {
    render(<ValueBreakdown components={DIAGNOSTICS.cashflows.components} basePrice={BASE_PRICE} />);
    const table = screen.getByRole("table", { name: "Expected present value by cashflow" });
    const expected = [
      ["Coupons", "0.1491"],
      ["Early redemption", "0.7389"],
      ["Protected maturity", "0.1558"],
      ["Downside redemption", "0.0352"],
    ];
    for (const [label, value] of expected) {
      const row = within(table).getByRole("row", { name: new RegExp(`^${label}`) });
      expect(within(row).getByText(value!)).toBeInTheDocument();
    }
  });

  it("labels each bar with its name and value", () => {
    const { container } = render(
      <ValueBreakdown components={DIAGNOSTICS.cashflows.components} basePrice={BASE_PRICE} />,
    );
    const chart = container.querySelector(".recharts-wrapper")!;
    expect(chart).not.toBeNull();
    expect(within(chart as HTMLElement).getByText("Downside redemption")).toBeInTheDocument();
    expect(within(chart as HTMLElement).getByText("0.7389")).toBeInTheDocument();
  });

  it("draws at the height its loading state reserves, whatever the components", () => {
    const three = DIAGNOSTICS.cashflows.components.slice(0, 3);
    const { container } = render(<ValueBreakdown components={three} basePrice={BASE_PRICE} />);
    const chart = container.querySelector<HTMLElement>(".recharts-responsive-container")!;
    expect(chart.style.height).toBe(`${VALUE_BREAKDOWN_HEIGHT}px`);
  });

  it("summarises the largest component's share of the price", () => {
    render(<ValueBreakdown components={DIAGNOSTICS.cashflows.components} basePrice={BASE_PRICE} />);
    expect(
      screen.getByText("Early redemption contributes 68.5% of the price."),
    ).toBeInTheDocument();
  });
});
