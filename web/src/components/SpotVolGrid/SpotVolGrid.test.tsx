import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { DIAGNOSTICS } from "../../test/fixtures";
import { SpotVolGrid } from "./SpotVolGrid";

describe("SpotVolGrid", () => {
  it("lays out prices by volatility row and spot column", () => {
    render(<SpotVolGrid surface={DIAGNOSTICS.surface} />);
    const table = screen.getByRole("table", { name: "Price under spot and volatility shocks" });
    for (const label of ["−20%", "−10%", "0%", "+10%", "+20%"]) {
      expect(within(table).getByRole("columnheader", { name: label })).toBeInTheDocument();
    }
    const rows = within(table)
      .getAllByRole("rowheader")
      .map((h) => h.textContent);
    expect(rows).toEqual(["+5 pt", "0", "−5 pt"]);
    expect(within(table).getByText("0.9480")).toBeInTheDocument();
  });

  it("marks the base cell and fills it with the neutral colour", () => {
    render(<SpotVolGrid surface={DIAGNOSTICS.surface} />);
    const base = screen.getByText("1.0790").closest("td")!;
    expect(base.style.getPropertyValue("--cell-fill")).toBe("var(--color-diverging-mid)");
    expect(base).toHaveTextContent("(base)");
  });

  it("gives each cell's change and standard error without hovering", () => {
    render(<SpotVolGrid surface={DIAGNOSTICS.surface} />);
    const cell = screen.getByText("0.9480").closest("td")!;
    expect(cell).toHaveTextContent(/0\.9480, change −0\.1310, std\. error 0\.0068/);
    const base = screen.getByText("1.0790").closest("td")!;
    expect(base).toHaveTextContent(/1\.0790 \(base\), std\. error 0\.0026/);
  });

  it("summarises the effect of a spot fall and a volatility rise", () => {
    render(<SpotVolGrid surface={DIAGNOSTICS.surface} />);
    expect(
      screen.getByText(
        "A 20% fall in spot lowers the price by 0.0619; a 5-point rise in volatility lowers it by 0.0341.",
      ),
    ).toBeInTheDocument();
  });
});
