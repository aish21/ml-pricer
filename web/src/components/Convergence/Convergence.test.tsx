import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { DIAGNOSTICS } from "../../test/fixtures";
import { Convergence } from "./Convergence";

describe("Convergence", () => {
  it("draws the estimate against paths and lists each point", () => {
    const { container } = render(<Convergence points={DIAGNOSTICS.convergence} />);
    expect(container.querySelector(".recharts-line")).not.toBeNull();
    const table = screen.getByRole("table", { name: "Estimate by number of paths" });
    const row = within(table).getByRole("row", { name: /^2,000/ });
    expect(within(row).getByText("1.0790")).toBeInTheDocument();
    expect(within(row).getByText("1.0739 – 1.0841")).toBeInTheDocument();
  });

  it("summarises how far the estimate moves", () => {
    render(<Convergence points={DIAGNOSTICS.convergence} />);
    expect(
      screen.getByText("The estimate moves by 0.0125 between 100 and 2,000 paths."),
    ).toBeInTheDocument();
  });
});
