import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ChartTooltip } from "./ChartTooltip";

describe("ChartTooltip", () => {
  it("leads with the value, then what it is and any details", () => {
    const { container } = render(
      <ChartTooltip value="0.7389" label="Early redemption" details={["± 0.0091 std. error"]} />,
    );
    expect([...container.querySelectorAll("p")].map((p) => p.textContent)).toEqual([
      "0.7389",
      "Early redemption",
      "± 0.0091 std. error",
    ]);
  });
});
