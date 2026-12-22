import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SAVED_MARKET } from "../../fixtures/savedMarket";
import { MarketLabel } from "./MarketLabel";

describe("MarketLabel", () => {
  it("names the saved market and its data date", () => {
    render(<MarketLabel market={SAVED_MARKET} saved building={null} />);
    expect(screen.getByRole("status")).toHaveTextContent("SPY · saved market from 21 Dec 2026");
  });

  it("names a live market and the time it was built", () => {
    render(<MarketLabel market={{ ...SAVED_MARKET, symbol: "NVDA" }} saved={false} building={null} />);
    expect(screen.getByRole("status")).toHaveTextContent(/^NVDA · live market built \d{2}:\d{2}$/);
  });

  it("says which market is being built", () => {
    render(<MarketLabel market={SAVED_MARKET} saved building="NVDA" />);
    expect(screen.getByRole("status")).toHaveTextContent("Building today's market for NVDA…");
  });
});
