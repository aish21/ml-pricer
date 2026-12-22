import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ComponentProps } from "react";
import { describe, expect, it, vi } from "vitest";
import type { PriceResult } from "../../api/types";
import { SAVED_MARKET } from "../../fixtures/savedMarket";
import { PriceCard } from "./PriceCard";

const result = {
  pricing_method: "monte_carlo_reference",
  price: 0.982,
  standard_error: 0.0018367,
  confidence_interval: [0.9784, 0.9856],
  n_paths: 10000,
  latency_ms: 1240,
  seed: 42,
  market_term_structure: SAVED_MARKET,
  contract: {} as PriceResult["contract"],
} satisfies PriceResult;

const cashflows = {
  autocall_probability: 0.664,
  downside_probability: 0.0612,
  expected_coupon_count: 1.34,
  components: [],
};

function renderCard(props: Partial<ComponentProps<typeof PriceCard>> = {}) {
  const onRetry = vi.fn();
  render(
    <PriceCard
      result={result}
      cashflows={cashflows}
      statsUpdating={false}
      statsFailed={false}
      freshness="current"
      error={null}
      onRetry={onRetry}
      {...props}
    />,
  );
  return { onRetry };
}

describe("PriceCard", () => {
  it("shows the price with its interval, paths and time", () => {
    renderCard();
    expect(screen.getByText("0.9820")).toBeInTheDocument();
    expect(screen.getByText("± 0.0036 (95%)")).toBeInTheDocument();
    expect(screen.getByText("10,000 paths · 1.2 s")).toBeInTheDocument();
    expect(screen.getByText("66.4%")).toBeInTheDocument();
    expect(screen.getByText("6.1%")).toBeInTheDocument();
    expect(screen.getByText("1.3")).toBeInTheDocument();
    expect(screen.queryByText("Out of date")).not.toBeInTheDocument();
  });

  it("holds placeholders until the first price and the stats arrive", () => {
    renderCard({ result: null, cashflows: null, freshness: "updating" });
    expect(screen.getByText("Pricing…")).toBeInTheDocument();
    expect(screen.getAllByText("Loading")).toHaveLength(3);
  });

  it("marks the stats unavailable when they fail", () => {
    renderCard({ cashflows: null, statsFailed: true });
    expect(screen.getAllByText("Unavailable")).toHaveLength(3);
  });

  it("shows an updating state without marking the price out of date", () => {
    renderCard({ freshness: "updating" });
    expect(screen.getByText("Updating…")).toBeInTheDocument();
    expect(screen.queryByText("Out of date")).not.toBeInTheDocument();
  });

  it("keeps the price beside an error and offers a retry", async () => {
    const { onRetry } = renderCard({ freshness: "outOfDate", error: "Busy." });
    expect(screen.getByRole("alert")).toHaveTextContent("Busy.");
    expect(screen.getByText("Out of date")).toBeInTheDocument();
    expect(screen.getByText("0.9820")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it("marks the stats as updating while they belong to earlier inputs", () => {
    renderCard({ statsUpdating: true });
    expect(screen.getByText("66.4%").closest("dl")).toHaveAttribute("aria-busy", "true");
  });

  it("marks the stats as updating while the price is", () => {
    renderCard({ freshness: "updating" });
    expect(screen.getByText("66.4%").closest("dl")).toHaveAttribute("aria-busy", "true");
  });

  it("shows current stats as settled", () => {
    renderCard();
    expect(screen.getByText("66.4%").closest("dl")).toHaveAttribute("aria-busy", "false");
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
  });
});
