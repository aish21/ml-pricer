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

/** An adaptive answer: ±0.00097 on 24,576 paths in 38 ms, by default meeting a ±0.001 target. */
function adaptive(accuracy: Partial<NonNullable<PriceResult["accuracy"]>> = {}): PriceResult {
  return {
    ...result,
    pricing_method: "monte_carlo_adaptive",
    standard_error: 0.000495,
    n_paths: 24_576,
    latency_ms: 38,
    accuracy: {
      target_half_width: 0.001,
      achieved_half_width: 0.00097,
      target_met: true,
      stopped_by: "target",
      n_paths: 24_576,
      batches: 4,
      deadline_ms: 1000,
      queued_ms: 0,
      elapsed_ms: 36,
      engine_version: "phoenix-fast-mc-v1",
      ...accuracy,
    },
  };
}

describe("PriceCard", () => {
  it("shows the price with its interval, paths and time", () => {
    renderCard();
    expect(screen.getByText("0.9820")).toBeInTheDocument();
    expect(screen.getByText("± 0.0036 (95%)")).toBeInTheDocument();
    expect(screen.getByText("10,000 paths · 1.2 s")).toBeInTheDocument();
    expect(screen.getByText("Monte Carlo reference")).toBeInTheDocument();
    expect(screen.getByText("66.4%")).toBeInTheDocument();
    expect(screen.getByText("6.1%")).toBeInTheDocument();
    expect(screen.getByText("1.3")).toBeInTheDocument();
    expect(screen.queryByText("Out of date")).not.toBeInTheDocument();
  });

  it("shows an adaptive price's interval to two significant figures, its paths and time", () => {
    renderCard({ result: adaptive() });
    expect(screen.getByText("Adaptive Monte Carlo")).toBeInTheDocument();
    expect(screen.getByText("± 0.00097 (95%)")).toBeInTheDocument();
    expect(screen.getByText("24,576 paths · 38 ms")).toBeInTheDocument();
    expect(screen.queryByText(/not reached/)).not.toBeInTheDocument();
  });

  it("says when the deadline came before the target", () => {
    renderCard({
      result: adaptive({ target_half_width: 0.0005, target_met: false, stopped_by: "deadline" }),
    });
    expect(
      screen.getByText("Target ±0.0005 not reached in 1 s; this is the best estimate."),
    ).toBeVisible();
  });

  it("says when the path limit came before the target", () => {
    renderCard({
      result: adaptive({ target_half_width: 0.0005, target_met: false, stopped_by: "path_cap" }),
    });
    expect(
      screen.getByText(
        "Target ±0.0005 not reached within the path limit; this is the best estimate.",
      ),
    ).toBeVisible();
  });

  it("holds placeholders until the first price and the stats arrive", () => {
    renderCard({ result: null, cashflows: null, freshness: "updating" });
    expect(screen.getByText("Pricing…")).toBeInTheDocument();
    expect(screen.getByText("Adaptive Monte Carlo")).toBeInTheDocument();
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
