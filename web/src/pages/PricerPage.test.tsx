import { QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { createQueryClient } from "../api/queryClient";
import { SAVED_MARKET } from "../fixtures/savedMarket";
import { API, mockPricingApi } from "../test/pricing";
import { server } from "../test/server";
import { PricerPage } from "./PricerPage";

const BUSY = "The pricing service is busy; try again in a moment.";

function renderPage() {
  render(
    <QueryClientProvider client={createQueryClient()}>
      <PricerPage />
    </QueryClientProvider>,
  );
}

/** Lets more than the 300 ms debounce pass, so a request that was going to fire has fired. */
async function settle() {
  await act(() => new Promise((resolve) => setTimeout(resolve, 450)));
}

function recordResearchCalls(response: () => Promise<Response> | Response) {
  const symbols: string[] = [];
  server.use(
    http.post(`${API}/market-data/research-term-structure`, async ({ request }) => {
      const body = (await request.json()) as { market: { symbol: string } };
      symbols.push(body.market.symbol);
      return response();
    }),
  );
  return symbols;
}

describe("PricerPage", () => {
  it("opens priced on the saved market without building a live one", async () => {
    const research = recordResearchCalls(() => HttpResponse.json({}, { status: 500 }));
    const calls = mockPricingApi();
    renderPage();

    expect(await screen.findByText("0.9820")).toBeInTheDocument();
    expect(screen.getByText("± 0.0036 (95%)")).toBeInTheDocument();
    expect(screen.getByText("2,000 paths · 412 ms")).toBeInTheDocument();
    expect(screen.getByText("Monte Carlo reference")).toBeInTheDocument();
    expect(screen.getByText("SPY · saved market from 21 Dec 2026")).toBeInTheDocument();
    expect(await screen.findByText("66.0%")).toBeInTheDocument();
    expect(screen.getByText("6.0%")).toBeInTheDocument();
    expect(screen.getByText("1.3")).toBeInTheDocument();

    expect(calls.price).toHaveLength(1);
    expect(calls.price[0]!.market.symbol).toBe("SPY");
    expect(calls.price[0]!.contract.reference_level).toBe(SAVED_MARKET.spot);
    expect(research).toEqual([]);
  });

  it("re-prices once after the debounce when the coupon rate changes", async () => {
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const coupon = screen.getByRole("textbox", { name: /Coupon rate/ });
    await userEvent.clear(coupon);
    await userEvent.type(coupon, "2.5");

    await waitFor(() => expect(calls.price).toHaveLength(2));
    expect(calls.price[1]!.contract.coupon_rate).toBeCloseTo(0.025);
    await settle();
    expect(calls.price).toHaveLength(2);
  });

  it("shows a field error, sends nothing and marks the last price out of date", async () => {
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const barrier = screen.getByRole("textbox", { name: /Coupon barrier/ });
    await userEvent.clear(barrier);
    await userEvent.type(barrier, "60");
    await settle();

    const knockIn = screen.getByRole("textbox", { name: /Knock-in level/ });
    expect(knockIn).toHaveAttribute("aria-invalid", "true");
    expect(knockIn).toHaveAccessibleDescription("Knock-in must be at or below the coupon barrier");
    expect(calls.price).toHaveLength(1);
    expect(screen.getByText("Out of date")).toBeInTheDocument();
    expect(screen.getByText("0.9820").closest("[data-freshness]")).toHaveAttribute(
      "data-freshness",
      "outOfDate",
    );
  });

  it("asks for a number when a field is cleared", async () => {
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const autocall = screen.getByRole("textbox", { name: /Autocall level/ });
    await userEvent.clear(autocall);
    await settle();

    expect(autocall).toHaveValue("");
    expect(autocall).toHaveAccessibleDescription("Enter a number");
    expect(calls.price).toHaveLength(1);
  });

  it("builds a live market when an underlier is picked", async () => {
    const nvda = { ...SAVED_MARKET, symbol: "NVDA", underlier_type: "equity", spot: 180 };
    const research = recordResearchCalls(async () => {
      await delay(50);
      return HttpResponse.json({ status: "success", market_term_structure: nvda });
    });
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Underlier" }), "NVDA");
    expect(await screen.findByText("Building today's market for NVDA…")).toBeInTheDocument();
    expect(screen.getByText("0.9820")).toBeInTheDocument();

    expect(await screen.findByText(/^NVDA · live market built \d{2}:\d{2}$/)).toBeInTheDocument();
    await waitFor(() => expect(calls.price).toHaveLength(2));
    expect(calls.price[1]!.market.symbol).toBe("NVDA");
    expect(calls.price[1]!.contract.reference_level).toBe(180);
    expect(research).toEqual(["NVDA"]);
    await waitFor(() => expect(calls.diagnostics).toBe(2));
  });

  it("keeps the saved market and its price when the live build fails", async () => {
    recordResearchCalls(async () => {
      await delay(50);
      return HttpResponse.json({ detail: "busy" }, { status: 503 });
    });
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const select = screen.getByRole("combobox", { name: "Underlier" });
    await userEvent.selectOptions(select, "NVDA");
    expect(await screen.findByText("Building today's market for NVDA…")).toBeInTheDocument();

    expect(await screen.findByRole("alert")).toHaveTextContent(BUSY);
    expect(select).toHaveValue("SPY");
    expect(screen.getByText("SPY · saved market from 21 Dec 2026")).toBeInTheDocument();
    expect(screen.getByText("0.9820")).toBeInTheDocument();
    expect(screen.queryByText("Out of date")).not.toBeInTheDocument();
    expect(calls.price).toHaveLength(1);
  });

  it("keeps the last price and the form usable when pricing is busy", async () => {
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");
    server.use(http.post(`${API}/phoenix/price`, () => new HttpResponse(null, { status: 503 })));

    const coupon = screen.getByRole("textbox", { name: /Coupon rate/ });
    await userEvent.clear(coupon);
    await userEvent.type(coupon, "3");

    expect(await screen.findByRole("alert")).toHaveTextContent(BUSY);
    expect(screen.getByText("0.9820")).toBeInTheDocument();
    expect(coupon).toBeEnabled();
    expect(calls.price).toHaveLength(1);
  });

  it("prices a seasoned trade from the entered reference level", async () => {
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const summary = screen.getByText("Seasoned trade");
    const details = summary.closest("details")!;
    expect(details).not.toHaveAttribute("open");

    await userEvent.click(summary);
    expect(details).toHaveAttribute("open");
    const reference = screen.getByRole("textbox", { name: /Reference level/ });
    expect(reference).toHaveValue(SAVED_MARKET.spot.toFixed(2));

    await userEvent.clear(reference);
    await userEvent.type(reference, "700");
    await waitFor(() => expect(calls.price.at(-1)!.contract.reference_level).toBe(700));
    await settle();
  });
});
