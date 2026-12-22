import { QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { createQueryClient } from "../api/queryClient";
import type { DiagnosticsRequest, PriceRequest } from "../api/types";
import { SAVED_MARKET } from "../fixtures/savedMarket";
import { adaptiveResult, API, diagnosticsBody, mockPricingApi } from "../test/pricing";
import { mockRiskApi, riskFigures } from "../test/risk";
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

function recordResearchCalls(
  response: () => Promise<Response> | Response,
  markets?: Record<string, { spot: number; delayMs: number }>,
) {
  const symbols: string[] = [];
  server.use(
    http.post(`${API}/market-data/research-term-structure`, async ({ request }) => {
      const body = (await request.json()) as { market: { symbol: string } };
      const symbol = body.market.symbol;
      symbols.push(symbol);
      const market = markets?.[symbol];
      if (!market) return response();
      await delay(market.delayMs);
      return HttpResponse.json({
        status: "success",
        market_term_structure: liveMarket(symbol, market.spot),
      });
    }),
  );
  return symbols;
}

function liveMarket(symbol: string, spot: number) {
  return { ...SAVED_MARKET, symbol, underlier_type: "equity", spot };
}

/** Builds a live market per symbol, after that symbol's delay in ms. */
function serveLiveMarkets(markets: Record<string, { spot: number; delayMs: number }>) {
  return recordResearchCalls(() => HttpResponse.json({}, { status: 500 }), markets);
}

describe("PricerPage", () => {
  it("opens priced on the saved market without building a live one", async () => {
    const research = recordResearchCalls(() => HttpResponse.json({}, { status: 500 }));
    const calls = mockPricingApi();
    renderPage();

    expect(await screen.findByText("0.9820")).toBeInTheDocument();
    expect(screen.getByText("± 0.0019 (95%)")).toBeInTheDocument();
    expect(screen.getByText("12,288 paths · 412 ms")).toBeInTheDocument();
    expect(screen.getByText("Adaptive Monte Carlo")).toBeInTheDocument();
    expect(screen.getByText("SPY · saved market from 21 Dec 2026")).toBeInTheDocument();
    expect(await screen.findByText("66.0%")).toBeInTheDocument();
    expect(screen.getByText("6.0%")).toBeInTheDocument();
    expect(screen.getByText("1.3")).toBeInTheDocument();

    expect(calls.price).toHaveLength(1);
    expect(calls.price[0]!.accuracy).toEqual({ half_width: 0.002, deadline_ms: 1000 });
    expect(calls.price[0]).not.toHaveProperty("n_paths");
    expect(calls.price[0]!.market.symbol).toBe("SPY");
    expect(calls.price[0]!.contract.reference_level).toBe(SAVED_MARKET.spot);
    expect(research).toEqual([]);
  });

  it("notes that the details come from a separate run, and on how many paths", async () => {
    mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");
    expect(
      screen.getByText(
        "Statistics and details come from a separate run of 5,000 paths; the Risk tab uses 10,000.",
      ),
    ).toBeInTheDocument();
  });

  it("keeps the statistics with the run on screen when the accuracy changes while they load", async () => {
    // ±0.002 meets its target on 12,288 paths; ±0.0005 runs out of time on 4,096.
    server.use(
      http.post(`${API}/phoenix/price`, async ({ request }) => {
        const body = (await request.json()) as PriceRequest;
        const result =
          body.accuracy!.half_width === 0.0005
            ? adaptiveResult(body, {
                price: 0.975,
                n_paths: 4_096,
                standard_error: 0.0006,
                stopped_by: "deadline",
              })
            : adaptiveResult(body);
        return HttpResponse.json({ status: "success", result });
      }),
    );
    // Each diagnostics request waits until the test releases it; its chance of autocall
    // names the path count it was priced on.
    const sent: { nPaths: number; onScreen: number }[] = [];
    const release: (() => void)[] = [];
    const pathsOnScreen = () =>
      Number(screen.getByText(/ paths · /).textContent!.split(" ")[0]!.replaceAll(",", ""));
    server.use(
      http.post(`${API}/phoenix/diagnostics`, async ({ request }) => {
        const onScreen = pathsOnScreen();
        const body = (await request.json()) as DiagnosticsRequest;
        sent.push({ nPaths: body.n_paths, onScreen });
        await new Promise<void>((resolve) => release.push(resolve));
        return HttpResponse.json({
          status: "success",
          diagnostics: diagnosticsBody(body.n_paths === 5000 ? 0.66 : 0.55),
        });
      }),
    );
    const user = userEvent.setup();
    renderPage();
    const stats = () => screen.getByText("Chance of autocall").closest("dl");

    await screen.findByText("0.9820");
    await waitFor(() => expect(sent).toHaveLength(1));

    await user.selectOptions(screen.getByRole("combobox", { name: "Accuracy" }), "0.0005");
    await screen.findByText("0.9750");
    expect(
      screen.getByText("Target ±0.0005 not reached in 1 s; this is the best estimate."),
    ).toBeInTheDocument();
    await waitFor(() => expect(sent).toHaveLength(2));

    // The first run's statistics arrive late, after the second run is on screen.
    act(() => release[0]!());
    await settle();
    expect(screen.queryByText("66.0%")).not.toBeInTheDocument();
    expect(within(stats()!).getAllByText("Loading")).toHaveLength(3);

    act(() => release[1]!());
    expect(await screen.findByText("55.0%")).toBeInTheDocument();
    expect(stats()).toHaveAttribute("aria-busy", "false");
    expect(screen.getByText("0.9750")).toBeInTheDocument();

    expect(sent.map((s) => s.nPaths)).toEqual([5000, 4_096]);
    for (const { nPaths, onScreen } of sent) expect(nPaths).toBe(Math.min(onScreen, 5000));
  });

  it("offers to reproduce a run only once one is priced", async () => {
    mockPricingApi();
    renderPage();
    const reproduce = () => screen.queryByRole("button", { name: "Reproduce this run" });
    expect(reproduce()).not.toBeInTheDocument();

    await screen.findByText("0.9820");
    expect(reproduce()).toBeInTheDocument();
  });

  it("prices risk for the run on screen only once the Risk tab opens", async () => {
    const calls = mockPricingApi();
    const risk = mockRiskApi();
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("0.9820");
    await settle();
    expect(risk).toEqual([]);

    await user.click(screen.getByRole("tab", { name: "Risk" }));
    await riskFigures();
    const priced = calls.price.at(-1)!;
    expect(risk).toEqual([
      { market: priced.market, contract: priced.contract, n_paths: 10_000, seed: 42 },
    ]);
  });

  it("tabs from the results tabs into the open panel, past Reproduce, then on to the form", async () => {
    mockPricingApi();
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("0.9820");
    await user.click(screen.getByRole("tab", { name: "Value breakdown" }));
    await user.tab();
    expect(screen.getByRole("tabpanel")).toHaveFocus();
    await user.tab();
    expect(screen.getByRole("button", { name: "Reproduce this run" })).toHaveFocus();
    await user.tab();
    const terms = screen.getByRole("region", { name: "Note terms" });
    expect(terms).toContainElement(document.activeElement as HTMLElement);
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
    const research = serveLiveMarkets({ NVDA: { spot: 180, delayMs: 50 } });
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

  it("clears a closed seasoned reference level when the market changes", async () => {
    serveLiveMarkets({ NVDA: { spot: 180, delayMs: 20 } });
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const summary = screen.getByText("Seasoned trade");
    await userEvent.click(summary);
    expect(screen.getByRole("textbox", { name: /Reference level/ })).toHaveValue("731.55");
    await userEvent.click(summary);

    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Underlier" }), "NVDA");
    await screen.findByText(/^NVDA · live market built/);
    await userEvent.click(summary);
    expect(screen.getByRole("textbox", { name: /Reference level/ })).toHaveValue("180.00");
    await waitFor(() => expect(calls.price.at(-1)!.contract.reference_level).toBe(180));
    await settle();
  });

  it("never pairs an open seasoned reference level with a new market", async () => {
    serveLiveMarkets({ NVDA: { spot: 180, delayMs: 20 } });
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");
    await userEvent.click(screen.getByText("Seasoned trade"));
    await settle();

    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Underlier" }), "NVDA");
    await screen.findByText(/^NVDA · live market built/);
    expect(screen.getByRole("textbox", { name: /Reference level/ })).toHaveValue("180.00");
    await settle();

    const nvda = calls.price.filter((body) => body.market.symbol === "NVDA");
    expect(nvda).toHaveLength(1);
    expect(nvda[0]!.contract.reference_level).toBe(180);
  });

  it("applies only the latest pick when an earlier build finishes later", async () => {
    const research = serveLiveMarkets({
      NVDA: { spot: 180, delayMs: 300 },
      QQQ: { spot: 610, delayMs: 20 },
    });
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const select = screen.getByRole("combobox", { name: "Underlier" });
    await userEvent.selectOptions(select, "NVDA");
    await screen.findByText("Building today's market for NVDA…");
    await userEvent.selectOptions(select, "QQQ");

    expect(await screen.findByText(/^QQQ · live market built/)).toBeInTheDocument();
    await settle();
    expect(screen.getByText(/^QQQ · live market built/)).toBeInTheDocument();
    expect(select).toHaveValue("QQQ");
    expect(research).toEqual(["NVDA", "QQQ"]);
    expect(calls.price.map((body) => body.market.symbol)).toEqual(["SPY", "QQQ"]);
  });

  it("builds again when a failed underlier is picked again", async () => {
    const research = recordResearchCalls(() => new HttpResponse(null, { status: 503 }));
    mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const select = screen.getByRole("combobox", { name: "Underlier" });
    await userEvent.selectOptions(select, "NVDA");
    await screen.findByRole("alert");
    expect(select).toHaveValue("SPY");

    await userEvent.selectOptions(select, "NVDA");
    await waitFor(() => expect(research).toEqual(["NVDA", "NVDA"]));
    expect(await screen.findByRole("alert")).toHaveTextContent(BUSY);
    await waitFor(() => expect(select).toHaveValue("SPY"));
  });

  it("clears out of date when the terms return to the priced note", async () => {
    const calls = mockPricingApi();
    renderPage();
    await screen.findByText("0.9820");

    const knockIn = screen.getByRole("textbox", { name: /Knock-in level/ });
    await userEvent.clear(knockIn);
    expect(screen.getByText("Out of date")).toBeInTheDocument();

    await userEvent.type(knockIn, "70");
    await waitFor(() => expect(screen.queryByText("Updating…")).not.toBeInTheDocument());
    expect(screen.queryByText("Out of date")).not.toBeInTheDocument();
    await settle();
    expect(calls.price).toHaveLength(1);
  });

  it("retries a busy price on request", async () => {
    const calls = mockPricingApi();
    server.use(
      http.post(`${API}/phoenix/price`, () => new HttpResponse(null, { status: 503 }), {
        once: true,
      }),
    );
    renderPage();

    expect(await screen.findByRole("alert")).toHaveTextContent(BUSY);
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));

    expect(await screen.findByText("0.9820")).toBeInTheDocument();
    expect(calls.price).toHaveLength(1);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows a retry after a failed re-price as updating, not failed", async () => {
    const calls = mockPricingApi();
    let busy = false;
    // Answers 503 while busy; otherwise waits, then falls through to the recording handler.
    server.use(
      http.post(`${API}/phoenix/price`, async () => {
        if (busy) return new HttpResponse(null, { status: 503 });
        await delay(100);
      }),
    );
    renderPage();
    await screen.findByText("0.9820");

    const coupon = screen.getByRole("textbox", { name: /Coupon rate/ });
    await userEvent.clear(coupon);
    await userEvent.type(coupon, "3");
    await waitFor(() => expect(calls.price).toHaveLength(2));
    await waitFor(() => expect(screen.queryByText("Updating…")).not.toBeInTheDocument());

    // New terms next to priced ones: their request fails, so the price is out of date.
    busy = true;
    await userEvent.clear(coupon);
    await userEvent.type(coupon, "4");
    expect(await screen.findByRole("alert")).toHaveTextContent(BUSY);

    busy = false;
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText("Updating…")).toBeInTheDocument();
    await waitFor(() => expect(calls.price).toHaveLength(3));
    await waitFor(() => expect(screen.queryByText("Updating…")).not.toBeInTheDocument());
  });
});
