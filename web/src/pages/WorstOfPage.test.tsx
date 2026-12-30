import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import { createQueryClient } from "../api/queryClient";
import { API } from "../test/pricing";
import { server } from "../test/server";
import { mockWorstOfApi, worstOfResult } from "../test/worstOf";
import { WorstOfPage } from "./WorstOfPage";

function renderPage() {
  render(
    <QueryClientProvider client={createQueryClient()}>
      <MemoryRouter>
        <WorstOfPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return userEvent.setup();
}

const priceCard = () => screen.getByRole("region", { name: /^Price/ });
const comparison = () => screen.getByRole("region", { name: "The same note, both ways" });
const mlSwitch = () => screen.getByRole("switch", { name: "ML assistance" });

describe("WorstOfPage", () => {
  it("opens priced with ML, and says what the plain engine would need", async () => {
    const calls = mockWorstOfApi();
    renderPage();

    expect(await within(priceCard()).findByText("0.8866")).toBeInTheDocument();
    expect(within(priceCard()).getByText("± 0.00042 (95%)")).toBeInTheDocument();
    expect(within(priceCard()).getByText("24,576 paths · 194 ms")).toBeInTheDocument();
    expect(within(priceCard()).getByText("420,000 paths")).toBeInTheDocument();
    expect(mlSwitch()).toBeChecked();
    expect(calls).toHaveLength(1);
    expect(calls[0]!.use_ml).toBe(true);
    expect(calls[0]!.stocks.map((s) => s.symbol)).toEqual(["MSFT", "AMZN", "META"]);
  });

  it("claims a speed-up only after the visitor has run the note both ways", async () => {
    const calls = mockWorstOfApi();
    const user = renderPage();
    await within(priceCard()).findByText("0.8866");
    expect(comparison()).not.toHaveTextContent("faster");

    await user.click(mlSwitch());

    expect(await within(priceCard()).findByText("0.8871")).toBeInTheDocument();
    expect(comparison()).toHaveTextContent(
      "ML met the target 5.8× faster: 194 ms instead of 1.1 s. The prices differ by 0.0005, within their combined error of 0.00065.",
    );
    // The two requests differ in nothing but the switch.
    expect(calls[1]).toEqual({ ...calls[0], use_ml: false });

    // Going back reuses the answer.
    await user.click(mlSwitch());
    expect(await within(priceCard()).findByText("0.8866")).toBeInTheDocument();
    expect(calls).toHaveLength(2);
  });

  it("drops the comparison when the note changes", async () => {
    mockWorstOfApi();
    const user = renderPage();
    await within(priceCard()).findByText("0.8866");
    await user.click(mlSwitch());
    await waitFor(() => expect(comparison()).toHaveTextContent("faster"));

    await user.selectOptions(screen.getByLabelText("Basket"), "10 large companies");

    await waitFor(() => expect(comparison()).not.toHaveTextContent("faster"));
    expect(
      await within(comparison()).findByRole("button", { name: "Run it with ML" }),
    ).toBeInTheDocument();
  });

  it("marks the price out of date on an invalid term, and sends nothing", async () => {
    const calls = mockWorstOfApi();
    const user = renderPage();
    await within(priceCard()).findByText("0.8866");

    const vol = screen.getByRole("textbox", { name: "AMZN volatility" });
    await user.clear(vol);
    await user.type(vol, "95");

    expect(screen.getByText("Volatility: Must be 10% to 80%")).toBeInTheDocument();
    expect(vol).toBeInvalid();
    expect(within(priceCard()).getByText("Out of date")).toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 400));
    // Typing passes through nothing valid: "", "9" and "95" are all out of range.
    expect(calls).toHaveLength(1);
  });

  it("adds and removes stocks, and keeps at least two", async () => {
    const calls = mockWorstOfApi();
    const user = renderPage();
    await within(priceCard()).findByText("0.8866");

    await user.selectOptions(screen.getByLabelText("Add a stock"), "JPM");
    await waitFor(() => expect(calls.at(-1)!.stocks).toHaveLength(4));
    expect(screen.getByLabelText("Basket")).toHaveDisplayValue("Your own basket");

    await user.click(screen.getByRole("button", { name: "Remove MSFT" }));
    await user.click(screen.getByRole("button", { name: "Remove AMZN" }));
    await waitFor(() =>
      expect(calls.at(-1)!.stocks.map((s) => s.symbol)).toEqual(["META", "JPM"]),
    );
    expect(screen.getByRole("button", { name: "Remove META" })).toBeDisabled();
  });

  it("replaces the saved market with a live one on request", async () => {
    const calls = mockWorstOfApi();
    server.use(
      http.post(`${API}/worst-of/market`, async ({ request }) => {
        const { symbols } = (await request.json()) as { symbols: string[] };
        const stocks = symbols.map((symbol) => ({
          symbol,
          volatility: 0.5,
          dividend_yield: 0.01,
        }));
        const market = {
          stocks,
          correlation: 0.6,
          risk_free_rate: 0.03,
          as_of: "2027-01-04T15:00:00Z",
        };
        return HttpResponse.json({ status: "success", market });
      }),
    );
    const user = renderPage();
    await within(priceCard()).findByText("0.8866");
    expect(screen.getByText(/Saved market from 30 Dec 2026/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Use live market data" }));

    expect(await screen.findByText(/Live market built/)).toBeInTheDocument();
    await waitFor(() =>
      expect(calls.at(-1)).toMatchObject({ correlation: 0.6, risk_free_rate: 0.03 }),
    );
  });

  it("keeps pricing on the saved market when live data fails", async () => {
    mockWorstOfApi();
    server.use(http.post(`${API}/worst-of/market`, () => HttpResponse.json({}, { status: 502 })));
    const user = renderPage();
    await within(priceCard()).findByText("0.8866");

    await user.click(screen.getByRole("button", { name: "Use live market data" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Live market data is not available right now.",
    );
    expect(screen.getByText(/Saved market from/)).toBeInTheDocument();
  });

  it("says when a price was made without the network", async () => {
    mockWorstOfApi(() => ({
      ...worstOfResult(false),
      ml: {
        used: false,
        plain_paths: null,
        unavailable_reason: "the hedge network could not be loaded",
      },
    }));
    renderPage();
    expect(
      await screen.findByText("Priced without ML: the hedge network could not be loaded."),
    ).toBeInTheDocument();
  });
});
