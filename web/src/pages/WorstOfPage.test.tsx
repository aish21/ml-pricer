import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import { createQueryClient } from "../api/queryClient";
import type { WorstOfRequest } from "../api/types";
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
    expect(priceCard()).toHaveTextContent("about 420,000 paths without ML, 17× as many");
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
      await within(comparison()).findByRole("button", {
        name: "Run it with ML",
      }),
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
    await waitFor(() => expect(calls.at(-1)!.stocks.map((s) => s.symbol)).toEqual(["META", "JPM"]));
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
      expect(calls.at(-1)).toMatchObject({
        correlation: 0.6,
        risk_free_rate: 0.03,
      }),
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

  it.each([
    [40_000, "1.6× as many"],
    [213, "ML does not reduce the paths this note needs. It is easy to price either way."],
    [0, "ML does not reduce the paths this note needs. It is easy to price either way."],
  ])("describes a saving of %i plain paths truthfully", async (plain_paths, text) => {
    mockWorstOfApi(() => worstOfResult(true, { plain_paths }));
    renderPage();
    await within(priceCard()).findByText("0.8866");
    expect(priceCard()).toHaveTextContent(text);
    expect(priceCard()).not.toHaveTextContent("0× as many");
  });

  it("can run a note again after it ran out of time", async () => {
    let late = true;
    const calls = mockWorstOfApi(() => worstOfResult(true, { target_met: !late }));
    const user = renderPage();
    const again = await within(priceCard()).findByRole("button", {
      name: "Run again",
    });

    late = false;
    await user.click(again);

    await waitFor(() => expect(again).not.toBeInTheDocument());
    expect(calls).toHaveLength(2);
  });

  it("runs a failed method from its row in the table", async () => {
    mockWorstOfApi();
    const user = renderPage();
    await within(priceCard()).findByText("0.8866");
    server.use(http.post(`${API}/worst-of/price`, () => HttpResponse.json({}, { status: 503 })));
    await user.click(mlSwitch());
    await screen.findByRole("alert");

    mockWorstOfApi();
    await user.click(within(comparison()).getByRole("button", { name: "Run it without ML" }));

    expect(await within(priceCard()).findByText("0.8871")).toBeInTheDocument();
  });

  it("stops the run it is leaving, so the two never compete for the server", async () => {
    let left: AbortSignal | undefined;
    server.use(
      http.post(`${API}/worst-of/price`, async ({ request }) => {
        const body = (await request.clone().json()) as WorstOfRequest;
        if (body.use_ml) {
          left = request.signal;
          await new Promise((resolve) => setTimeout(resolve, 300));
        }
        return HttpResponse.json({
          status: "success",
          result: worstOfResult(body.use_ml!),
        });
      }),
    );
    const user = renderPage();
    expect(within(comparison()).getByText("Running…")).toBeInTheDocument();
    await waitFor(() => expect(left).toBeDefined());

    await user.click(mlSwitch());

    await within(priceCard()).findByText("0.8871");
    expect(left!.aborted).toBe(true);
    expect(
      within(comparison()).getByRole("button", { name: "Run it with ML" }),
    ).toBeInTheDocument();
  });

  it("shows no comparison, and prices nothing, while a term is invalid", async () => {
    const calls = mockWorstOfApi();
    const user = renderPage();
    await within(priceCard()).findByText("0.8866");

    await user.clear(screen.getByRole("textbox", { name: "AMZN volatility" }));
    expect(comparison()).toHaveTextContent("Correct the terms to compare.");
    expect(comparison()).not.toHaveTextContent("0.8866");

    await user.click(mlSwitch());
    await new Promise((resolve) => setTimeout(resolve, 400));
    expect(calls).toHaveLength(1);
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
