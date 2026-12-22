import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { riskRequest } from "../../api/queries";
import { createQueryClient } from "../../api/queryClient";
import type { PricedRun } from "../../pages/usePricerState";
import { makeRun, RISK } from "../../test/fixtures";
import { mockRiskApi, riskFigures } from "../../test/risk";
import { RiskPanel } from "./RiskPanel";

const BUSY = "The pricing service is busy; try again in a moment.";

function renderPanel(run: PricedRun | null = makeRun()) {
  const client = createQueryClient();
  const ui = (r: PricedRun | null) => (
    <QueryClientProvider client={client}>
      <RiskPanel run={r} />
    </QueryClientProvider>
  );
  const view = render(ui(run));
  return { rerenderWith: (r: PricedRun) => view.rerender(ui(r)) };
}

const table = () => screen.getByRole("table", { name: /price change for a standard move/i });
const spotRow = () => within(table()).getByRole("row", { name: /^Spot \+1%( |$)/ });

/** Twice the delta for a 5,000-path run, so its row reads differently. */
function riskFor(paths: number) {
  if (paths !== 5000) return { result: RISK };
  const delta = { ...RISK.sensitivities.delta!, value: -0.002 };
  return { result: { ...RISK, sensitivities: { ...RISK.sensitivities, delta } }, delayMs: 150 };
}

describe("RiskPanel", () => {
  it("prices the risk of the run on screen, on the paths it used", async () => {
    const bodies = mockRiskApi();
    const run = makeRun(5000);
    renderPanel(run);
    await riskFigures();
    expect(bodies).toEqual([riskRequest(run.request.market, run.request.contract, 5000)]);
  });

  it("prices risk on at most 10,000 paths", async () => {
    const bodies = mockRiskApi();
    renderPanel(makeRun(24_576));
    await riskFigures();
    expect(bodies.map((b) => b.n_paths)).toEqual([10_000]);
  });

  it("shows each standard move with its standard error and whether it is resolved", async () => {
    mockRiskApi();
    renderPanel();
    await riskFigures();
    const table = screen.getByRole("table", { name: /price change for a standard move/i });
    expect(
      within(table)
        .getAllByRole("columnheader")
        .map((h) => h.textContent),
    ).toEqual(["Move", "Price change", "Std. error", "Resolved"]);
    const spot = within(table).getByRole("row", { name: /^Spot \+1% / });
    expect(within(spot).getByText("−0.0010")).toBeInTheDocument();
    expect(within(spot).getByText("0.0002")).toBeInTheDocument();
    expect(within(spot).getByRole("img", { name: "Resolved" })).toBeInTheDocument();
    const dividends = within(table).getByRole("row", { name: /^Dividends \+10\sbp/ });
    expect(within(dividends).getByText("within noise")).toBeInTheDocument();
    expect(within(table).getAllByRole("row")).toHaveLength(6);
  });

  it("holds the table's rows, labelled, while the run's risk loads", () => {
    renderPanel(null);
    expect(table()).toHaveAttribute("aria-busy", "true");
    expect(within(table()).getAllByRole("row")).toHaveLength(6);
    expect(within(spotRow()).queryByText(/\d\.\d{4}/)).toBeNull();
  });

  it("never shows one run's Greeks beside another run's price", async () => {
    mockRiskApi({ respond: (body) => riskFor(body.n_paths) });
    const { rerenderWith } = renderPanel(makeRun(2000));
    expect(await within(table()).findByText("−0.0010")).toBeInTheDocument();

    rerenderWith(makeRun(5000));
    expect(within(spotRow()).queryByText("−0.0010")).toBeNull();
    expect(table()).toHaveAttribute("aria-busy", "true");
    await waitFor(() => expect(within(spotRow()).getByText("−0.0020")).toBeInTheDocument());
    expect(table()).toHaveAttribute("aria-busy", "false");
  });

  it("shows the error and tries again on request", async () => {
    const status = { current: 503 as number | null };
    const bodies = mockRiskApi({ status });
    renderPanel();
    expect(await screen.findByText(BUSY)).toBeInTheDocument();
    status.current = null;
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    await riskFigures();
    expect(bodies).toHaveLength(2);
  });
});
