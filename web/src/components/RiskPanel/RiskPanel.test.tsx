import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { riskRequest } from "../../api/queries";
import { createQueryClient } from "../../api/queryClient";
import { makeRun } from "../../test/fixtures";
import { mockRiskApi } from "../../test/risk";
import { RiskPanel } from "./RiskPanel";

const BUSY = "The pricing service is busy; try again in a moment.";

function renderPanel(run = makeRun()) {
  render(
    <QueryClientProvider client={createQueryClient()}>
      <RiskPanel run={run} />
    </QueryClientProvider>,
  );
}

describe("RiskPanel", () => {
  it("prices the risk of the run on screen", async () => {
    const bodies = mockRiskApi();
    const run = makeRun(5000);
    renderPanel(run);
    await screen.findByRole("table", { name: /price change for a standard move/i });
    expect(bodies).toEqual([
      riskRequest(run.request.market, run.request.contract, run.request.n_paths),
    ]);
  });

  it("shows each standard move with its standard error and whether it is resolved", async () => {
    mockRiskApi();
    renderPanel();
    const table = await screen.findByRole("table", { name: /price change for a standard move/i });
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

  it("shows the error and tries again on request", async () => {
    const status = { current: 503 as number | null };
    const bodies = mockRiskApi(status);
    renderPanel();
    expect(await screen.findByText(BUSY)).toBeInTheDocument();
    status.current = null;
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("table", { name: /price change for a standard move/i }),
    ).toBeInTheDocument();
    expect(bodies).toHaveLength(2);
  });
});
