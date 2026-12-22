import { QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { describe, expect, it } from "vitest";
import { createQueryClient } from "../../api/queryClient";
import type { PricedRun } from "../../pages/usePricerState";
import { DIAGNOSTICS, makeRun } from "../../test/fixtures";
import { mockRiskApi, riskFigures } from "../../test/risk";
import { DetailTabs } from "./DetailTabs";

function renderTabs(run: PricedRun | null = makeRun(), diagnosticsStale = false) {
  const client = createQueryClient();
  const tabs = (r: PricedRun | null) => (
    <DetailTabs
      run={r}
      diagnostics={DIAGNOSTICS}
      diagnosticsError={null}
      diagnosticsStale={diagnosticsStale}
    />
  );
  const wrap = (ui: ReactElement) => (
    <QueryClientProvider client={client}>{ui}</QueryClientProvider>
  );
  const view = render(wrap(tabs(run)));
  return { rerenderWith: (r: PricedRun) => view.rerender(wrap(tabs(r))) };
}

/** Long enough for a request that was going to fire to have fired. */
async function settle() {
  await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
}

describe("DetailTabs", () => {
  it("follows the tabs pattern, opening on the value breakdown", async () => {
    renderTabs(null);
    const tabs = screen.getAllByRole("tab");
    expect(tabs.map((t) => t.textContent)).toEqual(["Value breakdown", "Convergence", "Risk"]);
    expect(screen.getByRole("tablist")).toBeInTheDocument();
    expect(tabs.map((t) => t.getAttribute("aria-selected"))).toEqual(["true", "false", "false"]);
    expect(tabs.map((t) => t.tabIndex)).toEqual([0, -1, -1]);
    const panel = screen.getByRole("tabpanel");
    expect(panel).toHaveAttribute("id", tabs[0]!.getAttribute("aria-controls"));
    expect(panel).toHaveAccessibleName("Value breakdown");
    expect(panel.tabIndex).toBe(0);
    // The chart loads lazily; the first import transforms Recharts, which takes a while.
    const summary = "Early redemption contributes 68.5% of the price.";
    expect(await screen.findByText(summary, {}, { timeout: 5000 })).toBeInTheDocument();
  });

  it("moves focus and selection with the arrow, Home and End keys", async () => {
    const user = userEvent.setup();
    renderTabs(null);
    await user.click(screen.getByRole("tab", { name: "Value breakdown" }));
    await user.keyboard("{ArrowRight}");
    const convergence = screen.getByRole("tab", { name: "Convergence" });
    expect(convergence).toHaveFocus();
    expect(convergence).toHaveAttribute("aria-selected", "true");
    expect(convergence.tabIndex).toBe(0);
    expect(screen.getByRole("tabpanel")).toHaveAccessibleName("Convergence");

    await user.keyboard("{End}");
    expect(screen.getByRole("tab", { name: "Risk" })).toHaveFocus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "Value breakdown" })).toHaveFocus();
    await user.keyboard("{ArrowLeft}");
    expect(screen.getByRole("tab", { name: "Risk" })).toHaveAttribute("aria-selected", "true");
    await user.keyboard("{Home}");
    expect(screen.getByRole("tab", { name: "Value breakdown" })).toHaveFocus();
  });

  it("leaves Alt, Ctrl and Meta arrow keys to the browser", async () => {
    const user = userEvent.setup();
    renderTabs(null);
    await user.click(screen.getByRole("tab", { name: "Value breakdown" }));
    for (const modifier of ["Alt", "Control", "Meta"]) {
      await user.keyboard(`{${modifier}>}{ArrowRight}{End}{/${modifier}}`);
    }
    expect(screen.getByRole("tab", { name: "Value breakdown" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
  });

  it("shows no grid for earlier terms while the current ones load", async () => {
    mockRiskApi();
    const user = userEvent.setup();
    renderTabs(makeRun(), true);
    await user.click(screen.getByRole("tab", { name: "Risk" }));
    await riskFigures();
    expect(screen.queryByRole("table", { name: /spot and volatility/i })).toBeNull();
    expect(screen.queryByText("0.9480")).toBeNull();
  });

  it("tabs from the active tab into its panel", async () => {
    const user = userEvent.setup();
    renderTabs(null);
    await user.click(screen.getByRole("tab", { name: "Value breakdown" }));
    await user.tab();
    expect(screen.getByRole("tabpanel")).toHaveFocus();
  });

  it("requests risk only once the Risk tab is opened, for the run on screen", async () => {
    const bodies = mockRiskApi();
    const user = userEvent.setup();
    renderTabs(makeRun(2000));
    await settle();
    expect(bodies).toHaveLength(0);

    await user.click(screen.getByRole("tab", { name: "Risk" }));
    await riskFigures();
    expect(bodies).toHaveLength(1);
    expect(bodies[0]).toMatchObject({ n_paths: 2000, seed: 42 });
    expect(bodies[0]!.market.spot).toBe(100);
  });

  it("does not repeat the request when the Risk tab reopens on the same run", async () => {
    const bodies = mockRiskApi();
    const user = userEvent.setup();
    const { rerenderWith } = renderTabs(makeRun(2000));
    await user.click(screen.getByRole("tab", { name: "Risk" }));
    await riskFigures();
    await user.click(screen.getByRole("tab", { name: "Convergence" }));
    await user.click(screen.getByRole("tab", { name: "Risk" }));
    await riskFigures();
    await settle();
    expect(bodies).toHaveLength(1);

    // A new run while the tab is open is priced at once...
    rerenderWith(makeRun(5000));
    await settle();
    expect(bodies.map((b) => b.n_paths)).toEqual([2000, 5000]);

    // ...and one made while it is closed waits until it reopens.
    await user.click(screen.getByRole("tab", { name: "Value breakdown" }));
    rerenderWith(makeRun(10000));
    await settle();
    expect(bodies).toHaveLength(2);
    await user.click(screen.getByRole("tab", { name: "Risk" }));
    await settle();
    expect(bodies.map((b) => b.n_paths)).toEqual([2000, 5000, 10000]);
  });

  it("shows the diagnostics error in place of the charts", async () => {
    const client = createQueryClient();
    render(
      <QueryClientProvider client={client}>
        <DetailTabs
          run={null}
          diagnostics={null}
          diagnosticsError="The pricing request failed."
          diagnosticsStale={false}
        />
      </QueryClientProvider>,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("The pricing request failed.");
  });
});
