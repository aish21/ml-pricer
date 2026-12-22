import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createQueryClient } from "../../api/queryClient";
import { DIAGNOSTICS } from "../../test/fixtures";
import { DetailTabs } from "./DetailTabs";

// The chart chunk cannot be fetched, as after a redeploy replaces its hashed file.
vi.mock("../ValueBreakdown/ValueBreakdown", () => {
  throw new Error("Failed to fetch dynamically imported module");
});

describe("DetailTabs when a chart chunk fails to load", () => {
  afterEach(() => vi.restoreAllMocks());

  it("shows the error in that panel and keeps the tabs usable", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    render(
      <QueryClientProvider client={createQueryClient()}>
        <DetailTabs
          run={null}
          diagnostics={DIAGNOSTICS}
          diagnosticsError={null}
          diagnosticsStale={false}
        />
      </QueryClientProvider>,
    );
    expect(await screen.findByRole("alert", {}, { timeout: 5000 })).toHaveTextContent(
      "This view could not be loaded. Reload the page to try again.",
    );
    await userEvent.click(screen.getByRole("tab", { name: "Risk" }));
    expect(screen.getByRole("table", { name: /spot and volatility/i })).toBeInTheDocument();
  });
});
