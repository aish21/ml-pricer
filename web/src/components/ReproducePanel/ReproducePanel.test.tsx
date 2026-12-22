import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { PriceResult } from "../../api/types";
import type { PricedRun } from "../../pages/usePricerState";
import { makeRun } from "../../test/fixtures";
import { ReproducePanel } from "./ReproducePanel";

const CONTRACT_ID = "sha256:3f9a2c41b7d0e85f6a1c9e2d4b7f0a3c5e8d1b6f9a2c4e7d0b3f6a9c2e5d8b1f";
const MARKET_ID = "sha256:9c1e4b7a2d5f8c0e3b6a9d2f5c8e1b4a7d0f3c6e9b2a5d8f1c4e7b0a3d6f9c2e";

function pricedRun(): PricedRun {
  const { request, result } = makeRun();
  return {
    request,
    result: {
      ...result,
      seed: request.seed,
      contract: { ...request.contract, contract_id: CONTRACT_ID },
      market_term_structure: { term_structure_id: MARKET_ID },
    } as PriceResult,
  };
}

async function openDialog() {
  const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name: "Reproduce this run" }));
  return {
    user,
    dialog: screen.getByRole("dialog", { name: "Reproduce this run" }),
  };
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("ReproducePanel", () => {
  it("offers nothing before the first price", () => {
    render(<ReproducePanel run={null} />);
    expect(screen.queryByRole("button", { name: "Reproduce this run" })).not.toBeInTheDocument();
  });

  it("keeps the identifiers out of view until opened", () => {
    render(<ReproducePanel run={pricedRun()} />);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.queryByText(CONTRACT_ID)).not.toBeVisible();
  });

  it("shows the ids, seed and paths used from the response, and the accuracy asked for", async () => {
    render(<ReproducePanel run={pricedRun()} />);
    const { dialog } = await openDialog();
    const value = (term: string) => within(dialog).getByText(term).nextElementSibling;
    expect(value("Contract id")).toHaveTextContent(CONTRACT_ID);
    expect(value("Market id")).toHaveTextContent(MARKET_ID);
    expect(value("Seed")).toHaveTextContent(String(pricedRun().result.seed));
    expect(value("Accuracy target")).toHaveTextContent(/^±0\.002$/);
    expect(value("Deadline")).toHaveTextContent(/^1,000 ms$/);
    expect(value("Paths")).toHaveTextContent(/^12,288$/);
  });

  it("says a run stopped by its target reproduces exactly, and one stopped by its deadline may not", async () => {
    render(<ReproducePanel run={pricedRun()} />);
    const { dialog } = await openDialog();
    expect(dialog).toHaveTextContent(/stopped by its accuracy target reproduces exactly/);
    expect(dialog).toHaveTextContent(/stopped by its deadline may not/);
  });

  it("moves focus into the dialog, closes on Escape and returns focus", async () => {
    render(<ReproducePanel run={pricedRun()} />);
    const trigger = screen.getByRole("button", { name: "Reproduce this run" });
    const { user, dialog } = await openDialog();
    expect(dialog).toContainElement(document.activeElement as HTMLElement);

    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();
  });

  it("closes from its Close button and returns focus", async () => {
    render(<ReproducePanel run={pricedRun()} />);
    const trigger = screen.getByRole("button", { name: "Reproduce this run" });
    const { user, dialog } = await openDialog();

    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();
  });

  it("downloads the exact request and the response, named by the contract hash", async () => {
    const blobs: Blob[] = [];
    URL.createObjectURL = vi.fn((blob: Blob) => {
      blobs.push(blob);
      return "blob:run";
    });
    URL.revokeObjectURL = vi.fn();
    const downloads: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      downloads.push(`${this.download} ${this.href}`);
    });
    const run = pricedRun();
    render(<ReproducePanel run={run} />);
    const { dialog } = await openDialog();

    vi.useFakeTimers();
    fireEvent.click(within(dialog).getByRole("button", { name: "Download JSON" }));

    expect(downloads).toEqual(["ml-pricer-3f9a2c41b7d0.json blob:run"]);
    expect(blobs).toHaveLength(1);
    expect(blobs[0]!.type).toBe("application/json");
    // Kept alive long enough for a slow browser to start a large download.
    vi.advanceTimersByTime(39_000);
    expect(URL.revokeObjectURL).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1_000);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:run");

    // jsdom reads a blob on a real timer.
    vi.useRealTimers();
    const file = JSON.parse(await blobs[0]!.text()) as unknown;
    expect(file).toEqual({ request: run.request, response: run.result });
  });
});
