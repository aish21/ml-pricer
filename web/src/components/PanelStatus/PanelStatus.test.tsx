import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PanelError, PanelLoading } from "./PanelStatus";

describe("PanelStatus", () => {
  it("reserves the height of the view that is loading", () => {
    const { container } = render(<PanelLoading height={180} />);
    expect(container.firstElementChild!.firstElementChild).toHaveStyle({ height: "180px" });
    expect(screen.getByText("Loading…")).toBeInTheDocument();
  });

  it("offers to try again only when it can", async () => {
    const retry = vi.fn();
    const { rerender } = render(<PanelError message="Failed." height={180} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Failed.");
    expect(screen.queryByRole("button")).toBeNull();
    rerender(<PanelError message="Failed." height={180} onRetry={retry} />);
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalledOnce();
  });
});
