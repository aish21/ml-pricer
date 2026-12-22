import { render, screen } from "@testing-library/react";
import { lazy, Suspense } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ViewBoundary } from "./ViewBoundary";

const MESSAGE = "This view could not be loaded. Reload the page to try again.";

describe("ViewBoundary", () => {
  afterEach(() => vi.restoreAllMocks());

  it("shows the panel error, at the reserved height, when a lazy view fails to load", async () => {
    // React reports the caught error to the console; the boundary is what is under test.
    vi.spyOn(console, "error").mockImplementation(() => {});
    const Broken = lazy(() =>
      Promise.reject(new Error("Failed to fetch dynamically imported module")),
    );
    render(
      <>
        <ViewBoundary height={176}>
          <Suspense fallback={null}>
            <Broken />
          </Suspense>
        </ViewBoundary>
        <p>The price stays</p>
      </>,
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(MESSAGE);
    expect(screen.getByRole("alert").parentElement).toHaveStyle({ minHeight: "176px" });
    expect(screen.getByText("The price stays")).toBeInTheDocument();
  });

  it("renders its view when nothing fails", () => {
    render(
      <ViewBoundary height={176}>
        <p>Chart</p>
      </ViewBoundary>,
    );
    expect(screen.getByText("Chart")).toBeInTheDocument();
  });
});
