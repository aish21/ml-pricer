import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import { App } from "./App";
import { createQueryClient } from "./api/queryClient";
import { mockPricingApi } from "./test/pricing";
import { mockWorstOfApi } from "./test/worstOf";

/** Waits for the first price on the root route, so no update lands after the test. */
async function renderAt(path: string) {
  render(
    <QueryClientProvider client={createQueryClient()}>
      <MemoryRouter initialEntries={[path]}>
        <App />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  if (path === "/") await screen.findByText("0.9820");
}

beforeEach(() => {
  mockPricingApi();
});

describe("App shell", () => {
  it("shows the title, subtitle and both header links", async () => {
    await renderAt("/");
    expect(screen.getByRole("link", { name: "ML Pricer" })).toHaveAttribute("href", "/");
    expect(
      screen.getByText("Monte Carlo pricing for Phoenix autocallables"),
    ).toBeInTheDocument();
    const nav = screen.getByRole("navigation");
    expect(nav).toContainElement(screen.getByRole("link", { name: "How it works" }));
    const github = screen.getByRole("link", { name: "GitHub" });
    expect(github).toHaveAttribute("href", "https://github.com/aish21/ml-pricer");
    expect(github).toHaveAttribute("target", "_blank");
    expect(github).toHaveAttribute("rel", expect.stringContaining("noreferrer"));
  });

  it("marks the current page in the header", async () => {
    await renderAt("/");
    expect(screen.getByRole("link", { name: "ML Pricer" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: "How it works" })).not.toHaveAttribute("aria-current");

    await userEvent.click(screen.getByRole("link", { name: "How it works" }));
    expect(screen.getByRole("link", { name: "How it works" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(screen.getByRole("link", { name: "ML Pricer" })).not.toHaveAttribute("aria-current");
  });

  it("renders the pricer page at the root", async () => {
    await renderAt("/");
    expect(screen.getByRole("heading", { level: 1, name: "Price a Phoenix note" })).toBeInTheDocument();
  });

  it("navigates to the how-it-works page", async () => {
    await renderAt("/");
    await userEvent.click(screen.getByRole("link", { name: "How it works" }));
    expect(screen.getByRole("heading", { level: 1, name: "How it works" })).toBeInTheDocument();
  });

  it("opens the several-stocks page from the header", async () => {
    mockWorstOfApi();
    await renderAt("/");
    await userEvent.click(screen.getByRole("link", { name: "Several stocks" }));
    expect(
      screen.getByRole("heading", { level: 1, name: "Price a note on several stocks" }),
    ).toBeInTheDocument();
    expect(await screen.findByText("24,576 paths · 194 ms")).toBeInTheDocument();
  });

  it("renders the how-it-works page at its route", async () => {
    await renderAt("/how-it-works");
    expect(screen.getByRole("heading", { name: "How it works" })).toBeInTheDocument();
  });
});
