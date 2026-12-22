import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import { App } from "./App";

function renderAt(path: string) {
  render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
}

describe("App shell", () => {
  it("shows the title, subtitle and both header links", () => {
    renderAt("/");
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

  it("renders the pricer page at the root", () => {
    renderAt("/");
    expect(screen.getByRole("heading", { level: 1, name: "Price a Phoenix note" })).toBeInTheDocument();
  });

  it("navigates to the how-it-works page", async () => {
    renderAt("/");
    await userEvent.click(screen.getByRole("link", { name: "How it works" }));
    expect(screen.getByRole("heading", { level: 1, name: "How it works" })).toBeInTheDocument();
  });

  it("renders the how-it-works page at its route", () => {
    renderAt("/how-it-works");
    expect(screen.getByRole("heading", { name: "How it works" })).toBeInTheDocument();
  });
});
