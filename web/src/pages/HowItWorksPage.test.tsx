import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import { HowItWorksPage } from "./HowItWorksPage";

function renderPage() {
  return render(
    <MemoryRouter>
      <HowItWorksPage />
    </MemoryRouter>,
  );
}

describe("HowItWorksPage", () => {
  it("has the three sections, in order", () => {
    renderPage();
    expect(screen.getByRole("heading", { level: 1, name: "How it works" })).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 2 }).map((h) => h.textContent)).toEqual([
      "The note",
      "Monte Carlo",
      "Can ML do it faster?",
    ]);
  });

  it("draws the barrier ladder as a labelled picture", () => {
    renderPage();
    expect(screen.getByRole("img", { name: /autocall.*105%.*coupon.*100%.*knock-in.*70%/i }))
      .toBeInTheDocument();
  });

  it("shows the cost-study figure with its alt text", () => {
    renderPage();
    const figure = screen.getByRole("img", {
      name: "Error against time per price for the surrogate and two Monte Carlo estimators",
    });
    expect(figure).toHaveAttribute("src", "/surrogate-vs-monte-carlo.svg");
  });

  it("links the full study and the research log in new tabs", () => {
    renderPage();
    for (const [name, href] of [
      [
        "Read the full study",
        "https://github.com/aish21/ml-pricer/blob/research-v1/docs/surrogate-vs-monte-carlo-v1.md",
      ],
      ["research log", "https://github.com/aish21/ml-pricer/blob/master/docs/research-log.md"],
    ] as const) {
      const link = screen.getByRole("link", { name });
      expect(link).toHaveAttribute("href", href);
      expect(link).toHaveAttribute("target", "_blank");
      expect(link).toHaveAttribute("rel", "noreferrer");
    }
  });

  it("links back to the pricer", () => {
    renderPage();
    expect(screen.getByRole("link", { name: "Back to the pricer" })).toHaveAttribute("href", "/");
  });

  it("stays under 400 words", () => {
    const { container } = renderPage();
    // Text nodes joined by spaces, so adjacent elements' words stay apart.
    const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
    const text: string[] = [];
    while (walker.nextNode()) text.push(walker.currentNode.textContent ?? "");
    const words = text.join(" ").split(/\s+/).filter(Boolean);
    expect(words.length).toBeLessThan(400);
  });
});
