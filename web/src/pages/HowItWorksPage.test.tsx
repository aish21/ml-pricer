import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { HowItWorksPage } from "./HowItWorksPage";

function renderPage(path = "/how-it-works") {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <HowItWorksPage />
    </MemoryRouter>,
  );
}

describe("HowItWorksPage", () => {
  it("has the four sections, in order", () => {
    renderPage();
    expect(screen.getByRole("heading", { level: 1, name: "How it works" })).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 2 }).map((h) => h.textContent)).toEqual([
      "The note",
      "Monte Carlo",
      "Can ML replace it?",
      "Can ML speed it up?",
    ]);
  });

  it("scrolls to the section named in the link", () => {
    const scrolled = vi.fn();
    Element.prototype.scrollIntoView = function () {
      scrolled(this.id);
    };
    renderPage("/how-it-works#ml-inside");
    expect(scrolled).toHaveBeenCalledExactlyOnceWith("ml-inside");
  });

  it("links the several-stocks page and its write-up", () => {
    renderPage();
    expect(screen.getByRole("link", { name: "Try it on your own basket" })).toHaveAttribute(
      "href",
      "/worst-of",
    );
    expect(screen.getByRole("link", { name: "read the write-up" })).toHaveAttribute(
      "href",
      "https://github.com/aish21/ml-pricer/blob/master/docs/ml-inside-monte-carlo.md",
    );
  });

  it("draws the barrier ladder as a labelled picture", () => {
    renderPage();
    expect(
      screen.getByRole("img", {
        name: /autocall.*105%.*coupon.*100%.*knock-in.*70%/i,
      }),
    ).toBeInTheDocument();
  });

  it("describes knock-in as monitored on every simulation-grid date, at or below the barrier", () => {
    renderPage();
    expect(
      screen.getByText(
        /at or below the knock-in barrier on any date of the simulation grid \(252 equal steps, plus the observation dates\)/,
      ),
    ).toBeInTheDocument();
  });

  it("says Monte Carlo runs until the chosen accuracy is reached, within one second", () => {
    renderPage();
    expect(
      screen.getByText(/adds paths until the chosen accuracy is reached, within one second/),
    ).toBeInTheDocument();
  });

  it("compares Monte Carlo with the shadow model the app runs, not the research model", () => {
    renderPage();
    expect(
      screen.getByText(
        /The model the app runs in shadow, trained for live markets, is less accurate: about 1\.5% of notional on average\. Monte Carlo matches that with about 20 paths in about a millisecond, faster than the model.s 2\.7 ms, so the app prices with Monte Carlo\./,
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/faster than the surrogate runs/)).not.toBeInTheDocument();
  });

  it("shows the cost-study figure with its alt text, linked at full size", () => {
    renderPage();
    const figure = screen.getByRole("img", {
      name: "Error against time per price for the surrogate and two Monte Carlo estimators",
    });
    expect(figure).toHaveAttribute("src", "/surrogate-vs-monte-carlo.svg");
    const fullSize = screen.getByRole("link", {
      name: /open the full-size chart/i,
    });
    expect(fullSize).toContainElement(figure);
    expect(fullSize).toHaveAttribute("href", "/surrogate-vs-monte-carlo.svg");
    expect(fullSize).toHaveAttribute("target", "_blank");
    expect(fullSize).toHaveAttribute("rel", "noreferrer");
  });

  it("explains the figure's second product", () => {
    renderPage();
    expect(
      screen.getByText(
        /also covered a barrier reverse convertible; this app prices the Phoenix only/,
      ),
    ).toBeInTheDocument();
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

  it("stays under 520 words", () => {
    const { container } = renderPage();
    // Every text node on the page (headings, lists, captions, link and diagram text),
    // joined by spaces so adjacent elements' words stay apart.
    const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
    const text: string[] = [];
    while (walker.nextNode()) text.push(walker.currentNode.textContent ?? "");
    const words = text
      .join(" ")
      .split(/\s+/)
      .filter((word) => /\w/.test(word));
    expect(words.length).toBeLessThan(520);
  });
});
