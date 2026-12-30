import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import { expect, test } from "./api";

const AXE_TAGS = ["wcag2a", "wcag2aa", "wcag21aa"];

async function seriousViolations(page: Page) {
  const { violations } = await new AxeBuilder({ page }).withTags(AXE_TAGS).analyze();
  return violations
    .filter((v) => v.impact === "serious" || v.impact === "critical")
    .map((v) => ({ id: v.id, impact: v.impact, targets: v.nodes.map((n) => n.target) }));
}

/** The first price and its interval are on screen: the app is ready. */
async function priced(page: Page) {
  await expect(page.getByText(/± .* \(95%\)/)).toBeVisible();
}

test("opens already priced, without waiting on a live market", async ({ page, api }) => {
  await page.goto("/");
  await expect(page.getByText(/± .* \(95%\)/)).toBeVisible({ timeout: 3000 });
  await expect(page.getByText(/^[\d,]+ paths · \d+ ms$/)).toBeVisible();
  await expect(page.getByText("Adaptive Monte Carlo")).toBeVisible();
  await expect(page.getByText(/^Statistics and details come from a separate run/)).toBeVisible();
  expect(api.calls).toContain("price");
  expect(api.calls).not.toContain("research-term-structure");
});

test("the Risk tab shows five rows and the spot-vol grid", async ({ page }) => {
  await page.goto("/");
  await priced(page);
  await page.getByRole("tab", { name: "Risk" }).click();
  const table = page.getByRole("table", { name: /Price change for a standard move/ });
  await expect(table.getByRole("row")).toHaveCount(6); // header plus five moves
  await expect(page.getByRole("table")).toHaveCount(2); // Greeks and spot-vol grid
});

test("has no serious accessibility violations on the pricing screen", async ({ page }) => {
  await page.goto("/");
  await priced(page);
  await expect(page.getByRole("tab", { name: "Value breakdown", selected: true })).toBeVisible();
  expect(await seriousViolations(page)).toEqual([]);

  await page.getByRole("tab", { name: "Risk" }).click();
  await expect(page.getByRole("table")).toHaveCount(2);
  expect(await seriousViolations(page)).toEqual([]);
});

test("has no serious accessibility violations on How it works", async ({ page }) => {
  await page.goto("/how-it-works");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  expect(await seriousViolations(page)).toEqual([]);
});

test("the several-stocks page opens priced with ML, and the switch prices without it", async ({
  page,
  api,
}) => {
  await page.goto("/worst-of");
  await priced(page);
  expect(await seriousViolations(page)).toEqual([]);

  await page.getByRole("switch", { name: "ML assistance" }).click();
  await expect(page.getByRole("button", { name: /^Run it/ })).toHaveCount(0);
  expect(api.calls).toEqual(["worst-of/price", "worst-of/price"]);
});

test.describe("at phone width", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  async function hasNoHorizontalScroll(page: Page) {
    return page.evaluate(
      () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
    );
  }

  test("the price sits above the tabs and the form, with no horizontal scroll", async ({
    page,
  }) => {
    await page.goto("/");
    await priced(page);
    await page.getByRole("tab", { name: "Risk" }).click();
    await expect(page.getByRole("table")).toHaveCount(2);
    expect(await hasNoHorizontalScroll(page)).toBe(true);

    const price = await page.getByRole("region", { name: /^Price/ }).boundingBox();
    const tabs = await page.getByRole("tablist", { name: "Result details" }).boundingBox();
    const form = await page.getByRole("region", { name: "Note terms" }).boundingBox();
    expect(price && tabs && form).toBeTruthy();
    expect(price!.y + price!.height).toBeLessThanOrEqual(tabs!.y);
    expect(price!.y + price!.height).toBeLessThanOrEqual(form!.y);
  });

  test("the several-stocks page has no horizontal scroll with 10 stocks", async ({ page }) => {
    await page.goto("/worst-of");
    await page.getByLabel("Basket", { exact: true }).selectOption("10 large companies");
    await priced(page);
    expect(await hasNoHorizontalScroll(page)).toBe(true);

    // The comparison may scroll inside its card, but no column should need it to.
    await page.getByRole("switch", { name: "ML assistance" }).click();
    await expect(page.getByRole("button", { name: /^Run it/ })).toHaveCount(0);
    const cut = await page.getByRole("table").first().evaluate((table) => {
      const box = table.parentElement!;
      return box.scrollWidth - box.clientWidth;
    });
    expect(cut).toBeLessThanOrEqual(0);
  });

  test("How it works has no horizontal scroll", async ({ page }) => {
    await page.goto("/how-it-works");
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    expect(await hasNoHorizontalScroll(page)).toBe(true);
  });
});

test("a busy pricing service shows a plain message and the form stays usable", async ({
  page,
  api,
}) => {
  await api.fail("price", 503);
  await page.goto("/");
  await expect(page.getByRole("alert")).toHaveText(
    "The pricing service is busy; try again in a moment.",
  );
  const coupon = page.getByLabel(/^Coupon rate/);
  await coupon.fill("9");
  await expect(coupon).toHaveValue("9");
});

test.describe("keyboard", () => {
  test("Tab reaches every interactive control on the pricing screen", async ({ page }) => {
    await page.goto("/");
    await priced(page);
    await expect(page.getByRole("button", { name: "Reproduce this run" })).toBeVisible();

    // Mark each element that should be in the tab order, then tab through.
    const expected = await page.evaluate(() => {
      const selector =
        "a[href], button, input, select, textarea, summary, [tabindex]:not([tabindex='-1'])";
      const found = [...document.querySelectorAll<HTMLElement>(selector)].filter(
        (el) =>
          el.tabIndex >= 0 &&
          !el.hasAttribute("disabled") &&
          el.checkVisibility({ visibilityProperty: true }),
      );
      found.forEach((el, i) => el.setAttribute("data-e2e-focusable", String(i)));
      return found.map((el) => ({
        id: el.getAttribute("data-e2e-focusable"),
        name: el.getAttribute("aria-label") ?? el.textContent?.trim().slice(0, 40) ?? el.tagName,
      }));
    });
    expect(expected.length).toBeGreaterThan(8);

    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
    const reached = new Set<string>();
    for (let i = 0; i < expected.length + 5; i++) {
      await page.keyboard.press("Tab");
      const id = await page.evaluate(() =>
        document.activeElement?.getAttribute("data-e2e-focusable") ?? null,
      );
      if (id !== null) reached.add(id);
    }
    const missed = expected.filter((e) => !reached.has(e.id!)).map((e) => e.name);
    expect(missed, "controls Tab never reached").toEqual([]);
  });

  test("arrow keys move between the tabs", async ({ page }) => {
    await page.goto("/");
    await priced(page);
    const value = page.getByRole("tab", { name: "Value breakdown" });
    const convergence = page.getByRole("tab", { name: "Convergence" });
    const risk = page.getByRole("tab", { name: "Risk" });

    await value.focus();
    await page.keyboard.press("ArrowRight");
    await expect(convergence).toBeFocused();
    await expect(convergence).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("ArrowLeft");
    await expect(value).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("End");
    await expect(risk).toBeFocused();
    await expect(risk).toHaveAttribute("aria-selected", "true");
  });
});
