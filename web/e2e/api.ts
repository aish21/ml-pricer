import { readFileSync } from "node:fs";
import { test as base, expect, type Page } from "@playwright/test";

const fixture = (name: string): string =>
  readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), "utf8");

// Recorded once from the local backend for the app's default request.
const BODIES: Record<string, string> = {
  price: fixture("price"),
  diagnostics: fixture("diagnostics"),
  risk: fixture("risk"),
  "worst-of/price": fixture("worst-of-price"),
};

export interface ApiMock {
  /** Endpoint names of every API request the page made, in order. */
  calls: string[];
  /** Answer `endpoint` with this status instead of its fixture. */
  fail(endpoint: string, status: number): Promise<void>;
}

async function mockApi(page: Page): Promise<ApiMock> {
  const calls: string[] = [];
  const failing = new Map<string, number>();
  await page.route("**/api/v2/**", async (route) => {
    const endpoint = new URL(route.request().url()).pathname.replace(
      /.*\/api\/v2\/(phoenix\/|market-data\/)?/,
      "",
    );
    calls.push(endpoint);
    const status = failing.get(endpoint);
    if (status) {
      await route.fulfill({ status, contentType: "application/json", body: "{}" });
    } else if (endpoint in BODIES) {
      await route.fulfill({ contentType: "application/json", body: BODIES[endpoint]! });
    } else {
      // Never reach a real network; the test fails on the unmocked call.
      await route.fulfill({ status: 500, body: `unmocked API request: ${endpoint}` });
    }
  });
  return {
    calls,
    async fail(endpoint, status) {
      failing.set(endpoint, status);
    },
  };
}

export const test = base.extend<{ api: ApiMock }>({
  api: [async ({ page }, provide) => {
    const api = await mockApi(page);
    await provide(api);
    const unmocked = api.calls.filter((c) => !(c in BODIES));
    expect(unmocked, "unmocked API requests").toEqual([]);
  },
  // Every test runs against the mock, whether or not it asks for it.
  { auto: true }],
});

export { expect };
