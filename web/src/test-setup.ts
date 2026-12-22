import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterAll, afterEach, beforeAll } from "vitest";
import { server } from "./test/server";

// jsdom has no layout. Recharts measures its responsive container's width once a
// ResizeObserver exists, so give it one and a fixed width; charts then render.
globalThis.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
};
const clientWidth = Object.getOwnPropertyDescriptor(Element.prototype, "clientWidth")!;
Object.defineProperty(HTMLElement.prototype, "clientWidth", {
  configurable: true,
  get(this: HTMLElement) {
    return this.classList.contains("recharts-responsive-container")
      ? 640
      : clientWidth.get!.call(this);
  },
});

beforeAll(() => server.listen({ onUnhandledRequest: "error" }));
afterEach(() => {
  cleanup();
  server.resetHandlers();
});
afterAll(() => server.close());
