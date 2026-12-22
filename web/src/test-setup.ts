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

// jsdom has no modal dialogs. Do what a browser does: open, focus the first
// button, cancel and close on Escape, and fire "close" when closed.
HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
  this.open = true;
  this.querySelector("button")?.focus();
  this.onkeydown ??= (event) => {
    if (event.key === "Escape" && this.dispatchEvent(new Event("cancel", { cancelable: true }))) {
      this.close();
    }
  };
};
HTMLDialogElement.prototype.close = function (this: HTMLDialogElement) {
  if (!this.open) return;
  this.open = false;
  this.dispatchEvent(new Event("close"));
};

beforeAll(() => server.listen({ onUnhandledRequest: "error" }));
afterEach(() => {
  cleanup();
  server.resetHandlers();
});
afterAll(() => server.close());
