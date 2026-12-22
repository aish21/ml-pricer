import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { server } from "../test/server";
import { ApiError, apiPost } from "./client";

const BUSY = "The pricing service is busy; try again in a moment.";

async function failure(): Promise<ApiError> {
  try {
    await apiPost("/api/v2/x", {}, new AbortController().signal);
  } catch (e) {
    return e as ApiError;
  }
  throw new Error("expected apiPost to reject");
}

function respondWith(status: number, body?: unknown) {
  server.use(
    http.post("http://api.test/api/v2/x", () =>
      body === undefined ? new HttpResponse(null, { status }) : HttpResponse.json(body, { status }),
    ),
  );
}

describe("apiPost", () => {
  it("returns the parsed body on success", async () => {
    respondWith(200, { ok: 1 });
    await expect(apiPost("/api/v2/x", {}, new AbortController().signal)).resolves.toEqual({ ok: 1 });
  });

  it("posts the body as JSON", async () => {
    let received: unknown;
    server.use(
      http.post("http://api.test/api/v2/x", async ({ request }) => {
        received = await request.json();
        expect(request.headers.get("content-type")).toBe("application/json");
        return HttpResponse.json({});
      }),
    );
    await apiPost("/api/v2/x", { a: 1 }, new AbortController().signal);
    expect(received).toEqual({ a: 1 });
  });

  it("uses the message of a 422 domain error", async () => {
    respondWith(422, { status: "error", message: "Knock-in must be below the coupon barrier" });
    const e = await failure();
    expect(e).toBeInstanceOf(ApiError);
    expect(e.status).toBe(422);
    expect(e.message).toBe("Knock-in must be below the coupon barrier");
  });

  it("uses the first detail message of a 422 validation error", async () => {
    respondWith(422, { detail: [{ msg: "Input should be positive" }, { msg: "other" }] });
    expect((await failure()).message).toBe("Input should be positive");
  });

  it("falls back to the generic message for a 422 without a usable body", async () => {
    respondWith(422, { detail: [] });
    expect((await failure()).message).toBe("The pricing request failed.");
  });

  it.each([429, 503])("maps %i to the busy message", async (status) => {
    respondWith(status, { status: "error", message: "ignored" });
    const e = await failure();
    expect(e.status).toBe(status);
    expect(e.message).toBe(BUSY);
  });

  it("maps a 500 to the generic message", async () => {
    respondWith(500, { status: "error", message: "stack trace" });
    const e = await failure();
    expect(e.status).toBe(500);
    expect(e.message).toBe("The pricing request failed.");
  });

  it("maps a 200 with a non-JSON body to the generic message", async () => {
    server.use(
      http.post("http://api.test/api/v2/x", () =>
        HttpResponse.text("<html></html>", { headers: { "Content-Type": "text/html" } }),
      ),
    );
    const e = await failure();
    expect(e).toBeInstanceOf(ApiError);
    expect(e.message).toBe("The pricing request failed.");
  });

  it("maps a 422 with an HTML body to the generic message", async () => {
    server.use(
      http.post("http://api.test/api/v2/x", () =>
        HttpResponse.text("<html></html>", { status: 422 }),
      ),
    );
    const e = await failure();
    expect(e.status).toBe(422);
    expect(e.message).toBe("The pricing request failed.");
  });

  it("maps a network failure to status 0", async () => {
    server.use(http.post("http://api.test/api/v2/x", () => HttpResponse.error()));
    const e = await failure();
    expect(e.status).toBe(0);
    expect(e.message).toBe("The pricing service could not be reached.");
  });

  it("lets an abort propagate unchanged", async () => {
    server.use(http.post("http://api.test/api/v2/x", () => HttpResponse.json({})));
    const c = new AbortController();
    c.abort();
    await expect(apiPost("/api/v2/x", {}, c.signal)).rejects.toMatchObject({ name: "AbortError" });
  });
});
