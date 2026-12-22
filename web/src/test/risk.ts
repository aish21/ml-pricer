import { screen } from "@testing-library/react";
import { delay, http, HttpResponse } from "msw";
import type { RiskRequest, RiskResult } from "../api/types";
import { RISK } from "./fixtures";
import { API } from "./pricing";
import { server } from "./server";

interface RiskApiOptions {
  /** While set, requests fail with this HTTP status. */
  status?: { current: number | null };
  /** The answer for a request, and how long it takes; `RISK` at once by default. */
  respond?: (body: RiskRequest) => { result: RiskResult; delayMs?: number };
}

/** Answers risk requests and records their bodies. */
export function mockRiskApi({ status, respond }: RiskApiOptions = {}): RiskRequest[] {
  const bodies: RiskRequest[] = [];
  server.use(
    http.post(`${API}/phoenix/risk`, async ({ request }) => {
      const body = (await request.json()) as RiskRequest;
      bodies.push(body);
      if (status?.current) return HttpResponse.json({}, { status: status.current });
      const { result, delayMs = 0 } = respond?.(body) ?? { result: RISK };
      if (delayMs) await delay(delayMs);
      return HttpResponse.json({ status: "success", result });
    }),
  );
  return bodies;
}

/** Resolves once the risk table shows figures, not its loading placeholders. */
export function riskFigures() {
  return screen.findAllByRole("img", { name: "Resolved" });
}
