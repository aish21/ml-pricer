import { http, HttpResponse } from "msw";
import type { RiskRequest } from "../api/types";
import { RISK } from "./fixtures";
import { API } from "./pricing";
import { server } from "./server";

/** Answers risk requests with `RISK` (or `status` while it is set) and records the bodies. */
export function mockRiskApi(status?: { current: number | null }): RiskRequest[] {
  const bodies: RiskRequest[] = [];
  server.use(
    http.post(`${API}/phoenix/risk`, async ({ request }) => {
      bodies.push((await request.json()) as RiskRequest);
      if (status?.current) return HttpResponse.json({}, { status: status.current });
      return HttpResponse.json({ status: "success", result: RISK });
    }),
  );
  return bodies;
}
