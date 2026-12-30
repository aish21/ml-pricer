import { http, HttpResponse } from "msw";
import type { WorstOfRequest, WorstOfResult } from "../api/types";
import { API } from "./pricing";
import { server } from "./server";

interface Outcome {
  price?: number;
  half_width?: number;
  latency_ms?: number;
  target_met?: boolean;
  queued_ms?: number;
  plain_paths?: number;
}

/** The default basket's answer at ±0.0005, rounded from the local backend. */
export function worstOfResult(useMl: boolean, outcome: Outcome = {}): WorstOfResult {
  const {
    price = useMl ? 0.8866 : 0.8871,
    half_width = useMl ? 0.00042 : 0.0005,
    latency_ms = useMl ? 194 : 1121,
    target_met = true,
    queued_ms = 0,
    plain_paths = 416_894,
  } = outcome;
  const n_paths = useMl ? 24_576 : 286_720;
  return {
    pricing_method: useMl ? "monte_carlo_ml_hedge" : "monte_carlo_adaptive",
    price,
    standard_error: half_width / 1.96,
    confidence_interval: [price - half_width, price + half_width],
    n_paths,
    seed: 42,
    latency_ms,
    ml: {
      used: useMl,
      plain_paths: useMl ? plain_paths : null,
      unavailable_reason: null,
    },
    accuracy: {
      target_half_width: 0.0005,
      achieved_half_width: half_width,
      target_met,
      stopped_by: target_met ? "target" : "deadline",
      n_paths,
      batches: n_paths / 8192,
      deadline_ms: 2000,
      queued_ms,
      elapsed_ms: latency_ms,
      engine_version: "worst-of-mc-v1",
    },
  };
}

/** Answers price requests, and records them. */
export function mockWorstOfApi(
  answer: (body: WorstOfRequest) => WorstOfResult = (body) => worstOfResult(body.use_ml!),
): WorstOfRequest[] {
  const calls: WorstOfRequest[] = [];
  server.use(
    http.post(`${API}/worst-of/price`, async ({ request }) => {
      const body = (await request.json()) as WorstOfRequest;
      calls.push(body);
      return HttpResponse.json({ status: "success", result: answer(body) });
    }),
  );
  return calls;
}
