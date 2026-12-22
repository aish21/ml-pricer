import type { Diagnostics } from "../../api/types";
import { formatCount, formatPrice } from "../../domain/format";

export type ConvergencePoint = Diagnostics["convergence"][number];

/** The chart's height including its x-axis band; the loading state reserves the same. */
export const CONVERGENCE_HEIGHT = 260;
/** At phone width the summary takes a second line; the loading state adds it. */
export const CONVERGENCE_NARROW_HEIGHT = CONVERGENCE_HEIGHT + 21;

export interface Estimate {
  paths: number;
  price: number;
  /** The 95% interval, low and high. */
  band: [number, number];
}

export function toEstimates(points: readonly ConvergencePoint[]): Estimate[] {
  return points.map((p) => ({
    paths: p.n_paths,
    price: p.price,
    band: [p.confidence_interval_low, p.confidence_interval_high],
  }));
}

const STEPS = [1, 2, 2.5, 5, 10];
const TARGET_INTERVALS = 4;

/** Round price ticks spanning every band, and the decimals that show their step. */
export function priceAxis(estimates: readonly Estimate[]): { ticks: number[]; decimals: number } {
  const low = Math.min(...estimates.map((e) => e.band[0]));
  const high = Math.max(...estimates.map((e) => e.band[1]));
  if (!(high > low)) return { ticks: [], decimals: 4 };
  const raw = (high - low) / TARGET_INTERVALS;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = STEPS.map((m) => m * magnitude).find((s) => s >= raw)!;
  const first = Math.floor(low / step);
  const last = Math.ceil(high / step);
  const ticks = Array.from({ length: last - first + 1 }, (_, i) =>
    Number(((first + i) * step).toFixed(10)),
  );
  const decimals = Math.max(0, String(Number(step.toFixed(10))).split(".")[1]?.length ?? 0);
  return { ticks, decimals };
}

export function formatInterval([low, high]: [number, number]): string {
  return `${formatPrice(low)} – ${formatPrice(high)}`;
}

export function convergenceSummary(points: readonly ConvergencePoint[]): string | null {
  const first = points[0];
  const last = points.at(-1);
  if (!first || !last || first === last) return null;
  const move = formatPrice(Math.abs(last.price - first.price));
  return `The estimate moves by ${move} between ${formatCount(first.n_paths)} and ${formatCount(last.n_paths)} paths.`;
}
