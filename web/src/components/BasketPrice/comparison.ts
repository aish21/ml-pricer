import type { WorstOfResult } from "../../api/types";
import { formatCount, formatHalfWidth, formatMs } from "../../domain/format";

/** Waits shorter than this change little: a deadline is 2 s. */
const LONG_WAIT_MS = 100;

/** What this note's own two runs show about speed, and nothing about other notes. */
export function compareSpeed(ml: WorstOfResult, plain: WorstOfResult): string {
  for (const [name, { accuracy }] of [
    ["with", ml],
    ["without", plain],
  ] as const) {
    // Queueing counts against the deadline, so this miss says nothing about the method.
    if (!accuracy.target_met && accuracy.queued_ms > LONG_WAIT_MS) {
      return (
        `The run ${name} ML waited ${formatMs(accuracy.queued_ms)} for a busy server and had ` +
        `less time to price, so these times cannot be compared. Run it again.`
      );
    }
  }
  if (!ml.accuracy.target_met) {
    return "The ML run stopped before reaching the target, so these times cannot be compared.";
  }
  if (!plain.accuracy.target_met) {
    return (
      `Without ML the run used its whole time limit and still missed the target, stopping at ` +
      `±${formatHalfWidth(plain.accuracy.achieved_half_width)}. ` +
      `With ML it was met in ${formatMs(ml.latency_ms)}.`
    );
  }
  const ratio = plain.latency_ms / Math.max(1, ml.latency_ms);
  if (ratio < 1.1) {
    return "ML saved no time here. This accuracy is easy enough for the plain engine.";
  }
  return (
    `ML met the target ${ratio.toFixed(1)}× faster: ` +
    `${formatMs(ml.latency_ms)} instead of ${formatMs(plain.latency_ms)}.`
  );
}

/** How many paths this ML run saved, judged by the noise it measured on its own paths. */
export function pathSaving(plainPaths: number, paths: number): string {
  const ratio = plainPaths / paths;
  if (ratio < 1.1) {
    return "ML does not reduce the paths this note needs. It is easy to price either way.";
  }
  return (
    `The same error bar would take about ${formatCount(Number(plainPaths.toPrecision(2)))} paths ` +
    `without ML, ${ratio.toFixed(ratio < 10 ? 1 : 0)}× as many. ` +
    `A path with ML takes longer, so compare the times below.`
  );
}

/** Whether the two prices are as close as their error bars say they should be. */
export function comparePrices(ml: WorstOfResult, plain: WorstOfResult): string {
  const gap = Math.abs(ml.price - plain.price);
  const allowed = 1.96 * Math.hypot(ml.standard_error, plain.standard_error);
  const facts = `The prices differ by ${formatHalfWidth(gap)}`;
  return gap <= allowed
    ? `${facts}, within their combined error of ${formatHalfWidth(allowed)}.`
    : `${facts}, more than their combined error of ${formatHalfWidth(allowed)}. ` +
        `Chance alone does this about 1 time in 20.`;
}
