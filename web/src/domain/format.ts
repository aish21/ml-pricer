export function formatPrice(x: number): string {
  return x.toFixed(4);
}

/** Formats a value that is already a percent (105 -> "105.0%"), not a fraction. */
export function formatPct(percent: number): string {
  return `${percent.toFixed(1)}%`;
}

export function formatMs(ms: number): string {
  const rounded = Math.round(ms);
  return rounded < 1000 ? `${rounded} ms` : `${(ms / 1000).toFixed(1)} s`;
}
