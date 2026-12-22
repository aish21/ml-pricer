export function formatPrice(x: number): string {
  return x.toFixed(4);
}

const HALF_WIDTH = new Intl.NumberFormat("en-US", {
  maximumSignificantDigits: 2,
  useGrouping: false,
});

/** A half-width to two significant figures, trailing zeros dropped ("0.00097", "0.002"). */
export function formatHalfWidth(x: number): string {
  return HALF_WIDTH.format(x);
}

/** A price change with its sign ("+0.0123", "−0.0619"); one that rounds to zero is unsigned. */
export function formatSignedPrice(x: number): string {
  const text = Math.abs(x).toFixed(4);
  if (Number(text) === 0) return text;
  return `${x > 0 ? "+" : "\u2212"}${text}`;
}

/** Formats a value that is already a percent (105 -> "105.0%"), not a fraction. */
export function formatPct(percent: number): string {
  return `${percent.toFixed(1)}%`;
}

export function formatMs(ms: number): string {
  const rounded = Math.round(ms);
  return rounded < 1000 ? `${rounded} ms` : `${(ms / 1000).toFixed(1)} s`;
}

export function formatCount(n: number): string {
  return n.toLocaleString("en-US");
}

const DATE = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});
const TIME = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false });

/** The UTC date ("21 Dec 2026"); a US close is on the same date in UTC. */
export function formatDate(iso: string): string {
  return DATE.format(new Date(iso));
}

/** The local time of day ("14:32"). */
export function formatTime(iso: string): string {
  return TIME.format(new Date(iso));
}
