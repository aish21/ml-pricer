import type { Sensitivities } from "../api/types";

export interface Row {
  name: string;
  label: string;
  value: number;
  standardError: number;
  resolved: boolean;
}

interface Spec {
  name: string;
  label: string;
  units: string;
  factor: (spot: number) => number;
}

// A standard move: spot 1%, volatility 1 point, rates 10 bp, dividends 10 bp.
// The expected units pin the backend's convention for each raw Greek.
const SPECS: readonly Spec[] = [
  {
    name: "delta",
    label: "Spot +1%",
    units: "price per 1 currency unit of spot",
    factor: (spot) => spot * 0.01,
  },
  {
    name: "gamma",
    label: "Spot +1%, second-order term",
    units: "price per squared currency unit of spot",
    factor: (spot) => 0.5 * (spot * 0.01) ** 2,
  },
  {
    name: "vega",
    label: "Volatility +1 pt",
    units: "price change per 1 volatility point",
    factor: () => 1,
  },
  {
    name: "rho",
    label: "Rates +10 bp",
    units: "price change per 100 basis points of rates",
    factor: () => 0.1,
  },
  {
    name: "dividend_rho",
    label: "Dividends +10 bp",
    units: "price change per 100 basis points of dividend yield",
    factor: () => 0.1,
  },
];

/** The standard moves' labels, in table order, for a table that is still loading. */
export const STANDARD_MOVE_LABELS: readonly string[] = SPECS.map((s) => s.label);

/** Throws if a sensitivity is missing or its units differ from what is expected. */
export function standardMoves(s: Sensitivities, spot: number): Row[] {
  return SPECS.map(({ name, label, units, factor }) => {
    const sensitivity = s[name];
    if (!sensitivity) throw new Error(`Missing sensitivity: ${name}`);
    if (sensitivity.units !== units) {
      throw new Error(
        `Unexpected units for ${name}: "${sensitivity.units}" (expected "${units}")`,
      );
    }
    const k = factor(spot);
    return {
      name,
      label,
      value: sensitivity.value * k,
      standardError: sensitivity.standard_error * k,
      resolved: sensitivity.statistically_resolved_95pct,
    };
  });
}
