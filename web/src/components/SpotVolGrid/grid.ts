import type { Diagnostics } from "../../api/types";
import { formatPrice } from "../../domain/format";

type Surface = Diagnostics["surface"];
export type SurfaceCell = Surface["cells"][number];

const MINUS = "\u2212";

export const NEUTRAL_FILL = "var(--color-diverging-mid)";

/**
 * A cell's fill on the diverging scale: neutral at no change, mixing in OKLab
 * towards the start pole for a rise and the end pole for a fall, in proportion
 * to the change's share of `maxAbs` (the domain is symmetric about zero).
 * Both poles keep dark text above 4.5:1, so cell text never switches colour.
 */
export function cellFill(change: number, maxAbs: number): string {
  if (change === 0 || maxAbs === 0) return NEUTRAL_FILL;
  const pole = change > 0 ? "start" : "end";
  const share = Math.round(Math.min(Math.abs(change) / maxAbs, 1) * 1000) / 10;
  return `color-mix(in oklab, var(--color-diverging-${pole}) ${share}%, ${NEUTRAL_FILL})`;
}

function signed(x: number): string {
  if (x === 0) return "0";
  return `${x > 0 ? "+" : MINUS}${Math.abs(x)}`;
}

export function spotLabel(pct: number): string {
  return `${signed(pct)}%`;
}

/** Absolute volatility shocks in points: 0.05 is "+5 pt". */
export function volLabel(abs: number): string {
  const points = Math.round(abs * 1000) / 10;
  return points === 0 ? "0" : `${signed(points)} pt`;
}

export interface GridRow {
  volatilityShock: number;
  cells: SurfaceCell[];
}

/** Rows from the highest volatility down; each row from the largest spot fall up. */
export function gridRows(surface: Surface): GridRow[] {
  const vols = [...surface.volatility_shocks_abs].sort((a, b) => b - a);
  const spots = [...surface.spot_shocks_pct].sort((a, b) => a - b);
  return vols.map((vol) => ({
    volatilityShock: vol,
    cells: spots.flatMap((spot) => {
      const cell = surface.cells.find(
        (c) => c.volatility_shock_abs === vol && c.spot_shock_pct === spot,
      );
      return cell ? [cell] : [];
    }),
  }));
}

export function maxAbsChange(surface: Surface): number {
  return Math.max(0, ...surface.cells.map((c) => Math.abs(c.price_change)));
}

function effect(change: number, subject: "the price" | "it"): string {
  const size = formatPrice(Math.abs(change));
  if (Number(size) === 0) return `leaves ${subject} unchanged`;
  return `${change > 0 ? "raises" : "lowers"} ${subject} by ${size}`;
}

/** The effect of the largest spot fall, and of the largest volatility rise. */
export function gridSummary(surface: Surface): string | null {
  const fall = Math.min(...surface.spot_shocks_pct);
  const rise = Math.max(...surface.volatility_shocks_abs);
  const spotCell = surface.cells.find(
    (c) => c.spot_shock_pct === fall && c.volatility_shock_abs === 0,
  );
  const volCell = surface.cells.find(
    (c) => c.spot_shock_pct === 0 && c.volatility_shock_abs === rise,
  );
  if (!spotCell || !volCell || fall >= 0 || rise <= 0) return null;
  return (
    `A ${Math.abs(fall)}% fall in spot ${effect(spotCell.price_change, "the price")}; ` +
    `a ${Math.round(rise * 100)}-point rise in volatility ${effect(volCell.price_change, "it")}.`
  );
}
