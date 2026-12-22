import type { Diagnostics } from "../../api/types";
import { formatPct } from "../../domain/format";

type CashflowComponent = Diagnostics["cashflows"]["components"][number];

/** One bar's band in the chart. */
export const ROW_HEIGHT = 44;

export interface BreakdownRow {
  label: string;
  value: number;
  standardError: number;
  /** Percent of the price. */
  share: number;
}

// The note's lifecycle order; a fixed order keeps each bar in place as terms change.
const LABELS: ReadonlyArray<[CashflowComponent["component"], string]> = [
  ["coupon_pv", "Coupons"],
  ["autocall_principal_pv", "Early redemption"],
  ["maturity_protected_pv", "Protected maturity"],
  // What is repaid after a loss, not the size of the loss.
  ["maturity_downside_pv", "Downside redemption"],
];

/** The chart's height for the four components; the loading state reserves the same. */
export const VALUE_BREAKDOWN_HEIGHT = LABELS.length * ROW_HEIGHT;

export function breakdownRows(
  components: readonly CashflowComponent[],
  basePrice: number,
): BreakdownRow[] {
  return LABELS.flatMap(([key, label]) => {
    const c = components.find((x) => x.component === key);
    if (!c) return [];
    return [
      {
        label,
        value: c.expected_pv,
        standardError: c.standard_error,
        share: (c.expected_pv / basePrice) * 100,
      },
    ];
  });
}

export function breakdownSummary(rows: readonly BreakdownRow[]): string | null {
  if (rows.length === 0) return null;
  const largest = rows.reduce((a, b) => (b.value > a.value ? b : a));
  return `${largest.label} contributes ${formatPct(largest.share)} of the price.`;
}
