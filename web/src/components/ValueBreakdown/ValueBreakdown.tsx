import {
  Bar,
  BarChart,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  type BaseTickContentProps,
  type TooltipContentProps,
} from "recharts";
import type { Diagnostics } from "../../api/types";
import { formatPct, formatPrice } from "../../domain/format";
import { ChartTooltip } from "../ChartTooltip/ChartTooltip";
import {
  breakdownRows,
  breakdownSummary,
  VALUE_BREAKDOWN_HEIGHT,
  type BreakdownRow,
} from "./breakdown";
import styles from "./ValueBreakdown.module.css";

const BAR_SIZE = 20;
const LABEL_WIDTH = 144;
/** Room right of the longest bar for its value label. */
const VALUE_ROOM = 60;

interface ValueBreakdownProps {
  components: Diagnostics["cashflows"]["components"];
  basePrice: number;
}

/** A one-line label: Recharts would wrap it to its own estimate of the axis width. */
function CategoryTick({ x, y, payload }: BaseTickContentProps) {
  return (
    <text x={x} y={y} dx={-8} dy="0.35em" textAnchor="end" fill="var(--color-text)" fontSize={13}>
      {payload.value}
    </text>
  );
}

function BarTooltip({ active, payload }: TooltipContentProps) {
  const row = payload?.[0]?.payload as BreakdownRow | undefined;
  if (!active || !row) return null;
  return (
    <ChartTooltip
      value={formatPrice(row.value)}
      label={row.label}
      details={[
        `± ${formatPrice(row.standardError)} std. error`,
        `${formatPct(row.share)} of the price`,
      ]}
    />
  );
}

/** Expected present value of each cashflow, as horizontal bars that sum to the price. */
export function ValueBreakdown({ components, basePrice }: ValueBreakdownProps) {
  const rows = breakdownRows(components, basePrice);
  return (
    <figure className={styles.figure}>
      {/* The bars repeat the table below for sighted readers; values are labelled on each bar. */}
      <div className={styles.chart} aria-hidden="true">
        <ResponsiveContainer width="100%" height={VALUE_BREAKDOWN_HEIGHT}>
          <BarChart
            data={rows}
            layout="vertical"
            margin={{ top: 0, right: VALUE_ROOM, bottom: 0, left: 0 }}
            accessibilityLayer={false}
          >
            <XAxis type="number" domain={[0, "dataMax"]} hide />
            <YAxis
              type="category"
              dataKey="label"
              width={LABEL_WIDTH}
              axisLine={false}
              tickLine={false}
              tick={CategoryTick}
            />
            <Tooltip content={BarTooltip} cursor={false} isAnimationActive={false} />
            <Bar
              dataKey="value"
              fill="var(--color-accent)"
              activeBar={{ fill: "var(--color-accent-hover)" }}
              barSize={BAR_SIZE}
              radius={[0, 4, 4, 0]}
              isAnimationActive={false}
            >
              <LabelList
                dataKey="value"
                position="right"
                formatter={(v) => formatPrice(Number(v))}
                fill="var(--color-text)"
                fontSize={13}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      {/* A table ignores a 1px width; its wrapper clips it instead. */}
      <div className="visually-hidden">
        <table>
          <caption>Expected present value by cashflow</caption>
          <thead>
            <tr>
              <th scope="col">Cashflow</th>
              <th scope="col">Expected value</th>
              <th scope="col">Std. error</th>
              <th scope="col">Share of price</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <th scope="row">{r.label}</th>
                <td>{formatPrice(r.value)}</td>
                <td>{formatPrice(r.standardError)}</td>
                <td>{formatPct(r.share)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className={styles.summary}>{breakdownSummary(rows)}</figcaption>
    </figure>
  );
}
