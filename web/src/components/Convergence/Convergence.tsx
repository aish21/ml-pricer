import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  type TooltipContentProps,
} from "recharts";
import { formatCount, formatPrice } from "../../domain/format";
import { ChartTooltip } from "../ChartTooltip/ChartTooltip";
import {
  CONVERGENCE_HEIGHT,
  convergenceSummary,
  formatInterval,
  priceAxis,
  toEstimates,
  type ConvergencePoint,
  type Estimate,
} from "./estimates";
import styles from "./Convergence.module.css";

const AXIS_TICK = { fill: "var(--color-text-muted)", fontSize: 12 };
const DOT = { r: 4, fill: "var(--color-accent)", stroke: "var(--color-surface)", strokeWidth: 2 };

function PointTooltip({ active, payload }: TooltipContentProps) {
  const d = payload?.[0]?.payload as Estimate | undefined;
  if (!active || !d) return null;
  return (
    <ChartTooltip
      value={formatPrice(d.price)}
      label={`Estimate at ${formatCount(d.paths)} paths`}
      details={[`95%: ${formatInterval(d.band)}`]}
    />
  );
}

/** The price estimate and its 95% band as the number of paths grows (log scale). */
export function Convergence({ points }: { points: ConvergencePoint[] }) {
  const data = toEstimates(points);
  const axis = priceAxis(data);
  return (
    <figure className={styles.figure}>
      <div className={styles.chart}>
        <ResponsiveContainer width="100%" height={CONVERGENCE_HEIGHT}>
          <ComposedChart
            data={data}
            margin={{ top: 8, right: 16, bottom: 0, left: 0 }}
            title="Price estimate and its 95% band against the number of paths"
          >
            <CartesianGrid vertical={false} stroke="var(--color-border)" />
            <XAxis
              dataKey="paths"
              type="number"
              scale="log"
              domain={["dataMin", "dataMax"]}
              ticks={data.map((d) => d.paths)}
              tickFormatter={formatCount}
              tick={AXIS_TICK}
              tickLine={false}
              axisLine={{ stroke: "var(--color-border)" }}
              height={44}
              label={{
                value: "Paths (log scale)",
                position: "insideBottom",
                fill: "var(--color-text-muted)",
                fontSize: 12,
              }}
            />
            <YAxis
              domain={[axis.ticks[0] ?? "auto", axis.ticks.at(-1) ?? "auto"]}
              ticks={axis.ticks}
              tickFormatter={(v: number) => v.toFixed(axis.decimals)}
              tick={AXIS_TICK}
              tickLine={false}
              axisLine={false}
              width={52}
            />
            <Tooltip
              content={PointTooltip}
              cursor={{ stroke: "var(--color-text-muted)", strokeWidth: 1 }}
              isAnimationActive={false}
            />
            <Area
              dataKey="band"
              fill="var(--color-accent)"
              fillOpacity={0.12}
              stroke="none"
              activeDot={false}
              isAnimationActive={false}
            />
            <Line
              dataKey="price"
              type="linear"
              stroke="var(--color-accent)"
              strokeWidth={2}
              dot={DOT}
              activeDot={{ ...DOT, r: 5 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      {/* A table ignores a 1px width; its wrapper clips it instead. */}
      <div className="visually-hidden">
        <table>
          <caption>Estimate by number of paths</caption>
          <thead>
            <tr>
              <th scope="col">Paths</th>
              <th scope="col">Estimate</th>
              <th scope="col">95% interval</th>
            </tr>
          </thead>
          <tbody>
            {data.map((d) => (
              <tr key={d.paths}>
                <th scope="row">{formatCount(d.paths)}</th>
                <td>{formatPrice(d.price)}</td>
                <td>{formatInterval(d.band)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className={styles.summary}>{convergenceSummary(points)}</figcaption>
    </figure>
  );
}
