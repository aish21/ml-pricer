import styles from "./ChartTooltip.module.css";

interface ChartTooltipProps {
  /** The figure the reader came for; it leads. */
  value: string;
  label: string;
  details?: string[];
}

/** The hover readout shared by the charts: value first, then what it is. */
export function ChartTooltip({ value, label, details = [] }: ChartTooltipProps) {
  return (
    <div className={styles.tooltip}>
      <p className={styles.value}>{value}</p>
      <p className={styles.label}>{label}</p>
      {details.map((d) => (
        <p key={d} className={styles.detail}>
          {d}
        </p>
      ))}
    </div>
  );
}
