import styles from "./BarrierLadder.module.css";

/*
 * A diagram, not data: the default note's three levels, its quarterly
 * observation dates over one year, and one made-up path that misses the coupon
 * at the first date, earns it at the second and is called at the third.
 */

const LEFT = 116;
const RIGHT = 424;
const QUARTER = (RIGHT - LEFT) / 4;

/** Level, as a percent of the reference, to y in the 440 × 224 viewBox. */
const y = (level: number) => 16 + (112 - level) * 4;

const BARRIERS = [
  { label: "Autocall 105%", level: 105 },
  { label: "Coupon 100%", level: 100 },
  { label: "Knock-in 70%", level: 70 },
];

const DATES = ["3 m", "6 m", "9 m", "1 y"];

// One level every 11 units of x, from the start to the third date.
const PATH_LEVELS = [
  100, 98.5, 99.5, 97, 97.8, 95.5, 96.8, 95.6, 97.5, 96.4, 99, 98.2, 100.6, 100, 102, 101, 103.2,
  102.4, 104.6, 103.8, 104.4, 107,
];
const PATH = PATH_LEVELS.map((level, i) => `${LEFT + i * 11},${y(level)}`).join(" ");
const OBSERVED = [1, 2, 3].map((date) => PATH_LEVELS[date * 7]!);

export function BarrierLadder() {
  return (
    <svg
      className={styles.ladder}
      viewBox="0 0 440 224"
      role="img"
      aria-label="The default note: autocall at 105%, coupon barrier at 100% and knock-in at 70% of the reference level, observed quarterly for one year. An example path misses the coupon at the first date, earns it at the second and is called at the third."
    >
      {DATES.map((date, i) => {
        const x = LEFT + (i + 1) * QUARTER;
        return (
          <g key={date}>
            <line className={styles.date} x1={x} x2={x} y1={20} y2={196} />
            <text className={styles.label} x={x} y={216} textAnchor="middle">
              {date}
            </text>
          </g>
        );
      })}
      {BARRIERS.map(({ label, level }) => (
        <g key={label}>
          <line className={styles.barrier} x1={LEFT} x2={RIGHT} y1={y(level)} y2={y(level)} />
          <text className={styles.label} x={LEFT - 10} y={y(level) + 5} textAnchor="end">
            {label}
          </text>
        </g>
      ))}
      <polyline className={styles.path} points={PATH} />
      {OBSERVED.map((level, i) => (
        <circle
          key={i}
          className={styles.point}
          cx={LEFT + (i + 1) * QUARTER}
          cy={y(level)}
          r={4.5}
        />
      ))}
    </svg>
  );
}
