import { useId } from "react";
import type { Diagnostics, PriceResult } from "../../api/types";
import {
  formatCount,
  formatHalfWidth,
  formatMs,
  formatPct,
  formatPrice,
} from "../../domain/format";
import styles from "./PriceCard.module.css";

/**
 * `updating`: a newer price is on its way. `outOfDate`: the shown price no
 * longer matches the terms (they are invalid, or the last request failed).
 */
export type Freshness = "current" | "updating" | "outOfDate";

interface PriceCardProps {
  /** The last successful price; null before the first one arrives. */
  result: PriceResult | null;
  cashflows: Diagnostics["cashflows"] | null;
  /** True while the stats shown belong to earlier terms or an earlier market. */
  statsUpdating: boolean;
  statsFailed: boolean;
  freshness: Freshness;
  error: string | null;
  /** Repeats the failed request. */
  onRetry: () => void;
}

const Z_95 = 1.96;

/** Why an adaptive price fell short of its target, or null when it met it (or had none). */
function shortfall(result: PriceResult): string | null {
  const accuracy = result.accuracy;
  if (!accuracy || accuracy.target_met) return null;
  const where = accuracy.stopped_by === "path_cap" ? "within the path limit" : "in 1 s";
  const target = formatHalfWidth(accuracy.target_half_width);
  return `Target ±${target} not reached ${where}; this is the best estimate.`;
}

export function PriceCard({
  result,
  cashflows,
  statsUpdating,
  statsFailed,
  freshness,
  error,
  onRetry,
}: PriceCardProps) {
  const headingId = useId();
  const missed = result && shortfall(result);
  const statsStale = statsUpdating || freshness !== "current";
  const stats = [
    {
      label: "Chance of autocall",
      value: cashflows && formatPct(cashflows.autocall_probability * 100),
    },
    {
      label: "Chance of loss at maturity",
      value: cashflows && formatPct(cashflows.downside_probability * 100),
    },
    {
      label: "Expected coupons paid",
      value: cashflows && cashflows.expected_coupon_count.toFixed(1),
    },
  ];

  return (
    <section className={styles.card} aria-labelledby={headingId} data-freshness={freshness}>
      <div className={styles.top}>
        <h2 id={headingId} className={styles.heading}>
          Price <span className={styles.unit}>per 1 of notional</span>
        </h2>
        <span className={styles.engine}>
          {/* The app requests only adaptive prices, so that is the label before the first. */}
          {result?.pricing_method === "monte_carlo_reference"
            ? "Monte Carlo reference"
            : "Adaptive Monte Carlo"}
        </span>
      </div>

      <div className={styles.priceRow}>
        {result ? (
          <p className={styles.price}>{formatPrice(result.price)}</p>
        ) : (
          <p className={styles.price}>
            <span className={styles.placeholderPrice} aria-hidden="true" />
            <span className={styles.srOnly}>Pricing…</span>
          </p>
        )}
        <p className={styles.status} aria-live="polite">
          {result && freshness === "outOfDate" && (
            <span className={styles.outOfDate}>Out of date</span>
          )}
          {result && freshness === "updating" && "Updating…"}
        </p>
      </div>
      <p className={styles.meta}>
        {result ? (
          <>
            <span>± {formatHalfWidth(Z_95 * result.standard_error)} (95%)</span>
            <span>
              {formatCount(result.n_paths)} paths · {formatMs(result.latency_ms)}
            </span>
          </>
        ) : (
          <span className={styles.placeholderLine} aria-hidden="true" />
        )}
      </p>
      {missed && <p className={styles.shortfall}>{missed}</p>}

      {error && (
        <div className={styles.errorRow}>
          <p className={styles.error} role="alert">
            {error}
          </p>
          <button type="button" className={styles.retry} onClick={onRetry}>
            Try again
          </button>
        </div>
      )}

      <dl className={styles.stats} aria-busy={statsStale} data-stale={statsStale}>
        {stats.map((stat) => (
          <div key={stat.label} className={styles.stat}>
            <dt className={styles.statLabel}>{stat.label}</dt>
            <dd className={styles.statValue}>
              {stat.value ??
                (statsFailed ? (
                  <span className={styles.unavailable}>Unavailable</span>
                ) : (
                  <>
                    <span className={styles.placeholderStat} aria-hidden="true" />
                    <span className={styles.srOnly}>Loading</span>
                  </>
                ))}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
