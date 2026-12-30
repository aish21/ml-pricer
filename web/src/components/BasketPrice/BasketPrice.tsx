import { useId } from "react";
import { Link } from "react-router";
import type { WorstOfResult } from "../../api/types";
import { formatCount, formatHalfWidth, formatMs, formatPrice } from "../../domain/format";
import cardStyles from "../PriceCard/PriceCard.module.css";
import type { Freshness } from "../PriceCard/PriceCard";
import styles from "./BasketPrice.module.css";
import { comparePrices, compareSpeed, pathSaving } from "./comparison";

interface BasketPriceProps {
  /** The last successful price; null before the first one arrives. */
  result: WorstOfResult | null;
  /** This exact note's answers so far, one for each way of pricing it. */
  withMl: WorstOfResult | null;
  withoutMl: WorstOfResult | null;
  useMl: boolean;
  onUseMlChange: (useMl: boolean) => void;
  freshness: Freshness;
  error: string | null;
  onRetry: () => void;
}

export function BasketPrice({
  result,
  withMl,
  withoutMl,
  useMl,
  onUseMlChange,
  freshness,
  error,
  onRetry,
}: BasketPriceProps) {
  const headingId = useId();
  const plainPaths = result?.ml.plain_paths ?? null;
  // Out of date without an error means a term is invalid, so there is no note to compare.
  const invalid = freshness === "outOfDate" && !error;
  const row = (ml: boolean) => ({
    run: ml ? withMl : withoutMl,
    running: ml === useMl && freshness === "updating",
    onRun: ml === useMl ? onRetry : () => onUseMlChange(ml),
  });

  return (
    <>
      <section className={cardStyles.card} aria-labelledby={headingId} data-freshness={freshness}>
        <div className={cardStyles.top}>
          <h2 id={headingId} className={cardStyles.heading}>
            Price <span className={cardStyles.unit}>per 1 of notional</span>
          </h2>
          <label className={styles.switch}>
            <input
              type="checkbox"
              role="switch"
              checked={useMl}
              onChange={(e) => onUseMlChange(e.target.checked)}
            />
            ML assistance
          </label>
        </div>

        <div className={cardStyles.priceRow}>
          {result ? (
            <p className={cardStyles.price}>{formatPrice(result.price)}</p>
          ) : (
            <p className={cardStyles.price}>
              <span className={cardStyles.placeholderPrice} aria-hidden="true" />
              <span className="visually-hidden">Pricing…</span>
            </p>
          )}
          <p className={cardStyles.status} aria-live="polite">
            {result && freshness === "outOfDate" && (
              <span className={cardStyles.outOfDate}>Out of date</span>
            )}
            {result && freshness === "updating" && "Updating…"}
          </p>
        </div>
        <p className={cardStyles.meta}>
          {result ? (
            <>
              <span>± {formatHalfWidth(result.accuracy.achieved_half_width)} (95%)</span>
              <span>
                {formatCount(result.n_paths)} paths · {formatMs(result.latency_ms)}
              </span>
            </>
          ) : (
            <span className={cardStyles.placeholderLine} aria-hidden="true" />
          )}
        </p>
        {result && !result.accuracy.target_met && (
          <div className={cardStyles.errorRow}>
            <p className={cardStyles.shortfall}>
              Target ±{formatHalfWidth(result.accuracy.target_half_width)} not reached in{" "}
              {result.accuracy.deadline_ms / 1000} s; this is the best estimate.
            </p>
            {freshness === "current" && (
              <button type="button" className={cardStyles.retry} onClick={onRetry}>
                Run again
              </button>
            )}
          </div>
        )}
        {result?.ml.unavailable_reason && (
          <p className={cardStyles.shortfall}>
            Priced without ML: {result.ml.unavailable_reason}.
          </p>
        )}
        {error && (
          <div className={cardStyles.errorRow}>
            <p className={cardStyles.error} role="alert">
              {error}
            </p>
            <button type="button" className={cardStyles.retry} onClick={onRetry}>
              Try again
            </button>
          </div>
        )}
        {result && plainPaths !== null && (
          <p className={styles.saving}>{pathSaving(plainPaths, result.n_paths)}</p>
        )}
      </section>

      <section className={cardStyles.card} aria-labelledby={`${headingId}-both`}>
        <h2 id={`${headingId}-both`} className={cardStyles.heading}>
          The same note, both ways
        </h2>
        {invalid ? (
          <p className={styles.verdict}>Correct the terms to compare.</p>
        ) : (
          <div className={styles.scroll}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th scope="col">Method</th>
                  <th scope="col">Price</th>
                  <th scope="col">95% error</th>
                  <th scope="col">Paths</th>
                  <th scope="col">Time</th>
                </tr>
              </thead>
              <tbody>
                <RunRow
                  label={withMl?.ml.used === false ? "With ML (unavailable)" : "With ML"}
                  {...row(true)}
                />
                <RunRow label="Without ML" {...row(false)} />
              </tbody>
            </table>
          </div>
        )}
        {!invalid && withMl?.ml.used && withoutMl && (
          <p className={styles.verdict}>
            {compareSpeed(withMl, withoutMl)} {comparePrices(withMl, withoutMl)}
          </p>
        )}
        <p className={styles.why}>
          The network only decides how to hedge along each path. A hedge earns nothing on average,
          so a bad network would cost speed, not accuracy.{" "}
          <Link to="/how-it-works#ml-inside">How this works</Link>
        </p>
      </section>
    </>
  );
}

function RunRow({
  label,
  run,
  running,
  onRun,
}: {
  label: string;
  run: WorstOfResult | null;
  running: boolean;
  onRun: () => void;
}) {
  return (
    <tr>
      <th scope="row">{label}</th>
      {run ? (
        <>
          <td>{formatPrice(run.price)}</td>
          <td>±{formatHalfWidth(run.accuracy.achieved_half_width)}</td>
          <td>{formatCount(run.n_paths)}</td>
          <td>{formatMs(run.latency_ms)}</td>
        </>
      ) : (
        <td colSpan={4}>
          {running ? (
            "Running…"
          ) : (
            <button type="button" className={cardStyles.retry} onClick={onRun}>
              Run it {label.toLowerCase().replace("ml", "ML")}
            </button>
          )}
        </td>
      )}
    </tr>
  );
}
