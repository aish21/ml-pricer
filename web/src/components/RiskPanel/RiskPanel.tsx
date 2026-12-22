import { useRisk } from "../../api/queries";
import type { Sensitivities } from "../../api/types";
import { formatPrice, formatSignedPrice } from "../../domain/format";
import { standardMoves, type Row } from "../../domain/greeks";
import type { PricedRun } from "../../pages/usePricerState";
import { PanelError, PanelLoading } from "../PanelStatus/PanelStatus";
import styles from "./RiskPanel.module.css";

/** The table's height with its caption, above the note line; loading and error states reserve it. */
export const RISK_TABLE_HEIGHT = 250;

const UNREADABLE = "The risk figures could not be read.";

/** Keeps a move's size with its unit ("+1 pt"), so a narrow column wraps before the size. */
function keepUnit(label: string): string {
  return label.replace(/(\d) (pt|bp)\b/g, "$1\u00a0$2");
}

/** Null when the response breaks the units contract `standardMoves` checks. */
function readMoves(sensitivities: Sensitivities, spot: number): Row[] | null {
  try {
    return standardMoves(sensitivities, spot);
  } catch {
    return null;
  }
}

/** Greeks for the run on screen, as the price change for a standard move. */
export function RiskPanel({ run }: { run: PricedRun }) {
  const { market, contract, n_paths } = run.request;
  const risk = useRisk(market, contract, n_paths, true);

  if (risk.isPending || (risk.isError && risk.isFetching)) {
    return <PanelLoading height={RISK_TABLE_HEIGHT} />;
  }
  if (risk.isError) {
    return (
      <PanelError
        message={risk.error.message}
        height={RISK_TABLE_HEIGHT}
        onRetry={() => void risk.refetch()}
      />
    );
  }
  const moves = readMoves(risk.data.sensitivities, market.spot);
  if (!moves) return <PanelError message={UNREADABLE} height={RISK_TABLE_HEIGHT} />;

  return (
    <div
      className={styles.wrap}
      data-stale={risk.isPlaceholderData}
      aria-busy={risk.isPlaceholderData}
    >
      <table className={styles.table}>
        <caption className={styles.caption}>
          Price change for a standard move <span className={styles.unit}>per 1 of notional</span>
        </caption>
        <thead>
          <tr>
            <th scope="col">Move</th>
            <th scope="col" className={styles.num}>
              Price change
            </th>
            <th scope="col" className={styles.num}>
              Std. error
            </th>
            <th scope="col" className={styles.resolved}>
              Resolved
            </th>
          </tr>
        </thead>
        <tbody>
          {moves.map((m) => (
            <tr key={m.name}>
              <th scope="row" className={styles.move}>
                {keepUnit(m.label)}
              </th>
              <td className={styles.num}>{formatSignedPrice(m.value)}</td>
              <td className={`${styles.num} ${styles.muted}`}>{formatPrice(m.standardError)}</td>
              <td className={styles.resolved}>
                {m.resolved ? (
                  <span role="img" aria-label="Resolved" className={styles.check}>
                    ✓
                  </span>
                ) : (
                  <span className={styles.muted}>within noise</span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className={styles.note}>A move is resolved when its 95% interval excludes zero.</p>
    </div>
  );
}
