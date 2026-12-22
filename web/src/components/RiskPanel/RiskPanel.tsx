import { useRisk } from "../../api/queries";
import type { Sensitivities } from "../../api/types";
import { formatPrice, formatSignedPrice } from "../../domain/format";
import { standardMoves, STANDARD_MOVE_LABELS, type Row } from "../../domain/greeks";
import type { PricedRun } from "../../pages/usePricerState";
import { PanelError } from "../PanelStatus/PanelStatus";
import styles from "./RiskPanel.module.css";

/** The loaded table's height with its caption at desktop width; an error keeps it. */
const RISK_TABLE_HEIGHT = 250;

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

/**
 * Greeks for the run on screen, as the price change for a standard move.
 * Until that run's risk arrives the table keeps its rows, labelled, with
 * placeholders for the figures, so it wraps as the loaded table does.
 */
export function RiskPanel({ run }: { run: PricedRun | null }) {
  return run ? <RunRisk run={run} /> : <MovesTable moves={null} />;
}

function RunRisk({ run }: { run: PricedRun }) {
  const { market, contract } = run.request;
  const risk = useRisk(market, contract, run.result.n_paths, true);

  if (risk.isError && !risk.isFetching) {
    return (
      <PanelError
        message={risk.error.message}
        height={RISK_TABLE_HEIGHT}
        onRetry={() => void risk.refetch()}
      />
    );
  }
  if (!risk.data) return <MovesTable moves={null} />;
  const moves = readMoves(risk.data.sensitivities, market.spot);
  if (!moves) return <PanelError message={UNREADABLE} height={RISK_TABLE_HEIGHT} />;
  return <MovesTable moves={moves} />;
}

function Placeholder() {
  return <span className={styles.placeholder} aria-hidden="true" />;
}

/** `moves` is null while loading. */
function MovesTable({ moves }: { moves: Row[] | null }) {
  const rows = moves ?? STANDARD_MOVE_LABELS.map((label) => ({ label, row: null }));
  return (
    <div>
      <table className={styles.table} aria-busy={moves === null}>
        <caption className={styles.caption}>
          Price change for a standard move <span className={styles.unit}>per 1 of notional</span>
          {moves === null && <span className="visually-hidden"> (loading)</span>}
        </caption>
        {/* Fixed widths: wrapping must not depend on the figures, or loading would jump. */}
        <colgroup>
          <col />
          <col className={styles.colChange} />
          <col className={styles.colError} />
          <col className={styles.colResolved} />
        </colgroup>
        <thead>
          <tr>
            <th scope="col">Move</th>
            <th scope="col" className={styles.num}>
              Price change
            </th>
            <th scope="col" className={styles.num}>
              Std. error
            </th>
            <th scope="col">Resolved</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const m = "row" in r ? null : r;
            return (
              <tr key={r.label}>
                <th scope="row" className={styles.move}>
                  {keepUnit(r.label)}
                </th>
                <td className={styles.num}>{m ? formatSignedPrice(m.value) : <Placeholder />}</td>
                <td className={`${styles.num} ${styles.muted}`}>
                  {m ? formatPrice(m.standardError) : <Placeholder />}
                </td>
                <td>
                  {!m ? (
                    <Placeholder />
                  ) : m.resolved ? (
                    <span role="img" aria-label="Resolved" className={styles.check}>
                      ✓
                    </span>
                  ) : (
                    <span className={styles.muted}>within noise</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className={styles.note}>A move is resolved when its 95% interval excludes zero.</p>
    </div>
  );
}
