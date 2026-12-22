import { useId, useRef } from "react";
import { formatCount, formatHalfWidth } from "../../domain/format";
import type { PricedRun } from "../../pages/usePricerState";
import styles from "./ReproducePanel.module.css";

/**
 * How long the file's URL outlives the click: FileSaver's 40 s, so a slow browser can still start
 * a large download.
 */
const REVOKE_AFTER_MS = 40_000;

/** Saves the exact request body and the full response as one JSON file. */
function download({ request, result }: PricedRun) {
  const json = JSON.stringify({ request, response: result }, null, 2);
  const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  // Ids read "sha256:<hex>"; the name takes the hex, as a colon is not allowed in file names.
  const hash = result.contract.contract_id.replace(/^\w+:/, "");
  link.download = `ml-pricer-${hash.slice(0, 12)}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), REVOKE_AFTER_MS);
}

/**
 * A link under the results that opens the identifiers of the run on screen,
 * which are kept off the main screen, and a download of the run.
 */
export function ReproducePanel({ run }: { run: PricedRun | null }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const headingId = useId();

  if (!run) return null;
  const { request, result } = run;

  return (
    <>
      <button
        ref={trigger}
        type="button"
        className={styles.trigger}
        onClick={() => dialog.current?.showModal()}
      >
        Reproduce this run
      </button>
      <dialog
        ref={dialog}
        className={styles.dialog}
        aria-labelledby={headingId}
        onClose={() => trigger.current?.focus()}
      >
        <h2 id={headingId} className={styles.heading}>
          Reproduce this run
        </h2>
        <p className={styles.text}>
          These values identify the run. Sent again, a run stopped by its accuracy target reproduces
          exactly; one stopped by its deadline may not, as the paths it completes depend on the
          machine&rsquo;s speed.
        </p>
        <dl className={styles.values}>
          <dt>Contract id</dt>
          <dd className="numeric">{result.contract.contract_id}</dd>
          <dt>Market id</dt>
          <dd className="numeric">{result.market_term_structure.term_structure_id}</dd>
          <dt>Seed</dt>
          <dd className="numeric">{result.seed}</dd>
          {request.accuracy && (
            <>
              <dt>Accuracy target</dt>
              <dd className="numeric">±{formatHalfWidth(request.accuracy.half_width)}</dd>
              <dt>Deadline</dt>
              <dd className="numeric">{formatCount(request.accuracy.deadline_ms)} ms</dd>
            </>
          )}
          <dt>Paths</dt>
          <dd className="numeric">{formatCount(result.n_paths)}</dd>
        </dl>
        <div className={styles.actions}>
          <button type="button" className={styles.primary} onClick={() => download(run)}>
            Download JSON
          </button>
          <button
            type="button"
            className={styles.secondary}
            onClick={() => dialog.current?.close()}
          >
            Close
          </button>
        </div>
      </dialog>
    </>
  );
}
