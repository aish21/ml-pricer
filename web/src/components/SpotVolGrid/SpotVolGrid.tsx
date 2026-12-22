import type { CSSProperties } from "react";
import type { Diagnostics } from "../../api/types";
import { formatPrice, formatSignedPrice } from "../../domain/format";
import { cellFill, gridRows, gridSummary, maxAbsChange, spotLabel, volLabel } from "./grid";
import styles from "./SpotVolGrid.module.css";

/**
 * The grid's height with its caption and legend, above the summary, as
 * measured; at phone width the legend and summary each wrap to a second line.
 */
export const SPOT_VOL_GRID_HEIGHT = 225;
export const SPOT_VOL_GRID_NARROW_HEIGHT = 261;

/**
 * Prices under spot and volatility shocks, as a heat grid. Colour is the
 * change from the base price on a diverging scale centred on a light neutral
 * at zero, symmetric about it; the base cell is outlined.
 */
export function SpotVolGrid({ surface }: { surface: Diagnostics["surface"] }) {
  const rows = gridRows(surface);
  const spots = rows[0]?.cells.map((c) => c.spot_shock_pct) ?? [];
  const maxAbs = maxAbsChange(surface);
  const lastColumn = spots.length - 1;
  return (
    <figure className={styles.figure}>
      <table className={styles.grid}>
        <caption className={styles.caption}>Price under spot and volatility shocks</caption>
        <colgroup>
          <col className={styles.volColumn} />
          <col span={spots.length} />
        </colgroup>
        <thead>
          <tr>
            <td />
            <th scope="colgroup" colSpan={spots.length} className={styles.axisTitle}>
              Spot
            </th>
          </tr>
          <tr>
            <th scope="col" className={styles.vol}>
              Vol
            </th>
            {spots.map((s) => (
              <th key={s} scope="col" className={styles.spot}>
                {spotLabel(s)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.volatilityShock}>
              <th scope="row" className={styles.vol}>
                {volLabel(row.volatilityShock)}
              </th>
              {row.cells.map((c, i) => {
                const base = c.spot_shock_pct === 0 && c.volatility_shock_abs === 0;
                const edge = i === 0 ? "start" : i === lastColumn ? "end" : undefined;
                return (
                  <td
                    key={c.spot_shock_pct}
                    className={styles.cell}
                    style={{ "--cell-fill": cellFill(c.price_change, maxAbs) } as CSSProperties}
                    data-base={base || undefined}
                    data-edge={edge}
                  >
                    {formatPrice(c.price)}
                    {/* What the hover readout shows, for readers who cannot hover. */}
                    <span className="visually-hidden">
                      {base ? " (base)" : `, change ${formatSignedPrice(c.price_change)}`}, std.
                      error {formatPrice(c.standard_error)}
                    </span>
                    <span className={styles.tip} aria-hidden="true">
                      <strong>{base ? "Base price" : formatSignedPrice(c.price_change)}</strong>
                      <span>
                        Spot {spotLabel(c.spot_shock_pct)}, vol {volLabel(c.volatility_shock_abs)}
                      </span>
                      <span>± {formatPrice(c.standard_error)} std. error</span>
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className={styles.legend}>
        <span>Change from base</span>
        <span className={styles.scale}>
          <span className={styles.tick}>{formatSignedPrice(-maxAbs)}</span>
          <span className={styles.ramp} aria-hidden="true" />
          <span className={styles.tick}>{formatSignedPrice(maxAbs)}</span>
        </span>
        <span className={styles.baseKey}>
          <span className={styles.baseSwatch} aria-hidden="true" />
          Base
        </span>
      </p>
      <figcaption className={styles.summary}>{gridSummary(surface)}</figcaption>
    </figure>
  );
}
