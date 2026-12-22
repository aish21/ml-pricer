import type { MarketEcho } from "../../api/types";
import { formatDate, formatTime } from "../../domain/format";
import styles from "./MarketLabel.module.css";

interface MarketLabelProps {
  /** The market in use. */
  market: MarketEcho;
  /** True for the bundled saved market, false for one built live. */
  saved: boolean;
  /** The symbol whose live market is being built, if any. */
  building: string | null;
}

export function MarketLabel({ market, saved, building }: MarketLabelProps) {
  let text: string;
  if (building) text = `Building today's market for ${building}…`;
  else if (saved) text = `${market.symbol} · saved market from ${formatDate(market.market_data_time)}`;
  else text = `${market.symbol} · live market built ${formatTime(market.valuation_time)}`;

  return (
    <p className={styles.label} role="status">
      {text}
    </p>
  );
}
