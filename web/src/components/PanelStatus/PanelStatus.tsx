import type { CSSProperties } from "react";
import styles from "./PanelStatus.module.css";

interface LoadingProps {
  /** The height of the view above its summary line, so nothing jumps when it arrives. */
  height: number;
  /** The same at phone width, where the view's text wraps more; `height` if unset. */
  narrowHeight?: number;
}

/** A block for the view and a line for its summary sentence. */
export function PanelLoading({ height, narrowHeight = height }: LoadingProps) {
  const heights = { "--height": `${height}px`, "--narrow-height": `${narrowHeight}px` };
  return (
    <div aria-busy="true">
      <div className={styles.block} style={heights as CSSProperties} />
      <div className={styles.line} />
      <span className="visually-hidden">Loading…</span>
    </div>
  );
}

interface ErrorProps {
  message: string;
  height: number;
  /** Repeats the failed request; no button without it. */
  onRetry?: () => void;
}

export function PanelError({ message, height, onRetry }: ErrorProps) {
  return (
    <div className={styles.error} style={{ minHeight: height }}>
      <p className={styles.message} role="alert">
        {message}
      </p>
      {onRetry && (
        <button type="button" className={styles.retry} onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}
