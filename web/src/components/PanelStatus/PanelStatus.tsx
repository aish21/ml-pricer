import styles from "./PanelStatus.module.css";

interface LoadingProps {
  /** The height of the view above its summary line, so nothing jumps when it arrives. */
  height: number;
}

/** A block for the view and a line for its summary sentence. */
export function PanelLoading({ height }: LoadingProps) {
  return (
    <div aria-busy="true">
      <div className={styles.block} style={{ height }} />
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
