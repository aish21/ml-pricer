import type { ReactNode } from "react";
import styles from "./Field.module.css";

export function Row({
  label,
  detail,
  unit,
  htmlFor,
  children,
}: {
  label: string;
  detail?: string;
  /** Shown beside the control; repeated here for screen readers. */
  unit?: string;
  htmlFor: string;
  children: ReactNode;
}) {
  return (
    <div className={styles.row}>
      <label htmlFor={htmlFor} className={styles.label}>
        {label}
        {detail && <span className={styles.detail}> {detail}</span>}
        {unit && <span className={styles.srOnly}> ({unit})</span>}
      </label>
      {children}
    </div>
  );
}

export function NumberField({
  id,
  label,
  detail,
  unit,
  value,
  error,
  inputMode = "decimal",
  onChange,
}: {
  id: string;
  label: string;
  detail?: string;
  unit?: string;
  value: string;
  error: string | undefined;
  inputMode?: "decimal" | "numeric";
  onChange: (value: string) => void;
}) {
  const errorId = `${id}-error`;
  return (
    <div className={styles.field}>
      <Row label={label} detail={detail} unit={unit} htmlFor={id}>
        <span className={styles.inputWrap}>
          <input
            id={id}
            className={styles.control}
            type="text"
            inputMode={inputMode}
            autoComplete="off"
            spellCheck={false}
            value={value}
            aria-invalid={error ? true : undefined}
            aria-describedby={error ? errorId : undefined}
            onChange={(e) => onChange(e.target.value)}
          />
          {unit && (
            <span className={styles.unit} aria-hidden="true">
              {unit}
            </span>
          )}
        </span>
      </Row>
      {error && (
        <p id={errorId} className={styles.error}>
          {error}
        </p>
      )}
    </div>
  );
}

export function Checkbox({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className={styles.checkbox}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}
