import { useId, type ReactNode } from "react";
import type { Frequency, NoteInputs } from "../../domain/note";
import { formatHalfWidth } from "../../domain/format";
import { UNDERLIERS, type Underlier } from "../../domain/underliers";
import { openSeasoned, type NoteFormValues } from "./formValues";
import styles from "./NoteForm.module.css";

interface NoteFormProps {
  values: NoteFormValues;
  /** Field name to message, from `validateNote`. */
  errors: Record<string, string>;
  /** Spot of the market in use: the default reference level of a seasoned trade. */
  spot: number;
  /** The symbol the underlier control shows. */
  underlier: string;
  underlierError: string | null;
  onChange: (values: NoteFormValues) => void;
  onUnderlierChange: (underlier: Underlier) => void;
}

const MATURITIES: { value: NoteInputs["maturityYears"]; label: string }[] = [
  { value: 0.5, label: "0.5 years" },
  { value: 1, label: "1 year" },
  { value: 1.5, label: "1.5 years" },
  { value: 2, label: "2 years" },
];

const FREQUENCIES: { value: Frequency; label: string }[] = [
  { value: "monthly", label: "Monthly" },
  { value: "quarterly", label: "Quarterly" },
  { value: "semiannual", label: "Semiannual" },
  { value: "annual", label: "Annual" },
];

const ACCURACIES: NoteInputs["accuracy"][] = [0.005, 0.002, 0.001, 0.0005];

const GROUPS: { label: string; type: Underlier["type"] }[] = [
  { label: "ETFs", type: "etf" },
  { label: "Stocks", type: "equity" },
];

export function NoteForm({
  values,
  errors,
  spot,
  underlier,
  underlierError,
  onChange,
  onUnderlierChange,
}: NoteFormProps) {
  const id = useId();
  const set = (patch: Partial<NoteFormValues>) => onChange({ ...values, ...patch });
  const text = (key: TextKey) => ({
    id: `${id}-${key}`,
    value: values[key],
    error: errors[key],
    onChange: (value: string) => set({ [key]: value }),
  });
  const underlierErrorId = `${id}-underlier-error`;

  return (
    <form className={styles.form} noValidate onSubmit={(e) => e.preventDefault()}>
      <div className={styles.stacked}>
        <label htmlFor={`${id}-underlier`} className={styles.label}>
          Underlier
        </label>
        <select
          id={`${id}-underlier`}
          className={styles.control}
          value={underlier}
          aria-describedby={underlierError ? underlierErrorId : undefined}
          onChange={(e) => {
            const picked = UNDERLIERS.find((u) => u.symbol === e.target.value);
            if (picked) onUnderlierChange(picked);
          }}
        >
          {GROUPS.map((group) => (
            <optgroup key={group.type} label={group.label}>
              {UNDERLIERS.filter((u) => u.type === group.type).map((u) => (
                <option key={u.symbol} value={u.symbol}>
                  {u.symbol} · {u.name}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
        {underlierError && (
          <p id={underlierErrorId} className={styles.error} role="alert">
            {underlierError}
          </p>
        )}
      </div>

      <div className={styles.group}>
        <Row label="Maturity" htmlFor={`${id}-maturity`}>
          <select
            id={`${id}-maturity`}
            className={styles.control}
            value={values.maturityYears}
            onChange={(e) =>
              set({ maturityYears: Number(e.target.value) as NoteInputs["maturityYears"] })
            }
          >
            {MATURITIES.map((m) => (
              <option key={m.value} value={m.value}>
                {m.label}
              </option>
            ))}
          </select>
        </Row>
        <Row label="Observations" htmlFor={`${id}-frequency`}>
          <select
            id={`${id}-frequency`}
            className={styles.control}
            value={values.frequency}
            onChange={(e) => set({ frequency: e.target.value as Frequency })}
          >
            {FREQUENCIES.map((f) => (
              <option key={f.value} value={f.value}>
                {f.label}
              </option>
            ))}
          </select>
        </Row>
      </div>

      <div className={styles.group}>
        <p className={styles.note}>Levels are a percentage of the reference level.</p>
        <NumberField label="Autocall level" unit="%" {...text("autocallPct")} />
        <NumberField label="Coupon barrier" unit="%" {...text("couponBarrierPct")} />
        <NumberField
          label="Coupon rate"
          detail="per observation"
          unit="%"
          {...text("couponRatePct")}
        />
        <NumberField label="Knock-in level" unit="%" {...text("knockInPct")} />
      </div>

      <div className={styles.group}>
        <Row label="Accuracy" htmlFor={`${id}-accuracy`}>
          <select
            id={`${id}-accuracy`}
            className={styles.control}
            value={values.accuracy}
            onChange={(e) =>
              set({ accuracy: Number(e.target.value) as NoteInputs["accuracy"] })
            }
          >
            {ACCURACIES.map((a) => (
              <option key={a} value={a}>
                ±{formatHalfWidth(a)}
              </option>
            ))}
          </select>
        </Row>
      </div>

      <details
        className={styles.seasoned}
        open={values.seasoned}
        onToggle={(e) => {
          const open = e.currentTarget.open;
          if (open === values.seasoned) return;
          onChange(open ? openSeasoned(values, spot) : { ...values, seasoned: false });
        }}
      >
        <summary className={styles.summary}>Seasoned trade</summary>
        <div className={styles.group}>
          <NumberField
            label="Reference level"
            detail="underlier price at issue"
            {...text("referenceLevel")}
          />
          <Checkbox
            label="Knock-in already breached"
            checked={values.knockInBreached}
            onChange={(knockInBreached) => set({ knockInBreached })}
          />
          <Checkbox
            label="Coupon memory"
            checked={values.memory}
            onChange={(memory) => set({ memory })}
          />
          <NumberField
            label="Missed coupons"
            detail="paid later with memory"
            inputMode="numeric"
            {...text("unpaidCoupons")}
          />
          <NumberField
            label="Final autocall level"
            detail="steps down by maturity"
            unit="%"
            {...text("finalAutocallPct")}
          />
        </div>
      </details>
    </form>
  );
}

type TextKey = {
  [K in keyof NoteFormValues]: NoteFormValues[K] extends string ? K : never;
}[keyof NoteFormValues];

function Row({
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

function NumberField({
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

function Checkbox({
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
