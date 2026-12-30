import { useId } from "react";
import {
  addStock,
  MAX_STOCKS,
  MIN_STOCKS,
  PRESETS,
  removeStock,
  startBasket,
  type BasketAccuracy,
  type BasketNumber,
  type BasketValues,
  type Observations,
} from "../../domain/basket";
import { formatDate, formatHalfWidth, formatTime } from "../../domain/format";
import { SAVED_BASKET_MARKET } from "../../fixtures/basketMarket";
import { Checkbox, NumberField, Row } from "../Field/Field";
import fieldStyles from "../Field/Field.module.css";
import formStyles from "../NoteForm/NoteForm.module.css";
import styles from "./BasketForm.module.css";

interface BasketFormProps {
  values: BasketValues;
  /** Field name to message, from `validateBasket`. */
  errors: Record<string, string>;
  onChange: (values: BasketValues) => void;
  buildingMarket: boolean;
  marketFailed: boolean;
  onBuildMarket: () => void;
}

const SCHEDULES: { value: Observations; label: string }[] = [
  { value: 12, label: "Monthly" },
  { value: 6, label: "2-monthly" },
  { value: 4, label: "Quarterly" },
  { value: 2, label: "Semiannual" },
];

const ACCURACIES: BasketAccuracy[] = [0.002, 0.001, 0.0005];
const CUSTOM = "custom";

export function BasketForm({
  values,
  errors,
  onChange,
  buildingMarket,
  marketFailed,
  onBuildMarket,
}: BasketFormProps) {
  const id = useId();
  const set = (patch: Partial<BasketValues>) => onChange({ ...values, ...patch });
  const number = (key: BasketNumber) => ({
    id: `${id}-${key}`,
    value: values[key],
    error: errors[key],
    onChange: (value: string) => set({ [key]: value }),
  });
  const symbols = values.stocks.map((s) => s.symbol);
  const preset = PRESETS.findIndex((p) => p.symbols.join() === symbols.join());
  const available = SAVED_BASKET_MARKET.stocks.filter((s) => !symbols.includes(s.symbol));

  return (
    <form className={formStyles.form} noValidate onSubmit={(e) => e.preventDefault()}>
      <div className={formStyles.group}>
        <div className={formStyles.stacked}>
          <label htmlFor={`${id}-preset`} className={fieldStyles.label}>
            Basket
          </label>
          <select
            id={`${id}-preset`}
            className={fieldStyles.control}
            value={preset < 0 ? CUSTOM : preset}
            onChange={(e) => onChange(startBasket(values, PRESETS[Number(e.target.value)]!.symbols))}
          >
            {PRESETS.map((p, i) => (
              <option key={p.label} value={i}>
                {p.label}
              </option>
            ))}
            {preset < 0 && (
              <option value={CUSTOM} disabled>
                Your own basket
              </option>
            )}
          </select>
        </div>

        <table className={styles.stocks}>
          <caption className="visually-hidden">Stocks in the basket</caption>
          <thead>
            <tr>
              <th scope="col">Stock</th>
              <th scope="col">Volatility %</th>
              <th scope="col">Dividend %</th>
              <th>
                <span className="visually-hidden">Remove</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {values.stocks.map((stock) => {
              const problem = (["volPct", "dividendPct"] as const)
                .filter((field) => errors[`${stock.symbol}-${field}`])
                .map((field) => {
                  const name = field === "volPct" ? "Volatility" : "Dividend";
                  return `${name}: ${errors[`${stock.symbol}-${field}`]}`;
                })
                .join(". ");
              const errorId = `${id}-${stock.symbol}-error`;
              const cell = (field: "volPct" | "dividendPct", label: string) => (
                <input
                  className={`${fieldStyles.control} ${styles.number}`}
                  type="text"
                  inputMode="decimal"
                  autoComplete="off"
                  aria-label={`${stock.symbol} ${label}`}
                  aria-invalid={errors[`${stock.symbol}-${field}`] ? true : undefined}
                  aria-describedby={problem ? errorId : undefined}
                  value={stock[field]}
                  onChange={(e) =>
                    set({
                      stocks: values.stocks.map((s) =>
                        s === stock ? { ...s, [field]: e.target.value } : s,
                      ),
                    })
                  }
                />
              );
              return (
                <tr key={stock.symbol}>
                  <th scope="row">
                    {stock.symbol}
                    {problem && (
                      <span id={errorId} className={`${fieldStyles.error} ${styles.problem}`}>
                        {problem}
                      </span>
                    )}
                  </th>
                  <td>{cell("volPct", "volatility")}</td>
                  <td>{cell("dividendPct", "dividend yield")}</td>
                  <td>
                    <button
                      type="button"
                      className={styles.remove}
                      aria-label={`Remove ${stock.symbol}`}
                      disabled={symbols.length <= MIN_STOCKS}
                      onClick={() => onChange(removeStock(values, stock.symbol))}
                    >
                      ×
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>

        {symbols.length < MAX_STOCKS && (
          <select
            className={fieldStyles.control}
            aria-label="Add a stock"
            value=""
            onChange={(e) => onChange(addStock(values, e.target.value))}
          >
            <option value="" disabled>
              Add a stock…
            </option>
            {available.map((s) => (
              <option key={s.symbol} value={s.symbol}>
                {s.symbol} · {s.name}
              </option>
            ))}
          </select>
        )}

        <NumberField
          label="Correlation"
          detail="the same for every pair"
          {...number("correlation")}
        />
        <NumberField label="Interest rate" unit="%" {...number("ratePct")} />

        <div>
          <p className={formStyles.note} role="status">
            {buildingMarket
              ? "Fetching today's market…"
              : values.liveAsOf
                ? `Live market built ${formatTime(values.liveAsOf)}.`
                : `Saved market from ${formatDate(SAVED_BASKET_MARKET.as_of)}.`}{" "}
            Correlation starts at the past year&rsquo;s average, kept within 0 to 0.9. It is not a
            forecast.
          </p>
          {marketFailed && !buildingMarket && (
            <p className={fieldStyles.error} role="alert">
              Live market data is not available right now.
            </p>
          )}
          <button
            type="button"
            className={styles.live}
            disabled={buildingMarket}
            onClick={onBuildMarket}
          >
            Use live market data
          </button>
        </div>
      </div>

      <div className={formStyles.group}>
        <p className={formStyles.note}>Levels are a percentage of each stock&rsquo;s price today.</p>
        <Row label="Observations" htmlFor={`${id}-observations`}>
          <select
            id={`${id}-observations`}
            className={fieldStyles.control}
            value={values.observations}
            onChange={(e) => set({ observations: Number(e.target.value) as Observations })}
          >
            {SCHEDULES.map((s) => (
              <option key={s.value} value={s.value}>
                {s.label}
              </option>
            ))}
          </select>
        </Row>
        <NumberField label="Autocall level" unit="%" {...number("autocallPct")} />
        <NumberField label="Coupon barrier" unit="%" {...number("couponBarrierPct")} />
        <NumberField
          label="Coupon rate"
          detail="per observation"
          unit="%"
          {...number("couponRatePct")}
        />
        <NumberField label="Knock-in level" unit="%" {...number("knockInPct")} />
        <Checkbox
          label="Pay missed coupons later"
          checked={values.memory}
          onChange={(memory) => set({ memory })}
        />
      </div>

      <div className={formStyles.group}>
        <Row label="Accuracy" htmlFor={`${id}-accuracy`}>
          <select
            id={`${id}-accuracy`}
            className={fieldStyles.control}
            value={values.accuracy}
            onChange={(e) => set({ accuracy: Number(e.target.value) as BasketAccuracy })}
          >
            {ACCURACIES.map((a) => (
              <option key={a} value={a}>
                ±{formatHalfWidth(a)}
              </option>
            ))}
          </select>
        </Row>
      </div>
    </form>
  );
}
