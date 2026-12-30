import { BasketForm } from "../components/BasketForm/BasketForm";
import { BasketPrice } from "../components/BasketPrice/BasketPrice";
import styles from "./PricerPage.module.css";
import { useWorstOfState } from "./useWorstOfState";

export function WorstOfPage() {
  const state = useWorstOfState();

  return (
    <div className={styles.page}>
      <div className={styles.intro}>
        <h1 className={styles.title}>Price a note on several stocks</h1>
        <p className={styles.lede}>
          This one-year Phoenix follows whichever stock has done worst. A neural network makes the
          simulation need far fewer paths, and it cannot bias the price. Switch it off to check.
        </p>
      </div>

      <div className={styles.layout}>
        <section className={styles.results} aria-label="Results">
          <BasketPrice
            result={state.shown}
            withMl={state.withMl}
            withoutMl={state.withoutMl}
            useMl={state.useMl}
            onUseMlChange={state.setUseMl}
            freshness={state.freshness}
            error={state.error}
            onRetry={state.retry}
          />
        </section>

        <section className={styles.terms} aria-label="Note and basket">
          <div className={styles.termsCard}>
            <BasketForm
              values={state.values}
              errors={state.errors}
              onChange={state.setValues}
              buildingMarket={state.buildingMarket}
              marketFailed={state.marketFailed}
              onBuildMarket={state.buildMarket}
            />
          </div>
        </section>
      </div>
    </div>
  );
}
