import { DetailTabs } from "../components/DetailTabs/DetailTabs";
import { MarketLabel } from "../components/MarketLabel/MarketLabel";
import { NoteForm } from "../components/NoteForm/NoteForm";
import { PriceCard } from "../components/PriceCard/PriceCard";
import { ReproducePanel } from "../components/ReproducePanel/ReproducePanel";
import { formatCount } from "../domain/format";
import styles from "./PricerPage.module.css";
import { usePricerState } from "./usePricerState";

export function PricerPage() {
  const state = usePricerState();
  const diagnostics = state.diagnostics.data ?? null;

  return (
    <div className={styles.page}>
      <div className={styles.intro}>
        <h1 className={styles.title}>Price a Phoenix note</h1>
        <p className={styles.lede}>
          Edit the terms and the note re-prices by Monte Carlo simulation, with a 95% confidence
          interval.
        </p>
      </div>

      {/* Results come first in the source, so on a phone the price is the first thing seen. */}
      <div className={styles.layout}>
        <section className={styles.results} aria-label="Results">
          <MarketLabel
            market={state.market.echo}
            saved={state.market.saved}
            building={state.building}
          />
          <PriceCard
            result={state.run?.result ?? null}
            cashflows={diagnostics?.cashflows ?? null}
            statsUpdating={state.diagnostics.isPlaceholderData}
            statsFailed={state.diagnostics.isError}
            freshness={state.freshness}
            error={state.priceError}
            onRetry={state.retryPrice}
          />
          {state.detailPaths && (
            <p className={styles.note}>
              Statistics and details come from a separate run of{" "}
              {formatCount(state.detailPaths.diagnostics)} paths; the Risk tab uses{" "}
              {formatCount(state.detailPaths.risk)}.
            </p>
          )}
          <DetailTabs
            run={state.run}
            diagnostics={diagnostics}
            diagnosticsError={state.diagnostics.isError ? state.diagnostics.error.message : null}
            diagnosticsStale={state.diagnostics.isPlaceholderData}
          />
          <ReproducePanel run={state.run} />
        </section>

        <section className={styles.terms} aria-labelledby="terms-heading">
          <h2 id="terms-heading" className={styles.caption}>
            Note terms
          </h2>
          <div className={styles.termsCard}>
            <NoteForm
              values={state.values}
              errors={state.errors}
              spot={state.market.echo.spot}
              underlier={state.building ?? state.market.echo.symbol}
              underlierError={state.buildError}
              onChange={state.setValues}
              onUnderlierChange={state.pickUnderlier}
            />
          </div>
        </section>
      </div>
    </div>
  );
}
