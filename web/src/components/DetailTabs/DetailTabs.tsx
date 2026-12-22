import { lazy, Suspense, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import type { Diagnostics } from "../../api/types";
import type { PricedRun } from "../../pages/usePricerState";
import { CONVERGENCE_HEIGHT } from "../Convergence/estimates";
import { PanelError, PanelLoading } from "../PanelStatus/PanelStatus";
import { RISK_TABLE_HEIGHT, RiskPanel } from "../RiskPanel/RiskPanel";
import { SPOT_VOL_GRID_HEIGHT, SpotVolGrid } from "../SpotVolGrid/SpotVolGrid";
import { VALUE_BREAKDOWN_HEIGHT } from "../ValueBreakdown/breakdown";
import styles from "./DetailTabs.module.css";

// The chart library loads after the price, in its own chunk.
const ValueBreakdown = lazy(() =>
  import("../ValueBreakdown/ValueBreakdown").then((m) => ({ default: m.ValueBreakdown })),
);
const Convergence = lazy(() =>
  import("../Convergence/Convergence").then((m) => ({ default: m.Convergence })),
);

const TABS = [
  { id: "value", label: "Value breakdown" },
  { id: "convergence", label: "Convergence" },
  { id: "risk", label: "Risk" },
] as const;

type TabId = (typeof TABS)[number]["id"];

interface DetailTabsProps {
  /** The last successful price and its request; risk is priced for exactly this. */
  run: PricedRun | null;
  diagnostics: Diagnostics | null;
  diagnosticsError: string | null;
  /** True while the diagnostics shown belong to earlier terms. */
  diagnosticsStale: boolean;
}

/**
 * Value breakdown, convergence and risk under the price, as WAI-ARIA tabs:
 * arrow keys, Home and End move focus and select. Only the open panel renders,
 * so risk is requested when its tab first opens.
 */
export function DetailTabs({
  run,
  diagnostics,
  diagnosticsError,
  diagnosticsStale,
}: DetailTabsProps) {
  const [active, setActive] = useState<TabId>("value");
  const tabRefs = useRef<Partial<Record<TabId, HTMLButtonElement | null>>>({});
  const id = useId();

  function onKeyDown(event: KeyboardEvent) {
    const index = TABS.findIndex((t) => t.id === active);
    const last = TABS.length - 1;
    const next = {
      ArrowRight: index === last ? 0 : index + 1,
      ArrowLeft: index === 0 ? last : index - 1,
      Home: 0,
      End: last,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    const tab = TABS[next]!.id;
    setActive(tab);
    tabRefs.current[tab]?.focus();
  }

  /** A diagnostics view, or its loading or error state at the same height. */
  function fromDiagnostics(height: number, view: (d: Diagnostics) => ReactNode) {
    const loading = <PanelLoading height={height} />;
    if (diagnostics) return <Suspense fallback={loading}>{view(diagnostics)}</Suspense>;
    if (diagnosticsError) return <PanelError message={diagnosticsError} height={height} />;
    return loading;
  }

  function panel(tab: TabId) {
    switch (tab) {
      case "value":
        return fromDiagnostics(VALUE_BREAKDOWN_HEIGHT, (d) => (
          <ValueBreakdown components={d.cashflows.components} basePrice={d.base.price} />
        ));
      case "convergence":
        return fromDiagnostics(CONVERGENCE_HEIGHT, (d) => <Convergence points={d.convergence} />);
      case "risk":
        return (
          <div className={styles.stack}>
            {run ? <RiskPanel run={run} /> : <PanelLoading height={RISK_TABLE_HEIGHT} />}
            {fromDiagnostics(SPOT_VOL_GRID_HEIGHT, (d) => (
              <SpotVolGrid surface={d.surface} />
            ))}
          </div>
        );
    }
  }

  return (
    <div className={styles.card}>
      <div
        role="tablist"
        aria-label="Result details"
        className={styles.tablist}
        onKeyDown={onKeyDown}
      >
        {TABS.map((t) => (
          <button
            key={t.id}
            ref={(el) => {
              tabRefs.current[t.id] = el;
            }}
            type="button"
            role="tab"
            id={`${id}-${t.id}-tab`}
            aria-controls={`${id}-${t.id}-panel`}
            aria-selected={t.id === active}
            tabIndex={t.id === active ? 0 : -1}
            className={styles.tab}
            onClick={() => setActive(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>
      {TABS.map((t) => (
        <div
          key={t.id}
          role="tabpanel"
          id={`${id}-${t.id}-panel`}
          aria-labelledby={`${id}-${t.id}-tab`}
          hidden={t.id !== active}
          tabIndex={0}
          className={styles.panel}
          data-stale={diagnosticsStale}
          aria-busy={diagnosticsStale}
        >
          {t.id === active && panel(t.id)}
        </div>
      ))}
    </div>
  );
}
