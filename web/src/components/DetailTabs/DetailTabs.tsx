import { lazy, Suspense, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import type { Diagnostics } from "../../api/types";
import type { PricedRun } from "../../pages/usePricerState";
import { CONVERGENCE_HEIGHT, CONVERGENCE_NARROW_HEIGHT } from "../Convergence/estimates";
import { PanelError, PanelLoading } from "../PanelStatus/PanelStatus";
import { RiskPanel } from "../RiskPanel/RiskPanel";
import {
  SPOT_VOL_GRID_HEIGHT,
  SPOT_VOL_GRID_NARROW_HEIGHT,
  SpotVolGrid,
} from "../SpotVolGrid/SpotVolGrid";
import { VALUE_BREAKDOWN_HEIGHT } from "../ValueBreakdown/breakdown";
import { ViewBoundary } from "../ViewBoundary/ViewBoundary";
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

/** A view's reserved height, wide and at phone width where its text wraps more. */
interface Height {
  wide: number;
  narrow?: number;
}

const VALUE: Height = { wide: VALUE_BREAKDOWN_HEIGHT };
const CONVERGENCE: Height = { wide: CONVERGENCE_HEIGHT, narrow: CONVERGENCE_NARROW_HEIGHT };
const GRID: Height = { wide: SPOT_VOL_GRID_HEIGHT, narrow: SPOT_VOL_GRID_NARROW_HEIGHT };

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
    // Alt+Left is the browser's Back; modified keys are not the tabs' to take.
    if (event.altKey || event.ctrlKey || event.metaKey) return;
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
  function fromDiagnostics(
    height: Height,
    view: (d: Diagnostics) => ReactNode,
    { stale = false }: { stale?: boolean } = {},
  ) {
    const loading = <PanelLoading height={height.wide} narrowHeight={height.narrow} />;
    if (diagnostics && !stale) return view(diagnostics);
    if (diagnosticsError) return <PanelError message={diagnosticsError} height={height.wide} />;
    return loading;
  }

  /** A lazily loaded chart: a failed chunk stays inside its panel. */
  function chart(height: Height, view: ReactNode) {
    return (
      <ViewBoundary height={height.wide}>
        <Suspense fallback={<PanelLoading height={height.wide} narrowHeight={height.narrow} />}>
          {view}
        </Suspense>
      </ViewBoundary>
    );
  }

  function panel(tab: TabId) {
    switch (tab) {
      case "value":
        return fromDiagnostics(VALUE, (d) =>
          chart(
            VALUE,
            <ValueBreakdown components={d.cashflows.components} basePrice={d.base.price} />,
          ),
        );
      case "convergence":
        return fromDiagnostics(CONVERGENCE, (d) =>
          chart(CONVERGENCE, <Convergence points={d.convergence} />),
        );
      case "risk":
        // Beside the Greeks, a surface for earlier terms would read as this run's.
        return (
          <div className={styles.stack}>
            <RiskPanel run={run} />
            {fromDiagnostics(
              GRID,
              (d) => (
                <SpotVolGrid surface={d.surface} />
              ),
              {
                stale: diagnosticsStale,
              },
            )}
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
