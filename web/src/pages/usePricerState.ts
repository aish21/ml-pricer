import { useEffect, useMemo, useState } from "react";
import {
  diagnosticsRequest,
  priceRequest,
  riskRequest,
  useDiagnostics,
  usePrice,
  useResearchMarket,
} from "../api/queries";
import type { MarketEcho, PriceRequest, PriceResult } from "../api/types";
import { INITIAL_VALUES, parseNote, type NoteFormValues } from "../components/NoteForm/formValues";
import type { Freshness } from "../components/PriceCard/PriceCard";
import { SAVED_MARKET } from "../fixtures/savedMarket";
import { buildContract, toMarketInput, validateNote, type NoteInputs } from "../domain/note";
import type { Underlier } from "../domain/underliers";

const DEBOUNCE_MS = 300;

/** A successful price and the exact request that produced it. */
export interface PricedRun {
  request: PriceRequest;
  result: PriceResult;
}

interface MarketInUse {
  echo: MarketEcho;
  /** True for the bundled saved market, false for one built live. */
  saved: boolean;
}

/**
 * The latest valid note, once it has stayed unchanged for `delay` ms. The
 * setter is for changes that must not wait for the debounce.
 */
function useSettledNote(note: NoteInputs, valid: boolean, delay: number) {
  const [settled, setSettled] = useState(note);
  useEffect(() => {
    if (!valid) return;
    const timer = setTimeout(() => setSettled(note), delay);
    return () => clearTimeout(timer);
  }, [note, valid, delay]);
  return [settled, setSettled] as const;
}

/**
 * The pricing screen's state. Hooks only ever see valid inputs: an invalid
 * note shows its errors and keeps the last valid one in use.
 */
export function usePricerState() {
  const [values, setValues] = useState<NoteFormValues>(INITIAL_VALUES);
  const [market, setMarket] = useState<MarketInUse>({ echo: SAVED_MARKET, saved: true });
  const [building, setBuilding] = useState<Underlier | null>(null);
  const [buildError, setBuildError] = useState<string | null>(null);
  const [run, setRun] = useState<PricedRun | null>(null);

  const note = useMemo(() => parseNote(values), [values]);
  const errors = useMemo(() => validateNote(note), [note]);
  const valid = Object.keys(errors).length === 0;
  const [settled, setSettled] = useSettledNote(note, valid, DEBOUNCE_MS);

  // A finished build replaces the market in use; a failed one leaves it.
  // Both are adjusted during render, so no frame shows the stale pairing.
  const build = useResearchMarket(building?.symbol ?? null, building?.type ?? "etf");
  if (building && build.data) {
    const reference = build.data.spot.toFixed(2);
    setMarket({ echo: build.data, saved: false });
    setBuilding(null);
    // A reference level belongs to its underlier. Reset it with the market, in
    // the settled note too, so no request pairs the old level with the new
    // market; a closed section clears it, so reopening starts from the new spot.
    setValues((v) => ({ ...v, referenceLevel: v.seasoned ? reference : "" }));
    setSettled((n) =>
      n.seasoned ? { ...n, seasoned: { ...n.seasoned, referenceLevel: Number(reference) } } : n,
    );
  } else if (building && build.isError) {
    setBuildError(build.error.message);
    setBuilding(null);
  }

  const marketInput = toMarketInput(market.echo);
  const contract = buildContract(settled, market.echo.spot);
  const price = usePrice(marketInput, contract, settled.accuracy);

  if (price.data && !price.isPlaceholderData && price.data !== run?.result) {
    setRun({ request: priceRequest(marketInput, contract, settled.accuracy), result: price.data });
  }

  // The details are separate reference runs, capped, sized from the paths the price on screen used.
  const diagnostics = useDiagnostics(run);
  let detailPaths: { diagnostics: number; risk: number } | null = null;
  if (run) {
    const { market, contract } = run.request;
    detailPaths = {
      diagnostics: diagnosticsRequest(market, contract, run.result.n_paths).n_paths,
      risk: riskRequest(market, contract, run.result.n_paths).n_paths,
    };
  }

  // A retry keeps the query's error status while it runs; it reads as updating.
  const priceFailed = price.isError && !price.isFetching;
  let freshness: Freshness = "current";
  if (!valid) freshness = "outOfDate";
  else if (note !== settled || price.isFetching) freshness = "updating";
  else if (priceFailed) freshness = "outOfDate";

  return {
    values,
    setValues,
    errors,
    market,
    building: building?.symbol ?? null,
    buildError,
    pickUnderlier(underlier: Underlier) {
      setBuildError(null);
      setBuilding(underlier);
    },
    run,
    freshness,
    priceError: priceFailed ? price.error.message : null,
    retryPrice() {
      void price.refetch();
    },
    diagnostics,
    detailPaths,
  };
}
