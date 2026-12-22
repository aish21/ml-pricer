import { useEffect, useMemo, useState } from "react";
import { priceRequest, useDiagnostics, usePrice, useResearchMarket } from "../api/queries";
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

/** The latest valid note, once it has stayed unchanged for `delay` ms. */
function useSettledNote(note: NoteInputs, valid: boolean, delay: number): NoteInputs {
  const [settled, setSettled] = useState(note);
  useEffect(() => {
    if (!valid) return;
    const timer = setTimeout(() => setSettled(note), delay);
    return () => clearTimeout(timer);
  }, [note, valid, delay]);
  return settled;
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
  const settled = useSettledNote(note, valid, DEBOUNCE_MS);

  // A finished build replaces the market in use; a failed one leaves it.
  // Both are adjusted during render, so no frame shows the stale pairing.
  const build = useResearchMarket(building?.symbol ?? null, building?.type ?? "etf");
  if (building && build.data) {
    const spot = build.data.spot;
    setMarket({ echo: build.data, saved: false });
    setBuilding(null);
    // A seasoned reference level belongs to the old underlier.
    setValues((v) => (v.seasoned ? { ...v, referenceLevel: spot.toFixed(2) } : v));
  } else if (building && build.isError) {
    setBuildError(build.error.message);
    setBuilding(null);
  }

  const marketInput = toMarketInput(market.echo);
  const contract = buildContract(settled, market.echo.spot);
  const price = usePrice(marketInput, contract, settled.paths);
  const diagnostics = useDiagnostics(marketInput, contract, settled.paths, true);

  if (price.data && !price.isPlaceholderData && price.data !== run?.result) {
    setRun({ request: priceRequest(marketInput, contract, settled.paths), result: price.data });
  }

  let freshness: Freshness = "current";
  if (!valid || price.isError) freshness = "outOfDate";
  else if (note !== settled || price.isFetching) freshness = "updating";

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
    priceError: price.isError ? price.error.message : null,
    diagnostics,
  };
}
