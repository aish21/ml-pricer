import { useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { useBasketMarket, useWorstOfPrice, WORST_OF_PRICE } from "../api/queries";
import type { WorstOfResult } from "../api/types";
import type { Freshness } from "../components/PriceCard/PriceCard";
import {
  applyMarket,
  DEFAULT_BASKET,
  parseBasket,
  validateBasket,
  worstOfRequest,
  type BasketValues,
} from "../domain/basket";
import { useSettled } from "./useSettled";

/** The worst-of screen's state. As on the one-stock page, only valid inputs are priced. */
export function useWorstOfState() {
  const queryClient = useQueryClient();
  const [values, setValues] = useState<BasketValues>(DEFAULT_BASKET);
  const [useMl, setUseMl] = useState(true);
  const [shown, setShown] = useState<WorstOfResult | null>(null);

  const inputs = useMemo(() => parseBasket(values), [values]);
  const errors = useMemo(() => validateBasket(inputs), [inputs]);
  const valid = Object.keys(errors).length === 0;
  const [settled] = useSettled(inputs, valid);

  // The same note both ways. Only the chosen way runs; the other keeps its answer if it
  // already ran for exactly these terms, which is what makes the two comparable.
  const withMl = useWorstOfPrice(worstOfRequest(settled, true), valid && useMl);
  const withoutMl = useWorstOfPrice(worstOfRequest(settled, false), valid && !useMl);
  const active = useMl ? withMl : withoutMl;
  if (active.data && active.data !== shown) setShown(active.data);

  const market = useBasketMarket((built) =>
    setValues((v) => {
      // The basket may have changed while its market was being built.
      const same = built.stocks.map((s) => s.symbol).join() === v.stocks.map((s) => s.symbol).join();
      return same ? applyMarket(v, built) : v;
    }),
  );

  const failed = active.isError && !active.isFetching;
  let freshness: Freshness = "current";
  if (!valid || failed) freshness = "outOfDate";
  else if (inputs !== settled || active.isFetching) freshness = "updating";

  return {
    values,
    setValues,
    errors,
    useMl,
    setUseMl(next: boolean) {
      // Turning a query off does not stop it, and two runs at once would slow each other.
      void queryClient.cancelQueries({ queryKey: [WORST_OF_PRICE] });
      setUseMl(next);
    },
    shown,
    freshness,
    withMl: withMl.data ?? null,
    withoutMl: withoutMl.data ?? null,
    error: failed ? active.error.message : null,
    retry() {
      void active.refetch();
    },
    buildingMarket: market.isPending,
    marketFailed: market.isError,
    buildMarket() {
      market.mutate(values.stocks.map((s) => s.symbol));
    },
  };
}
