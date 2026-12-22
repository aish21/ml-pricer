import type { MarketEcho } from "../api/types";
import spyMarket from "./spy-market.json";

/** SPY's market as the API built it; the app prices on it until a live market is picked. */
export const SAVED_MARKET = spyMarket as MarketEcho;
