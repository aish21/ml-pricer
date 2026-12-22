import { describe, expect, it } from "vitest";
import { UNDERLIERS } from "./underliers";

describe("UNDERLIERS", () => {
  it("lists the six ETFs and six equities", () => {
    expect(UNDERLIERS.filter((u) => u.type === "etf").map((u) => u.symbol)).toEqual([
      "SPY", "QQQ", "SMH", "GLD", "TLT", "USO",
    ]);
    expect(UNDERLIERS.filter((u) => u.type === "equity").map((u) => u.symbol)).toEqual([
      "MSFT", "NVDA", "AMZN", "META", "TSLA", "COIN",
    ]);
  });

  it("has unique symbols and a name for each", () => {
    expect(new Set(UNDERLIERS.map((u) => u.symbol)).size).toBe(12);
    expect(UNDERLIERS.every((u) => u.name.length > 0)).toBe(true);
  });
});
