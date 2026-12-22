import { describe, expect, it } from "vitest";
import { formatMs, formatPct, formatPrice } from "./format";

describe("format", () => {
  it("formats prices to 4 decimal places", () => {
    expect(formatPrice(0.98765)).toBe("0.9877");
    expect(formatPrice(1)).toBe("1.0000");
  });

  it("formats a percent value to 1 decimal place", () => {
    expect(formatPct(105)).toBe("105.0%");
    expect(formatPct(2.04)).toBe("2.0%");
  });

  it("formats durations in ms below a second and seconds above", () => {
    expect(formatMs(19)).toBe("19 ms");
    expect(formatMs(19.4)).toBe("19 ms");
    expect(formatMs(1200)).toBe("1.2 s");
    expect(formatMs(999.6)).toBe("1.0 s");
  });
});
