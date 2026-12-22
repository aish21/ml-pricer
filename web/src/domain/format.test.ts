import { describe, expect, it } from "vitest";
import {
  formatCount,
  formatDate,
  formatHalfWidth,
  formatMs,
  formatPct,
  formatPrice,
  formatSignedPrice,
  formatTime,
} from "./format";

describe("format", () => {
  it("formats prices to 4 decimal places", () => {
    expect(formatPrice(0.98765)).toBe("0.9877");
    expect(formatPrice(1)).toBe("1.0000");
  });

  it("formats a half-width to two significant figures, without trailing zeros", () => {
    expect(formatHalfWidth(0.00097)).toBe("0.00097");
    expect(formatHalfWidth(0.0036)).toBe("0.0036");
    expect(formatHalfWidth(0.00359)).toBe("0.0036");
    expect(formatHalfWidth(0.0005)).toBe("0.0005");
    expect(formatHalfWidth(0.002)).toBe("0.002");
    expect(formatHalfWidth(0.0000012)).toBe("0.0000012");
  });

  it("signs a price change with a true minus, and leaves a rounded zero unsigned", () => {
    expect(formatSignedPrice(0.01234)).toBe("+0.0123");
    expect(formatSignedPrice(-0.0619)).toBe("\u22120.0619");
    expect(formatSignedPrice(-0.00004)).toBe("0.0000");
    expect(formatSignedPrice(0)).toBe("0.0000");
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

  it("formats counts with thousands separators", () => {
    expect(formatCount(2000)).toBe("2,000");
    expect(formatCount(10000)).toBe("10,000");
  });

  it("formats a timestamp's UTC date as day, short month and year", () => {
    expect(formatDate("2026-12-21T20:59:00Z")).toBe("21 Dec 2026");
    expect(formatDate("2026-01-02T23:30:00Z")).toBe("2 Jan 2026");
  });

  it("formats a timestamp as a 24-hour local time", () => {
    expect(formatTime("2026-12-22T09:05:00Z")).toMatch(/^\d{2}:\d{2}$/);
  });
});
