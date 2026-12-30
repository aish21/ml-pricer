import { useEffect, useState } from "react";

const DEBOUNCE_MS = 300;

/**
 * The latest valid inputs, once they have stayed unchanged for a moment. The
 * setter is for changes that must not wait for the debounce.
 */
export function useSettled<T>(inputs: T, valid: boolean) {
  const [settled, setSettled] = useState(inputs);
  useEffect(() => {
    if (!valid) return;
    const timer = setTimeout(() => setSettled(inputs), DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [inputs, valid]);
  return [settled, setSettled] as const;
}
