import { QueryClient } from "@tanstack/react-query";
import { ApiError } from "./client";

/** Retry transient failures once; a 4xx will fail the same way again. */
function shouldRetry(failureCount: number, error: Error): boolean {
  if (error instanceof ApiError && error.status >= 400 && error.status < 500) return false;
  return failureCount < 1;
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: shouldRetry,
        // Prices are deterministic for a fixed seed, so a refocus adds nothing.
        refetchOnWindowFocus: false,
      },
    },
  });
}
