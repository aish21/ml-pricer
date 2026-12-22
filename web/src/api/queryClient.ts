import { QueryClient } from "@tanstack/react-query";
import { ApiError } from "./client";

declare module "@tanstack/react-query" {
  interface Register {
    defaultError: ApiError;
  }
}

/**
 * Retry once, and only for a network failure or a 5xx. A 4xx fails the same way
 * again, and 429/503 mean "busy": a retry adds load and delays the message.
 */
function shouldRetry(failureCount: number, error: ApiError): boolean {
  const retryable = error.status === 0 || (error.status >= 500 && error.status !== 503);
  return retryable && failureCount < 1;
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
