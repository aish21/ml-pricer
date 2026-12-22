const BASE_URL: string = import.meta.env.VITE_API_URL ?? "";

const BUSY = "The pricing service is busy; try again in a moment.";
const UNREACHABLE = "The pricing service could not be reached.";
const FAILED = "The pricing request failed.";

/** `status` is the HTTP status, or 0 when no response arrived. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function messageFor(response: Response): Promise<string> {
  if (response.status === 429 || response.status === 503) return BUSY;
  if (response.status !== 422) return FAILED;
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null) {
      const { message, detail } = body as { message?: unknown; detail?: unknown };
      if (typeof message === "string" && message) return message;
      if (Array.isArray(detail)) {
        const msg = (detail[0] as { msg?: unknown } | undefined)?.msg;
        if (typeof msg === "string" && msg) return msg;
      }
    }
  } catch {
    // An unreadable body falls through to the generic message.
  }
  return FAILED;
}

export async function apiPost<T>(path: string, body: unknown, signal: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new ApiError(0, UNREACHABLE);
  }
  if (!response.ok) throw new ApiError(response.status, await messageFor(response));
  try {
    return (await response.json()) as T;
  } catch {
    // A 200 that is not JSON (e.g. an SPA fallback page) is a misconfigured API URL.
    throw new ApiError(response.status, FAILED);
  }
}
