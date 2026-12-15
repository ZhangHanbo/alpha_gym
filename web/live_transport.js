export async function request(path, { method = "GET", body, signal, timeout = 10000, keepalive = false } = {}) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  const timer = setTimeout(abort, timeout);
  signal?.addEventListener("abort", abort, { once: true });
  if (signal?.aborted) {
    abort();
  }
  try {
    const response = await fetch(path, {
      method,
      signal: controller.signal,
      keepalive,
      cache: "no-store",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    if (response.status === 204) {
      return;
    }
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      const error = new Error(result?.error || `The simulation server returned HTTP ${response.status}.`);
      error.status = response.status;
      throw error;
    }
    return await response.json();
  } catch (error) {
    if (error.status) {
      throw error;
    }
    if (error instanceof SyntaxError) {
      throw new Error("The dashboard returned an invalid response.");
    }
    throw new Error(controller.signal.aborted
      ? "The dashboard request timed out."
      : "Couldn’t reach the Alpha Gym dashboard server.");
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}

export class StatusPoller {
  #timer;
  #controller;
  #onStatus;
  #onError;

  constructor(onStatus, onError) {
    this.#onStatus = onStatus;
    this.#onError = onError;
  }

  cancel() {
    clearTimeout(this.#timer);
    this.#controller?.abort();
    this.#controller = undefined;
  }

  schedule(path, interval) {
    this.cancel();
    this.#timer = setTimeout(async () => {
      const controller = new AbortController();
      this.#controller = controller;
      let next;
      try {
        next = await request(path, { signal: controller.signal, timeout: 4000 });
      } catch (error) {
        if (!controller.signal.aborted) {
          this.#onError(error);
        }
        return;
      }
      if (!controller.signal.aborted) {
        this.#onStatus(next);
      }
    }, interval);
  }
}
