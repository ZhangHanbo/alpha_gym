import { request, StatusPoller } from "./live_transport.js";

const api = "/api/live";
const cameras = new Set(["camera", "camera_view", "camera_retry"]);
const handoffs = new Set(["agent_instruction", "agent_pause", "agent_takeover"]);
export const sessionUrl = (id) => `${api}/sessions/${encodeURIComponent(id)}`;

export function readableConnectionError(message) {
  if (!message) return "";
  if (/lease|occupied|in use/i.test(message)) return "Another session holds this worker. Close it and recheck.";
  if (/mismatch|does not match/i.test(message)) return "The running worker has a different case. Check the task and instance.";
  if (/UNAVAILABLE|DEADLINE_EXCEEDED|timed out|connection refused/i.test(message)) {
    return "Cannot reach the simulator. Check the worker and SSH tunnel, then recheck.";
  }
  return message;
}

// Compute permissions once for both the component tree and the command boundary.
export function controlState(client, frame, active, pending) {
  const { current: session, sending, connected } = client;
  const ready = connected && session?.state === "ready";
  const busy = connected && session?.state === "busy";
  const ended = connected && session?.state === "ended";
  const agentControls = session?.agent?.owner === "agent";
  const recording = session?.state !== "error" && session?.recording?.state === "recording";
  const reconnect = session?.recovery === "reconnect";
  const interactive = active && !pending && !reconnect && connected;
  const manual = interactive && frame.visible && (ready || busy) && !agentControls && !session?.preview;
  const needsReset = session?.recordingNeedsReset ?? (session?.step > 0);
  const canBegin = interactive && ready && !sending && !recording && !agentControls &&
    session.recordingAvailable && frame.current && (needsReset || session.recordingReady);
  function canSend(action) {
    if (!session || !connected || reconnect || sending) return false;
    if (action === "agent_pause") return agentControls && (ready || busy);
    if (!interactive) return false;
    if (action === "reset") return ready || ended || (busy && agentControls);
    if (action === "move" || action === "native") return manual && ready;
    if (cameras.has(action)) return ready || busy || ended;
    if (action === "record_save") return recording && (ready || busy);
    if (action === "record_begin") return canBegin;
    if (action === "evaluate") return ready && !agentControls && !recording && session.canEvaluate;
    if (handoffs.has(action) || action === "agent_resume") {
      return recording && (ready || (busy && agentControls));
    }
    return false;
  }
  return { ready, ended, busy, manual, agentControls, recording, reconnect, needsReset, canBegin, canSend };
}

function bindCommand(body, session) {
  const command = { ...body, controlToken: session.controlToken };
  if (["move", "native", "record_begin"].includes(body.action)) {
    command.expectedStep = session.step;
    command.episodeId = session.episodeId;
  }
  return command;
}

// One client, one current worker. A late launch or HTTP response cannot replace a newer session.
export function createSession({ beforeRestore, onChange, onError, onDisconnect, permissions, awaitingFrame }) {
  let current;
  let revision = 0;
  let failures = 0;
  let restoring = true;
  let starting = false;
  let stopping = false;
  let releasing = false;
  let sending = false;
  let pauseWhenHidden = false;
  const poll = new StatusPoller(receive, disconnected);

  function publish(next) {
    const previous = current;
    current = next;
    onChange(previous, next);
  }

  function schedule() {
    if (!current || current.state === "error" || sending || stopping) return;
    const watching = awaitingFrame() || current.state === "starting" || current.agent?.owner === "agent";
    const interval = failures ? Math.min(3000, 250 * (2 ** Math.min(failures - 1, 4)))
      : current.state === "busy" ? 40 : watching ? 150 : current.recording ? 1500 : 3500;
    poll.schedule(sessionUrl(current.id), interval);
  }

  function receive(next) {
    if (!next?.id || next.id !== current?.id) {
      disconnected(new Error("The dashboard returned an invalid session status."));
      return;
    }
    failures = 0;
    publish(next);
    pauseHiddenAgent();
    schedule();
  }

  function disconnected(error) {
    onDisconnect();
    if (error.status === 404 || error.status === 410) {
      failures = 0;
      pauseWhenHidden = false;
      publish(undefined);
      onError("The previous session has ended. Load the task again.");
      return;
    }
    failures += 1;
    onChange(current, current);
    onError("Connection interrupted. Reconnecting to the same session…");
    schedule();
  }

  async function readCurrent() {
    const path = `${api}/session`;
    let next = await request(path, { timeout: 4000 });
    while (next?.releasing) {
      releasing = true;
      onChange(current, current);
      await new Promise((resolve) => setTimeout(resolve, 450));
      next = await request(path, { timeout: 4000 });
    }
    releasing = false;
    return next;
  }

  async function restore() {
    restoring = true;
    const version = revision;
    try {
      const next = await readCurrent();
      if (!next?.id || version !== revision) return;
      await beforeRestore(next);
      if (version !== revision) return;
      failures = 0;
      publish(next);
      schedule();
    } catch (error) {
      if (error.status !== 404) onError(error.message);
    } finally {
      releasing = restoring = false;
      onChange(current, current);
    }
  }

  async function release(previous) {
    try {
      await request(sessionUrl(previous.id), { method: "DELETE" });
    } catch (error) {
      if (error.status !== 404) {
        publish({ ...previous, state: "error", error: "Couldn’t stop the simulator. Select Stop to retry." });
        return false;
      }
    }
    return true;
  }

  async function start(body) {
    if (current || starting || restoring || stopping) return;
    const version = ++revision;
    starting = true;
    onChange();
    try {
      const next = await request(`${api}/sessions`, { method: "POST", body });
      if (version !== revision) {
        await release(next);
        return;
      }
      publish(next);
      schedule();
    } catch (error) {
      if (version === revision) {
        if (error.status === 409 || !error.status) await restore();
        if (!current) onError(error.message, "launch");
      }
    } finally {
      starting = false;
      if (version !== revision) stopping = false;
      onChange(current, current);
    }
  }

  async function stop(remote) {
    if (stopping || (!current && !starting)) return false;
    const previous = current;
    revision++;
    poll.cancel();
    stopping = true;
    sending = pauseWhenHidden = false;
    failures = 0;
    publish(undefined);
    if (!previous) return false; // start() releases the process once its ID is known.
    try {
      if (!await release(previous)) return false;
      if (remote) {
        const next = await readCurrent();
        if (next?.id) {
          await restore();
          return false;
        }
      }
      return true;
    } catch (error) {
      onError(`Couldn’t confirm worker release. ${error.message}`);
      return false;
    } finally {
      releasing = stopping = false;
      onChange(current, current);
      schedule();
    }
  }

  async function send(body, keepalive = false) {
    if (!permissions().canSend(body.action)) return;
    const version = revision;
    const path = sessionUrl(current.id);
    const command = bindCommand(body, current);
    poll.cancel();
    sending = true;
    onChange(current, current);
    try {
      const next = await request(`${path}/command`, { method: "POST", body: command, keepalive });
      if (version !== revision) return;
      publish(next);
      return next;
    } catch (error) {
      if (version !== revision) return;
      if (!error.status || [404, 410].includes(error.status) || error.status >= 500) {
        disconnected(error);
        return;
      }
      onDisconnect();
      if (error.status === 409) {
        // Refresh the binding, never retry a refused movement.
        try {
          const next = await request(path);
          if (version !== revision) return;
          publish(next);
        } catch (failure) {
          if (version === revision) disconnected(failure);
          return;
        }
      }
      onError(error.message, body.action);
    } finally {
      if (version === revision) {
        sending = false;
        onChange(current, current);
        pauseHiddenAgent();
        schedule();
      }
    }
  }

  function pauseHiddenAgent() {
    if (!pauseWhenHidden || !current || sending || failures) return;
    if (current.agent?.state === "running" && permissions().canSend("agent_pause")) {
      pauseWhenHidden = false;
      send({ action: "agent_pause" }, true);
    } else if (!["starting", "busy"].includes(current.state)) {
      pauseWhenHidden = false;
    }
  }

  return {
    restore, start, stop, send,
    hide() {
      pauseWhenHidden = Boolean(current || sending || starting);
      pauseHiddenAgent();
    },
    get current() { return current; },
    get sending() { return sending; },
    get starting() { return starting; },
    get stopping() { return stopping; },
    get releasing() { return releasing; },
    get connected() { return !failures && !stopping && !releasing; },
    get occupied() { return Boolean(current || restoring || starting || stopping || releasing); },
  };
}
