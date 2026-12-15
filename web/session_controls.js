// The same command rules drive button availability and the actual dispatcher.
const cameraActions = new Set(["camera", "camera_view", "camera_retry"]);
const duringAgent = new Set(["reset", "agent_instruction", "agent_pause", "agent_takeover"]);

export function controlState(session, view, connected) {
  const ready = connected && session?.state === "ready";
  const ended = connected && session?.state === "ended";
  const agentControls = session?.agent?.owner === "agent";
  const agentMoving = connected && agentControls && session?.state === "busy";
  const recording = session?.recording?.state === "recording";
  const manualControl = view === "live" || (view === "record" && recording);
  const reconnect = session?.recovery === "reconnect";
  const canSend = (action) => {
    if (!session || !connected || reconnect) return false;
    if ((action === "move" || action === "native") && (!manualControl || agentControls)) return false;
    if (ready) return true;
    if (ended) return action === "reset" || cameraActions.has(action);
    return session.state === "busy" &&
      (cameraActions.has(action) || action === "record_save" || (agentControls && duringAgent.has(action)));
  };
  return { ready, ended, agentControls, agentMoving, recording, manualControl, reconnect, canSend };
}

export function bindCommand(body, session) {
  if (session.controlToken === undefined) return body;
  const command = { ...body, controlToken: session.controlToken };
  if (body.action === "move" || body.action === "native") command.expectedStep = session.step;
  return command;
}

export function readableConnectionError(message) {
  if (!message) return "";
  if (/lease|occupied|in use/i.test(message)) return "Another session holds this worker. Close it and recheck.";
  if (/mismatch|does not match/i.test(message)) return "The running worker has a different case. Check the task and instance.";
  if (/UNAVAILABLE|DEADLINE_EXCEEDED|timed out|connection refused/i.test(message)) {
    return "Cannot reach the simulator. Check the worker and SSH tunnel, then recheck.";
  }
  return message;
}

function buildField(spec, index) {
  const field = document.createElement("label");
  const name = spec.components?.[index] || `Value ${index + 1}`;
  const unit = spec.units?.[index];
  field.textContent = unit && unit !== "1" ? `${name} (${unit})` : name;
  const input = document.createElement("input");
  input.type = "number";
  input.step = "any";
  input.required = true;
  input.autocomplete = "off";
  field.append(input);
  const low = spec.low?.[index];
  const high = spec.high?.[index];
  if (Number.isFinite(low) || Number.isFinite(high)) {
    const range = document.createElement("small");
    range.textContent = `${Number.isFinite(low) ? low : "−∞"} to ${Number.isFinite(high) ? high : "∞"}`;
    // Native validators retain authority, including coupled limits and tolerances.
    range.id = `native-range-${index}`;
    range.setAttribute("aria-hidden", "true");
    input.setAttribute("aria-describedby", range.id);
    field.append(range);
  }
  return { field, input };
}

export function nativeEditor(submit) {
  const panel = document.querySelector("#native-panel");
  const form = document.querySelector("#native-action-form");
  const contract = document.querySelector("#native-action-contract");
  const fields = document.querySelector("#native-action-fields");
  const apply = document.querySelector("#native-apply");
  const hold = document.querySelector("#native-hold");
  const source = document.querySelector("#native-source");
  let inputs = [];
  let signature = "";
  let step = 0;
  let values;
  const edited = new Map();

  function updateSource() {
    const firstEdit = Math.min(...edited.values());
    source.dataset.stale = String(firstEdit < step);
    const notes = [];
    if (values) notes.push(`Hold at step ${step}`);
    if (edited.size) {
      notes.push(`${edited.size} edited at step ${firstEdit}`);
      if (firstEdit < step) notes.push("State changed. Review edits or fill the latest hold.");
    }
    source.textContent = notes.join(" · ");
    source.hidden = !notes.length;
  }

  function followHold() {
    if (values) {
      inputs.forEach((input, index) => {
        if (!edited.has(input)) input.value = values[index];
      });
    }
    updateSource();
  }

  function clear() {
    edited.clear();
    for (const input of inputs) input.value = "";
    values = undefined;
    updateSource();
  }

  function update(session, enabled, keyboardAvailable) {
    const spec = enabled ? session?.actionSpec : null;
    const count = spec?.shape?.length === 1 ? spec.shape[0] : 0;
    const key = count ? JSON.stringify([session.id, spec]) : "";
    panel.hidden = count === 0;
    if (key !== signature) {
      signature = key;
      clear();
      const entries = Array.from({ length: count }, (_, index) => buildField(spec, index));
      fields.replaceChildren(...entries.map(({ field }) => field));
      inputs = entries.map(({ input }) => input);
      contract.textContent = count ? [spec.contract, spec.frame, `${count} values`].filter(Boolean).join(" · ") : "";
      panel.open = count > 0 && !keyboardAvailable;
    }
    if (count && session.state === "ready") {
      step = session.step ?? session.episode?.controlStep ?? 0;
      values = session.holdAction?.length === count ? session.holdAction : undefined;
      followHold();
    }
  }

  fields.addEventListener("input", ({ target }) => {
    edited.set(target, step);
    updateSource();
  });
  hold.addEventListener("click", () => {
    edited.clear();
    followHold();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (apply.disabled) return;
    const action = inputs.map((input) => input.valueAsNumber);
    if (action.length && action.every(Number.isFinite)) submit(action);
  });
  return {
    update, clear,
    allow(enabled) {
      apply.disabled = !enabled || !inputs.length;
      hold.disabled = !enabled;
      hold.hidden = !values;
    },
  };
}

export function trackingFeedback(tracking) {
  if (!tracking) return [];
  const info = [];
  const waypoint = tracking.firstMissedWaypoint;
  if (waypoint) info.push(`Missed waypoint ${waypoint}`);
  else if (tracking.withinTolerance !== undefined) {
    info.push(tracking.withinTolerance ? "Within tolerance" : "Outside tolerance");
  }
  if (Number.isInteger(tracking.executedTicks)) {
    info.push(`${tracking.executedTicks} / ${tracking.plannedTicks} ticks`);
  }
  const errors = tracking.waypoints?.find((point) => point.waypoint === waypoint)?.endpointError ?? tracking.endpointError;
  for (const [name, value] of Object.entries(errors || {})) {
    if (Number.isFinite(value)) {
      const label = {basePositionM: "Base", baseYawRad: "Yaw", jointPositionRad: "Joint"}[name] || name;
      info.push(`${label} error ${Number(value.toPrecision(3))} ${name.endsWith("Rad") ? "rad" : "m"}`);
    } else if (Number.isFinite(value?.positionM)) {
      const residuals = [`${name} error ${(value.positionM * 1000).toFixed(1)} mm`];
      if (Number.isFinite(value.rotationRad)) residuals.push(`rotation ${value.rotationRad.toFixed(3)} rad`);
      if (Number.isFinite(value.gripperWidthM)) residuals.push(`grip ${(value.gripperWidthM * 1000).toFixed(1)} mm`);
      info.push(residuals.join(", "));
    }
  }
  return info;
}

export function showDiagnostics(session, profile, frameStep) {
  const panel = document.querySelector("#session-diagnostics");
  panel.hidden = !session || (!profile?.remote && !session.diagnostics);
  if (panel.hidden) return;
  const worker = profile?.runtime?.workerCase;
  const latency = (ms) => Number.isFinite(ms) ? `${Math.round(ms)} ms` : "Waiting for sample";
  const samples = {
    "Selected task": session.taskId,
    "Worker case": worker && [worker.taskId || worker.scene, worker.split, worker.instance].filter((s) => s != null).join(" · "),
    "Connection": profile?.remote ? session.state : null,
    "Worker": profile?.remote && typeof session.remoteReusable === "boolean" ? (session.remoteReusable ? "Reusable" : "Dedicated") : null,
    "Lease": session.remoteLeaseSeconds && `${session.remoteLeaseSeconds} s`,
    "Confirmed step": session.step ?? session.episode?.controlStep,
    "Camera step": frameStep,
    "Command to state": latency(session.diagnostics?.stateMs),
    "Command to frame": latency(session.diagnostics?.frameMs),
  };
  const rows = [];
  for (const [name, value] of Object.entries(samples)) {
    if (value == null || value === "") continue;
    const label = document.createElement("dt");
    const detail = document.createElement("dd");
    label.textContent = name;
    detail.textContent = value;
    rows.push(label, detail);
  }
  panel.querySelector("dl").replaceChildren(...rows);
}

export function keyboardControl({ viewport, escape, send, selectJoint, bindings, listening, enabled }) {
  const baseKeys = new Set(["w", "s", "a", "d"]);
  const strafeKeys = new Set(["q", "e"]);
  const eeKeys = new Set(["arrowup", "arrowdown", "arrowleft", "arrowright", "r", "f"]);
  const heldKeys = new Map();
  const motionInterval = 100;
  const chordDelay = 24;
  let motionTimer;
  let nextMotionAt = 0;
  function clearMotion() {
    heldKeys.clear();
    clearTimeout(motionTimer);
    motionTimer = undefined;
    nextMotionAt = 0;
  }

  function canMove() {
    return !document.hidden && document.activeElement === viewport && enabled();
  }

  function scheduleMotion() {
    if (motionTimer !== undefined || !canMove() || !heldKeys.size) {
      return;
    }
    motionTimer = setTimeout(sendMotion, Math.max(chordDelay, nextMotionAt - performance.now()));
  }

  function sendMotion() {
    motionTimer = undefined;
    if (!canMove()) {
      return;
    }

    const { shared, hasStrafe, hasJoints, usingEndEffector, arm, joint } = bindings();
    const keys = new Set(heldKeys.values());
    const direction = (positive, negative) => Number(keys.has(positive)) - Number(keys.has(negative));
    const command = { action: "move", forward: direction("w", "s"), turn: direction("a", "d") };
    if (hasStrafe) {
      command.strafe = direction("q", "e");
    }
    if (arm) {
      command.arm = arm;
    }
    const vertical = direction("arrowup", "arrowdown");
    if (usingEndEffector) {
      const ee = [vertical, direction("arrowleft", "arrowright"), direction("r", "f")];
      if (ee.some(Boolean)) {
        command.ee = ee;
      }
    } else if (vertical && hasJoints) {
      command.joint = joint;
      command.direction = vertical;
    }
    if (keys.has("[") !== keys.has("]")) {
      command.gripper = keys.has("[");
    }

    if (command.forward || command.turn || command.strafe || command.ee || command.joint || command.gripper !== undefined) {
      nextMotionAt = performance.now() + motionInterval;
      send(command);
      if (!shared) {
        for (const [code, key] of heldKeys) {
          if (key === "[" || key === "]") heldKeys.delete(code);
        }
      }
    }
  }

  viewport.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      clearMotion();
      escape();
      return;
    }
    if (!listening() || event.ctrlKey || event.metaKey || event.altKey) return;
    const { shared, hasBase, hasStrafe, hasJoints, hasGripper, usingEndEffector, joint, jointCount } = bindings();
    const key = event.key.toLowerCase();
    const gripperKey = hasGripper && (key === "[" || key === "]");
    const digit = /^[1-7]$/.test(key) ? Number(key) : 0;
    const jointKey = hasJoints && !usingEndEffector && digit > 0 && (!shared || digit <= jointCount);
    const movementKey = (hasBase && baseKeys.has(key)) || (hasStrafe && strafeKeys.has(key)) || (usingEndEffector
      ? eeKeys.has(key) : hasJoints && (!shared || joint) && (key === "arrowup" || key === "arrowdown"));
    if (!gripperKey && !jointKey && !movementKey) {
      return;
    }
    event.preventDefault();
    if (event.repeat) {
      return;
    }
    if (jointKey) {
      selectJoint(digit);
    } else {
      heldKeys.set(event.code || key, key);
    }
    scheduleMotion();
  });

  window.addEventListener("keyup", (event) => {
    if (heldKeys.delete(event.code || event.key.toLowerCase())) {
      scheduleMotion();
    }
  });
  viewport.addEventListener("blur", clearMotion);
  window.addEventListener("blur", clearMotion);
  return { clearMotion, scheduleMotion };
}
