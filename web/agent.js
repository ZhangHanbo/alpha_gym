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

export function agentControls({ catalog, client, recording, permissions, clearMotion, refresh }) {
  const recordingPanel = document.querySelector("#live-recording");
  const agentForm = document.querySelector("#agent-instruction-form");
  const agentInstruction = document.querySelector("#agent-instruction");
  const agentSend = document.querySelector("#agent-send");
  const agentPause = document.querySelector("#agent-pause");
  const agentTakeover = document.querySelector("#agent-takeover");
  const agentResume = document.querySelector("#agent-resume");
  const agentStatus = document.querySelector("#agent-status");
  const currentInstruction = document.querySelector("#current-instruction");
  const reuseInstruction = document.querySelector("#reuse-instruction");
  const agentResult = document.querySelector("#agent-result");
  const armLabels = { left: "Left arm", right: "Right arm" };
  const agentMessages = {
    idle: "Manual control",
    running: "Generating trajectory",
    pausing: "Stopping after the current step",
    paused: "Agent paused",
    complete: "Agent run ended",
    error: "Agent error",
  };
  function measuredResult(result) {
    const feedback = [];
    const observation = result?.observation;
    const proprio = observation?.proprioception;
    const meters = (value) => Number(value.toFixed(3));
    const base = proprio?.base_pose_wxyz && proprio.qpos?.slice(0, 3);
    if (base?.length === 3 && base.every(Number.isFinite)) {
      const [x, y, yaw] = base;
      feedback.push(`Base x ${meters(x)} m, y ${meters(y)} m, yaw ${Math.round(yaw * 180 / Math.PI)}°`);
    }
    for (const name of ["left", "right"]) {
      const state = observation?.robotStates?.[name] || proprio?.[name];
      const xyz = state?.ee_pose_wxyz?.slice(0, 3);
      if (xyz?.length === 3 && xyz.every(Number.isFinite)) {
        const width = Number.isFinite(state.gripper_width_m) ? `, grip ${meters(state.gripper_width_m)} m` : "";
        feedback.push(`${armLabels[name]} xyz ${xyz.map(meters).join(", ")} m${width}`);
      }
    }
    return feedback;
  }

  function render(state) {
    const session = client.current;
    const agent = session?.agent;
    const autolife = ["autolife", "playground.autolife"].includes(catalog.profile?.id);
    const hasSkills = Array.isArray(session?.agentSkills)
      ? session.agentSkills.length > 0
      : Boolean(catalog.supportsAgent());
    recordingPanel.hidden = !hasSkills;
    if (!hasSkills) return;
    agentForm.hidden = false;
    agentSend.hidden = state.ended || session?.state === "error";
    agentInstruction.disabled = Boolean(agent?.state === "pausing" || recording.pending);
    const canRun = state.recording ? state.canSend("agent_instruction") : state.canBegin;
    agentSend.disabled = !agent?.available || !canRun || agentInstruction.disabled || !agentInstruction.value.trim();
    agentSend.textContent = state.agentControls ? "Send correction" :
      !state.recording && state.needsReset ? "Reset & run" : "Run instruction";
    agentPause.hidden = !state.recording || !["running", "pausing"].includes(agent?.state);
    agentPause.disabled = agent?.state !== "running" || !state.canSend("agent_pause");
    agentTakeover.hidden = !state.recording || !state.agentControls;
    agentTakeover.disabled = !state.canSend("agent_takeover");
    agentResume.hidden = !state.recording || agent?.state !== "paused" || agent?.canResume === false;
    agentResume.disabled = agentResume.hidden || !state.canSend("agent_resume") || !agent?.instruction;
    currentInstruction.hidden = !agent?.instruction || !state.recording;
    if (currentInstruction.textContent !== (agent?.instruction || "")) {
      currentInstruction.textContent = agent?.instruction || "";
    }
    reuseInstruction.hidden = agentForm.hidden || currentInstruction.hidden || Boolean(agentInstruction.value) ||
      agent?.owner === "agent";
    agentInstruction.placeholder = autolife
        ? "Move forward 5 cm, then turn left 10 degrees."
        : catalog.task?.id === "block_transfer"
          ? "Pick up the configured block and place it in the opposite target area."
          : "Raise the left gripper 3 cm, then open it.";
    let agentState = agentMessages[agent?.state];
    const operation = agent?.operation;
    if (agent?.state === "running") {
      if (operation && operation !== "observe") {
        agentState = "Executing trajectory";
      } else if (agent.result?.status) {
        agentState = "Reviewing trajectory result";
      }
    }
    if (agent?.state === "complete" && typeof agent.completed === "boolean") {
      agentState = agent.completed ? "Instruction complete" : "Instruction incomplete";
    }
    const agentDetails = state.recording
      ? [agentState, ["observe", "run_trajectory"].includes(operation) ? "" : operation?.replaceAll("_", " "),
        agent?.error || agent?.message]
      : [agent?.error];
    const status = agentDetails.filter(Boolean).join(" · ");
    agentStatus.hidden = !status;
    agentStatus.dataset.error = String(Boolean(agent?.error || agent?.state === "error"));
    if (agentStatus.textContent !== status) {
      agentStatus.textContent = status;
    }
    const result = state.recording ? agent?.result : null;
    const feedback = [result?.summary || result?.message, ...trackingFeedback(result?.tracking), ...measuredResult(result)];
    agentResult.dataset.stale = String(result?.tracking?.withinTolerance === false);
    const summary = feedback.filter((entry) => entry && entry !== agent?.message).join(" · ");
    agentResult.hidden = !summary;
    if (agentResult.textContent !== summary) {
      agentResult.textContent = summary;
    }
  }

  function acknowledge(session) {
    if (session?.recording?.state === "recording" &&
        session.agent?.instruction === agentInstruction.value.trim()) {
      agentInstruction.value = "";
    }
  }

  reuseInstruction.addEventListener("click", () => {
    agentInstruction.value = client.current?.agent?.instruction || "";
    agentInstruction.focus();
    refresh();
  });
  agentInstruction.addEventListener("input", refresh);
  agentForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const instruction = agentInstruction.value.trim();
    if (!instruction || agentSend.disabled) return;
    clearMotion();
    if (permissions().recording) client.send({ action: "agent_instruction", instruction });
    else recording.begin(instruction);
  });
  for (const [button, action] of [[agentPause, "agent_pause"], [agentTakeover, "agent_takeover"], [agentResume, "agent_resume"]]) {
    button.addEventListener("click", () => {
      clearMotion();
      client.send({ action });
    });
  }
  return { render, acknowledge };
}
