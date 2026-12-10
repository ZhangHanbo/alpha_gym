{
  const recordingsTab = document.querySelector("#recordings-tab");
  const liveTab = document.querySelector("#live-tab");
  const recordingsView = document.querySelector("#recordings-view");
  const liveView = document.querySelector("#live-view");
  const robotSelect = document.querySelector("#simulator-robot");
  const profileSelect = document.querySelector("#simulator-profile");
  const taskSelect = document.querySelector("#simulator-task");
  const taskDetail = document.querySelector("#simulator-task-detail");
  const taskLabel = document.querySelector("#simulator-task-label");
  const taskId = document.querySelector("#simulator-task-id");
  const controlSelect = document.querySelector("#simulator-control-mode");
  const armField = document.querySelector("#arm-field");
  const armSelect = document.querySelector("#simulator-arm");
  const startButton = document.querySelector("#start-simulation");
  const resetButton = document.querySelector("#reset-simulation");
  const stopButton = document.querySelector("#stop-simulation");
  const statusText = document.querySelector("#simulator-status");
  const viewport = document.querySelector("#live-viewport");
  const camera = document.querySelector("#live-frame");
  const placeholder = document.querySelector("#camera-placeholder");
  const cameraMessage = document.querySelector("#camera-message");
  const cameraDetail = document.querySelector("#camera-detail");
  const jointLabel = document.querySelector("#joint-selection");
  const jointKeys = document.querySelectorAll("[data-joint-key]");
  const cartesianKeys = document.querySelectorAll("[data-ee-key]");
  const cartesianNote = document.querySelector("#cartesian-note");
  const fetchKeys = document.querySelectorAll("[data-fetch-key]");
  const gripperKeyRow = document.querySelector("[data-gripper-key]");
  const liveTask = document.querySelector("#live-task");
  const liveTaskId = document.querySelector("#live-task-id");
  const liveTaskInstruction = document.querySelector("#live-task-instruction");
  const liveTaskObjectives = document.querySelector("#live-task-objectives");
  const liveTaskProgress = document.querySelector("#live-task-progress");
  const liveTaskNotice = document.querySelector("#live-task-notice");

  const liveApi = "/api/live";
  const baseKeys = new Set(["w", "s", "a", "d"]);
  const eeKeys = new Set(["arrowup", "arrowdown", "arrowleft", "arrowright", "r", "f"]);
  const heldKeys = new Map();
  const pendingPresses = new Map();
  const motionInterval = 100;
  const chordDelay = 24;
  const stateMessages = {
    starting: "Starting simulation…",
    ready: "Ready for keyboard control.",
    busy: "Applying command…",
    ended: "Episode ended. Reset to continue.",
    error: "The simulation stopped with an error.",
  };
  const panda = { id: "panda", label: "Franka Panda" };
  const legacyRobots = new Map([
    ["tabletop", panda],
    ["uplook", panda],
    ["fetch", { id: "fetch", label: "Fetch" }],
  ]);
  const armLabels = { left: "Left arm", right: "Right arm" };
  let profiles = [];
  let legacyRuntime;
  let benchmarkRuntime;
  let loadingProfiles = false;
  let selectedProfile;
  let tasks = [];
  let arms = [];
  let hasBase = false;
  let hasEndEffector = false;
  let hasJoints = false;
  let hasGripper = false;
  let preferredMode = "ee";
  let lastTaskState = "";
  let session;
  let sessionVersion = 0;
  let statusVersion = 0;
  let frameVersion = 0;
  let pollTimer;
  let motionTimer;
  let nextMotionAt = 0;
  let pendingGripper;
  let starting = false;
  let stopping = false;
  let sending = false;
  let moving = false;
  let selectedJoint = 1;

  async function request(path, { method = "GET", body, keepalive = false } = {}) {
    let response;
    try {
      response = await fetch(path, {
        method,
        keepalive,
        cache: "no-store",
        headers: body ? { "Content-Type": "application/json" } : undefined,
        body: body ? JSON.stringify(body) : undefined,
      });
    } catch {
      throw new Error("Couldn’t reach the RiseGym server. Run python3 -m tools.replay_server from the repository, then reload this page.");
    }
    if (response.status === 204) {
      return;
    }
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(result.error || `The simulation server returned HTTP ${response.status}.`);
      error.status = response.status;
      throw error;
    }
    return result;
  }

  function sessionUrl(id) {
    return `${liveApi}/sessions/${encodeURIComponent(id)}`;
  }

  function showStatus(message, isError = false) {
    if (statusText.textContent !== message) {
      statusText.textContent = message;
    }
    statusText.dataset.error = String(isError);
  }

  function showPlaceholder(title, detail) {
    cameraMessage.textContent = title;
    cameraDetail.textContent = detail;
    placeholder.hidden = false;
  }

  function showStartupFailure(detail) {
    showStatus("");
    showPlaceholder("Couldn’t start the simulation", detail);
  }

  function resetCamera() {
    frameVersion = 0;
    camera.hidden = true;
    camera.removeAttribute("src");
    showLiveTask();
    showPlaceholder("Simulation stopped", "Start an environment to see its camera.");
  }

  function selectJoint(joint) {
    selectedJoint = joint;
    jointLabel.textContent = `Joint ${joint} selected`;
  }

  function updateControls() {
    const occupied = starting || stopping || Boolean(session && session.state !== "error");
    taskDetail.hidden = occupied || !taskSelect.value;
    robotSelect.disabled = occupied || profiles.length === 0;
    profileSelect.disabled = occupied || !selectedProfile;
    taskSelect.disabled = occupied || tasks.length < 2;
    controlSelect.disabled = occupied || !hasEndEffector || !hasJoints;
    armSelect.disabled = starting || stopping || arms.length < 2;
    startButton.disabled = occupied || !selectedProfile || (tasks.length > 0 && !taskSelect.value) ||
      !controlSelect.value || Boolean(runtimeError());
    resetButton.disabled = sending || !["ready", "ended"].includes(session?.state);
    stopButton.disabled = stopping || !(starting || session);
    const canFocus = frameVersion > 0 && session?.state !== "error";
    viewport.tabIndex = canFocus ? 0 : -1;
    jointLabel.hidden = !canFocus;
    const mode = controlSelect.value === "ee" ? "End effector" : `Joint ${selectedJoint} selected`;
    const arm = arms.length ? armLabels[armSelect.value] : "";
    jointLabel.textContent = arm ? `${arm} · ${mode}` : mode;
  }

  function updateKeyMap() {
    hasBase = Boolean(selectedProfile?.base);
    hasEndEffector = Boolean(selectedProfile?.ee);
    hasJoints = Boolean(selectedProfile && selectedProfile.joint !== false);
    hasGripper = Boolean(selectedProfile && selectedProfile.gripper !== false);
    const modes = { ee: hasEndEffector, joint: hasJoints };
    for (const option of controlSelect.options) {
      option.disabled = !modes[option.value];
    }
    controlSelect.value = modes[preferredMode] ? preferredMode : Object.keys(modes).find((mode) => modes[mode]) || "";
    const usingEndEffector = controlSelect.value === "ee";
    for (const row of jointKeys) {
      row.hidden = !hasJoints || usingEndEffector;
    }
    for (const row of cartesianKeys) {
      row.hidden = !usingEndEffector;
    }
    cartesianNote.hidden = !usingEndEffector;
    cartesianNote.textContent = arms.length
      ? "The selected arm moves along the scene axes and holds its orientation."
      : "End-effector movement follows the robot’s base axes and holds its orientation.";
    for (const row of fetchKeys) {
      row.hidden = !hasBase;
    }
    gripperKeyRow.hidden = !hasGripper;
    updateControls();
  }

  function robotFor(profile) {
    return profile.robot || legacyRobots.get(profile.id) || { id: profile.id, label: profile.label };
  }

  function runtimeError() {
    if (!selectedProfile) {
      return "";
    }
    const fallback = legacyRobots.has(selectedProfile.id) ? legacyRuntime : benchmarkRuntime;
    return (selectedProfile.runtime || fallback)?.error || "";
  }

  function showRuntimeStatus() {
    const missingBenchmarkCatalog = !profiles.some((profile) => !legacyRobots.has(profile.id));
    const error = runtimeError() || (missingBenchmarkCatalog && benchmarkRuntime?.error) || "";
    showStatus(error, Boolean(error));
  }

  function updateTaskChoice() {
    const selected = tasks.find((task) => task.id === taskSelect.value);
    taskLabel.textContent = selected?.label !== selected?.id ? (selected?.label || "") : "";
    taskId.textContent = selected?.id || "";
    updateControls();
  }

  function updateProfile() {
    selectedProfile = profiles.find((profile) => profile.id === profileSelect.value);
    tasks = selectedProfile?.tasks || [];
    const groups = new Map();
    const options = [];
    for (const task of tasks) {
      const label = task.label && task.label !== task.id ? `${task.id} · ${task.label}` : task.id;
      const option = new Option(label, task.id);
      if (!task.group) {
        options.push(option);
        continue;
      }
      if (!groups.has(task.group)) {
        const group = document.createElement("optgroup");
        group.label = task.group;
        groups.set(task.group, group);
        options.push(group);
      }
      groups.get(task.group).append(option);
    }
    taskSelect.replaceChildren(...(options.length ? options : [new Option("Free control", "")]));
    arms = selectedProfile?.arms || [];
    armField.hidden = !arms.length;
    armSelect.replaceChildren(...arms.map((arm) => new Option(armLabels[arm] || arm, arm)));
    updateTaskChoice();
    updateKeyMap();
    showRuntimeStatus();
  }

  function updateRobot() {
    const available = profiles.filter((profile) => robotFor(profile).id === robotSelect.value);
    profileSelect.replaceChildren(...available.map((profile) => new Option(profile.label, profile.id)));
    updateProfile();
  }

  async function loadProfiles() {
    if (loadingProfiles || profiles.length > 0) {
      return;
    }
    loadingProfiles = true;
    showStatus("Loading environments…");
    try {
      const result = await request(`${liveApi}/profiles`);
      if (!Array.isArray(result.profiles) || result.profiles.length === 0) {
        throw new Error("No live environments were returned.");
      }
      profiles = result.profiles;
      legacyRuntime = result.runtime;
      benchmarkRuntime = result.benchmarkRuntime;
      const robots = new Map(profiles.map((profile) => {
        const robot = robotFor(profile);
        return [robot.id, robot];
      }));
      robotSelect.replaceChildren(...Array.from(robots.values(), (robot) => new Option(robot.label, robot.id)));
      updateRobot();
    } catch (error) {
      robotSelect.replaceChildren(new Option("Robots unavailable", ""));
      profileSelect.replaceChildren(new Option("Environments unavailable", ""));
      taskSelect.replaceChildren(new Option("Tasks unavailable", ""));
      showStartupFailure(error.status === 404
        ? "Start the RiseGym server with python3 -m tools.replay_server to use live control."
        : error.message);
    } finally {
      loadingProfiles = false;
      updateControls();
    }
  }

  function showLiveTask(task) {
    const hasTask = Boolean(task && (task.taskId || task.instruction || task.objectives?.length || task.success || task.notice));
    const taskState = hasTask ? JSON.stringify(task) : "";
    if (taskState === lastTaskState) {
      return;
    }
    lastTaskState = taskState;
    liveTask.hidden = !hasTask;
    if (!hasTask) {
      return;
    }
    const objectives = Array.isArray(task.objectives) ? task.objectives : [];
    const done = objectives.filter((objective) => objective.done).length;
    liveTaskProgress.textContent = task.success ? "Task complete" : `${done} of ${objectives.length} complete`;
    liveTaskProgress.hidden = !objectives.length && !task.success;
    liveTaskProgress.dataset.success = String(Boolean(task.success));
    const metadata = [task.taskId, Number.isInteger(task.seed) ? `Seed ${task.seed}` : ""].filter(Boolean);
    liveTaskId.textContent = metadata.join(" · ");
    liveTaskId.hidden = !metadata.length;
    liveTaskInstruction.textContent = task.instruction || "";
    liveTaskInstruction.hidden = !task.instruction || (objectives.length === 1 && objectives[0].label === task.instruction);
    liveTaskObjectives.hidden = !objectives.length;
    liveTaskObjectives.replaceChildren(...objectives.map((objective) => {
      const item = document.createElement("li");
      item.dataset.done = String(Boolean(objective.done));
      const mark = document.createElement("span");
      mark.className = "objective-mark";
      mark.setAttribute("aria-hidden", "true");
      mark.textContent = objective.done ? "✓" : "";
      const label = document.createElement("span");
      label.textContent = objective.label;
      const status = document.createElement("span");
      status.className = "visually-hidden";
      status.textContent = objective.done ? "Complete. " : "Pending. ";
      item.append(mark, status, label);
      return item;
    }));
    liveTaskNotice.textContent = task.notice || "";
    liveTaskNotice.hidden = !task.notice;
  }

  function applySession(next) {
    session = next;
    if (next.state === "ended" || next.state === "error") {
      clearMotion();
    }
    const state = next.state === "busy" && moving ? "ready" : next.state;
    const detail = next.error || stateMessages[state];
    if (next.state === "error" && frameVersion === 0) {
      showStartupFailure(detail);
    } else {
      showStatus(detail, next.state === "error");
    }
    if (next.frameVersion > frameVersion) {
      frameVersion = next.frameVersion;
      camera.src = `${sessionUrl(next.id)}/frame.jpg?v=${frameVersion}`;
    }
    showLiveTask(next.task);
    updateControls();
  }

  function scheduleStatus() {
    clearTimeout(pollTimer);
    if (!session || session.state === "error" || sending) {
      return;
    }
    scheduleMotion();
    const interval = session.state === "busy" ? 40 : session.state === "starting" ? 150 : 4000;
    pollTimer = setTimeout(readStatus, interval);
  }

  function clearMotion() {
    heldKeys.clear();
    pendingPresses.clear();
    pendingGripper = undefined;
    clearTimeout(motionTimer);
    motionTimer = undefined;
    nextMotionAt = 0;
  }

  function scheduleMotion() {
    if (motionTimer !== undefined || sending || session?.state !== "ready" ||
        document.activeElement !== viewport ||
        !(heldKeys.size || pendingPresses.size || pendingGripper !== undefined)) {
      return;
    }
    motionTimer = setTimeout(sendMotion, Math.max(chordDelay, nextMotionAt - performance.now()));
  }

  function sendMotion() {
    motionTimer = undefined;
    if (sending || session?.state !== "ready" || document.activeElement !== viewport) {
      return;
    }

    const keys = new Set([...heldKeys.values(), ...pendingPresses.values()]);
    const hadPendingPresses = pendingPresses.size > 0;
    const direction = (positive, negative) => Number(keys.has(positive)) - Number(keys.has(negative));
    const command = { action: "move", forward: direction("w", "s"), turn: direction("a", "d") };
    if (arms.length) {
      command.arm = armSelect.value;
    }
    const vertical = direction("arrowup", "arrowdown");
    if (controlSelect.value === "ee") {
      const ee = [vertical, direction("arrowleft", "arrowright"), direction("r", "f")];
      if (ee.some(Boolean)) {
        command.ee = ee;
      }
    } else if (vertical) {
      command.joint = selectedJoint;
      command.direction = vertical;
    }
    if (pendingGripper !== undefined) {
      command.gripper = pendingGripper;
    }
    pendingPresses.clear();
    pendingGripper = undefined;

    if (command.forward || command.turn || command.ee || command.direction || command.gripper !== undefined) {
      nextMotionAt = performance.now() + motionInterval;
      sendCommand(command);
    } else if (hadPendingPresses) {
      scheduleMotion();
    }
  }

  async function readStatus() {
    const version = ++statusVersion;
    try {
      const next = await request(sessionUrl(session.id));
      if (version === statusVersion) {
        applySession(next);
        scheduleStatus();
      }
    } catch (error) {
      if (version === statusVersion) {
        const wasStarting = frameVersion === 0;
        await stopSimulation();
        if (!session) {
          if (wasStarting) {
            showStartupFailure(error.message);
          } else {
            showStatus(error.message, true);
          }
        }
      }
    }
  }

  async function startSimulation() {
    if (startButton.disabled) {
      return;
    }
    if (session?.state === "error") {
      await stopSimulation();
      if (startButton.disabled || liveView.hidden) {
        return;
      }
    }
    const version = ++sessionVersion;
    starting = true;
    selectJoint(1);
    updateControls();
    showStatus("Starting simulation…");
    showPlaceholder("Starting simulation", "Waiting for the first camera frame.");
    try {
      const body = {
        profile: profileSelect.value,
        taskId: taskSelect.value || undefined,
        controlMode: controlSelect.value,
      };
      const next = await request(`${liveApi}/sessions`, { method: "POST", body });
      if (version !== sessionVersion) {
        await releaseSession(next);
        return;
      }
      applySession(next);
      scheduleStatus();
    } catch (error) {
      if (version === sessionVersion) {
        showStartupFailure(error.message);
      }
    } finally {
      starting = false;
      if (stopping && version !== sessionVersion) {
        stopping = false;
        if (!session) {
          showRuntimeStatus();
        }
      }
      updateControls();
    }
  }

  async function releaseSession(previous) {
    try {
      await request(sessionUrl(previous.id), { method: "DELETE" });
    } catch (error) {
      if (error.status !== 404) {
        session = { ...previous, state: "error" };
        showStatus("Couldn’t stop the simulator. Select Stop to retry.", true);
        showPlaceholder("Stop incomplete", "The session may still be active.");
      }
    }
  }

  async function stopSimulation() {
    clearMotion();
    if (!session && !starting) {
      return;
    }
    const previous = session;
    sessionVersion += 1;
    statusVersion += 1;
    clearTimeout(pollTimer);
    session = undefined;
    sending = false;
    moving = false;
    stopping = true;
    resetCamera();
    showStatus("Stopping simulation…");
    updateControls();
    if (!previous) {
      return;
    }
    await releaseSession(previous);
    if (!session) {
      showRuntimeStatus();
    }
    stopping = false;
    updateControls();
  }

  async function sendCommand(body) {
    if (!session || sending || (session.state !== "ready" && !(body.action === "reset" && session.state === "ended"))) {
      return;
    }
    const version = sessionVersion;
    statusVersion += 1;
    clearTimeout(pollTimer);
    sending = true;
    moving = body.action === "move";
    updateControls();
    try {
      const next = await request(`${sessionUrl(session.id)}/command`, { method: "POST", body });
      if (version === sessionVersion) {
        applySession(next);
      }
    } catch (error) {
      if (version === sessionVersion) {
        clearMotion();
        showStatus(error.message, true);
      }
    } finally {
      if (version === sessionVersion) {
        sending = false;
        updateControls();
        scheduleStatus();
      }
    }
  }

  function showView(live) {
    if (live === !liveView.hidden) {
      return;
    }
    recordingsTab.setAttribute("aria-pressed", String(!live));
    liveTab.setAttribute("aria-pressed", String(live));
    recordingsView.hidden = live;
    liveView.hidden = !live;
    if (live) {
      document.querySelector("#recording-video").pause();
      loadProfiles();
    } else {
      stopSimulation();
    }
  }

  recordingsTab.addEventListener("click", () => showView(false));
  liveTab.addEventListener("click", () => showView(true));
  robotSelect.addEventListener("change", updateRobot);
  profileSelect.addEventListener("change", updateProfile);
  taskSelect.addEventListener("change", updateTaskChoice);
  controlSelect.addEventListener("change", () => {
    preferredMode = controlSelect.value;
    updateKeyMap();
  });
  armSelect.addEventListener("change", () => {
    clearMotion();
    updateControls();
  });
  startButton.addEventListener("click", startSimulation);
  stopButton.addEventListener("click", stopSimulation);
  resetButton.addEventListener("click", () => {
    clearMotion();
    sendCommand({ action: "reset" });
  });

  camera.addEventListener("load", () => {
    if (session && frameVersion > 0) {
      camera.hidden = false;
      placeholder.hidden = true;
    }
  });
  camera.addEventListener("error", () => {
    if (session && frameVersion > 0) {
      camera.hidden = true;
      showPlaceholder("Camera frame unavailable", "Use Reset to request a fresh frame.");
    }
  });

  viewport.addEventListener("click", () => {
    if (viewport.tabIndex === 0) {
      viewport.focus();
    }
  });

  viewport.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      clearMotion();
      liveTab.focus();
      return;
    }
    if (!["ready", "busy"].includes(session?.state) || event.ctrlKey || event.metaKey || event.altKey) {
      return;
    }

    const key = event.key.toLowerCase();
    const usingEndEffector = controlSelect.value === "ee";
    const gripperKey = hasGripper && (key === "[" || key === "]");
    const jointKey = hasJoints && !usingEndEffector && /^[1-7]$/.test(key);
    const movementKey = (hasBase && baseKeys.has(key)) || (usingEndEffector
      ? eeKeys.has(key) : hasJoints && (key === "arrowup" || key === "arrowdown"));
    if (!gripperKey && !jointKey && !movementKey) {
      return;
    }
    event.preventDefault();
    if (event.repeat) {
      return;
    }
    if (jointKey) {
      selectJoint(Number(key));
    } else if (gripperKey) {
      pendingGripper = key === "[";
    } else {
      const keyId = event.code || key;
      heldKeys.set(keyId, key);
      pendingPresses.set(keyId, key);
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
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearMotion();
    }
  });

  window.addEventListener("pagehide", () => {
    clearMotion();
    if (session) {
      fetch(sessionUrl(session.id), { method: "DELETE", keepalive: true }).catch(() => {});
    }
  });
}
