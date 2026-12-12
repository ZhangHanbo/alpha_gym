{
  const recordingsTab = document.querySelector("#recordings-tab");
  const liveTab = document.querySelector("#live-tab");
  const recordingsView = document.querySelector("#recordings-view");
  const liveView = document.querySelector("#live-view");
  const robotSelect = document.querySelector("#simulator-robot");
  const profileSelect = document.querySelector("#simulator-profile");
  const taskSearchField = document.querySelector("#task-search-field");
  const taskSearch = document.querySelector("#task-search");
  const taskSelect = document.querySelector("#simulator-task");
  const taskDetail = document.querySelector("#simulator-task-detail");
  const taskLabel = document.querySelector("#simulator-task-label");
  const taskId = document.querySelector("#simulator-task-id");
  const launchFields = document.querySelector("#simulator-launch-fields");
  const legacyModeField = document.querySelector("#legacy-mode-field");
  const controlSelect = document.querySelector("#simulator-control-mode");
  const armField = document.querySelector("#arm-field");
  const armSelect = document.querySelector("#simulator-arm");
  const jointField = document.querySelector("#joint-field");
  const jointSelect = document.querySelector("#simulator-joint");
  const startButton = document.querySelector("#start-simulation");
  const resetButton = document.querySelector("#reset-simulation");
  const stopButton = document.querySelector("#stop-simulation");
  const evaluateButton = document.querySelector("#evaluate-simulation");
  const statusText = document.querySelector("#simulator-status");
  const remoteNote = document.querySelector("#simulator-remote-note");
  const viewport = document.querySelector("#live-viewport");
  const cameraField = document.querySelector("#camera-field");
  const cameraSelect = document.querySelector("#simulator-camera");
  const camera = document.querySelector("#live-frame");
  const placeholder = document.querySelector("#camera-placeholder");
  const cameraMessage = document.querySelector("#camera-message");
  const cameraDetail = document.querySelector("#camera-detail");
  const jointLabel = document.querySelector("#joint-selection");
  const keyboardPanel = document.querySelector("#keyboard-panel");
  const jointKeyHelp = document.querySelector("#joint-key-help");
  const jointKeys = document.querySelectorAll("[data-joint-key]");
  const cartesianKeys = document.querySelectorAll("[data-ee-key]");
  const cartesianNote = document.querySelector("#cartesian-note");
  const fetchKeys = document.querySelectorAll("[data-fetch-key]");
  const strafeKey = document.querySelector("[data-strafe-key]");
  const gripperKeyRow = document.querySelector("[data-gripper-key]");
  const liveTask = document.querySelector("#live-task");
  const liveTaskId = document.querySelector("#live-task-id");
  const liveTaskInstruction = document.querySelector("#live-task-instruction");
  const liveTaskObjectives = document.querySelector("#live-task-objectives");
  const liveTaskProgress = document.querySelector("#live-task-progress");
  const liveTaskNotice = document.querySelector("#live-task-notice");
  const episodePanel = document.querySelector("#live-episode");
  const episodeResult = document.querySelector("#live-episode-result");
  const nativePanel = document.querySelector("#native-panel");
  const nativeForm = document.querySelector("#native-action-form");
  const nativeContract = document.querySelector("#native-action-contract");
  const nativeFields = document.querySelector("#native-action-fields");
  const nativeApply = document.querySelector("#native-apply");
  const nativeHold = document.querySelector("#native-hold");

  const liveApi = "/api/live";
  const baseKeys = new Set(["w", "s", "a", "d"]);
  const strafeKeys = new Set(["q", "e"]);
  const eeKeys = new Set(["arrowup", "arrowdown", "arrowleft", "arrowright", "r", "f"]);
  const heldKeys = new Map();
  const pendingPresses = new Map();
  const motionInterval = 100;
  const chordDelay = 24;
  const stateMessages = {
    starting: "Starting simulation…",
    ready: "Ready.",
    busy: "Applying command…",
    ended: "Episode ended. Reset to continue.",
    error: "The simulation stopped with an error.",
  };
  const maniskillProfiles = new Set(["tabletop", "uplook", "fetch"]);
  const armLabels = { left: "Left arm", right: "Right arm" };
  const categoryLabels = { playground: "Playgrounds", benchmark: "Benchmarks" };
  let profiles = [];
  let maniskillRuntime;
  let benchmarkRuntime;
  let loadingProfiles = false;
  let selectedProfile;
  let tasks = [];
  let selectedTask;
  let launchInputs = [];
  let arms = [];
  let joints = [];
  let jointChoices = [];
  let hasBase = false;
  let hasStrafe = false;
  let hasEndEffector = false;
  let hasJoints = false;
  let hasGripper = false;
  let preferredMode = "ee";
  let lastTaskState = "";
  let lastNativeSpec = "";
  let nativeInputs = [];
  let nativeDefaultsPending = false;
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
      throw new Error("Couldn’t reach the Alpha Gym server. Run python3 -m tools.replay_server from the repository, then reload this page.");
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
    if (cameraMessage.textContent !== title) {
      cameraMessage.textContent = title;
    }
    if (cameraDetail.textContent !== detail) {
      cameraDetail.textContent = detail;
    }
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
    showSessionTools();
    showPlaceholder("Simulation stopped", "Start an environment to see its camera.");
  }

  function controlMode() {
    return selectedProfile?.shared ? session?.controls?.mode : controlSelect.value;
  }

  function keyboardAvailable() {
    return hasBase || hasStrafe || hasEndEffector || hasJoints || hasGripper;
  }

  function selectHasValue(select, value) {
    return Array.from(select.options).some((option) => option.value === value);
  }

  function groupedOptions(items) {
    const groups = new Map();
    const options = [];
    for (const item of items) {
      const option = new Option(item.label || item.id, item.id);
      if (!item.group) {
        options.push(option);
        continue;
      }
      if (!groups.has(item.group)) {
        const group = document.createElement("optgroup");
        group.label = item.group;
        groups.set(item.group, group);
        options.push(group);
      }
      groups.get(item.group).append(option);
    }
    return options;
  }

  function updateJointChoices() {
    const available = joints.filter((joint) => !joint.arm || joint.arm === armSelect.value);
    if (available.length !== jointChoices.length || available.some((joint, index) => joint.id !== jointChoices[index].id)) {
      const previous = jointSelect.value;
      jointChoices = available;
      jointSelect.replaceChildren(...groupedOptions(jointChoices));
      if (selectHasValue(jointSelect, previous)) {
        jointSelect.value = previous;
      }
    }
  }

  function updateRemoteNote() {
    remoteNote.hidden = !selectedProfile?.remote;
    if (remoteNote.hidden) {
      return;
    }
    let detail = "Stop closes the remote episode.";
    if (session?.remoteReusable === true) {
      detail = "Stop ends this episode. Select Start to reuse the same simulator worker.";
    } else if (session && !["starting", "error"].includes(session.state)) {
      detail = "Stop closes this episode and its dedicated simulator service. Start a new worker to connect again.";
    }
    if (remoteNote.textContent !== detail) {
      remoteNote.textContent = detail;
    }
  }

  function updateControls() {
    const occupied = starting || stopping || Boolean(session && session.state !== "error");
    const ready = session?.state === "ready";
    const ended = session?.state === "ended";
    const shared = Boolean(selectedProfile?.shared);
    const requiresTask = shared || tasks.length > 0;
    updateRemoteNote();
    taskDetail.hidden = occupied || !taskSelect.value;
    robotSelect.disabled = occupied || profiles.length === 0;
    profileSelect.disabled = occupied || !selectedProfile;
    taskSearch.disabled = occupied;
    taskSelect.disabled = occupied || taskSelect.options.length < 2;
    controlSelect.disabled = occupied || shared || !hasEndEffector || !hasJoints;
    armSelect.disabled = starting || stopping || arms.length < 2;
    jointSelect.disabled = starting || stopping || jointChoices.length < 2;
    updateLaunchFieldVisibility(occupied);
    startButton.disabled = occupied || !selectedProfile || (requiresTask && !selectedTask) ||
      (!shared && !controlSelect.value) || Boolean(runtimeError()) ||
      launchInputs.some(({ input }) => !input.disabled && (!input.validity.valid || (input.required && !input.value.trim())));
    resetButton.disabled = sending || !(ready || ended);
    stopButton.disabled = stopping || !(starting || session);
    evaluateButton.hidden = !session?.canEvaluate;
    evaluateButton.disabled = sending || !ready;
    cameraSelect.disabled = sending || !(ready || ended);
    nativeApply.disabled = sending || !ready || nativeInputs.length === 0;
    nativeHold.disabled = sending || !ready;
    nativeHold.hidden = !Array.isArray(session?.holdAction) || session.holdAction.length !== nativeInputs.length;
    const canFocus = (ready || session?.state === "busy") && keyboardAvailable();
    viewport.tabIndex = canFocus ? 0 : -1;
    jointLabel.hidden = !canFocus;
    let mode = "Keyboard control";
    if (controlMode() === "ee") {
      mode = "End effector";
    } else if (hasJoints) {
      mode = shared ? jointSelect.selectedOptions[0]?.textContent || "Joint control" : `Joint ${selectedJoint} selected`;
    }
    const arm = arms.length ? armSelect.selectedOptions[0]?.textContent : "";
    jointLabel.textContent = arm ? `${arm} · ${mode}` : mode;
  }

  function updateKeyMap() {
    const shared = selectedProfile?.shared;
    const capabilities = session?.controls;
    if (shared) {
      hasBase = Boolean(capabilities?.base);
      hasStrafe = Boolean(capabilities?.strafe);
      hasEndEffector = capabilities?.mode === "ee";
      hasJoints = capabilities?.mode === "joint" && Boolean(capabilities.joints?.length);
      hasGripper = Boolean(capabilities?.gripper);
    } else {
      hasBase = Boolean(selectedProfile?.base);
      hasStrafe = false;
      hasEndEffector = Boolean(selectedProfile?.ee);
      hasJoints = Boolean(selectedProfile && selectedProfile.joint !== false);
      hasGripper = Boolean(selectedProfile && selectedProfile.gripper !== false);
      const modes = { ee: hasEndEffector, joint: hasJoints };
      for (const option of controlSelect.options) {
        option.disabled = !modes[option.value];
      }
      controlSelect.value = modes[preferredMode] ? preferredMode : Object.keys(modes).find((mode) => modes[mode]) || "";
    }
    const offeredArms = shared ? capabilities?.arms || [] : (selectedProfile?.arms || []).map((id) => ({ id, label: armLabels[id] }));
    if (offeredArms.length !== arms.length || offeredArms.some((arm, index) => arm.id !== arms[index].id)) {
      const previous = armSelect.value;
      arms = offeredArms;
      armSelect.replaceChildren(...groupedOptions(arms));
      if (selectHasValue(armSelect, previous)) {
        armSelect.value = previous;
      }
    }
    joints = shared ? capabilities?.joints || [] : [];
    updateJointChoices();
    armField.hidden = !arms.length;
    jointField.hidden = !shared || !hasJoints;
    legacyModeField.hidden = Boolean(shared);
    keyboardPanel.hidden = !keyboardAvailable();
    const usingEndEffector = controlMode() === "ee";
    for (const row of jointKeys) {
      row.hidden = !hasJoints || usingEndEffector || (shared && !jointChoices.length);
    }
    jointKeyHelp.textContent = shared ? "Select one of the first seven joints" : "Select a joint";
    for (const row of cartesianKeys) {
      row.hidden = !usingEndEffector;
    }
    cartesianNote.hidden = !usingEndEffector || shared;
    cartesianNote.textContent = arms.length
      ? "The selected arm moves along the scene axes and holds its orientation."
      : "End-effector movement follows the robot’s base axes and holds its orientation.";
    for (const row of fetchKeys) {
      row.hidden = !hasBase;
    }
    strafeKey.hidden = !hasStrafe;
    gripperKeyRow.hidden = !hasGripper;
    updateControls();
  }

  function robotFor(profile) {
    return profile.robot || { id: profile.id, label: profile.label };
  }

  function runtimeError() {
    if (!selectedProfile) {
      return "";
    }
    if (selectedProfile.shared) {
      return selectedProfile.runtime?.error || selectedTask?.runtime?.error || "";
    }
    const fallback = maniskillProfiles.has(selectedProfile.id) ? maniskillRuntime : benchmarkRuntime;
    return (selectedProfile.runtime || fallback)?.error || "";
  }

  function showRuntimeStatus() {
    const error = runtimeError();
    showStatus(error, Boolean(error));
  }

  function searchText(value) {
    return String(value || "").toLowerCase().replace(/[._/-]+/g, " ").trim();
  }

  function taskMatches(item) {
    const haystack = searchText(`${item.id} ${item.label || ""} ${item.group || ""}`);
    return searchText(taskSearch.value).split(/\s+/).every((word) => haystack.includes(word));
  }

  function fieldValue({ spec, input }) {
    if (!input.value.trim()) {
      return undefined;
    }
    return spec.type === "integer" ? input.valueAsNumber : input.value.trim();
  }

  function updateLaunchFieldVisibility(occupied) {
    const values = new Map(launchInputs.map((entry) => [entry.spec.name, fieldValue(entry)]));
    for (const { spec, field, input } of launchInputs) {
      field.hidden = Boolean(spec.when && values.get(spec.when.field) !== spec.when.value);
      input.disabled = occupied || field.hidden;
    }
  }

  function showLaunchFields() {
    const previous = new Map(launchInputs.map(({ spec, input }) => [spec.name, input.value]));
    launchInputs = (selectedTask?.fields || []).map((spec, index) => {
      const field = document.createElement("div");
      field.className = "simulator-field";
      const label = document.createElement("label");
      label.textContent = spec.label;
      const input = document.createElement(spec.type === "select" ? "select" : "input");
      input.id = `launch-option-${index}`;
      input.required = Boolean(spec.required);
      label.htmlFor = input.id;
      if (spec.type === "select") {
        const matching = spec.choices.filter(taskMatches);
        const choices = !taskMatches(selectedTask) && matching.length ? matching : spec.choices;
        input.replaceChildren(...groupedOptions(choices));
        const preferred = previous.get(spec.name) ?? spec.default;
        if (preferred !== undefined && selectHasValue(input, String(preferred))) {
          input.value = String(preferred);
        }
      } else {
        input.type = spec.type === "integer" ? "number" : "text";
        input.autocomplete = "off";
        input.value = previous.get(spec.name) ?? spec.default ?? "";
        if (spec.type === "integer") {
          input.step = "1";
          if (spec.min !== undefined) input.min = spec.min;
          if (spec.max !== undefined) input.max = spec.max;
        }
      }
      field.append(label, input);
      return { spec, field, input };
    });
    launchFields.replaceChildren(...launchInputs.map(({ field }) => field));
    launchFields.hidden = !launchInputs.length;
  }

  function updateTaskChoice() {
    const nextTask = tasks.find((task) => task.id === taskSelect.value);
    if (nextTask !== selectedTask) {
      launchInputs = [];
    }
    selectedTask = nextTask;
    taskLabel.textContent = selectedTask?.label !== selectedTask?.id ? (selectedTask?.label || "") : "";
    taskId.textContent = selectedTask?.id || "";
    showLaunchFields();
    updateControls();
    showRuntimeStatus();
  }

  function filterTasks() {
    const previous = taskSelect.value;
    const visible = tasks.filter((task) => taskMatches(task) || task.fields?.some(
      (field) => field.choices?.some(taskMatches),
    ));
    const options = groupedOptions(visible);
    const emptyLabel = tasks.length ? "No tasks match your search"
      : selectedProfile?.shared ? "No tasks available" : "Free control";
    taskSelect.replaceChildren(...(options.length ? options : [new Option(emptyLabel, "")]));
    if (selectHasValue(taskSelect, previous)) {
      taskSelect.value = previous;
    }
    updateTaskChoice();
  }

  function updateProfile() {
    selectedProfile = profiles.find((profile) => profile.id === profileSelect.value);
    tasks = selectedProfile?.tasks || [];
    selectedTask = undefined;
    launchInputs = [];
    taskSearch.value = "";
    taskSearchField.hidden = tasks.length < 2 && !tasks.some((task) => task.fields?.some(
      (field) => field.choices?.length > 7,
    ));
    filterTasks();
    updateKeyMap();
  }

  function updateRobot() {
    const previous = profileSelect.value;
    const available = profiles.filter((profile) => !robotSelect.value || robotFor(profile).id === robotSelect.value);
    const entries = [...available.filter((profile) => profile.shared), ...available.filter((profile) => !profile.shared)];
    profileSelect.replaceChildren(...groupedOptions(entries.map((profile) => ({
      ...profile,
      group: categoryLabels[profile.category] || "Existing Simulations",
    }))));
    if (selectHasValue(profileSelect, previous)) {
      profileSelect.value = previous;
    }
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
      maniskillRuntime = result.runtime;
      benchmarkRuntime = result.benchmarkRuntime;
      const robots = new Map(profiles.map((profile) => {
        const robot = robotFor(profile);
        return [robot.id, robot];
      }));
      robotSelect.replaceChildren(new Option("All robots", ""), ...groupedOptions(robots.values()));
      updateRobot();
    } catch (error) {
      robotSelect.replaceChildren(new Option("Robots unavailable", ""));
      profileSelect.replaceChildren(new Option("Environments unavailable", ""));
      taskSelect.replaceChildren(new Option("Tasks unavailable", ""));
      showStartupFailure(error.status === 404
        ? "Start the Alpha Gym server with python3 -m tools.replay_server to use live control."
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

  function showEpisode(episode) {
    episodePanel.hidden = !episode;
    if (!episode) {
      return;
    }
    const status = [];
    if (episode.terminated) {
      status.push("Terminated");
    }
    if (episode.truncated) {
      status.push("Time limit reached");
    }
    if (!status.length) {
      status.push("In progress");
    }
    if (episode.success === true) {
      status.push("Succeeded");
    } else if (episode.success === false) {
      status.push(episode.terminated || episode.truncated ? "Goal incomplete" : "Goal pending");
    }
    if (Number.isFinite(episode.reward)) {
      status.push(`Reward ${Number(episode.reward.toPrecision(4))}`);
    }
    if (Number.isInteger(episode.controlStep)) {
      status.push(`Step ${episode.controlStep}`);
    }
    const result = status.join(" · ");
    if (episodeResult.textContent !== result) {
      episodeResult.textContent = result;
    }
    episodeResult.dataset.success = String(episode.success === true);
  }

  function showCameras(names, current) {
    cameraField.hidden = !names.length;
    const canRetry = current === null && names.length > 0;
    const values = canRetry ? ["", ...names] : names;
    if (cameraSelect.options.length !== values.length || values.some((name, index) => cameraSelect.options[index].value !== name)) {
      const options = values.map((name) => new Option(name ? name.replaceAll("_", " ") : "Choose a camera", name));
      if (canRetry) {
        options[0].disabled = true;
      }
      cameraSelect.replaceChildren(...options);
    }
    if (canRetry) {
      cameraSelect.value = "";
    } else if (current && selectHasValue(cameraSelect, current)) {
      cameraSelect.value = current;
    }
  }

  function nativeInput(spec, index) {
    const label = document.createElement("label");
    const name = spec.components?.[index] || `Value ${index + 1}`;
    const unit = spec.units?.[index];
    label.textContent = unit && unit !== "1" ? `${name} (${unit})` : name;
    const input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.required = true;
    input.autocomplete = "off";
    const low = spec.low?.[index];
    const high = spec.high?.[index];
    if (Number.isFinite(low) || Number.isFinite(high)) {
      input.title = `Native range ${Number.isFinite(low) ? low : "−∞"} to ${Number.isFinite(high) ? high : "∞"}`;
    }
    label.append(input);
    nativeFields.append(label);
    return input;
  }

  function showNativeEditor(spec) {
    const count = spec?.shape?.length === 1 ? spec.shape[0] : 0;
    nativePanel.hidden = count === 0;
    const signature = count ? JSON.stringify(spec) : "";
    if (signature !== lastNativeSpec) {
      lastNativeSpec = signature;
      nativeFields.replaceChildren();
      nativeInputs = count ? Array.from({ length: count }, (_, index) => nativeInput(spec, index)) : [];
      nativeContract.textContent = count ? [spec.contract, spec.frame, `${count} values`].filter(Boolean).join(" · ") : "";
      nativePanel.open = count > 0 && !keyboardAvailable();
      nativeDefaultsPending = count > 0;
    }
    if (nativeDefaultsPending && session?.state === "ready") {
      fillNativeHold();
      nativeDefaultsPending = false;
    }
  }

  function fillNativeHold() {
    const values = session?.holdAction;
    if (values?.length === nativeInputs.length) {
      for (const [index, input] of nativeInputs.entries()) {
        input.value = values[index];
      }
    }
  }

  function showSessionTools() {
    updateKeyMap();
    showCameras(session?.cameras || [], session?.camera);
    showEpisode(session?.episode);
    showNativeEditor(session?.actionSpec);
    updateControls();
  }

  async function applySession(next) {
    const remote = selectedProfile?.remote;
    const startingPhase = remote ? !session || session.state === "starting" : frameVersion === 0;
    const startupError = next.state === "error" && startingPhase;
    session = next;
    const state = next.state === "busy" && moving ? "ready" : next.state;
    const detail = next.error || stateMessages[state];
    if (startupError && remote) {
      await stopSimulation(detail);
      return;
    }
    const missingCamera = selectedProfile?.shared && next.state === "ready" && !next.camera;
    const canRetryCamera = missingCamera && next.camera === null && next.cameras?.length > 0;
    if (next.state === "ended" || next.state === "error") {
      clearMotion();
    }
    if (startupError) {
      showStartupFailure(detail);
    } else {
      showStatus(detail, next.state === "error");
    }
    if (next.frameVersion > frameVersion) {
      frameVersion = next.frameVersion;
      if (!canRetryCamera) {
        camera.src = `${sessionUrl(next.id)}/frame.jpg?v=${frameVersion}`;
      }
    }
    showLiveTask(next.task);
    showSessionTools();
    if (missingCamera && (canRetryCamera || frameVersion === 0)) {
      if (canRetryCamera) {
        camera.hidden = true;
        camera.removeAttribute("src");
      }
      const hint = canRetryCamera ? "Choose a camera to retry." : "Check the simulator’s camera setup.";
      const keyboardHint = keyboardAvailable() ? "You can click here to use the keyboard controls." : "";
      showPlaceholder("No camera feed", [next.cameraError, hint, keyboardHint].filter(Boolean).join(" "));
    }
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
    if (hasStrafe) {
      command.strafe = direction("q", "e");
    }
    if (arms.length) {
      command.arm = armSelect.value;
    }
    const vertical = direction("arrowup", "arrowdown");
    if (controlMode() === "ee") {
      const ee = [vertical, direction("arrowleft", "arrowright"), direction("r", "f")];
      if (ee.some(Boolean)) {
        command.ee = ee;
      }
    } else if (vertical && hasJoints) {
      command.joint = selectedProfile.shared ? jointSelect.value : selectedJoint;
      command.direction = vertical;
    }
    if (pendingGripper !== undefined) {
      command.gripper = pendingGripper;
    } else if (keys.has("[") !== keys.has("]")) {
      command.gripper = keys.has("[");
    }
    pendingPresses.clear();
    pendingGripper = undefined;

    if (command.forward || command.turn || command.strafe || command.ee || command.joint || command.gripper !== undefined) {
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
        await applySession(next);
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
    const body = { profile: profileSelect.value, taskId: taskSelect.value || undefined };
    if (selectedProfile.shared) {
      body.options = Object.fromEntries(launchInputs.flatMap((entry) => {
        const value = fieldValue(entry);
        return entry.input.disabled || value === undefined ? [] : [[entry.spec.name, value]];
      }));
    } else {
      body.controlMode = controlSelect.value;
    }
    const version = ++sessionVersion;
    starting = true;
    selectedJoint = 1;
    updateControls();
    showStatus("Starting simulation…");
    showPlaceholder("Starting simulation", "Waiting for the first camera frame.");
    try {
      const next = await request(`${liveApi}/sessions`, { method: "POST", body });
      if (version !== sessionVersion) {
        await releaseSession(next);
        return;
      }
      await applySession(next);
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

  async function stopSimulation(startupError = "") {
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
    if (startupError) {
      if (session) {
        showPlaceholder("Couldn’t start the simulation", startupError);
      } else {
        showStartupFailure(startupError);
      }
    } else if (!session) {
      showRuntimeStatus();
    }
    stopping = false;
    updateControls();
  }

  async function sendCommand(body) {
    const allowedAfterEnd = body.action === "reset" || body.action === "camera";
    if (!session || sending || (session.state !== "ready" && !(allowedAfterEnd && session.state === "ended"))) {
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
        await applySession(next);
      }
    } catch (error) {
      if (version === sessionVersion) {
        clearMotion();
        if (body.action === "camera" && session.camera) {
          cameraSelect.value = session.camera;
        }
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
  taskSearch.addEventListener("input", filterTasks);
  taskSelect.addEventListener("change", updateTaskChoice);
  launchFields.addEventListener("input", updateControls);
  launchFields.addEventListener("change", updateControls);
  controlSelect.addEventListener("change", () => {
    preferredMode = controlSelect.value;
    updateKeyMap();
  });
  armSelect.addEventListener("change", () => {
    clearMotion();
    updateKeyMap();
  });
  jointSelect.addEventListener("change", () => {
    clearMotion();
    updateControls();
  });
  startButton.addEventListener("click", startSimulation);
  stopButton.addEventListener("click", () => stopSimulation());
  resetButton.addEventListener("click", () => {
    clearMotion();
    for (const input of nativeInputs) {
      input.value = "";
    }
    nativeDefaultsPending = nativeInputs.length > 0;
    sendCommand({ action: "reset" });
  });
  evaluateButton.addEventListener("click", () => {
    clearMotion();
    sendCommand({ action: "evaluate" });
  });
  cameraSelect.addEventListener("change", () => {
    clearMotion();
    sendCommand({ action: "camera", camera: cameraSelect.value });
  });
  nativeForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const values = nativeInputs.map((input) => input.valueAsNumber);
    if (values.length && values.every(Number.isFinite)) {
      clearMotion();
      sendCommand({ action: "native", values });
    }
  });
  nativeHold.addEventListener("click", fillNativeHold);

  camera.addEventListener("load", () => {
    if (session && frameVersion > 0 && camera.hasAttribute("src")) {
      camera.hidden = false;
      placeholder.hidden = true;
    }
  });
  camera.addEventListener("error", () => {
    if (session && frameVersion > 0 && camera.hasAttribute("src")) {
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
    const usingEndEffector = controlMode() === "ee";
    const gripperKey = hasGripper && (key === "[" || key === "]");
    const digit = /^[1-7]$/.test(key) ? Number(key) : 0;
    const shared = selectedProfile.shared;
    const jointKey = hasJoints && !usingEndEffector && digit > 0 && (!shared || digit <= jointChoices.length);
    const movementKey = (hasBase && baseKeys.has(key)) || (hasStrafe && strafeKeys.has(key)) || (usingEndEffector
      ? eeKeys.has(key) : hasJoints && (!shared || jointSelect.value) && (key === "arrowup" || key === "arrowdown"));
    if (!gripperKey && !jointKey && !movementKey) {
      return;
    }
    event.preventDefault();
    if (event.repeat) {
      return;
    }
    if (jointKey) {
      if (shared) {
        jointSelect.value = jointChoices[digit - 1].id;
      } else {
        selectedJoint = digit;
      }
      updateControls();
    } else if (gripperKey) {
      pendingGripper = key === "[";
      if (shared) {
        heldKeys.set(event.code || key, key);
      }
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
