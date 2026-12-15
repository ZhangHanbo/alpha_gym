import { boundedView, equalView, fittedImageSize, cameraGestures, neutralView, viewTransform } from "./camera_view.js";
import { request, StatusPoller } from "./live_transport.js";
import { caseSetup, groupedOptions, selectHasValue } from "./case_setup.js";
import { bindCommand, controlState, nativeEditor, keyboardControl, showDiagnostics, trackingFeedback } from "./session_controls.js";

{
  const recordingsTab = document.querySelector("#recordings-tab");
  const liveTab = document.querySelector("#live-tab");
  const recordTab = document.querySelector("#record-tab");
  const recordingsView = document.querySelector("#recordings-view");
  const liveView = document.querySelector("#live-view");
  const dashboardBuild = document.querySelector("#dashboard-build");
  const simulatorHeading = document.querySelector("#simulator-heading");
  const legacyModeField = document.querySelector("#legacy-mode-field");
  const controlSelect = document.querySelector("#simulator-control-mode");
  const armField = document.querySelector("#arm-field");
  const armSelect = document.querySelector("#simulator-arm");
  const jointField = document.querySelector("#joint-field");
  const jointSelect = document.querySelector("#simulator-joint");
  const startButton = document.querySelector("#start-simulation");
  const viewTask = document.querySelector("#view-task");
  const editSetup = document.querySelector("#edit-setup");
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
  const actionSummary = document.querySelector("#live-action-spec");
  const nativeMetrics = document.querySelector("#live-native-metrics");
  const catalog = caseSetup({
    view: () => activeView, hasSession: () => Boolean(session), onStatus: showStatus,
    onSetup: showSetupPlaceholder, onFailure: showStartupFailure, onChange: updateKeyMap, onControlChange: updateControls,
  });
  const editor = nativeEditor((values) => {
    clearMotion();
    sendCommand({ action: "native", values });
  });
  const setup = document.querySelector("#case-setup");
  const manualControls = document.querySelector("#manual-controls");
  const phaseLabel = document.querySelector("#session-phase");
  const caseSummary = document.querySelector("#session-case");
  const reconnectButton = document.querySelector("#reconnect-worker");
  const runtimeBox = document.querySelector("#runtime-box");
  const recordStart = document.querySelector("#record-start");
  const recordSave = document.querySelector("#record-save");
  const openTake = document.querySelector("#open-take");
  const recordingPanel = document.querySelector("#live-recording");
  const recordingStatus = document.querySelector("#live-recording-status");
  const recordingError = document.querySelector("#recording-error");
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
  const cameraStep = document.querySelector("#live-frame-step");
  const cameraAge = document.querySelector("#live-frame-age");
  const viewerTools = document.querySelector("#viewer-tools");
  const viewerHelp = document.querySelector("#viewer-help");
  const viewerButtons = document.querySelector("#viewer-buttons");
  const viewerReset = document.querySelector("#viewer-reset");
  const cameraRetry = document.querySelector("#camera-retry");
  const workspaceTabs = { recordings: recordingsTab, live: liveTab, record: recordTab };

  const liveApi = "/api/live";
  const stateMessages = {
    starting: "Starting simulation…",
    ready: "Ready.",
    busy: "Applying command…",
    ended: "Episode ended. Reset to continue.",
    error: "The simulation stopped with an error.",
  };
  const armLabels = { left: "Left arm", right: "Right arm" };
  const recordingActions = new Set(["record_begin", "record_save", "agent_instruction", "agent_pause", "agent_takeover", "agent_resume"]);
  const viewLabels = { native: "Top-down camera", fixed: "Fixed top-down camera", onboard: "Onboard camera" };
  const agentMessages = {
    idle: "Manual control",
    running: "Generating trajectory",
    pausing: "Stopping after the current step",
    paused: "Agent paused",
    complete: "Agent run ended",
    error: "Agent error",
  };
  const reconnecting = "Connection interrupted. Reconnecting to the same session…";

  const statusPoll = new StatusPoller(receiveStatus, handleStatusFailure);
  let activeView = "recordings";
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
  let displayedStep;
  let releasing = false;
  let session;
  let sessionView;
  let sessionVersion = 0;
  let connectionFailures = 0;
  let restoringSession = true;
  let incompatibleDashboard = false;
  let pauseWhenHidden = false;
  let frameVersion = 0;
  let displayedVersion = 0;
  let cameraLoad;
  let cameraObjectUrl;
  let retryCameraNeeded = false;
  let viewerPose = { ...neutralView };
  let requestedView;
  let queuedView;
  let sentView;
  let viewerTimer;
  let submittedDraft;
  let starting = false;
  let stopping = false;
  let sending = false;
  let moving = false;
  let selectedJoint = 1;
  const { clearMotion, scheduleMotion } = keyboardControl({
    viewport, escape: () => workspaceTabs[activeView].focus(), send: sendCommand,
    bindings: () => ({
      shared: catalog.profile?.shared, hasBase, hasStrafe, hasJoints, hasGripper, usingEndEffector: controlMode() === "ee",
      arm: arms.length ? armSelect.value : null, joint: catalog.profile?.shared ? jointSelect.value : selectedJoint,
      jointCount: jointChoices.length,
    }),
    listening: () => !connectionFailures && ["ready", "busy"].includes(session?.state) &&
      session.agent?.owner !== "agent" && (activeView === "live" || session.recording?.state === "recording"),
    enabled: () => !sending && controlState(session, activeView, !connectionFailures).canSend("move"),
    selectJoint(digit) {
      if (catalog.profile.shared) jointSelect.value = jointChoices[digit - 1].id;
      else selectedJoint = digit;
      updateControls();
    },
  });

  const clearGesture = cameraGestures({
    viewport, camera, enabled: canPanView, pose: () => viewerPose,
    apply: changeViewerPose, repaint: paintViewerPose, beforeGesture: clearMotion,
  });

  function sessionUrl(id) {
    return `${liveApi}/sessions/${encodeURIComponent(id)}`;
  }

  function showStatus(message, isError = false) {
    if (statusText.textContent !== message) {
      statusText.textContent = message;
    }
    statusText.dataset.error = String(isError);
  }

  function showFrameAge(age) {
    cameraAge.hidden = camera.hidden || !Number.isFinite(age);
    cameraAge.textContent = cameraAge.hidden
      ? ""
      : `Frame ${age < 1 ? "less than 1" : Math.floor(age)} s old`;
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
    const title = activeView === "record" ? "Couldn’t load the task" : "Couldn’t start the simulation";
    showPlaceholder(title, detail);
  }

  function resetCamera() {
    frameVersion = 0;
    displayedVersion = 0;
    cameraLoad?.abort();
    cameraLoad = undefined;
    if (cameraObjectUrl) {
      URL.revokeObjectURL(cameraObjectUrl);
      cameraObjectUrl = undefined;
    }
    retryCameraNeeded = false;
    resetViewerState();
    submittedDraft = undefined;
    camera.hidden = true;
    camera.removeAttribute("src");
    displayedStep = undefined;
    cameraStep.hidden = true;
    showFrameAge();
    recordingError.textContent = "";
    showLiveTask();
    showSessionTools();
    showSetupPlaceholder();
  }

  function showSetupPlaceholder() {
    if (catalog.problem) {
      showPlaceholder("Simulator unavailable", catalog.problem);
      return;
    }
    const detail = activeView === "record"
      ? "Select View the task to load the scene."
      : "Start an environment to see its camera.";
    showPlaceholder(activeView === "record" ? "Preview your task" : "Simulation stopped", detail);
  }

  function controlMode() {
    return catalog.profile?.shared ? session?.controls?.mode : controlSelect.value;
  }

  function keyboardAvailable() {
    return hasBase || hasStrafe || hasEndEffector || hasJoints || hasGripper;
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
    remoteNote.hidden = !catalog.profile?.remote;
    if (remoteNote.hidden) {
      return;
    }
    let detail = "Stop closes the remote episode.";
    if (session?.remoteReusable === true) {
      const button = activeView === "record" ? "View the task" : "Start";
      detail = `Stop ends this episode. Select ${button} to reuse the same simulator worker.`;
    } else if (session && !["starting", "error"].includes(session.state)) {
      detail = "Stop closes this episode and its dedicated simulator service. Start a new worker to connect again.";
    }
    if (remoteNote.textContent !== detail) {
      remoteNote.textContent = detail;
    }
  }

  function updateFrameStatus() {
    const step = session?.step ?? session?.episode?.controlStep;
    cameraStep.hidden = camera.hidden || !Number.isInteger(displayedStep);
    const lag = step - displayedStep;
    if (!cameraStep.hidden) {
      cameraStep.textContent = lag > 0
        ? `Camera at step ${displayedStep} · ${lag} behind`
        : `Camera at step ${displayedStep}`;
      cameraStep.dataset.stale = String(lag > 0);
    }
    showDiagnostics(session, catalog.profile, camera.hidden ? undefined : displayedStep);
  }

  function updatePhase(recording) {
    const opened = Boolean(session && session.state !== "error");
    const phase = releasing ? "Releasing" : stopping ? "Stopping" : starting || session?.state === "starting" ? "Loading"
      : !opened ? "Setup" : session.preview ? "Preview" : recording ? "Recording"
      : session.recording?.state === "saved" ? "Saved" : session.state === "ended" ? "Ended" : "Live";
    liveView.dataset.phase = phase;
    liveView.dataset.open = String(opened);
    phaseLabel.textContent = phase;
    const label = [catalog.profile?.label, catalog.task?.label || catalog.task?.id, ...(opened ? catalog.summary : [])]
      .filter(Boolean).join(" · ");
    caseSummary.textContent = label;
    caseSummary.title = label;
    runtimeBox.hidden = opened;
    // Keep locked fields in the accessibility tree for inspection on a resumed session.
    setup.classList.toggle("visually-hidden", opened);
    simulatorHeading.hidden = opened;
    manualControls.hidden = !opened || session?.preview || (armField.hidden && jointField.hidden) ||
      (activeView === "record" && !recording);
    updateFrameStatus();
  }

  function updateControls() {
    const occupied = starting || stopping || releasing || restoringSession || incompatibleDashboard ||
      Boolean(session && session.state !== "error");
    const connected = connectionFailures === 0;
    const { ready, agentControls, agentMoving, recording, manualControl, reconnect, canSend } =
      controlState(session, activeView, connected);
    const shared = Boolean(catalog.profile?.shared);
    const agent = session?.agent;
    const oneMoreStep = agent?.state === "pausing";
    const recordingView = activeView === "record";
    const recordingPreview = recordingView && session?.preview;
    const readyPreview = canRecordPreview();
    updateRemoteNote();
    catalog.lock(occupied);
    updatePhase(recording);
    controlSelect.disabled = occupied || shared || !hasEndEffector || !hasJoints;
    armSelect.disabled = starting || stopping || arms.length < 2;
    jointSelect.disabled = starting || stopping || jointChoices.length < 2;
    startButton.hidden = recordingView || Boolean(session && session.state !== "error");
    startButton.disabled = occupied || catalog.unavailable() || (!shared && !controlSelect.value);
    viewTask.hidden = !recordingView || Boolean(session && session.state !== "error");
    viewTask.disabled = startButton.disabled;
    editSetup.hidden = !recordingView || recording || (!session && !starting);
    editSetup.disabled = stopping;
    recordStart.hidden = !recordingView || Boolean(session && !recordingPreview);
    recordStart.disabled = !readyPreview;
    recordSave.hidden = !recording;
    recordSave.disabled = sending || stopping || !canSend("record_save");
    openTake.hidden = recordingPreview || recording || !session?.recording?.id;
    resetButton.hidden = reconnect || !session;
    resetButton.disabled = sending || !canSend("reset");
    stopButton.hidden = !(starting || session);
    stopButton.disabled = stopping;
    reconnectButton.hidden = !reconnect;
    reconnectButton.disabled = sending || stopping;
    evaluateButton.hidden = recordingPreview || !session?.canEvaluate;
    evaluateButton.disabled = sending || !ready || agentControls || recording || recordingPreview;
    cameraSelect.disabled = sending || !canSend("camera");
    editor.allow(!sending && canSend("native"));
    const canFocus = connected && manualControl && !agentControls && (ready || session?.state === "busy") && keyboardAvailable();
    viewport.tabIndex = canFocus || canPanView() ? 0 : -1;
    jointLabel.hidden = !canFocus;
    let mode = "Keyboard control";
    if (controlMode() === "ee") {
      mode = "End effector";
    } else if (hasJoints) {
      mode = shared ? jointSelect.selectedOptions[0]?.textContent || "Joint control" : `Joint ${selectedJoint} selected`;
    }
    const arm = arms.length ? armSelect.selectedOptions[0]?.textContent : "";
    jointLabel.textContent = arm ? `${arm} · ${mode}` : mode;
    const canRunAgent = agent?.available && ((recording && (ready || agentMoving)) || readyPreview);
    agentInstruction.disabled = Boolean(oneMoreStep || (recording && !agent?.available));
    agentSend.disabled = !canRunAgent || agentInstruction.disabled || sending || !agentInstruction.value.trim();
    agentSend.textContent = agentControls ? "Send correction" : "Run instruction";
    agentPause.hidden = agent?.state !== "running" && agent?.state !== "pausing";
    agentPause.disabled = !connected || sending || agent?.state !== "running";
    agentTakeover.hidden = !agentControls;
    agentTakeover.disabled = !connected || sending || !agentControls;
    agentResume.hidden = agent?.state !== "paused" || agent?.canResume === false;
    agentResume.disabled = sending || !recording || !ready || agentResume.hidden || !agent.instruction;
    showViewerControls();
    showRecording();
  }

  function updateKeyMap() {
    const shared = catalog.profile?.shared;
    const capabilities = session?.controls;
    if (shared) {
      hasBase = Boolean(capabilities?.base);
      hasStrafe = Boolean(capabilities?.strafe);
      hasEndEffector = capabilities?.mode === "ee";
      hasJoints = capabilities?.mode === "joint" && Boolean(capabilities.joints?.length);
      hasGripper = Boolean(capabilities?.gripper);
    } else {
      hasBase = Boolean(catalog.profile?.base);
      hasStrafe = false;
      hasEndEffector = Boolean(catalog.profile?.ee);
      hasJoints = Boolean(catalog.profile && catalog.profile.joint !== false);
      hasGripper = Boolean(catalog.profile && catalog.profile.gripper !== false);
      const modes = { ee: hasEndEffector, joint: hasJoints };
      for (const option of controlSelect.options) {
        option.disabled = !modes[option.value];
      }
      controlSelect.value = modes[preferredMode] ? preferredMode : Object.keys(modes).find((mode) => modes[mode]) || "";
    }
    const offeredArms = shared ? capabilities?.arms || [] : (catalog.profile?.arms || []).map((id) => ({ id, label: armLabels[id] }));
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
    legacyModeField.hidden = activeView === "record" || Boolean(shared);
    keyboardPanel.hidden = !keyboardAvailable() || (activeView === "record" && session?.recording?.state !== "recording");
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
    const spec = session?.actionSpec;
    actionSummary.hidden = !spec;
    if (spec) {
      actionSummary.textContent = [spec.contract, spec.frame, spec.dtype, spec.shape?.join(" × ")].filter(Boolean).join(" · ");
    }
    nativeMetrics.hidden = !episode.nativeMetrics;
    if (episode.nativeMetrics) {
      nativeMetrics.querySelector("pre").textContent = JSON.stringify(episode.nativeMetrics, null, 2);
    }
    const status = [];
    if (episode.resetRequired) {
      status.push(session?.recovery === "reconnect" ? "Reconnect required" : "Reset required");
    }
    if (episode.terminated) {
      status.push("Terminated");
    }
    if (episode.truncated) {
      status.push("Truncated");
    }
    if (!status.length) {
      status.push("In progress");
    }
    if (episode.success === true) {
      status.push("Succeeded");
    } else if (episode.success === false) {
      status.push(episode.terminated || episode.truncated || episode.resetRequired ? "Goal incomplete" : "Goal pending");
    } else {
      status.push("Unscored");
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

  function showRecording() {
    const take = session?.preview ? null : session?.recording;
    const agent = session?.agent;
    recordingStatus.hidden = activeView !== "record";
    recordingPanel.hidden = activeView !== "record";
    if (recordingPanel.hidden) {
      return;
    }
    recordingStatus.hidden = !take;
    if (take) {
      const count = take.steps ?? 0;
      const label = { recording: "Recording", saved: "Saved", partial: "Partial take" }[take.state] || take.state;
      const description = `${label} · ${count} ${count === 1 ? "step" : "steps"}`;
      if (recordingStatus.textContent !== description) {
        recordingStatus.textContent = description;
      }
    }
    const autolife = catalog.profile?.id === "playground.autolife";
    const hasSkills = Array.isArray(session?.agentSkills)
      ? session.agentSkills.length > 0
      : Boolean(catalog.supportsAgent());
    agentForm.hidden = agentSend.hidden = !hasSkills || Boolean(take && take.state !== "recording");
    currentInstruction.hidden = !agent?.instruction || !take;
    if (currentInstruction.textContent !== (agent?.instruction || "")) {
      currentInstruction.textContent = agent?.instruction || "";
    }
    reuseInstruction.hidden = agentForm.hidden || currentInstruction.hidden || Boolean(agentInstruction.value) ||
      agent?.owner === "agent";
    document.querySelector("#live-recording-heading").textContent = take
      ? (take.state === "recording" ? "Recording controls" : "Take details")
      : session?.preview ? "Record this scene" : hasSkills ? "Draft an instruction" : "Manual recording";
    if (hasSkills) {
      agentInstruction.placeholder = autolife
        ? "Move forward 5 cm, then turn left 10 degrees."
        : catalog.task?.id === "block_transfer"
          ? "Pick up the configured block and place it in the opposite target area."
          : "Raise the left gripper 3 cm, then open it.";
    }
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
    let agentDetails;
    if (take?.state === "recording") {
      agentDetails = [
        hasSkills ? agentState : "Manual recording",
        ["observe", "run_trajectory"].includes(operation) ? "" : operation?.replaceAll("_", " "),
        agent?.error || agent?.message,
      ];
    } else if (take) {
      agentDetails = [agent?.state === "complete" ? agentState : "", agent?.message ||
        (take.state === "partial" ? "The confirmed steps are available in Recordings." : "Open the take to watch the recording.")];
    } else if (session?.preview && displayedVersion) {
      agentDetails = [agent?.error || (hasSkills
        ? "Run an instruction to generate a trajectory from this scene."
        : "Start recording to use the keyboard or native action editor.")];
    } else if (!session && catalog.problem) {
      agentDetails = [hasSkills ? "You can draft an instruction while the simulator is unavailable." : ""];
    } else if (catalog.task) {
      agentDetails = [session?.preview
        ? "Waiting for the first camera frame."
        : "View the task to load the scene before recording."];
    } else {
      agentDetails = [];
    }
    const status = agentDetails.filter(Boolean).join(" · ");
    agentStatus.hidden = !status;
    agentStatus.dataset.error = String(Boolean(agent?.error || agent?.state === "error"));
    if (agentStatus.textContent !== status) {
      agentStatus.textContent = status;
    }
    const result = agent?.result;
    const feedback = [result?.summary || result?.message, ...trackingFeedback(result?.tracking), ...measuredResult(result)];
    agentResult.dataset.stale = String(result?.tracking?.withinTolerance === false);
    const summary = feedback.filter((entry) => entry && entry !== agent?.message).join(" · ");
    agentResult.hidden = !summary;
    if (agentResult.textContent !== summary) {
      agentResult.textContent = summary;
    }
  }

  function showSessionTools() {
    updateKeyMap();
    showCameras(session?.cameras || [], session?.camera);
    showEpisode(session?.episode);
    const allowNative = activeView !== "record" || session?.recording?.state === "recording";
    editor.update(session, allowNative, keyboardAvailable());
    updateControls();
  }

  function canRecordPreview() {
    return activeView === "record" && session?.preview && session?.previewReady &&
      session.state === "ready" && !connectionFailures && !sending && !retryCameraNeeded && !requestedView &&
      displayedVersion > 0 && displayedVersion === session.frameVersion;
  }

  function canPanView() {
    return activeView === "record" && Boolean(viewLabels[session?.viewer?.mode]) &&
      !camera.hidden && !stopping && !connectionFailures && session?.state !== "error";
  }

  function showViewerControls() {
    const visible = activeView === "record" && Boolean(session) && session.state !== "error";
    const label = viewLabels[session?.viewer?.mode] || "";
    const canPan = canPanView();
    viewerTools.hidden = !visible || (!label && !retryCameraNeeded);
    viewerButtons.hidden = !canPan;
    document.querySelector("#viewer-gestures").hidden = !canPan;
    cameraRetry.hidden = !retryCameraNeeded;
    cameraRetry.disabled = sending || stopping || connectionFailures > 0;
    if (viewerHelp.textContent !== label) {
      viewerHelp.textContent = label;
    }
    viewport.dataset.pan = String(canPan);
  }

  function resetViewerState() {
    viewerPose = { ...neutralView };
    requestedView = undefined;
    queuedView = undefined;
    sentView = undefined;
    clearGesture();
    clearTimeout(viewerTimer);
    viewerTimer = undefined;
    camera.style.transform = "";
  }

  function paintViewerPose() {
    if (session?.viewer?.mode === "native" || camera.hidden) {
      camera.style.transform = "";
      return;
    }
    const size = fittedImageSize(viewport.getBoundingClientRect(), camera.naturalWidth, camera.naturalHeight);
    camera.style.transform = viewTransform(viewerPose, size);
  }

  function changeViewerPose(pose) {
    const next = boundedView(pose);
    if (!canPanView() || equalView(next, viewerPose)) {
      return;
    }
    viewerPose = next;
    if (session.viewer.mode === "native") {
      requestedView = next;
      queuedView = next;
      scheduleViewerPose();
      updateControls();
    } else {
      paintViewerPose();
    }
  }

  function scheduleViewerPose() {
    if (queuedView && !sentView && viewerTimer === undefined) {
      viewerTimer = setTimeout(sendViewerPose, 75);
    }
  }

  async function beginPreviewRecording(instruction) {
    if (!canRecordPreview()) {
      return;
    }
    clearMotion();
    const command = { action: "record_begin", frameVersion: displayedVersion };
    if (instruction) {
      command.instruction = instruction;
      submittedDraft = instruction;
    }
    if (!(await sendCommand(command))) {
      submittedDraft = undefined;
    }
  }

  async function sendViewerPose() {
    viewerTimer = undefined;
    if (!queuedView || sentView || !canPanView()) {
      return;
    }
    if (sending) {
      scheduleViewerPose();
      return;
    }
    const view = queuedView;
    const version = sessionVersion;
    const command = { view, frameVersion };
    queuedView = undefined;
    sentView = command;
    const sent = await sendCommand({ action: "camera_view", ...view });
    if (!sent && version === sessionVersion && sentView === command) {
      sentView = undefined;
      if (!queuedView) {
        requestedView = undefined;
        viewerPose = session?.viewer?.view || { ...neutralView };
        updateControls();
      }
      scheduleViewerPose();
    }
  }

  function showCameraRetry(detail) {
    retryCameraNeeded = true;
    if (camera.hidden) {
      showPlaceholder("Camera preview unavailable", detail || "Select Retry camera to request a fresh frame.");
    } else {
      showStatus(detail || "The newest camera frame is unavailable. Select Retry camera.", true);
    }
    updateControls();
  }

  async function loadRecordingFrame(next) {
    cameraLoad?.abort();
    const controller = new AbortController();
    cameraLoad = controller;
    const isCurrent = () => cameraLoad === controller &&
      sessionView === "record" && session?.id === next.id && frameVersion === next.frameVersion;
    let objectUrl;
    try {
      const response = await fetch(`${sessionUrl(next.id)}/frame.jpg?version=${next.frameVersion}`, {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) {
        throw new Error(response.status === 409 ? "The camera frame changed. Waiting for the next frame." : "");
      }
      objectUrl = URL.createObjectURL(await response.blob());
      const image = new Image();
      image.src = objectUrl;
      await image.decode();
      if (!isCurrent()) {
        return;
      }
      const previous = cameraObjectUrl;
      cameraObjectUrl = objectUrl;
      objectUrl = undefined;
      camera.src = cameraObjectUrl;
      if (previous) {
        URL.revokeObjectURL(previous);
      }
      displayedVersion = next.frameVersion;
      if (equalView(requestedView, next.viewer?.view) && !queuedView) {
        requestedView = undefined;
      }
      retryCameraNeeded = false;
      camera.hidden = false;
      showFrameAge(session.frameAgeSeconds);
      placeholder.hidden = true;
      displayedStep = next.frameStep;
      paintViewerPose();
      updateControls();
    } catch (error) {
      if (isCurrent() && !controller.signal.aborted) {
        showCameraRetry(error.message);
      }
    } finally {
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    }
  }

  function applySession(next) {
    const startingPhase = !session || session.state === "starting";
    const startupError = next.state === "error" && startingPhase;
    const previousTake = session?.recording;
    const previousCamera = session?.camera;
    const previousMode = session?.viewer?.mode;
    if (next.agent?.owner !== session?.agent?.owner || next.controlToken !== session?.controlToken) {
      clearMotion();
      editor.clear();
    }
    session = next;
    if (next.recording && next.recording.state !== "recording" &&
        (previousTake?.id !== next.recording.id || previousTake?.state !== next.recording.state)) {
      document.dispatchEvent(new Event("refresh-takes"));
    }
    if (activeView === "recordings") {
      return;
    }
    const state = next.state === "busy" && moving ? "ready" : next.state;
    const detail = next.recovery === "reconnect"
      ? "Reconnect to begin a new episode. The last command will not be repeated."
      : next.error || (next.episode?.resetRequired ? "Reset required before moving again." : stateMessages[state]);
    const missingCamera = catalog.profile?.shared && next.state === "ready" && !next.camera;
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
      if (activeView === "record") {
        if (previousCamera !== next.camera || previousMode !== next.viewer?.mode) {
          resetViewerState();
        }
        const applied = next.viewer?.view;
        if (sentView && next.frameVersion > sentView.frameVersion && equalView(sentView.view, applied)) {
          sentView = undefined;
          if (equalView(queuedView, applied)) {
            queuedView = undefined;
          }
          scheduleViewerPose();
        }
        if (next.viewer?.mode === "native" && !requestedView && next.viewer.view) {
          viewerPose = next.viewer.view;
        }
        loadRecordingFrame(next);
      } else if (!canRetryCamera) {
        cameraAge.hidden = true;
        camera.dataset.step = Number.isInteger(next.frameStep) ? String(next.frameStep) : "";
        camera.src = `${sessionUrl(next.id)}/frame.jpg?version=${frameVersion}`;
      }
    } else if (activeView !== "record" || displayedVersion === next.frameVersion) {
      showFrameAge(next.frameAgeSeconds);
    }
    if (submittedDraft && next.recording?.state === "recording" && !next.preview) {
      if (agentInstruction.value.trim() === submittedDraft) {
        agentInstruction.value = "";
      }
      submittedDraft = undefined;
    }
    showLiveTask(next.task);
    showSessionTools();
    if (activeView === "record" && next.state === "ready" && (next.cameraError || frameVersion === 0)) {
      if (next.cameraError) {
        resetViewerState();
      }
      showCameraRetry(next.cameraError);
    } else if (activeView !== "record" && missingCamera && (canRetryCamera || frameVersion === 0)) {
      if (canRetryCamera) {
        camera.hidden = true;
        camera.removeAttribute("src");
        cameraStep.hidden = true;
        showFrameAge();
      }
      const hint = canRetryCamera ? "Choose a camera to retry." : "Check the simulator’s camera setup.";
      const keyboardHint = keyboardAvailable() ? "You can click here to use the keyboard controls." : "";
      showPlaceholder("No camera feed", [next.cameraError, hint, keyboardHint].filter(Boolean).join(" "));
    }
  }

  function scheduleStatus() {
    if (!session || session.state === "error" || sending) {
      statusPoll.cancel();
      return;
    }
    scheduleMotion();
    const awaitingFinalFrame = session.step > displayedStep && session.frameAgeSeconds < 3 && !retryCameraNeeded;
    const viewing = activeView === "record" && (requestedView || displayedVersion !== session.frameVersion || awaitingFinalFrame);
    let interval = session.workspace === "record" ? 1500 : 4000;
    if (connectionFailures) {
      interval = Math.min(3000, 250 * (2 ** Math.min(connectionFailures - 1, 4)));
    } else if (session.state === "busy") {
      interval = 40;
    } else if (session.state === "starting" || viewing || session.agent?.owner === "agent") {
      interval = 150;
    }
    statusPoll.schedule(sessionUrl(session.id), interval);
  }

  function receiveStatus(next) {
    if (!next?.id || next.id !== session?.id) {
      handleStatusFailure(new Error("The dashboard returned an invalid session status."));
      return;
    }
    connectionFailures = 0;
    applySession(next);
    pauseHiddenAgent();
    scheduleStatus();
  }

  function handleStatusFailure(error) {
    clearMotion();
    if (error.status === 404 || error.status === 410) {
      session = undefined;
      sessionView = undefined;
      connectionFailures = 0;
      pauseWhenHidden = false;
      resetCamera();
      showStatus("The previous simulator session has ended. Start a new episode.", true);
      document.dispatchEvent(new Event("refresh-takes"));
      return;
    }
    connectionFailures += 1;
    showStatus(reconnecting, true);
    updateControls();
    scheduleStatus();
  }

  async function startSimulation(preview = false) {
    const launchButton = preview ? viewTask : startButton;
    if (launchButton.disabled) {
      return;
    }
    if (session?.state === "error") {
      await stopSimulation();
      if (session || launchButton.disabled || liveView.hidden) {
        return;
      }
    }
    const body = catalog.launch(preview, controlSelect.value);
    const version = ++sessionVersion;
    window.scrollTo(0, 0);
    sessionView = activeView;
    starting = true;
    selectedJoint = 1;
    updateControls();
    const message = preview ? "Loading the task" : "Starting simulation";
    showStatus(`${message}…`);
    showPlaceholder(message, "Waiting for the first camera frame.");
    try {
      const next = await request(`${liveApi}/sessions`, { method: "POST", body });
      if (version !== sessionVersion) {
        await releaseSession(next);
        return;
      }
      applySession(next);
      pauseHiddenAgent();
      scheduleStatus();
    } catch (error) {
      if (version === sessionVersion) {
        sessionView = undefined;
        showStartupFailure(error.message);
        if (error.status === 409 || !error.status) {
          await restoreSession();
        }
      }
    } finally {
      starting = false;
      if (stopping && version !== sessionVersion) {
        stopping = false;
        if (!session) {
          catalog.showRuntime();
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
        sessionView = previous.workspace || (previous.viewer ? "record" : "live");
        showStatus("Couldn’t stop the simulator. Select Stop to retry.", true);
        showPlaceholder("Stop incomplete", "The session may still be active.");
      }
    }
  }

  async function waitForRelease() {
    releasing = true;
    showStatus("Releasing the simulator worker…");
    updateControls();
    try {
      while (true) {
        const current = await request(`${liveApi}/session`, { timeout: 4000 });
        if (!current?.releasing) return current;
        await new Promise((resolve) => setTimeout(resolve, 450));
      }
    } finally {
      releasing = false;
      updateControls();
    }
  }

  async function stopSimulation() {
    clearMotion();
    if (!session && !starting) {
      return;
    }
    const previous = session;
    sessionVersion += 1;
    statusPoll.cancel();
    session = undefined;
    sending = false;
    moving = false;
    stopping = true;
    connectionFailures = 0;
    pauseWhenHidden = false;
    resetCamera();
    showStatus("Stopping simulation…");
    updateControls();
    if (!previous) {
      sessionView = undefined;
      return;
    }
    await releaseSession(previous);
    if (previous.recording) {
      document.dispatchEvent(new Event("refresh-takes"));
    }
    if (!session) {
      sessionView = undefined;
      if (catalog.profile?.remote) {
        try {
          const current = await waitForRelease();
          if (current?.id) await restoreSession();
        } catch (error) {
          stopping = false;
          updateControls();
          showStatus(`Couldn’t confirm worker release. ${error.message}`, true);
          return false;
        }
      }
      if (!session) catalog.showRuntime();
    }
    stopping = false;
    updateControls();
  }

  async function sendCommand(body, keepalive = false) {
    const controls = controlState(session, activeView, !connectionFailures);
    if (sending || !controls.canSend(body.action)) return false;
    body = bindCommand(body, session);
    const version = sessionVersion;
    statusPoll.cancel();
    sending = true;
    moving = body.action === "move";
    if (recordingActions.has(body.action)) {
      recordingError.textContent = "";
    }
    updateControls();
    try {
      const next = await request(`${sessionUrl(session.id)}/command`, { method: "POST", body, keepalive });
      if (version === sessionVersion) {
        applySession(next);
        return true;
      }
    } catch (error) {
      if (version === sessionVersion) {
        clearMotion();
        if (!error.status || error.status === 404 || error.status === 410 || error.status >= 500) {
          if (recordingActions.has(body.action) && !recordingPanel.hidden) {
            recordingError.textContent = error.message;
          }
          handleStatusFailure(error);
          return false;
        }
        if (body.action === "camera" && session.camera) {
          cameraSelect.value = session.camera;
        }
        if (error.status === 409) {
          // Never replay a declined movement. Refresh the server revision before re-enabling input.
          editor.clear();
          if (body.action === "record_begin" || body.action === "reset" || body.action === "camera") {
            displayedVersion = 0;
            frameVersion = 0;
          }
          try {
            const current = await request(sessionUrl(session.id));
            if (version !== sessionVersion) return false;
            applySession(current);
          } catch (refreshError) {
            if (version === sessionVersion) handleStatusFailure(refreshError);
            return false;
          }
        } else if (body.action === "camera_retry") {
          showCameraRetry(error.message);
        }
        if (recordingActions.has(body.action) && !recordingPanel.hidden) {
          recordingError.textContent = error.message;
        } else {
          showStatus(error.message, true);
        }
      }
    } finally {
      if (version === sessionVersion) {
        sending = false;
        updateControls();
        pauseHiddenAgent();
        scheduleStatus();
      }
    }
    return false;
  }

  function pauseHiddenAgent() {
    if (!pauseWhenHidden || !session || sending || connectionFailures) {
      return;
    }
    if (session.agent?.state === "running") {
      pauseWhenHidden = false;
      sendCommand({ action: "agent_pause" }, true);
    } else if (session.state !== "starting" && session.state !== "busy") {
      pauseWhenHidden = false;
    }
  }

  function showView(view) {
    if (view !== "recordings" && sessionView && view !== sessionView) {
      showView(sessionView);
      showStatus("Stop the current episode before opening the other control workspace.");
      return;
    }
    if (view === activeView) {
      return;
    }
    clearMotion();
    if (activeView !== "recordings") {
      catalog.remember();
    }
    activeView = view;
    window.scrollTo(0, 0);
    for (const [name, tab] of Object.entries(workspaceTabs)) {
      tab.setAttribute("aria-pressed", String(name === view));
    }
    const playback = view === "recordings";
    recordingsView.hidden = !playback;
    liveView.hidden = playback;
    if (playback) {
      pauseWhenHidden = Boolean(session || sending || starting);
      pauseHiddenAgent();
      document.dispatchEvent(new Event("refresh-takes"));
      return;
    }
    liveView.setAttribute("aria-label", view === "record" ? "Record a take" : "Live control");
    simulatorHeading.textContent = view === "record" ? "Recording setup" : "Simulator";
    document.querySelector("#recording-video").pause();
    if (catalog.hasProfiles) {
      catalog.show();
    } else {
      catalog.load();
    }
    if (session) {
      if (!connectionFailures) {
        applySession(session);
      } else {
        showStatus(reconnecting, true);
      }
      scheduleStatus();
    } else if (!starting) {
      resetCamera();
    }
    if (stopping) {
      showStatus("Stopping simulation…");
    }
  }

  async function restoreSession() {
    restoringSession = true;
    updateControls();
    try {
      let current = await request(`${liveApi}/session`, { timeout: 4000 });
      if (current?.releasing) {
        current = await waitForRelease();
        if (!current?.id) catalog.showRuntime();
      }
      if (!current?.id) {
        return;
      }
      sessionView = current.workspace === "record" ? "record" : "live";
      preferredMode = ["ee", "joint"].includes(current.controlMode) ? current.controlMode : preferredMode;
      catalog.select(sessionView, {
        profile: current.profile,
        task: current.taskId,
        options: new Map(Object.entries(current.launchOptions || {}).map(([key, value]) => [key, String(value)])),
      });
      if (activeView !== sessionView) {
        showView(sessionView);
      } else if (!catalog.hasProfiles) {
        catalog.load();
      } else {
        catalog.show();
      }
      await catalog.loading;
      connectionFailures = 0;
      applySession(current);
      pauseHiddenAgent();
      scheduleStatus();
    } catch (error) {
      if (error.status !== 404) {
        showStatus(error.message, true);
      }
    } finally {
      restoringSession = false;
      updateControls();
    }
  }

  async function initializeDashboard() {
    try {
      const dashboard = await request("/api/dashboard", { timeout: 4000 });
      if (dashboard?.apiVersion !== 2) {
        incompatibleDashboard = true;
      } else {
        const { agentModel, agentEffort } = dashboard.runtime || {};
        dashboardBuild.textContent = [`Build ${dashboard.build}`, [agentModel, agentEffort].filter(Boolean).join(" · ")]
          .filter(Boolean).join(" · ");
        dashboardBuild.hidden = false;
      }
    } catch (error) {
      incompatibleDashboard = error.status === 404;
    }
    if (incompatibleDashboard) {
      dashboardBuild.textContent = "The dashboard and server versions differ. Restart the Alpha Gym dashboard server and reload.";
      dashboardBuild.hidden = false;
      restoringSession = false;
      updateControls();
      return;
    }
    await restoreSession();
  }

  for (const [view, tab] of Object.entries(workspaceTabs)) {
    tab.addEventListener("click", () => showView(view));
  }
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
  startButton.addEventListener("click", () => startSimulation());
  viewTask.addEventListener("click", () => startSimulation(true));
  editSetup.addEventListener("click", () => stopSimulation());
  recordStart.addEventListener("click", () => beginPreviewRecording());
  recordSave.addEventListener("click", () => {
    clearMotion();
    sendCommand({ action: "record_save" });
  });
  openTake.addEventListener("click", () => {
    const id = session?.recording?.id;
    if (id) {
      showView("recordings");
      document.dispatchEvent(new CustomEvent("open-take", { detail: id }));
    }
  });
  reuseInstruction.addEventListener("click", () => {
    if (session?.agent?.instruction) {
      agentInstruction.value = session.agent.instruction;
      agentInstruction.focus();
      updateControls();
    }
  });
  agentInstruction.addEventListener("input", updateControls);
  agentForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const instruction = agentInstruction.value.trim();
    if (!instruction || agentSend.disabled) {
      return;
    }
    if (session?.preview) {
      await beginPreviewRecording(instruction);
      return;
    }
    clearMotion();
    if (await sendCommand({ action: "agent_instruction", instruction })) {
      agentInstruction.value = "";
      updateControls();
    }
  });
  for (const [button, action] of [[agentPause, "agent_pause"], [agentTakeover, "agent_takeover"], [agentResume, "agent_resume"]]) {
    button.addEventListener("click", () => {
      clearMotion();
      sendCommand({ action });
    });
  }
  reconnectButton.addEventListener("click", async () => {
    const view = activeView;
    if (await stopSimulation() === false || session || activeView !== view) return;
    await catalog.load(true);
    if (!session && activeView === view && !catalog.unavailable()) await startSimulation(view === "record");
  });
  stopButton.addEventListener("click", () => stopSimulation());
  resetButton.addEventListener("click", () => {
    clearMotion();
    if (activeView === "record") {
      cameraLoad?.abort();
      displayedVersion = 0;
      retryCameraNeeded = false;
      resetViewerState();
      camera.hidden = true;
      cameraStep.hidden = true;
      showPlaceholder("Resetting the task", "Waiting for the first camera frame.");
    }
    editor.clear();
    sendCommand({ action: "reset" });
  });
  evaluateButton.addEventListener("click", () => {
    clearMotion();
    sendCommand({ action: "evaluate" });
  });
  cameraSelect.addEventListener("change", () => {
    clearMotion();
    if (activeView === "record") {
      cameraLoad?.abort();
      displayedVersion = 0;
      resetViewerState();
    }
    sendCommand({ action: "camera", camera: cameraSelect.value });
  });
  viewerReset.addEventListener("click", () => changeViewerPose(neutralView));
  for (const button of viewerButtons.querySelectorAll("button[data-pan-x], button[data-pan-y], button[data-zoom]")) {
    button.addEventListener("click", () => {
      changeViewerPose({
        panX: viewerPose.panX + Number(button.dataset.panX || 0) * 0.2 / viewerPose.zoom,
        panY: viewerPose.panY + Number(button.dataset.panY || 0) * 0.2 / viewerPose.zoom,
        zoom: viewerPose.zoom * Number(button.dataset.zoom || 1),
      });
    });
  }
  cameraRetry.addEventListener("click", () => {
    clearMotion();
    sendCommand({ action: "camera_retry" });
  });
  camera.addEventListener("load", () => {
    if (activeView === "record") {
      paintViewerPose();
      return;
    }
    if (session && frameVersion > 0 && camera.hasAttribute("src")) {
      camera.hidden = false;
      showFrameAge(session.frameAgeSeconds);
      placeholder.hidden = true;
      displayedStep = camera.dataset.step ? Number(camera.dataset.step) : undefined;
      updateFrameStatus();
    }
  });
  camera.addEventListener("error", () => {
    if (activeView === "record") {
      return;
    }
    if (session && frameVersion > 0 && camera.hasAttribute("src")) {
      camera.hidden = true;
      cameraStep.hidden = true;
      showFrameAge();
      showPlaceholder("Camera frame unavailable", "Use Reset to request a fresh frame.");
    }
  });

  viewport.addEventListener("click", () => {
    if (viewport.tabIndex === 0) {
      viewport.focus();
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearMotion();
      pauseWhenHidden = Boolean(session || sending || starting);
      pauseHiddenAgent();
    }
  });

  window.addEventListener("pagehide", () => {
    clearMotion();
    pauseWhenHidden = Boolean(session || sending || starting);
    pauseHiddenAgent();
  });

  initializeDashboard();
}
