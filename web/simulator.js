import { request } from "./live_transport.js";
import { caseSetup } from "./case_setup.js";
import { createSession, controlState } from "./session.js";
import { manualControls } from "./controls.js";
import { createViewer } from "./viewer.js";
import { episodeDetails } from "./episode.js";
import { recordingControls } from "./recording.js";
import { agentControls } from "./agent.js";

const tabs = {
  simulator: document.querySelector("#live-tab"),
  recordings: document.querySelector("#recordings-tab"),
  data: document.querySelector("#data-engine-tab"),
};
const dataView = document.querySelector("#data-engine-view");
let dataEngine;
let dataLoading;
const simulator = document.querySelector("#live-view");
const playback = document.querySelector("#recordings-view");
const build = document.querySelector("#dashboard-build");
const phaseLabel = document.querySelector("#session-phase");
const summary = document.querySelector("#session-case");
const heading = document.querySelector("#simulator-heading");
const status = document.querySelector("#simulator-status");
const remoteNote = document.querySelector("#simulator-remote-note");
const load = document.querySelector("#start-simulation");
const reset = document.querySelector("#reset-simulation");
const stop = document.querySelector("#stop-simulation");
const evaluate = document.querySelector("#evaluate-simulation");
const reconnect = document.querySelector("#reconnect-worker");
const episode = episodeDetails();
let activeView = "recordings";
let selectedTab = false;

const catalog = caseSetup({
  hasSession: () => Boolean(client.current || client.starting),
  onStatus: showStatus, onSetup: setupPlaceholder, onFailure: launchFailed,
  onChange: refresh,
});
const client = createSession({
  beforeRestore, onChange, onDisconnect: cancelInput, permissions,
  onError(message, action) {
    if (action === "launch") launchFailed(message);
    else showStatus(message, true);
  },
  awaitingFrame: () => viewer.waiting || recording.pending,
});
const viewer = createViewer({
  client, clearMotion, refresh, onFailure: cancelInput,
  active: () => activeView === "simulator" && !recording.pending,
});
const manual = manualControls({ catalog, client, permissions, refresh, viewport: viewer.viewport });
const recording = recordingControls({
  client, viewer, permissions, clearMotion, refresh,
  openTake(id) {
    if (!id) return;
    showView("recordings");
    document.dispatchEvent(new CustomEvent("open-take", { detail: id }));
  },
});
const agent = agentControls({ catalog, client, recording, permissions, clearMotion, refresh });

function clearMotion() {
  manual.clearMotion();
}

function cancelInput() {
  clearMotion();
  recording.cancel();
}

function permissions() {
  return controlState(client, viewer, activeView === "simulator" && !document.hidden, recording.pending);
}

function showStatus(message, error = false) {
  if (status.textContent !== message) status.textContent = message;
  status.dataset.error = String(error);
}

function launchFailed(message) {
  showStatus(message, true);
  viewer.showPlaceholder("Couldn’t load the task", message);
}

function setupPlaceholder() {
  if (catalog.problem) viewer.showPlaceholder("Simulator unavailable", catalog.problem);
  else viewer.showPlaceholder("Load a task to begin", "Choose a task and its starting conditions.");
}

function phaseName(session, state) {
  if (client.releasing) return "Releasing";
  if (client.stopping) return "Stopping";
  if (client.starting || session?.state === "starting") return "Loading";
  if (!session) return "Setup";
  if (session.state === "error") return session.error?.startsWith("Busy.") ? "Busy" : "Error";
  if (state.ended) return "Ended";
  return state.recording ? "Recording" : "Live";
}

function refresh() {
  recording.confirm();
  const session = client.current;
  const state = permissions();
  const opened = Boolean(session || client.starting);
  const phase = phaseName(session, state);
  simulator.dataset.open = String(opened);
  simulator.dataset.phase = phase;
  phaseLabel.textContent = phase;
  const hasControls = session && !["error", "starting"].includes(session.state);
  heading.textContent = hasControls ? "Controls" : opened ? "Session" : "Selected case";
  summary.textContent = [
    catalog.profile?.label, catalog.profile?.id.startsWith("explore/") ? "Exploration" : "",
    ...catalog.summary,
  ].filter(Boolean).join(" / ");
  summary.title = summary.textContent;
  catalog.lock(client.occupied);
  viewer.render(state);
  manual.render(state, viewer.canPanView());
  episode(session, catalog.profile, viewer.step);
  recording.render(state);
  agent.render(state);
  load.hidden = opened;
  load.disabled = client.occupied || catalog.unavailable() || (!catalog.profile?.shared && !manual.mode);
  stop.hidden = !opened;
  stop.disabled = client.stopping;
  reset.hidden = !session || state.reconnect || ["starting", "error"].includes(session.state);
  reset.disabled = !state.canSend("reset");
  reconnect.hidden = !state.reconnect;
  reconnect.disabled = client.sending || client.stopping;
  evaluate.hidden = !session?.canEvaluate || state.recording;
  evaluate.disabled = !state.canSend("evaluate");
  remoteNote.hidden = !catalog.profile?.remote || !hasControls;
  remoteNote.textContent = session?.remoteReusable ? "Reset reuses this worker. Stop releases this episode." :
    "Stop closes this remote episode. A dedicated worker may need to be restarted.";
}

function onChange(previous, session) {
  if (previous !== session) {
    if (previous?.controlToken !== session?.controlToken || previous?.episodeId !== session?.episodeId ||
        previous?.id !== session?.id) manual.reset(session);
    if (session?.lastRecording?.id !== previous?.lastRecording?.id || (!session && previous?.recording)) {
      document.dispatchEvent(new Event("refresh-takes"));
    }
    if (session) {
      if (["error", "ended"].includes(session.state)) cancelInput();
      if (session.state === "error") {
        showStatus("Select Stop to return to this task’s setup and retry.");
      } else if (session.recovery === "reconnect") {
        showStatus("Reconnect to begin a new episode. The last command will not be repeated.", true);
      } else if (session.episode?.resetRequired) {
        showStatus("Reset required before moving again.", true);
      } else if (session.state === "ended") {
        showStatus("Episode ended. Reset to continue.");
      } else {
        showStatus(session.error || (session.state === "ready" ? "Ready." : ""), Boolean(session.error));
      }
      if (session.agent?.instruction !== previous?.agent?.instruction || session.recording?.id !== previous?.recording?.id) {
        agent.acknowledge(session);
      }
    } else {
      cancelInput();
      showStatus("");
      setupPlaceholder();
    }
    viewer.update(session);
  }
  refresh();
}

async function startTask() {
  if (load.disabled || load.hidden) return;
  window.scrollTo(0, 0);
  showStatus("");
  viewer.showPlaceholder("Loading task", "Waiting for the first camera frame.");
  await client.start(catalog.launch(manual.mode));
}

async function stopTask() {
  cancelInput();
  const released = await client.stop(catalog.profile?.remote);
  if (released) catalog.showRuntime();
  return released;
}

function leaveSimulator() {
  cancelInput();
  viewer.cancelGesture();
  client.hide();
  refresh();
}

function dataLink() {
  const params = new URLSearchParams(location.hash.slice(1));
  return params.get("view") === "data-engine" ? params : null;
}

async function openData(link) {
  try {
    dataLoading ??= import("./data_engine.js");
    const { createDataEngine } = await dataLoading;
    if (activeView !== "data") return;
    dataEngine ??= createDataEngine(dataView);
    await dataEngine.open(link);
  } catch (error) {
    dataLoading = null;
    if (!dataEngine) dataView.textContent = error.message;
  }
}

function showView(view) {
  if (view === activeView) return;
  const previous = activeView;
  activeView = view;
  for (const [name, tab] of Object.entries(tabs)) tab.setAttribute("aria-pressed", String(view === name));
  window.scrollTo(0, 0);
  simulator.hidden = view !== "simulator";
  playback.hidden = view !== "recordings";
  dataView.hidden = view !== "data";
  if (previous === "simulator") leaveSimulator();
  if (previous === "recordings") document.dispatchEvent(new Event("leave-recordings"));
  if (previous === "data") {
    dataEngine?.close();
    if (dataLink()) history.replaceState(null, "", location.pathname + location.search);
  }
  if (view === "data") {
    openData(dataLink());
    return;
  }
  if (view === "recordings") {
    document.dispatchEvent(new Event("refresh-takes"));
    return;
  }
  if (catalog.hasProfiles) catalog.show();
  else catalog.load();
  if (!client.current && !client.starting) setupPlaceholder();
  refresh();
}

async function beforeRestore(session) {
  catalog.select({
    profile: session.profile, task: session.taskId,
    options: new Map(Object.entries(session.launchOptions || {}).map(([key, value]) => [key, String(value)])),
  });
  if (activeView !== "simulator" && !selectedTab) showView("simulator");
  else if (!catalog.hasProfiles) catalog.load();
  else catalog.show();
  await catalog.loading;
}

for (const [view, tab] of Object.entries(tabs)) {
  tab.addEventListener("click", () => {
    selectedTab = true;
    showView(view);
  });
}

load.addEventListener("click", startTask);
stop.addEventListener("click", stopTask);
reset.addEventListener("click", () => {
  cancelInput();
  viewer.resetViewerState();
  client.send({ action: "reset" });
});
evaluate.addEventListener("click", () => {
  clearMotion();
  client.send({ action: "evaluate" });
});
reconnect.addEventListener("click", async () => {
  if (!await stopTask() || simulator.hidden) return;
  await catalog.load(true);
  if (!simulator.hidden) await startTask();
});
window.addEventListener("hashchange", () => {
  if (dataLink() && !tabs.data.hidden) {
    selectedTab = true;
    if (activeView === "data") openData(dataLink());
    else showView("data");
    return;
  }
  if (client.occupied || !catalog.restoreLink()) return;
  if (simulator.hidden) showView("simulator");
  else catalog.show();
});
document.addEventListener("visibilitychange", () => {
  if (activeView === "data" && document.hidden) dataEngine?.pause();
  if (document.hidden) leaveSimulator();
  else refresh();
});
window.addEventListener("pagehide", leaveSimulator);
window.addEventListener("pagehide", () => dataEngine?.close());
window.addEventListener("pageshow", event => {
  if (event.persisted && activeView === "data") openData(dataLink());
});

async function initialize() {
  try {
    const dashboard = await request("/api/dashboard", { timeout: 4000 });
    if (dashboard?.apiVersion !== 2) throw new Error("Restart the Alpha Gym dashboard and reload this page.");
    if (dashboard.recordingsOnly) {
      tabs.simulator.hidden = true;
      tabs.data.hidden = true;
      if (activeView === "data") showView("recordings");
      build.textContent = "Playback only · Install Alpha Gym to enable simulation.";
      return;
    }
    const { agentModel, agentEffort } = dashboard.runtime || {};
    build.textContent = [`Build ${dashboard.build}`, [agentModel, agentEffort].filter(Boolean).join(" · ")]
      .filter(Boolean).join(" · ");
    if (dataLink() && !selectedTab) {
      selectedTab = true;
      showView("data");
    }
    await client.restore();
    if (!selectedTab) showView("simulator");
  } catch (error) {
    build.textContent = error.message;
  } finally {
    build.hidden = false;
  }
}

initialize();
