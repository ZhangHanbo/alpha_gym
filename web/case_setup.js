import { request } from "./live_transport.js";
import { readableConnectionError } from "./session_controls.js";

export function selectHasValue(select, value) {
  return Array.from(select.options).some((option) => option.value === value);
}

export function groupedOptions(items) {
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

export function caseSetup({ view, hasSession, onStatus, onFailure, onChange, onControlChange, onSetup }) {
  const robotSelect = document.querySelector("#simulator-robot");
  const profileSelect = document.querySelector("#simulator-profile");
  const taskSearchField = document.querySelector("#task-search-field");
  const taskSearch = document.querySelector("#task-search");
  const taskSelect = document.querySelector("#simulator-task");
  const taskDetail = document.querySelector("#simulator-task-detail");
  const taskLabel = document.querySelector("#simulator-task-label");
  const taskId = document.querySelector("#simulator-task-id");
  const launchFields = document.querySelector("#simulator-launch-fields");
  const runtimeNote = document.querySelector("#simulator-runtime");
  const refreshRuntimes = document.querySelector("#refresh-runtimes");
  const runtimeDetail = document.querySelector("#runtime-detail");
  const workspaceSelections = new Map();
  const maniskillProfiles = new Set(["tabletop", "uplook", "fetch"]);
  const categoryLabels = { playground: "Playgrounds", benchmark: "Benchmarks" };
  const runtimeStates = { unavailable: "Unavailable", configured: "Configured", ready: "Ready" };
  let profiles = [];
  let maniskillRuntime;
  let benchmarkRuntime;
  let profileLoad;
  let selectedProfile;
  let tasks = [];
  let selectedTask;
  let launchInputs = [];

  function robotFor(profile) {
    return profile.robot || { id: profile.id, label: profile.label };
  }

  function runtimeError() {
    if (!selectedProfile) {
      return "";
    }
    if (selectedProfile.shared) {
      const runtime = selectedProfile.runtime;
      return runtime?.error || selectedTask?.runtime?.error ||
        (runtime?.state === "unavailable" ? runtime.detail || "Runtime unavailable" : "");
    }
    const fallback = maniskillProfiles.has(selectedProfile.id) ? maniskillRuntime : benchmarkRuntime;
    return (selectedProfile.runtime || fallback)?.error || "";
  }

  function showRuntimeStatus() {
    const fallback = maniskillProfiles.has(selectedProfile?.id) ? maniskillRuntime : benchmarkRuntime;
    const runtime = selectedProfile && (selectedTask?.runtime || selectedProfile.runtime || fallback);
    const error = runtimeError();
    const worker = runtime?.workerCase;
    const layout = worker?.archiveSha256 && worker.instance;
    const workerCase = layout
      ? [`Layout ${worker.instance.replaceAll("_", " ")}`]
      : [worker?.taskId, worker?.split, worker?.instance == null ? "" : `Instance ${worker.instance}`];
    const detail = runtime?.detail || error || "";
    const reason = readableConnectionError(error || (worker ? "" : detail));
    runtimeDetail.hidden = !error || detail === reason;
    runtimeDetail.open = false;
    runtimeDetail.querySelector("p").textContent = runtimeDetail.hidden ? "" : detail;
    refreshRuntimes.textContent = selectedProfile?.remote ? "Recheck worker" : "Recheck runtime";
    const parts = [runtimeStates[runtime?.state] || (error ? "Unavailable" : ""), reason, ...workerCase];
    runtimeNote.textContent = parts.filter(Boolean).join(" · ");
    runtimeNote.hidden = !runtimeNote.textContent;
    if (!hasSession()) {
      onStatus("");
      onSetup();
    }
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

  function launchValues() {
    return new Map(launchInputs.map(({ spec, input }) => [spec.name, input.value]));
  }

  function showLaunchFields(previous = launchValues()) {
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

  function updateTaskChoice(previousOptions) {
    const nextTask = tasks.find((task) => task.id === taskSelect.value);
    if (nextTask !== selectedTask) {
      launchInputs = [];
    }
    selectedTask = nextTask;
    taskLabel.textContent = selectedTask?.label !== selectedTask?.id ? (selectedTask?.label || "") : "";
    taskId.textContent = selectedTask?.id || "";
    showLaunchFields(previousOptions);
    onControlChange();
    showRuntimeStatus();
  }

  function filterTasks(previous = taskSelect.value, previousOptions) {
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
    updateTaskChoice(taskSelect.value === previous ? previousOptions : undefined);
  }

  function updateProfile(selection = {}) {
    selectedProfile = profiles.find((profile) => profile.id === profileSelect.value);
    tasks = selectedProfile?.tasks || [];
    selectedTask = undefined;
    launchInputs = [];
    taskSearch.value = selection.search || "";
    taskSearchField.hidden = tasks.length < 2 && !tasks.some((task) => task.fields?.some(
      (field) => field.choices?.length > 7,
    ));
    const worker = selectedProfile?.runtime?.workerCase;
    const workerTask = worker?.taskId;
    const useWorker = workerTask && (!selection.task || selection.task === workerTask);
    const defaults = useWorker && new Map([["split", worker.split], ["instance", worker.instance]]);
    filterTasks(selection.task || workerTask || "", selection.options ?? (defaults || undefined));
    onChange();
  }

  function workspaceProfiles() {
    return view() === "record" ? profiles.filter((profile) => profile.shared) : profiles;
  }

  function updateRobot(selection = { profile: profileSelect.value }) {
    const available = workspaceProfiles().filter(
      (profile) => !robotSelect.value || robotFor(profile).id === robotSelect.value,
    );
    const entries = [...available.filter((profile) => profile.shared), ...available.filter((profile) => !profile.shared)];
    const options = groupedOptions(entries.map((profile) => ({
      ...profile,
      group: categoryLabels[profile.category] || "Existing Simulations",
    })));
    profileSelect.replaceChildren(...(options.length ? options : [new Option("No environments available", "")]));
    if (selectHasValue(profileSelect, selection.profile)) {
      profileSelect.value = selection.profile;
    }
    updateProfile(profileSelect.value === selection.profile ? selection : {});
  }

  function showProfileSelectors() {
    const selection = workspaceSelections.get(view()) || {};
    const robots = new Map(workspaceProfiles().map((profile) => {
      const robot = robotFor(profile);
      return [robot.id, robot];
    }));
    robotSelect.replaceChildren(new Option("All robots", ""), ...groupedOptions(robots.values()));
    robotSelect.value = selectHasValue(robotSelect, selection.robot) ? selection.robot : "";
    updateRobot(selection);
  }

  function loadProfiles(refresh = false) {
    if (profileLoad || (!refresh && profiles.length > 0)) {
      return profileLoad;
    }
    if (refresh && view() !== "recordings") {
      rememberSelection();
    }
    profileLoad = fetchProfiles(refresh);
    onControlChange();
    return profileLoad;
  }

  async function fetchProfiles(refresh) {
    onStatus("Loading environments…");
    try {
      const result = await request(`/api/live/profiles${refresh ? "?refresh=1" : ""}`, { timeout: 45000 });
      if (!Array.isArray(result.profiles) || result.profiles.length === 0) {
        throw new Error("No live environments were returned.");
      }
      profiles = result.profiles;
      maniskillRuntime = result.runtime;
      benchmarkRuntime = result.benchmarkRuntime;
      if (view() !== "recordings") {
        showProfileSelectors();
      }
    } catch (error) {
      profiles = [];
      selectedProfile = undefined;
      selectedTask = undefined;
      launchInputs = [];
      robotSelect.replaceChildren(new Option("Robots unavailable", ""));
      profileSelect.replaceChildren(new Option("Environments unavailable", ""));
      taskSelect.replaceChildren(new Option("Tasks unavailable", ""));
      onFailure(error.status === 404
        ? "Start the Alpha Gym server with python3 -m tools.replay_server to use live control."
        : error.message);
    } finally {
      profileLoad = undefined;
      onControlChange();
    }
  }

  function rememberSelection() {
    workspaceSelections.set(view(), {
      robot: robotSelect.value,
      profile: profileSelect.value,
      task: taskSelect.value,
      search: taskSearch.value,
      options: launchValues(),
    });
  }

  function lock(occupied) {
    taskDetail.hidden = occupied || !taskSelect.value;
    robotSelect.disabled = occupied || profiles.length === 0;
    profileSelect.disabled = occupied || !selectedProfile;
    taskSearch.disabled = occupied;
    taskSelect.disabled = occupied || taskSelect.options.length < 2;
    refreshRuntimes.disabled = occupied || Boolean(profileLoad);
    updateLaunchFieldVisibility(occupied);
  }

  function unavailable() {
    const requiresTask = selectedProfile?.shared || tasks.length > 0;
    return Boolean(profileLoad) || !selectedProfile || (requiresTask && !selectedTask) ||
      Boolean(runtimeError()) ||
      launchInputs.some(({ input }) => !input.disabled && (!input.validity.valid || (input.required && !input.value.trim())));
  }

  function launch(preview, controlMode) {
    const body = { profile: profileSelect.value, taskId: taskSelect.value || undefined };
    if (selectedProfile.shared) {
      if (preview) {
        body.preview = true;
      }
      body.options = Object.fromEntries(launchInputs.flatMap((entry) => {
        const value = fieldValue(entry);
        return entry.input.disabled || value === undefined ? [] : [[entry.spec.name, value]];
      }));
      // Pin the layout shown in this tab even if another tab refreshed the catalog.
      if (body.profile === "playground.autolife" && body.taskId === "mobile_push" && !launchInputs.length) {
        const worker = selectedProfile.runtime.workerCase;
        body.options = { instance_id: worker.instance, archive_sha256: worker.archiveSha256 };
      }
    } else {
      body.controlMode = controlMode;
    }
    return body;
  }

  refreshRuntimes.addEventListener("click", () => loadProfiles(true));
  robotSelect.addEventListener("change", () => updateRobot());
  profileSelect.addEventListener("change", () => updateProfile());
  taskSearch.addEventListener("input", () => filterTasks());
  taskSelect.addEventListener("change", () => updateTaskChoice());
  launchFields.addEventListener("input", onControlChange);
  launchFields.addEventListener("change", onControlChange);

  return {
    lock, unavailable, launch,
    get problem() { return readableConnectionError(runtimeError()); },
    get profile() { return selectedProfile; },
    get task() { return selectedTask; },
    get hasProfiles() { return profiles.length > 0; },
    get loading() { return profileLoad; },
    get summary() {
      return launchInputs.filter(({ field }) => !field.hidden).map(({ spec, input }) => {
        if (spec.name === "archive_sha256") return "";
        return input.selectedOptions?.[0]?.textContent || (input.value && `${spec.label} ${input.value}`);
      });
    },
    supportsAgent() {
      const capability = selectedTask?.agent;
      const needs = capability?.when;
      return capability?.available && (!needs ||
        launchInputs.some((entry) => entry.spec.name === needs.field && fieldValue(entry) === needs.value));
    },
    select(workspace, values) { workspaceSelections.set(workspace, values); },
    load: loadProfiles,
    show: showProfileSelectors,
    remember: rememberSelection,
    showRuntime: showRuntimeStatus,
  };
}
