import { request } from "./live_transport.js";
import { readableConnectionError } from "./session.js";
import { launchForm, groupedOptions, selectHasValue } from "./case_fields.js";

const composeId = "franka_dual_pnp_compose/v1";
const examples = new Set(["tabletop", "uplook", "fetch"]);
const variants = {
  block_transfer: "dual-franka",
  composition: "dual-franka-composition",
  t08: "dual-flexiv-t08",
};
const runtimeStates = { unavailable: "Unavailable", configured: "Configured", ready: "Ready", checking: "Checking" };

function text(value) {
  return String(value || "").replaceAll("_", " ");
}

function title(value) {
  return text(value).replace(/^./, (first) => first.toUpperCase());
}

function element(tag, content, className) {
  const node = document.createElement(tag);
  node.textContent = content;
  if (className) node.className = className;
  return node;
}

function searchText(value) {
  return text(value).toLowerCase().replace(/[./-]+/g, " ").trim();
}

function suiteLabel(suite) {
  return ({ "10": "Long", "90": "LIBERO-90" })[suite] || title(suite);
}

function searchIndex(task) {
  const number = task.suite && task.id.split("/").pop().padStart(2, "0");
  return searchText([task.id, task.label, task.instruction, task.native_name, task.group, task.scene, task.suite, suiteLabel(task.suite), number,
    task.family, task.split, task.category, task.perturbation, ...task.rooms || [], ...task.task_sets || []].join(" "));
}

function taskBrowser(onSelect) {
  const list = document.querySelector("#simulator-task");
  const search = document.querySelector("#task-search");
  const facets = document.querySelector("#task-filters");
  const count = document.querySelector("#task-count");
  const empty = document.querySelector("#task-empty");
  const pages = document.querySelector("#task-pages");
  const back = document.querySelector("#previous-tasks");
  const forward = document.querySelector("#next-tasks");
  const pageSize = 100;
  let pageStart = 0;
  let tasks = [];
  let visible = [];
  let active;
  let free;
  let filters;
  let hasPresets;
  let protocol;

  function choose(next, previousOptions) {
    active = next;
    const previous = list.querySelector('[aria-selected="true"]');
    if (previous) previous.setAttribute("aria-selected", "false");
    const index = visible.indexOf(active);
    if (index >= 0 && (index < pageStart || index >= pageStart + pageSize)) renderPage(index);
    const item = list.children[index - pageStart];
    if (item) {
      item.setAttribute("aria-selected", "true");
      list.setAttribute("aria-activedescendant", item.id);
      // Keep the workspace and the page at their current scroll position.
      const top = item.offsetTop;
      const bottom = top + item.offsetHeight;
      if (top < list.scrollTop) list.scrollTop = top;
      else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
    } else {
      list.removeAttribute("aria-activedescendant");
    }
    onSelect(active, previousOptions);
  }

  function refresh(preferred = active?.id, previousOptions) {
    const words = searchText(search.value).split(/\s+/);
    visible = tasks.filter((task) => {
      const matched = [...filters].every(([name, selected]) => {
        if (name === "preset") return (task.preset === "composition") === (selected === "composition");
        if (name === "task_sets" || name === "rooms") return task[name]?.includes(selected);
        return task[name] === selected;
      });
      if (!matched || !words[0]) return matched;
      const index = searchIndex(task);
      return words.every((word) => index.includes(word));
    });
    const total = protocol ? tasks.filter((task) => task.split === filters.get("split")).length : tasks.length;
    count.textContent = visible.length === total ? String(total) : `${visible.length} of ${total}`;
    empty.hidden = Boolean(visible.length);
    empty.textContent = free ? "Free control" : tasks.length ? "No matching tasks. Try another filter or search." : "No tasks available.";
    list.hidden = !visible.length;
    const index = Math.max(0, visible.findIndex((task) => task.id === preferred));
    renderPage(index);
    const next = visible[index];
    choose(next, next?.id === preferred ? previousOptions : undefined);
  }

  function renderPage(index) {
    pageStart = Math.floor(index / pageSize) * pageSize;
    const end = Math.min(visible.length, pageStart + pageSize);
    pages.hidden = visible.length <= pageSize;
    back.disabled = pageStart === 0;
    forward.disabled = end === visible.length;
    document.querySelector("#task-range").textContent = `${pageStart + 1}–${end} of ${visible.length}`;
    list.replaceChildren(...visible.slice(pageStart, end).map((task, offset) => {
      const index = pageStart + offset;
      const item = element("div", "");
      item.id = "task-row-" + index;
      item.setAttribute("role", "option");
      item.setAttribute("aria-selected", "false");
      item.dataset.task = task.id;
      item.setAttribute("aria-posinset", String(index + 1));
      item.setAttribute("aria-setsize", String(visible.length));
      item.append(element("strong", task.label || task.id));
      const meta = [task.id, text(task.scene), title(task.split), title(task.family), task.exploration_only ? "Exploration only" : ""];
      item.append(element("small", meta.filter(Boolean).join("  ·  ")));
      item.addEventListener("click", () => {
        list.focus({ preventScroll: true });
        choose(task);
      });
      return item;
    }));
    list.scrollTop = 0;
  }

  back.addEventListener("click", () => choose(visible[pageStart - pageSize]));
  forward.addEventListener("click", () => choose(visible[pageStart + pageSize]));

  function showFilters() {
    const nodes = [];
    function add(name, label, choices, allowAll = true) {
      const field = element("div", "", "simulator-field");
      const select = document.createElement("select");
      select.id = "filter-" + name;
      const caption = element("label", label);
      caption.htmlFor = select.id;
      if (allowAll) select.append(new Option("All", ""));
      select.append(...groupedOptions(choices));
      if (filters.has(name) && selectHasValue(select, filters.get(name))) select.value = filters.get(name);
      select.addEventListener("change", () => {
        if (select.value) filters.set(name, select.value);
        else filters.delete(name);
        if (name === "preset") {
          filters.delete("split");
          filters.delete("family");
          search.value = "";
          showFilters();
          document.querySelector("#filter-preset").focus({ preventScroll: true });
        }
        refresh();
      });
      field.append(caption, select);
      nodes.push(field);
    }

    if (hasPresets) {
      add("preset", "Preset", [{ id: "basic", label: "Basic tasks" }, { id: "composition", label: "Composition" }], false);
    }
    const labels = {
      suite: "Suite", perturbation: "Perturbation", task_sets: "Task set", category: "Category",
      split: "Split", family: "Family", rooms: "Room", scene: "Scene",
    };
    for (const [name, label] of Object.entries(labels)) {
      if (hasPresets && filters.get("preset") !== "composition") continue;
      if (name === "scene" && tasks.some((task) => task.suite)) continue;
      const values = [...new Set(tasks.flatMap((task) => task[name] || []))];
      if (values.length < 2) continue;
      add(name, label, values.map((id) => ({ id, label: name === "suite" ? suiteLabel(id) : title(id) })), !protocol || name !== "split");
    }
    facets.replaceChildren(...nodes);
    facets.hidden = !nodes.length;
  }

  list.addEventListener("keydown", (event) => {
    const index = visible.indexOf(active);
    const keys = {
      ArrowDown: index + 1, ArrowUp: index - 1, Home: 0, End: visible.length - 1,
      PageDown: index + 5, PageUp: index - 5,
    };
    if (!Object.hasOwn(keys, event.key) || !visible.length) return;
    event.preventDefault();
    choose(visible[Math.max(0, Math.min(visible.length - 1, keys[event.key]))]);
  });
  search.addEventListener("input", () => refresh());
  search.addEventListener("keydown", (event) => {
    if (["Enter", "ArrowDown"].includes(event.key) && visible.length) {
      event.preventDefault();
      list.focus({ preventScroll: true });
    }
  });

  return {
    show(profile, selection = {}) {
      tasks = profile?.tasks || [];
      free = !profile?.shared && tasks.length === 0;
      active = undefined;
      filters = new Map(selection.filters);
      protocol = profile?.id === composeId;
      if (protocol) {
        const selectedSplit = tasks.find((task) => task.id === selection.task)?.split;
        filters.set("split", selectedSplit || filters.get("split") || "dev");
      }
      hasPresets = tasks.some((task) => task.preset === "composition") && tasks.some((task) => task.preset !== "composition");
      if (hasPresets) {
        filters.set("preset", selection.task?.startsWith("composition/") ? "composition" : filters.get("preset") || "basic");
      }
      search.value = selection.search || "";
      document.querySelector("#task-search-field").hidden = tasks.length < 2;
      showFilters();
      refresh(selection.task, selection.options);
    },
    get selection() { return { task: active?.id, search: search.value, filters: new Map(filters) }; },
  };
}

// Both historical #view=live and #view=record links describe this same case.
// No link can start a simulation, recording or agent run.
function readLink() {
  const params = new URLSearchParams(location.hash.slice(1));
  if (!params.has("profile") && ["simulator", "live", "record"].includes(params.get("view"))) return {};
  if (!params.has("profile")) return;
  const options = new Map();
  for (const [key, value] of params) {
    if (key.startsWith("option.")) options.set(key.slice(7), value);
  }
  return { profile: params.get("profile"), task: params.get("task"), options, fromLink: true };
}

function linkFor({ profile, taskId, options = {} }) {
  const url = new URL(location.href);
  const params = new URLSearchParams({ view: "simulator", profile });
  if (taskId) params.set("task", taskId);
  for (const [key, value] of Object.entries(options)) params.set("option." + key, String(value));
  url.hash = params.toString();
  return url.href;
}

async function downloadCases(body) {
  const response = await fetch("/api/catalog/export", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.error || "Couldn’t export the selected task.");
  }
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.download = `${body.profile}-${body.taskId}.jsonl`.replaceAll("/", "-");
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

export function caseSetup({ hasSession, onStatus, onFailure, onChange, onSetup }) {
  const environmentList = document.querySelector("#environment-list");
  const exampleList = document.querySelector("#simulator-examples");
  const categoryButtons = document.querySelectorAll("#catalog-kind button");
  const taskSection = document.querySelector("#task-browser");
  const taskDetail = document.querySelector("#simulator-task-detail");
  const advanced = document.querySelector("#case-advanced");
  const variant = document.querySelector("#legacy-variant");
  const variantField = document.querySelector("#legacy-variant-field");
  const refresh = document.querySelector("#refresh-runtimes");
  const layouts = document.querySelector("#refresh-layouts");
  const runtimeNote = document.querySelector("#simulator-runtime");
  const runtimeDetail = document.querySelector("#runtime-detail");
  const feedback = document.querySelector("#case-feedback");
  const caseTools = document.querySelector("#case-tools");
  const byCollection = new Map();
  let pendingSelection = readLink();

  function persistSelection() {
    if (hasSession() || !selected || !form.valid || (!task && selected.tasks?.length)) return;
    // Old worker-bound profiles can contain internal archive fields.
    if (selected.shared && !selected.location) return;
    const url = linkFor(launch());
    if (url !== location.href) history.replaceState(history.state, "", url);
  }

  const form = launchForm(() => {
    feedback.textContent = "";
    onChange();
    persistSelection();
  });
  const browser = taskBrowser(selectTask);
  let profiles = [];
  let profileLoad;
  let selected;
  let task;
  let legacy;
  let legacyTask;
  let probe;
  let occupied = false;

  function runtime() {
    return legacy ? legacy.runtime : task?.runtime || selected?.runtime;
  }

  function runtimeError() {
    const status = runtime();
    return status?.error || (status?.state === "unavailable" ? status.detail || "Runtime unavailable" : "");
  }

  function showRuntimeStatus() {
    const status = runtime();
    const error = runtimeError();
    const worker = status?.workerCase;
    const workerCase = worker?.archiveSha256 && worker.instance
      ? [`Layout ${text(worker.instance)}`]
      : [worker?.taskId, worker?.split, worker?.instance == null ? "" : `Instance ${worker.instance}`];
    const detail = status?.detail || error || "";
    const reason = readableConnectionError(error || (worker ? "" : detail));
    runtimeDetail.hidden = !error || detail === reason;
    runtimeDetail.open = false;
    runtimeDetail.querySelector("p").textContent = runtimeDetail.hidden ? "" : detail;
    refresh.textContent = selected?.remote ? "Recheck worker" : "Recheck runtime";
    const state = status?.state;
    const label = error ? "Unavailable" : state === "checking" ? "Checking runtime…" : runtimeStates[state];
    runtimeNote.textContent = [reason || label, ...workerCase].filter(Boolean).join(" · ");
    runtimeNote.hidden = !runtimeNote.textContent;
    runtimeNote.dataset.state = error ? "unavailable" : state || "";
    document.querySelector("#runtime-box").hidden = hasSession() || (!selected?.shared && !status);
    if (!hasSession()) {
      onStatus("");
      onSetup();
    }
  }

  function updateCard(card, entry) {
    const status = entry.runtime;
    const state = status?.state;
    const badge = card.querySelector(".card-runtime");
    badge.dataset.state = state || "unknown";
    badge.textContent = [entry.location || "Local", runtimeStates[state]].filter(Boolean).join(" · ");
  }

  async function checkRuntime(force = false) {
    const entry = selected;
    if (!entry?.location || hasSession() || legacy || (!force && entry.runtime && entry.runtime.state !== "checking")) return;
    probe?.abort();
    probe = new AbortController();
    const { signal } = probe;
    entry.runtime = { state: "checking" };
    const card = environmentList.querySelector('[aria-pressed="true"]');
    if (card) updateCard(card, entry);
    showRuntimeStatus();
    onChange();
    const params = new URLSearchParams({ profile: entry.id });
    if (force) params.set("refresh", "1");
    try {
      const result = await request("/api/catalog/runtime?" + params, { signal, timeout: 45000 });
      if (!signal.aborted) entry.runtime = result;
    } catch (error) {
      if (!signal.aborted) entry.runtime = { state: "unavailable", error: error.message };
    }
    if (signal.aborted || entry !== selected) return;
    if (card) updateCard(card, entry);
    if (!hasSession()) showRuntimeStatus();
    onChange();
  }

  function environmentCard(entry) {
    const button = element("button", "", "environment-card");
    button.type = "button";
    button.dataset.profile = entry.id;
    button.setAttribute("aria-pressed", String(selected === entry));
    const counts = entry.tasks?.length || 0;
    const robot = entry.robot?.label;
    const heading = element("strong", entry.label);
    const badge = element("span", "", "card-runtime");
    if (entry.id.startsWith("explore/")) heading.append(element("small", "Exploration", "explore-label"));
    const meta = element("span", [robot, counts + (counts === 1 ? " task" : " tasks")].filter(Boolean).join(" · "));
    if (entry.id === composeId) {
      const splitCount = (split) => entry.tasks.filter((task) => task.split === split)
        .reduce((total, task) => total + task.instances, 0).toLocaleString("en-US");
      const perSplit = entry.tasks.filter((task) => task.split === "dev").length;
      meta.textContent = `${perSplit} tasks per split · ${splitCount("eval")} eval + ${splitCount("dev")} dev`;
      button.title = robot;
    }
    button.append(heading, meta, badge);
    updateCard(button, entry);
    button.addEventListener("click", () => {
      if (selected === entry) return;
      chooseProfile(entry);
      environmentList.querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
    });
    return button;
  }

  function showCards(entries) {
    const category = selected?.category || "playground";
    for (const button of categoryButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.category === category));
      button.disabled = !entries.some((profile) => profile.category === button.dataset.category);
    }
    environmentList.replaceChildren(...entries.filter((entry) => entry.category === category).map(environmentCard));
    const activeCard = environmentList.querySelector('[aria-pressed="true"]');
    if (activeCard) environmentList.scrollLeft = activeCard.offsetLeft - environmentList.offsetLeft;
    const examplesAvailable = entries.filter((entry) => examples.has(entry.id));
    exampleList.hidden = !examplesAvailable.length || category === "benchmark";
    if (!exampleList.hidden) {
      const select = document.createElement("select");
      select.setAttribute("aria-label", "ManiSkill example");
      select.append(new Option("ManiSkill examples", ""), ...groupedOptions(examplesAvailable));
      select.options[0].disabled = true;
      if (examples.has(selected?.id)) select.value = selected.id;
      select.addEventListener("change", () => chooseProfile(entries.find((entry) => entry.id === select.value)));
      exampleList.replaceChildren(select);
    } else {
      exampleList.replaceChildren();
    }
  }

  function variantFor(entry) {
    if (!entry || !["dual_franka", "dual_flexiv"].includes(selected.id)) return;
    const id = variants[entry.preset || entry.id];
    const profile = profiles.find((item) => item.id === id);
    const legacyId = entry.id.replace(/^composition\//, "");
    const match = profile?.tasks.find((item) => item.id === legacyId) ||
      (profile?.tasks.length === 1 ? profile.tasks[0] : undefined);
    if (match) return { profile, task: match };
  }

  function selectTask(next, options) {
    const previous = task === next ? form.values() : undefined;
    task = next;
    feedback.textContent = "";
    layouts.hidden = !task?.can_index;
    const alternative = variantFor(task);
    variantField.hidden = !alternative;
    if (alternative) {
      variant.replaceChildren(new Option("Native", ""), new Option(alternative.profile.label, alternative.profile.id));
    }
    if (!alternative || legacy !== alternative.profile) legacy = legacyTask = undefined;
    if (legacy) {
      variant.value = legacy.id;
      legacyTask = alternative.task;
    }
    taskDetail.hidden = !task;
    document.querySelector("#simulator-task-label").textContent = task?.instruction || task?.label || "";
    document.querySelector("#simulator-task-id").textContent = task?.id || "";
    const context = [task?.scene, ...(task?.rooms || []), task?.horizon ? `${task.horizon} steps` : "",
      task?.exploration_only ? "Exploration only" : ""];
    if (selected.id.startsWith("explore/")) context.push("Custom reset");
    if (task?.train_start != null) context.push("Reporting uses public test IDs 0–9");
    document.querySelector("#simulator-task-context").textContent = context.filter(Boolean).map(text).join(" · ");
    form.render(legacy ? null : task, options ?? previous);
    advanced.hidden = !(form.hasAdvanced || alternative || !selected.shared);
    showRuntimeStatus();
    onChange();
    persistSelection();
    if (!selected.runtime) checkRuntime();
  }

  function catalogProfiles() {
    return profiles.filter((entry) => entry.shared || examples.has(entry.id));
  }

  function chooseProfile(profile, selection = {}) {
    if (probe && selected?.runtime?.state === "checking") {
      probe.abort();
      delete selected.runtime;
    }
    selected = profile;
    task = legacy = legacyTask = undefined;
    advanced.open = false;
    if (selection.variant) legacy = profiles.find((entry) => entry.id === selection.variant);
    showCards(catalogProfiles());
    const worker = selected.runtime?.workerCase;
    if (worker?.taskId && !selection.task) {
      selection = { ...selection, task: worker.taskId, options: new Map([["split", worker.split], ["instance", worker.instance]]) };
    }
    browser.show(selected, selection);
  }

  function currentSelection() {
    if (!selected) return;
    return { profile: selected.id, variant: legacy?.id, ...browser.selection, options: form.values() };
  }

  function showProfiles() {
    if (selected && !pendingSelection) return;
    const entries = catalogProfiles();
    let selection = pendingSelection || {};
    pendingSelection = undefined;
    const preset = Object.keys(variants).find((name) => variants[name] === selection.profile);
    if (preset) {
      selection = {
        variant: selection.profile,
        profile: preset === "t08" ? "dual_flexiv" : "dual_franka",
        task: preset === "composition" ? "composition/" + selection.task : preset,
      };
    }
    const match = entries.find((entry) => entry.id === selection.profile);
    if (!entries.length) throw new Error("No simulator environments are available.");
    chooseProfile(match || entries[0], match ? selection : {});
    const applied = form.options();
    const changed = selection.fromLink &&
      [...selection.options].some(([key, value]) => String(applied[key]) !== value);
    if (selection.profile && (!match || changed || (selection.task && selection.task !== task?.id))) {
      feedback.dataset.error = "true";
      feedback.textContent = "This case is no longer listed. Choose an available task.";
    }
  }

  async function fetchProfiles(refresh) {
    onStatus("Loading environments…");
    try {
      const result = await request("/api/live/profiles?catalog=1" + (refresh ? "&refresh=1" : ""), { timeout: 45000 });
      if (!result.profiles?.length) throw new Error("No live environments were returned.");
      profiles = result.profiles;
      for (const entry of profiles) {
        if (!entry.shared) entry.runtime = examples.has(entry.id) ? result.runtime : result.benchmarkRuntime;
      }
      pendingSelection ??= currentSelection();
      showProfiles();
    } catch (error) {
      profiles = [];
      selected = task = undefined;
      environmentList.textContent = "Environments unavailable";
      onFailure(error.status === 404 ? "Start the Alpha Gym server with python3 -m tools.replay_server." : error.message);
    } finally {
      profileLoad = undefined;
      onChange();
    }
  }

  function load(refresh = false) {
    if (profileLoad || (!refresh && profiles.length)) return profileLoad;
    if (refresh && selected?.location && !legacy) return checkRuntime(true);
    profileLoad = fetchProfiles(refresh);
    onChange();
    return profileLoad;
  }

  function lock(busy) {
    occupied = busy;
    const catalogPanel = document.querySelector("#environment-browser");
    catalogPanel.inert = busy;
    taskSection.inert = busy;
    for (const control of catalogPanel.querySelectorAll("button, select")) {
      const category = control.dataset.category;
      control.disabled = busy || (category && !profiles.some((entry) => entry.category === category));
    }
    for (const control of taskSection.querySelectorAll("select, input")) control.disabled = busy;
    taskSection.querySelector('[role="listbox"]').setAttribute("aria-disabled", String(busy));
    variant.disabled = busy;
    refresh.disabled = busy || Boolean(profileLoad) || runtime()?.state === "checking";
    form.lock(busy);
    caseTools.hidden = !selected?.shared || !task || !selected?.location || Boolean(legacy) || busy || Boolean(task.runtime?.error);
    for (const button of caseTools.children) button.disabled = !form.valid;
  }

  function launch(controlMode) {
    const body = { profile: legacy?.id || selected.id, taskId: legacyTask?.id || task?.id };
    if (!selected.shared || legacy) return { ...body, controlMode };
    body.options = form.options();
    const worker = selected.runtime?.workerCase;
    if (body.profile === "playground.autolife" && body.taskId === "mobile_push" && worker?.archiveSha256 && !task.fields?.length) {
      body.options = { instance_id: worker.instance, archive_sha256: worker.archiveSha256 };
    }
    return body;
  }

  async function share(event) {
    const button = event.target.closest("button");
    if (!button || occupied) return;
    button.disabled = true;
    const body = launch();
    feedback.dataset.error = "false";
    try {
      if (button.id === "export-cases") {
        await downloadCases(body);
        feedback.textContent = "Cases downloaded as JSONL.";
      } else {
        const copyLink = button.id === "copy-link";
        const payload = copyLink ? linkFor(body) :
          JSON.stringify(await request("/api/catalog/resolve", { method: "POST", body }), null, 2);
        await navigator.clipboard.writeText(payload);
        feedback.textContent = copyLink ? "Setup link copied." : "Case JSON copied.";
      }
    } catch (error) {
      feedback.dataset.error = "true";
      feedback.textContent = error.message;
    } finally {
      button.disabled = !form.valid;
    }
  }

  for (const button of categoryButtons) {
    button.addEventListener("click", () => {
      if (button.getAttribute("aria-pressed") === "true") return;
      byCollection.set(selected.category || "playground", currentSelection());
      const last = byCollection.get(button.dataset.category);
      const candidates = catalogProfiles().filter((entry) => (entry.category || "playground") === button.dataset.category);
      const restored = candidates.find((entry) => entry.id === last?.profile);
      if (candidates.length) chooseProfile(restored || candidates[0], restored ? last : {});
    });
  }
  variant.addEventListener("change", () => {
    legacy = profiles.find((entry) => entry.id === variant.value);
    if (!legacy) legacyTask = undefined;
    selectTask(task);
  });
  layouts.addEventListener("click", async () => {
    if (occupied || !task?.can_index) return;
    const original = task;
    layouts.disabled = true;
    layouts.textContent = "Reading layouts…";
    try {
      const { count } = await request("/api/catalog/mobile-index", {
        method: "POST", body: { profile: "autolife" }, timeout: 65000,
      });
      if (hasSession() || occupied) return;
      await fetchProfiles(true);
      if (task?.can_index) {
        feedback.dataset.error = "false";
        feedback.textContent = `${count} verified layouts available.`;
      }
    } catch (error) {
      if (task === original && !hasSession()) {
        feedback.dataset.error = "true";
        feedback.textContent = error.message;
      }
    } finally {
      layouts.disabled = false;
      layouts.textContent = "Refresh layouts";
    }
  });
  refresh.addEventListener("click", () => load(true));
  caseTools.addEventListener("click", share);

  return {
    load, lock, launch, show: showProfiles,
    showRuntime() {
      showRuntimeStatus();
      checkRuntime();
    },
    get problem() { return readableConnectionError(runtimeError()); },
    get profile() { return legacy || selected; },
    get task() { return legacyTask || task; },
    get hasProfiles() { return profiles.length > 0; },
    get loading() { return profileLoad; },
    get summary() {
      const path = task?.suite
        ? [suiteLabel(task.suite), title(task.perturbation), task.id.split("/").pop().padStart(2, "0")]
        : task?.preset === "composition"
          ? [title(task.split), title(task.family), task.id.replace(/^composition\//, "")]
          : [task?.label || task?.id];
      return [...path, ...form.summary];
    },
    unavailable() {
      return Boolean(profileLoad || !selected || runtimeError() || runtime()?.state === "checking" ||
        ((selected.shared || selected.tasks?.length) && !task) || !form.valid);
    },
    supportsAgent() {
      if (legacy || !selected?.shared) return false;
      const capability = task?.agent;
      const needs = capability?.when;
      return Boolean(capability?.available && (!needs || form.options()[needs.field] === needs.value));
    },
    restoreLink() {
      const linked = readLink();
      if (!linked) return;
      if (linked.profile) pendingSelection = linked;
      else persistSelection();
      return "simulator";
    },
    select(values) { pendingSelection = values; },
  };
}
