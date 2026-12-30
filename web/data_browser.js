import { envName, esc, groupName, icon, iconButton, verdict } from "./data_ui.js";

const fields = [
  ["env", "Environment"], ["run", "Run"], ["role", "Role"], ["phase", "Phase"],
  ["profile", "Profile"], ["caseId", "Case ID"], ["status", "Outcome"], ["toolset", "Toolset"],
  ["arm", "Group"], ["member", "Scene member"],
];
const exportFiles = ["manifest.json", "samples.jsonl"];
const number = n => n.toLocaleString("en-US");
const count = (n, label) => `${number(n)} ${label}${n === 1 ? "" : "s"}`;
const compare = new Intl.Collator("en", { numeric: true }).compare;
const searchText = parts => parts.filter(Boolean).join(" ").toLowerCase();
const profileName = id => ({ robot_rgbd: "RGB-D", benchmark_rgb: "RGB" })[id] || id;

function indexCatalog(data) {
  // Task membership comes from the simulator identity. The original run remains
  // attached to each attempt, including different branches of the same case.
  const tasks = data.tasks.map(task => ({ ...task, rows: [] }));
  const exports = data.groups.filter(group => group.kind === "export").map(group => ({ ...group, rows: [], source: group }));
  const byId = new Map([...tasks, ...exports].map(group => [group.id, group]));
  for (const row of data.episodes) {
    const group = byId.get(row.kind === "raw" ? row.taskKey : row.groupId);
    const text = searchText([row.task, row.caseId, row.env, envName(row.env), row.run, row.path,
      row.producer, row.toolset, row.generated && "generated", row.instruction, row.view, row.role, row.phase, row.profile, profileName(row.profile), verdict(row),
      row.pairId, row.pairId && "pair " + row.pairOrdinal, row.arm && "group " + groupName(row.arm),
      row.member && "scene " + row.member, row.hasSegments && "controller",
      row.branch != null && "Branch " + row.branch]);
    group.rows.push({ row, text });
  }
  for (const task of tasks) {
    task.rows.sort(({ row:a }, { row:b }) =>
      compare(a.pairOrdinal, b.pairOrdinal) || compare(a.arm,b.arm) ||
      compare(a.member,b.member) || compare(a.caseId, b.caseId) || compare(a.run, b.run) || compare(a.path, b.path));
  }
  tasks.sort((a, b) => compare(a.rows[0].row.caseId, b.rows[0].row.caseId) || compare(a.task, b.task));
  return { raw: tasks, export: exports };
}

function matches({ row, text }, terms, filters) {
  for (const [field] of fields) {
    if (filters[field] && (field === "status" ? verdict(row) : row[field]) !== filters[field]) return false;
  }
  switch (filters.modality) {
    case "rgb": if (!row.hasFrames || row.profile !== "benchmark_rgb") return false; break;
    case "rgbd": if (!row.hasFrames || row.profile !== "robot_rgbd") return false; break;
    case "depth": if (!row.hasDepth) return false; break;
    case "mask": if (!row.hasMasks) return false; break;
    case "controller": if (!row.hasSegments) return false; break;
    case "none": if (row.hasFrames) return false; break;
  }
  return terms.every(term => text.includes(term));
}

function summary(group, rows, raw) {
  const shown = rows.length;
  const total = number(group.episodes);
  const amount = shown === group.episodes ? total : `${number(shown)}/${total}`;
  if (raw) {
    const successes = rows.filter(row => row.success === true).length;
    const rate = shown ? +(100 * successes / shown).toFixed(1) + "%" : "—";
    return `<summary title="${esc(group.env + " / " + group.task)}&#10;${successes} successes in ${shown} visible episodes · All visible phases">
      <span class="de-group-label"><strong>${esc(group.task || "Unspecified").replaceAll("/", "/<wbr>")}</strong>
        <small>${esc(envName(group.env))} · ${rate} success in view</small></span>
      <span class="de-count" title="Episodes">${amount}</span></summary>`;
  }
  const profile = profileName(group.profile);
  const release = group.manifest?.published ? "Published" : group.manifest?.diagnostic ? "Diagnostic" : "Research";
  return `<summary title="${esc(group.path)}&#10;${esc(group.profile)}">
    ${icon("folder")}<span class="de-group-label"><strong>${esc(group.name || group.path)}</strong>
    <small>${esc([group.view, profile, release].filter(Boolean).join(" · "))}</small>
    <small>${amount} episode${group.episodes === 1 ? "" : "s"} · ${count(group.samples, "sample")}</small></span></summary>`;
}

function episodeRow(item) {
  const raw = item.kind === "raw";
  const outcome = verdict(item);
  const branch = raw && item.branch != null ? `<b class="de-branch">Branch ${esc(item.branch)}</b>` : "";
  const mask = item.hasMasks ? '<b class="de-has-mask" title="Segment masks" aria-label="Has masks">M</b>' : "";
  const name = item.pairId ? `Pair ${item.pairOrdinal} · ${item.member}` : raw ? item.caseId || item.name : item.name;
  const detail = item.arm ? groupName(item.arm) : raw ? item.run : count(item.samples, "sample");
  const button = document.createElement("button");
  button.className = "de-episode";
  button.dataset.episode = item.id;
  button.dataset.outcome = outcome;
  button.title = [item.path, item.instruction, item.status].filter(Boolean).join("\n");
  const tag = item.phase === "branch" && !branch ? '<b class="de-branch">Branch</b>' : branch;
  button.innerHTML = `<span class="de-case">${esc(name)}${tag}${mask}</span>
    <span class="de-outcome"><i class="de-dot"></i>${outcome}</span>
    <small class="de-run">${esc(detail)}</small><small>${count(item.steps, "step")}</small>`;
  return button;
}

export function createBrowser(root, { select, refresh, openGroup }) {
  root.innerHTML = `
    <div class="de-browser-title">${icon("database")}<h2>Datasets</h2>${iconButton("refresh","refresh","Refresh catalog")}</div>
    <div class="de-browser-tools">
      <div class="de-segments">
        <button data-kind="raw" aria-pressed="true">Tasks <span></span></button>
        <button data-kind="export" aria-pressed="false">Exports <span></span></button>
      </div>
      <div class="de-search">${icon("search")}<input type="search" placeholder="Task, run, case ID…" aria-label="Search episodes">
        ${iconButton("filter","filter","Filter episodes")}</div>
      <div id="de-filters" hidden>
        ${fields.map(([field, label]) => `<select aria-label="${label}" data-filter="${field}"></select>`).join("")}
        <select aria-label="Available streams" data-filter="modality">
          <option value="">All streams</option><option value="rgb">RGB only</option><option value="rgbd">RGB-D</option>
          <option value="depth">Has depth</option><option value="mask">Has masks</option>
          <option value="controller">Controller segments</option>
          <option value="none">No frames</option>
        </select>
      </div>
      <div class="de-filter-summary"><span role="status"></span><button id="de-clear" hidden>Clear</button>
        ${iconButton("episode-prev","prev","Previous episode")}${iconButton("episode-next","next","Next episode")}
      </div>
    </div>
    <div class="de-tree"></div>
    <details id="de-problems" hidden><summary></summary><div></div></details>`;

  const find = selector => root.querySelector(selector);
  const tree = find(".de-tree");
  const search = find(".de-search input");
  const filters = find("#de-filters");
  const filterButton = find("#de-filter");
  const clear = find("#de-clear");
  const kindButtons = root.querySelectorAll("[data-kind]");
  const description = find('[role="status"]');
  const prev = find("#de-episode-prev"), next = find("#de-episode-next");
  const expanded = new Set();
  let catalog, selected, selectedGroup, selectedFile, kind = "raw", visible = [];

  function controls() {
    const index = visible.findIndex(row => row.id === selected?.id);
    const amount = number(visible.length);
    description.textContent = index < 0 ? count(visible.length, "episode") :
      `${number(index + 1)} / ${amount} episode${visible.length === 1 ? "" : "s"}`;
    prev.disabled = index <= 0;
    next.disabled = index + 1 >= visible.length;
    prev.onclick = () => select(visible[index - 1].id);
    next.onclick = () => select(visible[index + 1].id);
  }

  function populateFilters() {
    const entries = catalog[kind].flatMap(group => group.rows);
    search.placeholder = kind === "raw" ? "Task, run, case ID…" : "Dataset, view, sample…";
    for (const [field, label] of fields) {
      const el = find(`[data-filter="${field}"]`);
      const prior = el.value;
      const values = new Set(entries.map(({ row }) => field === "status" ? verdict(row) : row[field]));
      el.hidden = kind === "export" && !["env", "profile"].includes(field) || ![...values].some(Boolean);
      el.replaceChildren(new Option(label, ""));
      for (const value of [...values].filter(Boolean).sort(compare)) {
        const name = field === "env" ? envName(value) : field === "arm" ? groupName(value) : value;
        el.add(new Option(name, value));
      }
      if (!el.hidden && values.has(prior)) el.value = prior;
    }
  }

  function files(host, group) {
    for (const path of exportFiles) {
      const button = document.createElement("button");
      button.className = "de-shared-file";
      button.dataset.groupFile = path;
      button.dataset.group = group.id;
      if (selectedGroup === group.id && selectedFile === path) button.setAttribute("aria-current", "true");
      button.innerHTML = `<span>${path}</span>${path === "samples.jsonl" ? `<small>${number(group.samples)}</small>` : ""}`;
      button.onclick = () => {
        selectedFile = path;
        openGroup(group.source, path);
      };
      host.append(button);
    }
  }

  // Only mount visible branches. The navigation buttons still traverse the full filtered list.
  function list(host, rows) {
    // Leave room for neighbouring tasks even when a deep link targets the end of a long run.
    const initialSize = kind === "raw" ? 8 : 24;
    const selectedIndex = rows.findIndex(row => row.id === selected?.id);
    let start = Math.max(0, Math.min(selectedIndex - 3, rows.length - initialSize));
    let end = Math.min(rows.length, start + initialSize);
    function button(item) {
      const el = episodeRow(item);
      if (item.id === selected?.id) el.setAttribute("aria-current", "true");
      el.onclick = () => select(item.id);
      return el;
    }
    function more(earlier) {
      const el = document.createElement("button");
      el.className = "de-more";
      function update() {
        const left = earlier ? start : rows.length - end;
        el.textContent = earlier ? `Show earlier · ${number(left)}` : `Show more · ${number(left)}`;
        if (!left) el.remove();
      }
      el.onclick = () => {
        if (earlier) {
          const from = Math.max(0, start - 50);
          el.after(...rows.slice(from, start).map(button));
          start = from;
        } else {
          const through = Math.min(rows.length, end + 50);
          el.before(...rows.slice(end, through).map(button));
          end = through;
        }
        update();
      };
      host.append(el);
      update();
    }
    if (start) more(true);
    host.append(...rows.slice(start, end).map(button));
    if (end < rows.length) more(false);
  }

  function reveal(button) {
    const rect = button.getBoundingClientRect();
    const bounds = tree.getBoundingClientRect();
    const header = button.closest("details").querySelector("summary").offsetHeight;
    if (rect.top < bounds.top + header || rect.bottom > bounds.bottom) {
      tree.scrollTop += rect.top - bounds.top - Math.max(header, (bounds.height - rect.height) / 2);
    }
  }

  function draw(showSelection = false) {
    if (!catalog) return;
    const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    const f = Object.fromEntries([...filters.querySelectorAll("select")].map(el => [el.dataset.filter, el.value]));
    const active = Object.values(f).some(Boolean);
    const filtered = Boolean(terms.length || active);
    const raw = kind === "raw";
    filterButton.setAttribute("aria-pressed", String(active || !filters.hidden));
    filterButton.setAttribute("aria-expanded", String(!filters.hidden));
    clear.hidden = !filtered;
    for (const btn of kindButtons) {
      btn.setAttribute("aria-pressed", String(btn.dataset.kind === kind));
      btn.querySelector("span").textContent = number(catalog[btn.dataset.kind].length);
    }
    tree.replaceChildren();
    visible = [];
    for (const group of catalog[kind]) {
      const rows = group.rows.filter(entry => matches(entry, terms, f)).map(entry => entry.row);
      if (!rows.length) {
        const text = searchText([group.path, group.view, group.profile, ...exportFiles]);
        if (raw || f.env || f.modality || (f.profile && f.profile !== group.profile) ||
            group.episodes || !terms.every(term => text.includes(term))) continue;
      }
      visible.push(...rows);
      const details = document.createElement("details");
      details.className = raw ? "de-group de-task" : "de-group";
      details.dataset.group = group.id;
      details.innerHTML = summary(group, rows, raw);
      function mount() {
        if (details.childElementCount > 1) return;
        const body = document.createElement("div");
        if (!raw) files(body, group);
        list(body, rows);
        details.append(body);
      }
      if (showSelection && (group.id === selectedGroup || rows.some(row => row.id === selected?.id))) expanded.add(group.id);
      if (expanded.has(group.id) || (filtered && rows.length <= 30)) {
        details.open = true;
        mount();
      }
      details.ontoggle = () => {
        if (!details.isConnected) return;
        if (details.open) mount();
        if (!filtered) {
          if (details.open) expanded.add(group.id);
          else expanded.delete(group.id);
        }
      };
      tree.append(details);
    }
    controls();
    if (!tree.childElementCount) tree.innerHTML = '<p class="de-hint">No matching datasets.</p>';
    const activeRow = tree.querySelector("[aria-current]");
    if (showSelection && activeRow) reveal(activeRow);
  }

  function reset(mode) {
    search.value = "";
    for (const el of filters.querySelectorAll("select")) el.value = "";
    if (mode !== kind) {
      kind = mode;
      populateFilters();
    }
    tree.scrollTop = 0;
  }

  find("#de-refresh").onclick = refresh;
  filterButton.setAttribute("aria-controls", "de-filters");
  filterButton.onclick = () => { filters.hidden = !filters.hidden; draw(); };
  clear.onclick = () => { reset(kind); draw(true); };
  search.oninput = () => draw();
  filters.onchange = () => draw();
  for (const btn of kindButtons) btn.onclick = () => {
    if (!catalog || kind === btn.dataset.kind) return;
    reset(btn.dataset.kind);
    draw();
  };

  function load(data) {
    catalog = indexCatalog(data);
    const errors = find("#de-problems");
    errors.hidden = !data.errors?.length;
    errors.querySelector("summary").textContent = `${data.errors?.length || 0} catalog warnings`;
    errors.querySelector("div").textContent = data.errors?.join("\n") || "";
    populateFilters();
    draw();
  }

  function focus(item, resetFilters = false) {
    selected = item;
    selectedGroup = null;
    if (resetFilters || kind !== item.kind) reset(item.kind);
    const button = [...tree.querySelectorAll("[data-episode]")].find(el => el.dataset.episode === item.id);
    if (button && !resetFilters && button.getClientRects().length) {
      find("[aria-current]")?.removeAttribute("aria-current");
      button.setAttribute("aria-current", "true");
      controls();
      reveal(button);
    } else draw(true);
  }

  function focusGroup(group, path = selectedFile || "manifest.json") {
    selected = null;
    selectedGroup = group.id;
    selectedFile = path;
    if (kind !== "export" || ![...tree.children].some(el => el.dataset.group === group.id)) reset("export");
    draw(true);
  }
  return { load, focus, focusGroup };
}
