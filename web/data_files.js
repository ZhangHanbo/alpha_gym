import { base, copy, esc, icon } from "./data_ui.js";
import { request } from "./live_transport.js";
import { createArrays } from "./data_arrays.js";

const leaf = path => path.split("/").at(-1);
const size = n => n == null ? "—" : n < 1024 ? n + " B" :
  n < 1048576 ? (n / 1024).toFixed(1) + " KiB" : (n / 1048576).toFixed(1) + " MiB";
const compact = (value, max = 80) => {
  if (value == null) return value === null ? "null" : "—";
  const str = typeof value === "object" ? JSON.stringify(value) : String(value);
  return str.length > max ? str.slice(0, max - 1) + "…" : str;
};
const treeId = f => f.scope + "/" + f.path;
const isObject = v => v != null && typeof v === "object";
const typeOf = v => v === null ? "null" : Array.isArray(v) ? "array" : typeof v;
const search = (label, cls) => `<label class="de-file-search">${icon("search")}<input type="search"
  class="${cls}" aria-label="${label}" placeholder="${label}"></label>`;

function fileTree(host, files, selected, query, opened, choose) {
  const filter = query.trim().toLowerCase();
  const tree = new Map();
  for (const file of files) {
    if (!file.path.toLowerCase().includes(filter)) continue;
    const parts = file.path.split("/");
    const name = parts.pop();
    const match = name.match(/^(.+?[-_])\d+(\.npz)$/i);
    if (match) parts.push(match[1] + "*" + match[2]);
    let node = tree;
    for (const part of [file.scope, ...parts]) {
      if (!node.has(part)) node.set(part, { children:new Map(), count:0 });
      const folder = node.get(part);
      folder.count++;
      node = folder.children;
    }
    node.set(name, { file });
  }
  let selectedRow;
  function render(parent, entries, prefix = "") {
    const rows = [...entries].sort(([a, x],[b, y]) =>
      Number(!!x.children) - Number(!!y.children) || a.localeCompare(b, "en", { numeric:true }));
    let offset = 0;
    const more = document.createElement("button");
    more.className = "de-link de-file-more";
    const page = () => {
      more.remove();
      let end = offset + 100;
      if (!offset && selected) end = Math.max(end, rows.findIndex(([,v]) => v.file === selected) + 1);
      for (const [name, node] of rows.slice(offset,end)) {
        const f = node.file;
        if (f) {
          const row = document.createElement("button");
          row.className = "de-file-row";
          row.dataset.path = f.path;
          row.dataset.scope = f.scope;
          row.dataset.format = f.format;
          row.title = [f.path, size(f.size), f.status].join(" · ");
          const alert = !["available","empty"].includes(f.status);
          row.innerHTML = `<i aria-hidden="true">${["NPZ","Zarr","Depth"].includes(f.format) ? "▧" : f.format === "JSONL" ? "☷" : "{}"}</i>
            <span>${esc(name)}</span><small class="${alert ? "de-file-warn" : ""}">${esc(alert ? f.status : size(f.size))}</small>`;
          row.onclick = () => choose(f);
          if (f === selected) {
            row.setAttribute("aria-current", "true");
            selectedRow = row;
          }
          parent.append(row);
          continue;
        }
        const path = prefix + name + "/";
        const section = document.createElement("details");
        const label = prefix ? name : name === "episode" ? "Episode" : files.find(f => f.scope === "group")?.scopeName;
        section.innerHTML = `<summary>${icon("folder")}<span>${esc(label)}</span><small>${node.count}</small></summary>`;
        const attach = () => {
          if (section.childElementCount > 1) return;
          const inner = document.createElement("div");
          section.append(inner);
          render(inner, node.children, path);
        };
        const series = name.includes("*");
        const contains = selected && (treeId(selected).startsWith(path) ||
          (series && treeId(selected).startsWith(prefix + name.split("*")[0])));
        if (filter || contains || opened.has(path) || !series && !prefix) {
          section.open = true;
          attach();
        }
        section.ontoggle = () => {
          if (section.open) attach();
          if (!filter && section.isConnected) section.open ? opened.add(path) : opened.delete(path);
        };
        parent.append(section);
      }
      offset = end;
      if (rows.length > offset) {
        more.textContent = `Show more · ${rows.length - offset} left`;
        parent.append(more);
      }
    };
    more.onclick = page;
    page();
  }
  host.replaceChildren();
  render(host, tree);
  if (!host.childElementCount) host.textContent = "No matching files.";
  if (selectedRow) reveal(host, selectedRow);
}

function reveal(parent, node) {
  const box = parent.getBoundingClientRect(), row = node.getBoundingClientRect();
  if (row.top < box.top + 30 || row.bottom > box.bottom) {
    parent.scrollTop += row.top - box.top - parent.clientHeight / 2;
  }
}

function documentTree(host, value, query = "") {
  const filter = query.trim().toLowerCase();
  host.replaceChildren();
  function scalar(parent, key, child) {
    const row = document.createElement("div");
    row.className = "de-file-field";
    row.innerHTML = `<code>${esc(key)}</code><span data-type="${typeOf(child)}">${esc(String(child))}</span>`;
    parent.append(row);
  }
  function branch(parent, key, child, depth) {
    if (!isObject(child)) return scalar(parent,key,child);
    const section = document.createElement("details");
    const count = Object.keys(child).length;
    const array = Array.isArray(child);
    section.innerHTML = `<summary><code>${esc(key)}</code> <small>${array ? "[" + count + "]" : count + " fields"}</small></summary>`;
    const attach = () => {
      if (section.childElementCount > 1) return;
      const inner = document.createElement("div");
      section.append(inner);
      const keys = Object.keys(child);
      let offset = 0;
      const more = document.createElement("button");
      more.className = "de-link";
      more.onclick = () => {
        more.remove();
        for (const k of keys.slice(offset, offset + 80)) branch(inner, array ? "[" + k + "]" : k, child[k], depth + 1);
        offset += 80;
        if (offset < count) {
          more.textContent = "Show more · " + (count - offset) + " left";
          inner.append(more);
        }
      };
      more.click();
    };
    if (depth === 0 || depth === 1 && count <= 8 && !array) {
      section.open = true;
      attach();
    }
    section.ontoggle = () => { if (section.open) attach(); };
    parent.append(section);
  }
  if (!filter) return branch(host, "Record", value, 0);
  function walk(v, name) {
    if (host.childElementCount >= 250) return;
    if (isObject(v)) {
      for (const [k, item] of Object.entries(v)) {
        const path = Array.isArray(v) ? name + "[" + k + "]" : [name,k].filter(Boolean).join(".");
        walk(item, path);
        if (host.childElementCount >= 250) break;
      }
    } else if ((name + " " + String(v)).toLowerCase().includes(filter)) scalar(host,name,v);
  }
  walk(value, "");
  if (!host.childElementCount) host.textContent = "No matching fields.";
  if (host.childElementCount === 250) host.append("First 250 matches · Refine your search to see more.");
}

function schema(host, file) {
  const fields = file.fields?.length ? file.fields : file.arrays || [];
  host.innerHTML = `<div class="de-file-bar">${search("Find a field", "de-file-schema-query")}
    <span>${fields.length} fields</span></div>
    <div class="de-file-scroll"><table class="de-file-schema"><thead><tr>
    <th>Field path</th><th>Type</th><th>Shape</th><th>Unit</th><th>Example</th>
    </tr></thead><tbody></tbody></table></div>`;
  const input = host.querySelector("input");
  input.oninput = () => {
    const needle = input.value.toLowerCase();
    const rows = fields.filter(f => [f.name,f.dtype,f.unit].join(" ").toLowerCase().includes(needle));
    host.querySelector("tbody").innerHTML = rows.map(f => {
      const shape = Array.isArray(f.shape) ? f.shape.join(" × ") || "scalar" : f.shape || "—";
      return `<tr><td><code>${esc(f.name)}</code></td><td>${esc(f.dtype)}</td><td>${esc(shape)}</td>
        <td>${esc(f.unit || "—")}</td><td>${esc(compact(f.example, 160))}</td></tr>`;
    }).join("") || '<tr><td colspan="5">No matching fields.</td></tr>';
  };
  input.oninput();
}

function highlights(name, value) {
  if (!isObject(value)) return "";
  const groups = {
    "metadata.json": {
      "Episode": { id:value.row?.id, phase:value.phase, profile:value.profile, role:value.row?.role },
      "Scene": { environment:value.row?.case?.env_id, task:value.row?.case?.task_id,
        instance:value.row?.case?.instance, seed:value.row?.case?.seed },
    },
    "result.json": { "Outcome": { success:value.success, status:value.status, steps:value.steps,
      calls:value.calls, qualified:value.qualified, terminated:value.terminated, truncated:value.truncated } },
    "manifest.json": { "Export": { view:value.view, profile:value.profile, episodes:value.episodes,
      samples:value.samples, roles:value.roles } },
  };
  if (name === "program.json" && Array.isArray(value.calls)) {
    return `<div class="de-file-highlights"><strong>Goal · ${esc(value.goal)}</strong><ol>
      ${value.calls.map((v,i) => `<li>${i+1} · ${esc(compact(v))}</li>`).join("")}</ol></div>`;
  }
  if (name === "tools.json" && Array.isArray(value.tools)) {
    return `<details class="de-file-tools" open><summary>${value.tools.length} tools · ${esc(value.contract)}</summary>
      <table><thead><tr><th>Tool</th><th>Category</th><th>Inputs</th><th>Budget</th></tr></thead>
      <tbody>${value.tools.map(t => `<tr><td>${esc(t.name)}</td><td>${esc(t.category)}</td>
        <td>${esc(t.inputs?.join?.(", ") || "—")}</td><td>${esc(t.max_steps ?? "—")}</td></tr>`).join("")}</tbody></table></details>`;
  }
  return Object.entries(groups[name] || {}).map(([title, facts]) =>
    `<div class="de-file-highlights"><strong>${title}</strong><dl>${Object.entries(facts)
      .filter(([,v]) => v != null).map(([key,v]) => `<div><dt>${esc(key)}</dt><dd>${esc(compact(v))}</dd></div>`)
      .join("")}</dl></div>`).join("");
}

const columns = {
  observations: ["step","instruction","frame.file","time_ns","proprioception"],
  actions: ["step","callId","action","requested","dtype","contract"],
  dispatch: ["step","callId","requested","action","dtype","contract"],
  effects: ["step","success","reward","terminated","truncated","applied.values","native_metrics"],
  calibration: ["step","artifact.file","artifact.sha256"],
  decisions: ["step","decision_id","end_step","executed","calls"],
  controller_segments: ["step","segment_id","phase","end_step","decision_id","tool","caller","callId","channels","stop"],
  controller_intents: ["step","segment_id","phase","decision_id","tool","caller","callId","channels"],
  calls: ["step","decision_id","callId","tool","caller","parent_call_id","arguments","version"],
  receipts: ["step","callId","status","steps_executed","result.reason","result"],
  world: ["step","time","physics_step","success","world"],
  samples: ["step","assets","segment_id","phase","end_step","channels","stop","target.tool","target.calls","observation.instruction","chosen","rejected","call.tool","action.action"],
};
const headings = {
  index:"Line",step:"Step",callId:"Call ID",status:"Status",tool:"Tool", "frame.file":"Image",
  "artifact.file":"Depth", "artifact.sha256":"SHA-256", "observation.instruction":"Instruction",
  "target.tool":"Target", "result.reason":"Reason", "applied.values":"Applied",
};
function field(row, key) {
  if (["index","step","callId","status","tool"].includes(key)) return row[key];
  return key.split(".").reduce((v,k) => v?.[k],row.value);
}
function tableValue(value) {
  if (Array.isArray(value) && value.length && value.every(Number.isFinite)) {
    const preview = value.slice(0,4).map(v => Number(v.toPrecision(4))).join(", ");
    return `<td title="${esc(JSON.stringify(value))}"><span class="de-file-dim">[${value.length}]</span>
      ${preview}${value.length > 4 ? ", …" : ""}</td>`;
  }
  if (isObject(value) && !Array.isArray(value)) {
    const vectors = Object.values(value);
    if (vectors.length && vectors.every(v => Array.isArray(v) && v.every(Number.isFinite))) {
      const n = vectors.reduce((total,v) => total + v.length, 0);
      return `<td title="${esc(JSON.stringify(value))}">${vectors.length} vectors · ${n} values</td>`;
    }
  }
  const text = compact(value,180);
  return `<td title="${esc(text)}">${esc(text)}</td>`;
}
function tableFields(name, rows) {
  const fixed = columns[name.split(".")[0]];
  if (fixed) return ["index",...fixed.filter(k => k === "step" || rows.some(r => field(r,k) != null))];
  const keys = [...new Set(rows.flatMap(row => Object.keys(row.value || {})))];
  return ["index", ...keys.filter(k => k !== "index").slice(0,12)];
}

function records(host, {file,item,address,seek,pause,navigate,selectAsset,initial,step}) {
  const jsonl = file.format === "JSONL", name = leaf(file.path);
  const samples = name === "samples.jsonl";
  const canFollow = jsonl && item?.frames.length && (file.scope === "episode" || samples);
  let pinned = initial != null, controller, timer, currentStep = step, sort = "index", order = "asc";
  let rows = [], chosen, offset = 0, total = 0, mode = jsonl ? "Table" : "Document";
  host.innerHTML = `<div class="de-file-bar de-record-bar" ${jsonl ? "" : "hidden"}>
    ${search("Search records","de-file-query")}
    <label>Line <input class="de-file-line" type="number" min="1" aria-label="Go to line"></label>
    <button class="de-button de-file-pin" aria-pressed="false" ${canFollow ? "" : "hidden"}></button>
    <span class="de-file-current"></span></div>
    <div class="de-file-view"></div>
    <div class="de-file-pager" ${jsonl ? "" : "hidden"}><span></span>
    <label>Rows <select aria-label="Rows per page"><option>25</option><option selected>50</option><option>100</option></select></label>
    <button class="de-button" aria-label="Previous page">‹</button>
    <button class="de-button" aria-label="Next page">›</button></div>
    <div class="de-file-detail"></div>`;
  const get = selector => host.querySelector(selector);
  const pin = get(".de-file-pin"), query = get(".de-file-query"), line = get(".de-file-line");
  const pager = get(".de-file-pager"), limit = pager.querySelector("select");
  const [prev,next] = pager.querySelectorAll("button");
  const main = get(".de-file-view"), detail = get(".de-file-detail"), notice = get(".de-file-current");
  const stepOf = row => canFollow && Number.isInteger(row.step) && row.step >= 0 && row.step <= item?.steps &&
    (!samples || row.episodeRefs?.some(r => r.name === item.name)) ? row.step : null;

  function abortPage() {
    controller?.abort();
    host.setAttribute("aria-busy","false");
  }
  function setPin(pinRow) {
    pinned = pinRow;
    pin.setAttribute("aria-pressed", String(pinned));
    pin.title = pinned ? "Resume following the timeline" : "Pin this record while playing";
    pin.textContent = pinned ? "Pinned" : "Pin row";
  }

  function select(row, manual = false) {
    if (manual) {
      clearTimeout(timer);
      timer = null;
      abortPage();
      pause();
      setPin(true);
    }
    chosen = row;
    if (row && line !== document.activeElement) line.value = row.index + 1;
    if (!row) line.value = "";
    main.querySelector("[aria-selected=true]")?.removeAttribute("aria-selected");
    const active = main.querySelector(`[data-row="${row?.index}"]`);
    if (active) {
      active.setAttribute("aria-selected","true");
      if (!manual) reveal(main,active);
    }
    notice.textContent = canFollow && !pinned ? `${row ? "Following" : "No row at"} step ${currentStep}` : "";
    detail.replaceChildren();
    if (!row) return;
    const exact = stepOf(row);
    detail.innerHTML = `<div class="de-file-bar de-record-heading">
      <strong>${jsonl ? "Line " + (row.index+1) : "Document"}</strong>
      ${exact != null ? `<button class="de-link" data-step="${exact}">Step ${exact} ↗</button>` : ""}
      <button class="de-button de-file-copy">${icon("copy")} Copy ${jsonl ? "record" : "JSON"}</button>
      </div><div class="de-file-refs"></div>`;
    const jump = detail.querySelector("[data-step]");
    if (jump) jump.onclick = () => seek(exact);
    const copier = detail.querySelector(".de-file-copy");
    copier.onclick = () => copy(row.raw,copier);
    const links = detail.querySelector(".de-file-refs");
    const link = (label, action) => {
      const btn = document.createElement("button");
      btn.className = "de-link";
      btn.textContent = label + " ↗";
      btn.onclick = action;
      links.append(btn);
    };
    for (const ref of row.refs || []) link(ref.path, () => navigate({path:ref.path, array:ref.array, scope:file.scope}));
    for (const ref of row.episodeRefs || []) link(ref.role + " · " + ref.name, () => selectAsset(ref.name, row.step ?? 0));
    if (row.error) {
      const warning = document.createElement("div");
      warning.className = "de-file-alerts";
      warning.textContent = row.error;
      detail.append(warning);
    }
    if (mode === "Raw") return;
    get(".de-record-heading").insertAdjacentHTML("beforeend", search("Find fields or values","de-file-find"));
    if (!jsonl) detail.insertAdjacentHTML("beforeend",highlights(name,row.value));
    detail.insertAdjacentHTML("beforeend",'<div class="de-file-record"></div>');
    const searchField = get(".de-file-find"), tree = get(".de-file-record");
    searchField.oninput = () => documentTree(tree,row.value,searchField.value);
    searchField.oninput();
  }

  function show(row) {
    main.hidden = mode === "Document";
    main.dataset.mode = mode;
    main.replaceChildren();
    if (mode === "Table" && rows.length) {
      const columns = tableFields(name, rows);
      const th = key => {
        const active = key === sort;
        const label = headings[key] || key.replaceAll("_"," ");
        return `<th ${active ? 'aria-sort="' + (order === "asc" ? "ascending" : "descending") + '"' : ""}>
          <button data-sort="${esc(key)}">${esc(label)} ${active ? order === "asc" ? "↑" : "↓" : "↕"}</button></th>`;
      };
      function cell(row, key) {
        if (key === "index") return `<td><button class="de-link" aria-label="Select line ${row.index+1}">${row.index+1}</button></td>`;
        const step = stepOf(row);
        if (key === "step" && step != null) {
          return `<td><button class="de-link" data-seek="${step}" aria-label="Go to step ${step}">${step} ↗</button></td>`;
        }
        return tableValue(field(row,key));
      }
      main.innerHTML = `<table class="de-file-table"><thead><tr>${columns.map(th).join("")}</tr></thead>
        <tbody>${rows.map(r => `<tr data-row="${r.index}">${columns.map(k => cell(r,k)).join("")}</tr>`).join("")}</tbody></table>`;
    } else if (mode === "Raw") {
      for (const r of rows) {
        const source = document.createElement("div");
        source.className = "de-file-raw-line";
        source.dataset.row = r.index;
        const number = document.createElement("button");
        number.textContent = r.index + 1;
        number.title = "Select source line";
        const text = document.createElement("pre");
        text.textContent = r.raw;
        source.append(number,text);
        main.append(source);
      }
    }
    if (!rows.length) main.textContent = "No matching records.";
    select(row);
    if (!row && mode === "Document") detail.textContent = rows.length ?
      "Choose a table row or enter a source line to view its fields." : "No matching records.";
  }

  async function fetchPage(target, fromLink = false) {
    clearTimeout(timer);
    timer = null;
    controller?.abort();
    const { signal } = controller = new AbortController();
    const params = { sort, order, limit:limit.value, q:query.value, ...target };
    if (!params.q) delete params.q;
    host.setAttribute("aria-busy","true");
    try {
      const data = await request(address("/records",params), {signal,timeout:30000});
      if (signal.aborted) return;
      ({ rows, offset, total } = data);
      const exact = target.step != null || target.row != null;
      const row = exact ? rows.find(r => r.index === data.matched) :
        (samples && canFollow && !pinned ? null : rows[0]);
      if (fromLink && row && stepOf(row) === currentStep) setPin(false);
      prev.disabled = offset <= 0;
      next.disabled = offset + rows.length >= total;
      pager.querySelector("span").textContent = total ? `${offset+1}–${offset+rows.length} of ${total}` : "0 rows";
      show(row);
      if (!row && target.row != null) notice.textContent = "Line not found";
    } catch (error) {
      if (!signal.aborted) {
        main.hidden = false;
        main.textContent = error.message;
        detail.replaceChildren();
      }
    } finally {
      if (!signal.aborted) host.setAttribute("aria-busy","false");
    }
  }

  function follow() {
    const sample = samples && item.samples.find(s => s.step === currentStep);
    if (samples && !sample) {
      if (rows.length) {
        abortPage();
        select(null);
      } else fetchPage({offset:0});
      return;
    }
    const row = rows.find(r => sample ? r.index === sample.index : r.step === currentStep);
    if (row) {
      abortPage();
      if (chosen !== row) select(row);
    } else fetchPage(sample ? {row:sample.index} : {step:currentStep});
  }
  function synchronize(value) {
    currentStep = value;
    if (!canFollow || pinned) return;
    if (timer) return;
    timer = setTimeout(() => {
      timer = null;
      if (!pinned) follow();
    }, 80);
  }
  function browse(start) {
    setPin(true);
    fetchPage({offset:Math.max(0,start)});
  }
  main.onclick = event => {
    const button = event.target.closest("button");
    const key = button?.dataset.sort;
    if (key) {
      order = key === sort && order === "asc" ? "desc" : "asc";
      sort = key;
      return browse(0);
    }
    if (mode === "Raw" && !button) return;
    const tr = event.target.closest("[data-row]");
    if (!tr) return;
    select(rows.find(r => r.index === Number(tr.dataset.row)),true);
    if (button?.dataset.seek != null) seek(Number(button.dataset.seek));
  };
  pin.onclick = () => {
    setPin(!pinned);
    if (!pinned) {
      query.value = "";
      rows = [];
      follow();
    } else {
      if (chosen) abortPage();
      notice.textContent = "";
    }
  };
  query.oninput = () => {
    abortPage();
    setPin(true);
    clearTimeout(timer);
    timer = setTimeout(() => browse(0), 180);
  };
  line.onchange = () => {
    if (line.valueAsNumber >= 1 && line.validity.valid) {
      query.value = "";
      setPin(true);
      fetchPage({row:line.valueAsNumber - 1});
    }
  };
  line.onkeydown = e => { if (e.key === "Enter") line.blur(); };
  prev.onclick = () => browse(offset - Number(limit.value));
  next.onclick = () => browse(offset + Number(limit.value));
  limit.onchange = () => browse(0);
  setPin(pinned);
  if (initial != null) fetchPage({row:initial}, true);
  else if (canFollow) follow();
  else fetchPage({offset:0});

  return {
    synchronize, selected:() => chosen?.index,
    switchMode(next) {
      mode = next;
      show(chosen);
    },
    destroy() { controller?.abort(); clearTimeout(timer); },
  };
}

export function createFiles(root, { inventory, seek, selectAsset, pause, showCamera }) {
  root.classList.add("de-files");
  root.innerHTML = `
    <header class="de-file-top">
      <button class="de-button de-icon" data-fold aria-label="Toggle file tree" title="Toggle file tree">${icon("side")}</button>
      <strong>Files</strong><span class="de-file-count"></span>
      <button class="de-button" data-grow aria-pressed="false">Expand</button>
      <button class="de-button" data-full>Fullscreen</button>
    </header>
    <div class="de-file-columns">
      <aside><div class="de-file-bar">${search("Find a file", "de-file-filter")}</div>
        <div class="de-file-tree" aria-label="File tree"></div><div class="de-file-errors" role="status"></div></aside>
      <div class="de-file-work"></div>
    </div>`;
  const find = selector => root.querySelector(selector);
  const filter = find(".de-file-filter"), tree = find(".de-file-tree"), work = find(".de-file-work");
  const grow = find("[data-grow]"), full = find("[data-full]"), fold = find("[data-fold]");
  let item, group, files, file, content, pending, active = false, step = 0, version = 0, restore;
  const opened = new Set();
  function drawTree() {
    fileTree(tree, files || [], file, filter.value, opened, f => choose(f));
  }
  function collapsed(value) {
    root.classList.toggle("de-file-folded",value);
    fold.setAttribute("aria-expanded", String(!value));
  }
  function endFile() {
    pending?.abort();
    content?.destroy();
    content = null;
    work.replaceChildren();
  }
  function inspect(meta, target, address) {
    const npz = ["NPZ","Zarr","Depth"].includes(meta.format);
    const unit = (npz ? "array" : "record") + (meta.count === 1 ? "" : "s");
    const tabs = npz ? ["Visual","Schema"] :
      meta.format === "JSONL" ? ["Table","Document","Raw","Schema"] : ["Document","Raw","Schema"];
    work.innerHTML = `<div class="de-file-name"><strong>${esc(meta.path)}</strong>
      <span>${esc(meta.format)} · ${size(meta.size)}${meta.count != null ? " · " + meta.count + " " + unit : ""}</span>
      <span class="de-file-badge">${esc(meta.role)}</span>
      <span class="de-file-badge" data-check="${esc(meta.checksum)}" title="${esc(meta.sha256)}">${meta.checksum === "none" ?
        (meta.sha256 ? "No recorded checksum" : "Not verified") : "SHA-256 · " + esc(meta.checksum)}</span>
      </div><div class="de-file-mode" role="group" aria-label="File view">
      ${tabs.map(t => `<button>${t}</button>`).join("")}</div>
      <div class="de-file-alerts" role="status"></div>
      <div class="de-file-content"></div><div class="de-file-fields" hidden></div>`;
    const alerts = find(".de-file-alerts"), container = find(".de-file-content");
    const missingArray = target.array && !meta.arrays?.some(a => a.name === target.array);
    const messages = [missingArray ? "Array unavailable · " + target.array : null, meta.error, ...(meta.errors || []), meta.large ? "Large file · Data is loaded on demand." : null,
      meta.status !== "available" ? "File status · " + meta.status : null].filter(Boolean);
    alerts.textContent = messages.join(" ");
    const modes = [...find(".de-file-mode").querySelectorAll("button")];
    const fields = find(".de-file-fields");
    function mode(name) {
      for (const b of modes) b.setAttribute("aria-pressed",String(b.textContent === name));
      container.hidden = name === "Schema";
      fields.hidden = !container.hidden;
      if (!fields.hidden) {
        if (!fields.childElementCount) schema(fields, meta);
      } else if (content && !npz) content.switchMode(name);
    }
    for (const btn of modes) btn.onclick = () => mode(btn.textContent);
    mode(tabs[0]);
    // A changed journal can still contain readable observations. Keep the warning visible.
    const readableText = !npz && meta.count > 0;
    if (missingArray || (meta.error && !readableText) || ["missing","unsupported","empty"].includes(meta.status)) {
      if (!alerts.textContent) alerts.textContent = "No preview available.";
      return;
    }
    if (npz) {
      if (!meta.arrays?.length) return;
      content = createArrays(container,{item,file:meta,address,showCamera,seek,selected:target.array});
    } else if (["JSON","JSONL"].includes(meta.format)) {
      content = records(container,{file:meta,item,address,seek,pause,navigate:open,selectAsset,initial:target.row,step});
    }
  }
  async function choose(f, target = {}) {
    endFile();
    file = f;
    if (!f) {
      work.textContent = "No files available for this selection.";
      return;
    }
    drawTree();
    if (root.clientWidth < 640) collapsed(true);
    const { signal } = pending = new AbortController();
    const privacy = item?.private ? 1 : 0;
    const address = (tail = "", params = {}) =>
      `${base}/files/${f.id}${tail}?${new URLSearchParams({private:privacy,...params})}`;
    work.textContent = "Reading " + f.path + "…";
    try {
      const meta = await request(address(), { signal, timeout:30000 });
      if (!signal.aborted) inspect({...f,...meta},target,address);
    } catch (error) {
      if (!signal.aborted) work.textContent = error.message;
    }
  }
  async function open(target) {
    root.hidden = false;
    active = true;
    if (target?.path && !target.path.toLowerCase().includes(filter.value.trim().toLowerCase())) {
      filter.value = "";
    }
    const token = ++version;
    if (!files) {
      tree.textContent = "Reading files…";
      work.textContent = "";
      const scopes = ["episode","group"];
      const data = await Promise.allSettled(scopes.map(scope => inventory(scope)));
      if (token !== version) return;
      files = [];
      const errors = [];
      data.forEach((response,i) => {
        if (response.status === "rejected") errors.push(response.reason.message);
        else {
          const {files:items,errors:warnings} = response.value;
          const scopeName = group.kind === "export" ? "Shared export" : "Run files";
          files.push(...items.map(f => ({...f,scope:scopes[i],scopeName})));
          errors.push(...(warnings || []));
        }
      });
      find(".de-file-errors").textContent = errors.join(" ");
      find(".de-file-count").textContent = `${files.length} entries · ${size(files.reduce((n,f) => n + (f.size || 0),0))}`;
      drawTree();
    }
    const next = target?.path ? target : restore;
    restore = null;
    const selected = next ? files.find(f => f.path === next.path && f.scope === (next.scope || "episode")) :
      files.find(f => leaf(f.path) === "observations.jsonl") ||
      files.find(f => f.path === "manifest.json") || files[0];
    if (next && !selected) {
      endFile();
      work.textContent = `File unavailable · ${next.path}`;
      return;
    }
    return choose(selected, next || {});
  }
  function hide() {
    if (file) restore = {path:file.path,scope:file.scope,...(["NPZ","Zarr","Depth"].includes(file.format) ?
      {array:content?.selected()} : {})};
    ++version;
    active = false;
    endFile();
    root.hidden = true;
    if (document.fullscreenElement === root) document.exitFullscreen();
  }
  function clear() {
    hide();
    opened.clear();
    filter.value = "";
    collapsed(false);
    restore = files = item = group = file = null;
    tree.replaceChildren();
    find(".de-file-errors").textContent = find(".de-file-count").textContent = "";
    step = 0;
  }
  filter.oninput = drawTree;
  fold.onclick = () => collapsed(fold.getAttribute("aria-expanded") === "true");
  grow.onclick = () => {
    const expanded = root.classList.toggle("de-file-expanded");
    grow.textContent = expanded ? "Collapse" : "Expand";
    grow.setAttribute("aria-pressed", String(expanded));
  };
  full.hidden = !document.fullscreenEnabled;
  full.onclick = () => {
    if (document.fullscreenElement === root) document.exitFullscreen();
    else root.requestFullscreen().catch(() => { full.title = "Fullscreen unavailable"; });
  };
  root.onfullscreenchange = () => {
    full.textContent = document.fullscreenElement === root ? "Exit fullscreen" : "Fullscreen";
  };
  return {
    load(episode, owner) { clear(); item = episode; group = owner; },
    currentFile() {
      if (!active) return null;
      if (!file || file.role === "private" || file.scope === "group") return {};
      const selection = content?.selected();
      return {path:file.path, ...(["NPZ","Zarr","Depth"].includes(file.format) ? {array:selection} : {row:selection})};
    },
    open, hide, clear,
    synchronize(index) { step = index; if (active) content?.synchronize?.(step); },
  };
}
