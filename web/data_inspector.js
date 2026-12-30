import { request } from "./live_transport.js";
import { base, esc, copy, icon } from "./data_ui.js";
import { createFiles } from "./data_files.js";
import { currentStep, fileLink, jsonBox, overview, plot, publicFile, showInventory } from "./data_overview.js";

function calls(item) {
  const ends = new Map(item.receipts.map((r,i) => [r.call_id, i]));
  const indices = new Map(item.calls.map((call,i) => [call,i]));
  const children = new Map();
  for (const call of item.calls) {
    const parent = call.parent_call_id;
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent).push(call);
  }
  const visited = new Set();
  function node(call, depth = 0) {
    if (visited.has(call.call_id) || depth > 100) return "";
    visited.add(call.call_id);
    const receiptRow = ends.get(call.call_id);
    const r = item.receipts[receiptRow];
    const end = r?.end_step ?? call.start_step;
    const status = r?.result?.status ?? "pending";
    const nested = children.get(call.call_id) || [];
    return `<details class="de-call" data-start="${esc(call.start_step)}" data-end="${esc(end)}" ${depth ? "" : "open"}>
      <summary><code>${esc(call.tool)}</code><small>${esc(call.caller)} · ${esc(status)}</small>
      <button class="de-link" data-step="${esc(call.start_step)}">${esc(call.start_step)}–${esc(end)} ↗</button></summary>
      <div class="de-record-links">
        <span>${esc(call.call_id)} · ${esc(r?.steps_executed ?? "—")} steps</span>
        ${fileLink(publicFile(item,"calls.jsonl"),indices.get(call))}
        ${r ? fileLink(publicFile(item,"receipts.jsonl"),receiptRow) : ""}
        ${r?.result?.model_io ? fileLink(publicFile(item,r.result.model_io.file)) : ""}
      </div>
      ${jsonBox("Arguments & receipt", { arguments:call.arguments, receipt:r }, !nested.length)}
      ${nested.map(c => node(c,depth + 1)).join("")}</details>`;
  }
  const roots = new Map(item.calls.filter(c => c.parent_call_id == null).map(c => [c.call_id,c]));
  const turns = (item.decisions || []).map((turn,i) => {
    const ids = Array.isArray(turn.executed) ? turn.executed : [];
    const executed = ids.map(id => roots.get(id)).filter(Boolean);
    return `<details class="de-call" open data-start="${esc(turn.observation_step)}" data-end="${esc(turn.end_step)}">
      <summary><code>Decision ${esc(turn.decision_id)}</code>
        <small>${executed.length} of ${esc(turn.calls?.length)} requested calls executed</small>
        <button class="de-link" data-step="${esc(turn.observation_step)}">${esc(turn.observation_step)}–${esc(turn.end_step)} ↗</button>
      </summary><div class="de-record-links">${fileLink(publicFile(item,"decisions.jsonl"),i)}</div>
      ${jsonBox("Requested sequence",turn.calls)}${executed.map(c => node(c)).join("")}</details>`;
  }).join("");
  // Partial attempts may have started a tool without closing its decision.
  const remaining = [...roots.values(), ...item.calls].map(c => node(c)).join("");
  return (turns + remaining) || "No tool calls recorded.";
}

function segments(item) {
  return '<p class="de-dim">Derived from execution · Intervals exclude the final step. Channels in a segment run together.</p>' +
    item.controllerSegments.map((s,i) => {
      const channels = s.channels.map(c => c.effector + " · " + c.controller).join(" + ");
      return `<details class="de-call" data-start="${esc(s.start_step)}" data-end="${esc(s.end_step)}">
        <summary><code>${esc(s.phase)}</code><small>${esc(channels || "Unclassified control")}</small>
        <button class="de-link" data-step="${esc(s.start_step)}">[${esc(s.start_step)}, ${esc(s.end_step)}) ↗</button></summary>
        <div class="de-record-links">
          <span>Decision ${esc(s.decision_id)} · ${esc(s.caller)} / ${esc(s.tool)} · ${esc(s.call_id)} · ${esc(s.stop)}</span>
          ${fileLink(publicFile(item,"controller_segments.jsonl"),i)}
          ${fileLink(publicFile(item,"actions.jsonl"),s.start_step)}
        </div>
        ${jsonBox("Controller targets",s.channels,true)}
      </details>`;
    }).join("");
}

function charts(host, item, seek) {
  const states = item.frames.map(f => f.proprioception);
  const series = [["Action", item.actions.map(a => a.action)]];
  if (Array.isArray(states[0])) series.push(["Proprioception",states]);
  else for (const field of Object.keys(states[0] || {})) {
    series.push([field,states.map(s => s[field])]);
  }
  const update = series.map(([label,values],i) => plot(host,label,values,item.steps,seek,
    publicFile(item,i ? "observations.jsonl" : "actions.jsonl")));
  if (!host.childElementCount) host.textContent = "No measurements recorded.";
  return step => update.forEach(fn => fn(step));
}

export function createInspector(root, { seek, select, pause, showCamera }) {
  const tabs = ["Overview","Files","Tool calls","State & action","Samples","Controllers"];
  root.innerHTML = `<div class="de-inspector-bar"><div role="group" aria-label="Data inspection">
    ${tabs.map(text => `<button>${text}</button>`).join("")}</div>
    <button class="de-button" id="de-verify">${icon("verify")} Verify</button></div>
    <div id="de-check" hidden role="status"></div><div class="de-inspector-body"></div>
    <div class="de-file-workspace" hidden></div>`;
  const buttons = root.querySelectorAll('[role="group"] button');
  const body = root.querySelector(".de-inspector-body");
  const workspace = root.querySelector(".de-file-workspace");
  const check = root.querySelector("#de-check"), verify = root.querySelector("#de-verify");
  let item, group, catalog, step, tab, controller, lifetime, update, sampleIndex, lastStep;
  const listings = new Map();
  const files = createFiles(workspace,{seek,select,selectAsset,showCamera,pause,inventory});
  const url = tail => `${base}/episodes/${item.id}/${tail}${item.private ? "?private=1" : ""}`;

  function selectAsset(name, frame = 0) {
    const asset = catalog.episodes.find(row => row.groupId === group.id && row.name === name);
    if (asset) select(asset.id,frame);
  }

  function inventory(scope) {
    if (!item && scope === "episode") return Promise.resolve({files:[]});
    if (!listings.has(scope)) {
      const path = scope === "group" ? `${base}/groups/${group.id}/files?private=${Number(!!item?.private)}` : url("files");
      const { signal } = lifetime;
      const pending = request(path,{signal,timeout:30000}).catch(error => {
        if (!signal.aborted) listings.delete(scope);
        throw error;
      });
      listings.set(scope,pending);
    }
    return listings.get(scope);
  }

  function synchronize(value) {
    step = value;
    if (tab === 0 && item?.frames.length && step !== lastStep) {
      lastStep = step;
      const host = body.querySelector(".de-step-data");
      const label = body.querySelector("[data-step-label]");
      label.textContent = `#${step}`;
      fill(host,url(`steps/${step}`),data => currentStep(item,data));
    }
    if (tab === 1) files.synchronize(step);
    if (tab === 2 || tab === 5) for (const call of body.querySelectorAll("[data-start]")) {
      const {start,end} = call.dataset;
      call.classList.toggle("is-current", Number(start) === step || (+start < step && step < +end));
    }
    if (tab === 3) update?.(step);
  }

  async function fill(target, address, render) {
    controller?.abort();
    const active = controller = new AbortController();
    target.setAttribute("aria-busy","true");
    try {
      const data = await request(address, { signal:active.signal,timeout:30000 });
      if (active.signal.aborted) return;
      const expanded = new Map([...target.querySelectorAll("details[data-key]")].map(d => [d.dataset.key,d.open]));
      target.innerHTML = render(data);
      for (const d of target.querySelectorAll("details[data-key]")) {
        if (expanded.has(d.dataset.key)) d.open = expanded.get(d.dataset.key);
      }
    } catch (error) {
      if (!active.signal.aborted) target.textContent = error.message;
    } finally {
      if (!active.signal.aborted) target.setAttribute("aria-busy","false");
    }
  }

  function samples() {
    if (!item.samples.length) {
      body.textContent = "No training rows point to this episode.";
      return;
    }
    body.innerHTML = `<div class="de-training"><label>Training row <select>
      ${item.samples.map(s => `<option>${s.index + 1} · ${esc(s.role)}${s.step == null ? "" : " · step " + esc(s.step)}</option>`).join("")}
      </select></label><span>${esc(item.view)}</span></div><div></div>`;
    const chooser = body.querySelector("select");
    const show = () => {
      sampleIndex = chooser.selectedIndex;
      const s = item.samples[sampleIndex];
      if (s.step != null) seek(s.step);
      fill(body.lastElementChild,url(`samples/${s.index}`),({row}) => {
        const { target, history, observation, ...rest } = row;
        const file = fileLink("samples.jsonl",s.index,null,"group");
        if (row.chosen && row.rejected) {
          const pair = ["chosen","rejected"].map(role => `<button class="de-button" data-asset="${esc(row[role])}"
            aria-pressed="${row[role] === item.name}">${role} · ${esc(row[role])}</button>`);
          return `<div class="de-training">${pair.join("")}${file}</div>` + jsonBox("Preference",row,true);
        }
        if (!target) return file + jsonBox("Training row",row,true);
        return file + jsonBox("Target",target,true) + jsonBox("Observation",observation) +
          jsonBox("History",history) + jsonBox("Tools & assets",rest);
      });
    };
    chooser.selectedIndex = sampleIndex;
    chooser.onchange = show;
    show();
  }

  function verificationLabel() {
    const status = body.querySelector("[data-verification]");
    if (!status) return;
    status.textContent = check.hidden ? "Not verified" : verify.disabled ? "Verifying…" :
      check.dataset.ok === "true" ? "Verified" : "Check failed";
  }

  function open(next, target) {
    controller?.abort();
    if (tab === 1 && next !== 1) files.hide();
    tab = next;
    update = lastStep = null;
    buttons.forEach((button,i) => button.setAttribute("aria-pressed", String(i === next)));
    body.hidden = next === 1;
    workspace.hidden = next !== 1;
    body.replaceChildren();
    body.scrollTop = 0;
    if (next === 0) {
      body.innerHTML = overview(item,group,catalog);
      verificationLabel();
      const host = body.querySelector("[data-inventory]");
      const privateMode = item.private;
      inventory("episode").then(list => showInventory(host,list,privateMode))
        .catch(() => { host.textContent = "File count unavailable"; });
    }
    if (next === 1) {
      pause();
      files.synchronize(step);
      files.open(target);
      return;
    }
    if (next === 2) body.innerHTML = calls(item);
    if (next === 3) update = charts(body,item,seek);
    if (next === 4) { pause(); samples(); }
    if (next === 5) body.innerHTML = segments(item);
    synchronize(step);
  }

  function openFile(target) {
    open(1,target);
    root.scrollIntoView({block:"nearest"});
  }
  buttons.forEach((button,i) => { button.onclick = () => open(i); });
  body.onclick = event => {
    const button = event.target.closest("button");
    if (!button) return;
    const {record,openFile:path,scope,array,step:jump,source,asset} = button.dataset;
    if (button.hasAttribute("data-copy")) copy(button.nextElementSibling.textContent,button);
    if (jump != null) {
      event.preventDefault();
      seek(Number(jump));
    }
    if (path || button.hasAttribute("data-files")) {
      openFile(path ? {path,scope,row:record == null ? undefined : Number(record),array} : undefined);
    }
    if (source) select(source,step);
    if (asset) selectAsset(asset);
  };
  verify.onclick = async () => {
    const {signal} = lifetime;
    verify.disabled = true;
    check.hidden = false;
    check.dataset.ok = "";
    check.textContent = "Verifying files and references…";
    verificationLabel();
    try {
      const result = await request(url("verify"), { method:"POST",signal,timeout:120000 });
      if (signal.aborted) return;
      check.dataset.ok = String(result.ok);
      check.textContent = [result.message,...result.checks].join(" · ");
    } catch (error) {
      if (signal.aborted) return;
      check.dataset.ok = "false";
      check.textContent = error.message;
    } finally {
      if (!signal.aborted) {
        verify.disabled = false;
        verificationLabel();
      }
    }
  };

  function clear() {
    lifetime?.abort();
    controller?.abort();
    files.clear();
    listings.clear();
    verify.disabled = false;
    check.hidden = workspace.hidden = true;
    body.replaceChildren();
    item = group = catalog = update = tab = null;
  }
  function load(episode, container, initial, index, sharedPath, file) {
    clear();
    lifetime = new AbortController();
    step = initial;
    sampleIndex = 0;
    item = episode;
    group = container;
    catalog = index;
    verify.hidden = !item;
    buttons.forEach((button,i) => button.hidden = !item ? i !== 1 :
      (i === 4 && item.kind !== "export") || (i === 5 && !item.controllerSegments.length));
    files.load(item,group);
    if (item) open(file ? 1 : 0,file);
    else open(1,{scope:"group",path:sharedPath});
  }
  return { load, clear, synchronize, openFile, currentFile:files.currentFile };
}
