import { envName, esc, icon, pretty, rgbAsset } from "./data_ui.js";

export const publicFile = (item, name) => (item.kind === "raw" ? "public/" : "") + name;

// File links use the real relative name and zero-based journal row. Displayed
// line numbers are one-based, independent of sensor steps or table sorting.
export function fileLink(path, row, label, scope = "episode", array) {
  const location = path + (row == null ? "" : " · line " + (row + 1));
  return `<button class="de-link de-source-link" data-open-file="${esc(path)}" data-scope="${scope}"
    ${row == null ? "" : `data-record="${esc(row)}"`} ${array == null ? "" : `data-array="${esc(array)}"`}
    title="Open ${esc(location)}">${esc(label || location.split("/").at(-1))} ↗</button>`;
}

export function jsonBox(name, value, open = false) {
  return `<details class="de-json" ${open ? "open" : ""}><summary>${esc(name)}</summary>
    <button class="de-button" data-copy>${icon("copy")} Copy</button><pre>${esc(pretty(value))}</pre></details>`;
}

function fields(items) {
  return `<dl class="de-properties">${items.filter(([,v]) => v != null && v !== "").map(([label,v,key]) =>
    `<div title="${esc(key || label)}"><dt>${esc(label)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>`;
}

function section(name, link, content) {
  return `<section class="de-property-group"><header><h4>${esc(name)}</h4>${link}</header>${content}</section>`;
}

function diagnosticsPanel(item,group) {
  const access = item.permissions, rate = group.throughput;
  let html = "";
  if (access && item.profile) {
    const matches = access.programProfile === item.profile && access.depthAllowed === access.depthJournal;
    html += section("Observation permissions","",fields([
      ["Agent inputs",access.depthAllowed ? "Instruction, RGB-D, calibration, proprioception" : "Instruction, RGB, proprioception"],
      ["Public depth journal",access.depthJournal ? "Present" : "Absent"],
      ["Program & journal",matches ? "Match declared profile" : "Missing data or profile mismatch"],
      ["Private diagnostics",item.private ? "Visible to reviewer" : "Hidden"],
    ]));
  }
  if (rate) html += section("Run throughput",`<small>${rate.measured} timed episodes</small>`,fields([
    ["Wall time",rate.seconds.toFixed(2) + " s"],["Episodes / hour",rate.episodesPerHour.toFixed(1)],
    ["Decisions / hour",rate.decisionsPerHour.toFixed(1)],["Steps / second",rate.stepsPerSecond.toFixed(2)],
  ]));
  if (item.pairedSummary) {
    const {wins,attempts,passed,pairs,missing,errors,recovered,opportunities,episodeRecovery} = item.pairedSummary;
    const ratio = (n,total) => Number.isInteger(n) && total ? `${n} / ${total}` : "Unavailable";
    html += section("Preregistered results",`<small>${esc(item.role)} · Group ${esc(item.arm)}</small>`,fields([
      ["Successful episodes",ratio(wins,attempts)],["Passing pairs",ratio(passed,pairs)],
      ["Full-task recoveries",opportunities === 0 ? "No opportunities" : ratio(recovered,opportunities)],
      ["This episode’s recovery",episodeRecovery],
      ["Missing",missing],["Errors",errors],
    ]));
  }
  if (item.hardware) {
    const hw = item.hardware;
    const names = Array.isArray(hw.controllers) ? hw.controllers.map(c => c?.name).join(", ") : null;
    html += section("Robot capabilities",fileLink(publicFile(item,"hardware.json")),fields([
      ["Controllers",names],["Control frequency",hw.control_hz && hw.control_hz + " Hz"],
      ["Mobile base",hw.mobile],["Force feedback",hw.force_feedback],
    ]) + jsonBox("Camera roles and projections",hw.sensors));
  }
  if (item.runtime) {
    const {episode,horizon,rebuilt,lineage} = item.runtime;
    html += section("Branch lineage",fileLink("private/runtime.json"),fields([
      ["Episode",episode], ["Parent",lineage?.parent_episode_id || "Fresh reset"],
      ["Fork step",lineage?.fork_step], ["Parent decision",lineage?.decision],
      ["Restore verified",lineage?.verified], ["Remaining steps",lineage?.remaining_steps],
      ["Decision budget",lineage?.max_decisions],["Recovery level",lineage?.recovery_level],["Prefix digest",lineage?.prefix_digest],
      ["Step budget",horizon],["Worker rebuilt",rebuilt],["Protected states checked",item.audit?.frozen_states_checked],
      ["Layout audit",item.audit?.safe == null ? null : item.audit.safe ? "Passed" : "Failed"],
    ]));
  }
  if (item.timings && Object.keys(item.timings).length) {
    const ms = t => (1000*t).toFixed(2);
    html += section("Latency · P50 / P95",fileLink("private/timings.json"),fields(
      Object.entries(item.timings).map(([name,t]) => [name,`${ms(t.p50)} / ${ms(t.p95)} ms · n=${t.count}`])
    ));
  }
  return html;
}

function metadata(item, group) {
  const meta = item.metadata, row = meta?.row, scene = row?.case, options = scene?.options;
  const raw = item.kind === "raw";
  const source = raw ? item.pairId && !item.private ? "" : fileLink("metadata.json") :
    fileLink("manifest.json", null, null, "group");
  const task = [
    ["Environment",envName(item.env),"row.case.env_id"], ["Task ID",item.task,"row.case.task_id"],
    ["Instruction",item.instruction,"observations.jsonl · instruction"],
    ["Task source",row?.task_ref && (item.pairId ? "Paired training scene" : item.generated ? "Generated composition" : "Native extension")],
    ["Track",row?.track], ["Parent task",row?.parent_task,"row.parent_task"], ["Goal family",row?.goal_family,"row.goal_family"],
  ];
  const identifiers = [
    ["Case ID",item.caseId,"row.id"], ["Seed",scene?.seed,"row.case.seed"],
    ["Instance",scene?.instance,"row.case.instance"], ["Split",scene?.split,"row.case.split"],
    ["Layout",options?.layout_id,"row.case.options.layout_id"], ["Style",options?.style_id,"row.case.options.style_id"],
    ["Scene template",row?.scene_template,"row.scene_template"],
    ["Pair ID",item.pairId],["Scene member",item.member],["Experimental group",item.arm],
    ["Intervention",item.private && row?.intervention ? JSON.stringify(row.intervention) : null],
  ];
  const collection = [
    [raw ? "Run" : "Dataset",group.name], ["Branch",item.branch], ["Role",item.role,"row.role"],
    ["Phase",item.phase], ["Profile",item.profile], ["Training view", item.view],
    ["Release",group.manifest?.published ? "Published" : group.manifest?.diagnostic ? "Diagnostic" : raw ? null : "Research"],
    ["Inspection",item.offlineOnly ? "Recorded playback only" : null],
    ["Producer",item.producer], ["Toolset",item.toolset],
    ["Schema",meta?.schema || group.manifest?.schema],
  ];
  const failed = item.receipts.filter(r => r.result?.status && r.result.status !== "success").at(-1);
  const status = [
    ["Decisions",item.decisionCount ?? (item.decisions?.length || null)],
    ["Elapsed",item.elapsedSeconds && item.elapsedSeconds.toFixed(2) + " s"],
    ["Public-only run",item.publicOnly], ["Qualified",item.qualified],
    ["Unconfirmed step",item.uncertain?.step],
    ["Last non-success",failed && `${failed.call_id} · ${failed.result.status}`],
    ["Reason",failed?.result?.reason],
    ["Status",item.status,"status"], ["Success",item.success,"success"], ["Steps",item.steps,"steps"],
    ["Calls",item.calls.length,"calls"], ["Terminated",item.terminated,"terminated"],
    ["Truncated",item.truncated,"truncated"],
  ];
  const coverage = item.coverage;
  const counts = [
    ["RGB frames",coverage?.observations], ["Depth frames",coverage?.depth],
    ["Controller segments",item.hasSegments ? item.controllerSegments.length : "Not recorded"],
    ["Masks",coverage && `${coverage.masks} across ${coverage.maskSteps} steps`],
    ["Action shape",item.actions.length ? `${item.actions.length} × ${item.actions[0].action?.length}` : null],
    ["Rate",item.controlDt ? `${(1/item.controlDt).toFixed(1)} Hz` : item.frames.length ? "20 Hz assumed" : null],
    ["Action contract",item.tools?.contract,"tools.json · contract"],
  ];
  const cameras = item.cameras.map(c => `<li><code>${esc(c.name)}</code>
    <span>${c.width} × ${c.height}</span></li>`).join("");
  const resultFile = item.sealed ? "result.json" : item.status === "error" ? "failure.json" : null;
  const diagnostics = resultFile && item.private ? fileLink(resultFile) : resultFile ?
    `<small title="Enable Private diagnostics to inspect the full record">${resultFile} · Summary</small>` : "";
  return section("Task",source,fields(task)) +
    (raw && row ? section("Scene","",fields(identifiers)) : "") +
    section(raw ? "Collection" : "Export","",fields(collection)) +
    section("Execution",diagnostics,fields(status) + (item.failure ? jsonBox("Failure",item.failure,true) : "")) +
    diagnosticsPanel(item,group) +
    section("Data coverage",`<button class="de-link" data-files>Browse files ↗</button>`,
      fields(counts) + `<ul class="de-cameras">${cameras}</ul>`) +
    section("Integrity","",`<div class="de-integrity">
      <span>${raw ? item.sealed ? "Sealed" : "Unsealed" : "Exported"}</span><span data-inventory>Reading file list…</span>
      <span data-verification>Not verified</span></div><code class="de-location">${esc(item.path)}</code>`);
}

function provenance(item, catalog) {
  if (item.kind === "export") {
    const source = catalog.episodes.find(r => r.id === item.sourceId);
    return section("Original episode","",source ?
      `<button class="de-link de-related" data-source="${source.id}">Open matching raw episode ↗</button>
      <code class="de-location">${esc(source.path)}</code>` :
      `<span class="de-dim">${item.sourceCount ? "Multiple source matches" : "No matching raw episode"}</span>`);
  }
  const releases = catalog.episodes.filter(r => item.exportIds.includes(r.id));
  const others = catalog.episodes.filter(r => item.caseId && item.caseId === r.caseId &&
    r.groupId === item.groupId && r.id !== item.id);
  const related = others.length ? section("Other attempts on this case",`<small>${others.length}</small>`,others.map(r =>
    `<button class="de-link de-related" data-source="${r.id}">${esc(r.branch || r.name)} · ${esc(r.status)} · ${esc(r.steps)} steps ↗</button>`
  ).join("")) : "";
  if (!releases.length) return related;
  return related + section("Related exports",`<small>${releases.length}</small>`,releases.map(e =>
    `<button class="de-link de-related" data-source="${e.id}">${esc(e.path)} ↗</button>`).join(""));
}

export function overview(item, group, catalog) {
  return `<div class="de-overview">
    <div class="de-meta-column"><h3>${item.kind === "raw" ? "Episode metadata" : "Export metadata"}</h3>
      ${metadata(item,group)}${provenance(item,catalog)}</div>
    <div class="de-step-column"><h3>Current step <span data-step-label></span></h3>
      <div class="de-step-data">${item.frames.length ? "Reading observation…" :
        "No observations available. Inspect the recorded files for more details."}</div></div></div>`;
}

export function showInventory(host, inventory, privateMode) {
  const files = inventory.files.filter(f => f.status !== "missing");
  const bytes = files.reduce((total,f) => total + (f.size || 0),0);
  const unit = bytes >= 1048576 ? "MiB" : bytes >= 1024 ? "KiB" : "B";
  const amount = unit === "MiB" ? bytes/1048576 : unit === "KiB" ? bytes/1024 : bytes;
  host.textContent = `${files.length} ${privateMode ? "" : "visible "}files · ${amount.toFixed(unit === "B" ? 0 : 1)} ${unit}`;
}

function vector(data) {
  if (!Array.isArray(data)) return esc(data);
  return `<div class="de-vector">${data.map((value,i) =>
    `<code title="[${i}] ${esc(value)}">${esc(Number.isFinite(value) ? Number(value.toPrecision(4)) : value)}</code>`
  ).join("")}</div>`;
}

function measurement(key, data) {
  return `<div class="de-measurement"><span>${esc(key)}</span>${vector(data)}</div>`;
}

function callRows(item, records) {
  return records.map(({call,row,receipt,receiptRow}) => {
    const link = fileLink(publicFile(item,"calls.jsonl"),row,"Call");
    const result = receipt ? fileLink(publicFile(item,"receipts.jsonl"),receiptRow,"Receipt") : "";
    return `<details class="de-active-call" data-key="call-${row}">
      <summary><b>${esc(call.tool)}</b><span>${esc(call.caller)} · ${esc(call.start_step)}–${esc(receipt?.end_step ?? "…")}</span></summary>
      <div>${link}${result}</div>
      ${fields([["Call ID",call.call_id],["Parent",call.parent_call_id],["Final status",receipt?.result?.status]])}
      <pre>${esc(pretty({arguments:call.arguments,result:receipt?.result}))}</pre></details>`;
  }).join("");
}

export function currentStep(item, data) {
  const { step, observation, action, sources, effects, world, calibration, masks, calls } = data;
  const link = source => fileLink(source.path,source.row);
  const proprio = observation.proprioception;
  const state = Array.isArray(proprio) ? measurement("proprioception",proprio) :
    Object.entries(proprio || {}).map(([key,v]) => measurement(key,v)).join("");
  const rgb = observation.frame?.file && publicFile(item,observation.frame.file);
  const rgbLinks = observation.frame?.file === "cameras.zarr" ?
    Object.entries(observation.frame.cameras || {}).map(([camera, info]) => {
      const target = rgbAsset(rgb, camera, step, info.block);
      return fileLink(target.path,null,camera,"episode",target.array);
    }).join(" ") :
    rgb ? fileLink(rgb) : "No frame reference";
  const sensors = [
    `<div><span>RGB</span> ${rgbLinks}</div>`,
    `<div><span>Depth</span> ${sources.calibration ? fileLink(sources.calibration.file) : "Not recorded at this step"}</div>`,
    `<div><span>Mask</span> ${masks.length ? masks.map(m => {
      const ref = item.receipts.find(r => r.call_id === m.callId)?.result?.model_io;
      return ref ? fileLink(publicFile(item,ref.file),null,`${m.prompt || m.camera} · ${m.candidates.length} masks`) : "";
    }).join("") : "Not recorded at this step"}</div>`,
  ];
  const actionInfo = action ? fields([
    ["Dimensions",action.action?.length], ["Data type",action.dtype,"dtype"],
    ["Contract",action.contract], ["Call ID",action.call_id,"call_id"],
  ]) + measurement("requested",action.requested) + measurement("action",action.action) :
    `<span class="de-dim">${step === item.steps && (item.sealed || item.kind === "export") ? "Final observation · No outgoing action" :
      "No confirmed outgoing action"}</span>`;

  const segment = data.controllerSegment;
  const controller = segment ? section("Controller · Derived",link(sources.controller),
    fields([["Phase",segment.phase],["Decision",segment.decision_id],
      ["Source",segment.caller + " / " + segment.tool],
      ["Interval",`[${segment.start_step}, ${segment.end_step})`],["Stop",segment.stop]]) +
      jsonBox("Simultaneous channels",segment.channels)) : "";

  return section("Observation", link(sources.observation),
      `<p class="de-instruction">${esc(observation.instruction)}</p>
       <div class="de-sensor-files">${sensors.join("")}</div>
       <details class="de-sensor-state" data-key="state" open><summary>Robot state</summary>${state}</details>`) +
    controller + section("Action",action ? link(sources.action) : "",actionInfo) +
    (calls.length ? section("Tool calls & receipts",`<small>${calls.length}</small>`,callRows(item,calls)) : "") +
    (sources.calibration ? section("Calibration",link(sources.calibration),
      data.calibrationError ? esc(data.calibrationError) : jsonBox("Intrinsics, extrinsics & depth range",calibration)) : "") +
    (effects ? section("Private · action effects",link(sources.effects),jsonBox("Effect record",effects)) : "") +
    (world ? section("Private · world",link(sources.world),jsonBox("Simulator state",world)) : "");
}

const colors = ["#4f57bd","#048775","#d58a13","#bb4876","#498fd0","#8053a5","#055870","#997058"];
export function plot(host, title, values, last, seek, path) {
  const chart = document.createElement("section");
  chart.className = "de-chart";
  const dimensions = values[0]?.length || 0;
  if (!dimensions) return () => {};
  const fields = Array.from({length:dimensions}, (_,i) => i);
  let min = Infinity, max = -Infinity;
  for (const row of values) {
    for (const value of row) {
      if (!Number.isFinite(value)) continue;
      min = Math.min(min,value);
      max = Math.max(max,value);
    }
  }
  if (min === Infinity) return () => {};
  const x = step => step / Math.max(1,last) * 1000;
  const y = n => 97 - 94 * (n - min) / (max - min || 1);
  chart.innerHTML = `<div><strong>${esc(title)}</strong>
    ${path ? fileLink(path,null,"Open source") : ""}<small>${min.toFixed(3)} – ${max.toFixed(3)}</small></div>
    <svg class="de-plot" viewBox="0 0 1000 100" preserveAspectRatio="none" aria-label="${esc(title)}">
      ${fields.map(i => `<polyline fill="none" stroke="${colors[i % colors.length]}" stroke-width="1.5"
        vector-effect="non-scaling-stroke" points="${values.map((arr,s) =>
          Number.isFinite(arr[i]) ? `${x(s).toFixed(2)},${y(arr[i]).toFixed(2)}` : "").join(" ")}"/>`).join("")}
      <line x1="0" x2="0" y1="0" y2="100" stroke="#161f35" stroke-width="2"/>
    </svg><div>${fields.map(i => `<button aria-pressed="true" title="Toggle dimension ${i}" data-dim="${i}" style="color:${colors[i%colors.length]}">${i} <code></code></button>`).join("")}</div>`;
  const svg = chart.querySelector("svg");
  const marker = svg.querySelector("line");
  const readouts = chart.querySelectorAll("code");
  const lines = svg.querySelectorAll("polyline");
  const link = chart.querySelector("[data-open-file]");
  for (const button of chart.querySelectorAll("[data-dim]")) {
    button.onclick = () => {
      const visible = button.getAttribute("aria-pressed") !== "true";
      button.setAttribute("aria-pressed", String(visible));
      lines[button.dataset.dim].style.display = visible ? "" : "none";
    };
  }
  svg.onclick = e => seek((e.clientX - svg.getBoundingClientRect().left) * last / svg.clientWidth);
  host.append(chart);
  return step => {
    if (link) {
      if (step < values.length) link.dataset.record = String(step);
      else delete link.dataset.record;
    }
    marker.setAttribute("transform", `translate(${x(step)},0)`);
    readouts.forEach((el,i) => {
      const value = values[step]?.[i];
      el.textContent = Number.isFinite(value) ? value.toFixed(4) : "—";
    });
  };
}
