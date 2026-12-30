import { request } from "./live_transport.js";
import { base, groupName, verdict } from "./data_ui.js";
import { createDataViewer } from "./data_viewer.js";

function label(item) {
  const scene = item.pairId ? `Scene ${item.member}` : item.caseId;
  const strategy = item.arm ? "Group " + groupName(item.arm) : item.phase === "branch" ? "Branch · " + item.name :
    item.branch != null ? "Branch " + item.branch : item.run;
  return [scene,strategy,verdict(item),item.steps + " steps"].filter(Boolean).join(" · ");
}

// Display the actual root choices. A change of arm inside a skill must never
// appear here as a separate decision.
function describe(item) {
  const actions = item.calls.filter(call => call.parent_call_id == null);
  const events = new Map(item.receipts.map(r => [r.call_id,r]));
  const toolName = call => [call.tool,call.arguments?.arm].filter(Boolean).join(" ");
  const choices = actions.map(toolName).join(" → ");
  const failures = actions.map(c => events.get(c.call_id)?.result)
    .filter(r => r && r.status !== "success" && r.reason !== "episode_boundary")
    .map(r => [r.stage,r.reason || r.status].filter(Boolean).join(" · "));
  const last = item.frames.at(-1).step;
  return {
    choices, last,
    failures: failures.join(" → ") || (item.success === false ? item.status : ""),
    active(step) {
      const turns = actions.filter(c => c.start_step === step ||
        (c.start_step < step && step < (events.get(c.call_id)?.end_step ?? last)));
      const segment = item.controllerSegments.find(s => s.start_step <= step && step < s.end_step);
      return ["#" + step,turns.map(toolName).join(" → "),segment?.phase,
        step === last && "Final observation"].filter(Boolean).join(" · ");
    },
  };
}

function related(item, catalog) {
  if (item.kind !== "raw" || !item.instruction) return [];
  const rows = catalog.episodes.filter(r => r.id !== item.id && r.kind === "raw" &&
    r.hasFrames && !r.readError && r.taskKey === item.taskKey && r.profile === item.profile &&
    r.role === item.role && r.instruction === item.instruction &&
    (item.pairId ? item.pairId === r.pairId :
      item.caseId && item.caseId === r.caseId && (item.phase === "branch" || r.phase === "branch" || item.groupId === r.groupId)));
  const rank = r => (r.arm !== item.arm ? 8 : 0) + (r.phase !== item.phase ? 4 : 0) +
    (r.member === item.member ? 2 : 0) + (r.groupId !== item.groupId ? 1 : 0);
  return rows.sort((a,b) => rank(a) - rank(b));
}

function caption(host, item) {
  const info = describe(item);
  host.querySelector("strong").textContent = label(item);
  const choices = host.querySelector("small");
  choices.title = choices.textContent = info.choices || "No recorded root calls";
  const warning = host.querySelector("b");
  warning.hidden = !info.failures;
  warning.title = warning.textContent = info.failures;
  const now = host.querySelector("output");
  return step => { now.textContent = info.active(step); };
}

// Two independent episode clocks. Matching progress is a display convenience,
// never a claim of equivalent physical states or a shared action prefix.
export function createComparison(player, { viewer, seek, select, pause, notice, replayButton }) {
  const toolbar = player.querySelector(".de-compare-bar");
  const chooser = toolbar.querySelector("[data-compare]");
  const mode = toolbar.querySelector("[data-align]");
  const side = player.querySelector(".de-second");
  const open = toolbar.querySelector("button");
  const other = createDataViewer(side.querySelector(".de-views"), {
    seek: step => seek(mapStep(step,peer,item)),
    openFile: file => select(peer.id,peerStep,file),
  });
  const currentCaption = player.querySelector(".de-primary-caption");
  let item, peer, pending, position = 0, peerStep = 0, primaryLine, secondaryLine;
  const mapStep = (step,from,to) => {
    const last = to.frames.at(-1).step;
    return mode.value === "steps" ? Math.min(step,last) : Math.round(step / Math.max(1,from.frames.at(-1).step) * last);
  };

  function show(value) {
    side.hidden = currentCaption.hidden = mode.hidden = open.hidden = !value;
    player.classList.toggle("de-comparing",value);
    player.classList.toggle("de-branch-comparison",value && (item.phase === "branch" || peer.phase === "branch"));
    replayButton.hidden = value;
  }

  function clear() {
    pending?.abort();
    pending = null;
    item = peer = null;
    primaryLine = secondaryLine = null;
    other.clear();
    show(false);
    toolbar.hidden = true;
    position = peerStep = 0;
    chooser.replaceChildren();
  }

  async function compare() {
    pending?.abort();
    const controller = pending = new AbortController();
    pause();
    const previous = peer;
    peer = null;
    other.clear();
    show(false);
    if (previous) {
      viewer.load(item,item.private);
      seek(position);
    }
    if (!chooser.value) {
      notice("");
      return;
    }
    replayButton.hidden = true;
    notice("Opening recorded comparison…");
    try {
      const data = await request(`${base}/episodes/${chooser.value}?private=0`,{signal:controller.signal,timeout:30000});
      if (controller.signal.aborted) return;
      if (data.readError || !data.cameras.length || !data.frames.length) {
        throw new Error(data.readError || "No camera frames in the selected comparison.");
      }
      peer = data;
      primaryLine = caption(currentCaption,item);
      secondaryLine = caption(side.querySelector(".de-secondary-caption"),peer);
      show(true);
      viewer.load(item,item.private,true);
      other.load(peer,false,true);
      notice("");
      await seek(position);
    } catch (error) {
      if (controller.signal.aborted) return;
      chooser.value = "";
      show(false);
      notice(error.message,true);
    }
  }

  function load(data,catalog,link) {
    item = data;
    const options = related(item,catalog);
    if (!options.length) return;
    chooser.replaceChildren(new Option(item.pairId ? "Compare scenes or groups…" : "Compare branches…",""));
    for (const row of options) {
      const option = new Option(label(row) + " · " + row.path,row.id);
      option.title = row.path;
      chooser.add(option);
    }
    toolbar.hidden = false;
    mode.value = link?.get("align") === "steps" ? "steps" : "progress";
    if (options.some(row => row.id === link?.get("compare"))) {
      chooser.value = link.get("compare");
      return compare();
    }
  }

  chooser.onchange = compare;
  mode.onchange = () => seek(position);
  open.onclick = () => select(peer.id,peerStep);
  return {
    load, clear,
    replay(active) { chooser.disabled = active; },
    link(params) {
      if (peer) {
        params.set("compare",peer.id);
        params.set("align",mode.value);
      }
    },
    paint(step,job) {
      position = step;
      const main = viewer.render(step,job);
      if (!peer) return main;
      peerStep = mapStep(step,item,peer);
      primaryLine(step);
      secondaryLine(peerStep);
      return Promise.all([main,other.render(peerStep)]);
    },
    prefetch(step) {
      viewer.prefetch(step);
      if (peer) other.prefetch(mapStep(step,item,peer));
    },
  };
}
