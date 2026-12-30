import { esc, icon, iconButton } from "./data_ui.js";

const unique = values => [...new Set(values)].sort((a, b) => a - b);

export function createTimeline(root, { paint, prefetch }) {
  root.className = "de-timeline";
  root.innerHTML = `
    <div class="de-transport">
      ${iconButton("prev","prev","Previous frame (←)")}
      ${iconButton("play","play","Play (Space)")}
      ${iconButton("next","next","Next frame (→)")}
      ${iconButton("loop","loop","Loop playback")}
      <select id="de-speed" aria-label="Playback speed">
        <option value=".25">0.25×</option><option value=".5">0.5×</option><option selected value="1">1×</option>
        <option value="2">2×</option><option value="4">4×</option>
      </select>
      <select id="de-stride" aria-label="Playback frames"></select>
      <span class="de-time"></span>
      <label>Step <input id="de-index" aria-label="Step number" type="number" min="0"> / <span></span></label>
    </div>
    <div class="de-scrub"><input id="de-scrub" aria-label="Episode step" type="range" min="0" value="0"></div>
    <div class="de-rails"></div>`;
  const find = selector => root.querySelector(selector);
  const play = find("#de-play"), loop = find("#de-loop"), speed = find("#de-speed");
  const stride = find("#de-stride"), rails = find(".de-rails");
  const scrub = find("#de-scrub"), index = find("#de-index"), clock = find(".de-time");
  let step = 0, last = 0, dt = 0.05, measured = false, points = {}, playing = false, timer;
  let epoch = 0, nextTime, latest;
  let pausedAtFrontier = false;

  const pct = s => 100 * s / Math.max(1, last);
  const span = (start, end, tip, style = "", label = "") => `<i class="${style}" title="${esc(tip)}"
    style="left:${pct(start)}%;width:${pct(end - start)}%">${esc(label)}</i>`;
  const row = (title, tone, bars) => `<div class="de-rail" style="--tone:${tone}">
    <span>${title}</span><div>${bars}</div></div>`;

  function showPlaying(active) {
    playing = active;
    const label = active ? "Pause" : "Play";
    play.innerHTML = icon(label.toLowerCase());
    play.title = label + " (Space)";
    play.setAttribute("aria-label", label);
  }

  function pause() {
    ++epoch;
    clearTimeout(timer);
    pausedAtFrontier = false;
    showPlaying(false);
  }

  function direction(delta) {
    const keys = points[stride.value];
    if (!keys) return step + delta;
    if (delta > 0) return keys.find(n => n > step) ?? last + 1;
    for (let i = keys.length - 1; i >= 0; --i) if (keys[i] < step) return keys[i];
    return -1;
  }

  function load(episode) {
    pause();
    last = episode.frames.at(-1)?.step || 0;
    const interval = episode.frames[1]?.simTime - episode.frames[0]?.simTime;
    const actual = episode.controlDt || (interval > 0 ? interval : 0);
    measured = Boolean(actual);
    dt = actual || 0.05;
    latest = undefined;
    step = 0;
    points = {
      depth: unique(episode.depthSteps),
      masks: unique(episode.masks.map(mask => mask.step)),
      calls: unique(episode.calls.map(call => call.start_step)),
      decisions: unique(episode.decisions.map(turn => turn.observation_step)),
      segments: unique(episode.controllerSegments.map(part => part.start_step)),
    };
    stride.innerHTML = '<option value="all">All frames</option>' +
      [["decisions", "Decision steps"],["segments", "Controller starts"],["calls", "Tool starts"],
        ["depth", "Depth frames"],["masks", "Mask frames"]]
        .filter(([key]) => points[key].length).map(([key,label]) =>
          `<option value="${key}">${label} · ${points[key].length}</option>`).join("");
    scrub.max = index.max = last;
    find("label span").textContent = last;
    for (const el of [play, scrub, index, loop, speed, stride]) el.disabled = !last;
    const ends = new Map(episode.receipts.map(r => [r.call_id, r]));
    const bars = filter => episode.calls.filter(filter).map(call => {
      const result = ends.get(call.call_id);
      const end = result?.end_step ?? call.start_step;
      const status = result?.result?.status || "pending";
      const text = `${call.tool} · ${call.start_step}–${end} · ${status}`;
      const style = ["failed","refused"].includes(status) ? "de-bad" : "de-segment";
      return span(call.start_step, end, text, style, call.tool);
    }).join("");
    // A single decision can execute several root calls at the same tick.
    // Keep zero-motion turns visible even when a later turn starts there.
    const roots = new Map(episode.calls.filter(c => c.parent_call_id == null).map(c => [c.call_id,c]));
    const decisionBars = [], markers = new Map();
    for (const turn of episode.decisions) {
      const ids = Array.isArray(turn.executed) ? turn.executed : [];
      const calls = ids.map(id => roots.get(id)).filter(Boolean);
      const label = calls.map(c => c.tool).join(" → ");
      const text = `Decision ${turn.decision_id} · ${label} · ${turn.observation_step}–${turn.end_step}`;
      if (turn.end_step === turn.observation_step) {
        const n = turn.end_step;
        if (!markers.has(n)) markers.set(n, []);
        markers.get(n).push(text);
      } else decisionBars.push(span(turn.observation_step, turn.end_step, text,"de-segment",label));
    }
    for (const [n, labels] of markers) decisionBars.push(span(n,n,labels.join("\n"),"de-mark"));
    const controls = episode.controllerSegments.map(part => {
      const label = part.channels.map(c => c.effector + " · " + c.controller).join(" + ") || part.tool;
      return span(part.start_step, part.end_step,
        `${part.phase} · ${label} · [${part.start_step}, ${part.end_step}) · ${part.stop}`,
        "de-segment",part.phase);
    });
    rails.innerHTML = [
      row("RGB", "#6488be", span(0,last,`${episode.frames.length} recorded steps`)),
      row("Depth", "#0d9488", points.depth.map(n => span(n,n,`Depth · ${n}`,"de-mark")).join("")),
      row("Mask", "#b0568b", points.masks.map(n => span(n,n,`Mask · ${n}`,"de-mark")).join("")),
      decisionBars.length && row("Decision", "#6556c2", decisionBars.join("")),
      row("Tool", "#4464ad", bars(c => c.parent_call_id == null)),
      row("Internal", "#855598", bars(c => c.parent_call_id != null)),
      controls.length && row("Controller", "#087d75", controls.join("")),
      row("Action", "#c89538", last ? span(0,last,`${episode.actions.length} actions`) : ""),
      '<div class="de-now"></div><div class="de-diff" hidden></div>',
    ].filter(Boolean).join("");
    root.hidden = !episode.frames.length;
  }

  function position(value) {
    step = value;
    index.value = scrub.value = value;
    clock.textContent = `${measured ? "" : "≈ " }${(step * dt).toFixed(2)} / ${(last * dt).toFixed(2)} s`;
    clock.title = measured ? `${(1 / dt).toFixed(1)} Hz` : "Estimated at 20 steps/s · No recorded control period";
    find("#de-prev").disabled = direction(-1) < 0;
    find("#de-next").disabled = direction(1) > last;
    rails.style.setProperty("--position", pct(step) + "%");
  }

  function display(value) {
    // Manual seeks can inspect recorded frames while the simulator catches up.
    position(Math.min(Math.max(0, Math.round(Number(value) || 0)), last));
    const ready = paint(step);
    const next = direction(1);
    if (next <= (latest ?? last)) prefetch(next);
    return ready;
  }

  function seek(value) {
    pause();
    return display(value);
  }

  async function tick(current) {
    if (current !== epoch) return;
    let next = direction(1);
    if (next > last && loop.getAttribute("aria-pressed") === "true") next = points[stride.value]?.[0] ?? 0;
    if (next > last || next === step) return pause();
    if (latest !== undefined && next > latest) {
      pausedAtFrontier = true;
      return;
    }
    await display(next);
    if (current !== epoch) return;
    const seconds = stride.value === "all" ? dt : 0.5;
    nextTime = Math.max(performance.now(), nextTime + seconds * 1000 / Number(speed.value));
    timer = setTimeout(() => tick(current), nextTime - performance.now());
  }

  async function toggle() {
    if (playing) return pause();
    if (!last) return;
    const current = ++epoch;
    showPlaying(true);
    const first = points[stride.value]?.[0] ?? 0;
    if (direction(1) > last || step < first) await display(first);
    if (current !== epoch) return;
    nextTime = performance.now() + (stride.value === "all" ? dt * 1000 : 500) / Number(speed.value);
    timer = setTimeout(() => tick(current), nextTime - performance.now());
  }

  function progress(replay) {
    latest = replay ? Math.max(0, replay.step) : undefined;
    const diff = find(".de-diff");
    if (diff) {
      diff.hidden = !replay?.divergence;
      if (!diff.hidden) {
        diff.style.left = pct(replay.divergence.step) + "%";
        diff.title = `First divergence · ${replay.divergence.field}`;
      }
    }
    if (pausedAtFrontier && playing) {
      if (replay?.status === "error" || (replay?.status === "complete" && step >= latest)) return pause();
      pausedAtFrontier = false;
      nextTime = performance.now();
      tick(epoch);
    }
  }

  function jump(delta) {
    const next = direction(delta);
    if (next >= 0 && next <= last) seek(next);
  }
  find("#de-prev").onclick = () => jump(-1);
  find("#de-next").onclick = () => jump(1);
  play.onclick = toggle;
  loop.setAttribute("aria-pressed","false");
  loop.onclick = () => loop.setAttribute("aria-pressed", String(loop.getAttribute("aria-pressed") !== "true"));
  stride.onchange = () => seek(points[stride.value]?.[0] ?? step);
  index.onchange = () => seek(index.value);
  scrub.oninput = () => seek(scrub.value);
  rails.onclick = event => {
    const bar = event.target.closest(".de-rail > div");
    if (!bar) return;
    const bounds = bar.getBoundingClientRect();
    const n = (event.clientX - bounds.left) / bounds.width * last;
    const mark = event.target.closest("i");
    seek(mark && mark.offsetWidth < 8 ? parseFloat(mark.style.left) / 100 * last : n);
  };
  return { load, pause, toggle, seek, jump, progress, get step() { return step; },
    get playing() { return playing; } };
}
