import { request, StatusPoller } from "./live_transport.js";
import { base, envName, groupName, icon, iconButton, copy, verdict } from "./data_ui.js";
import { createBrowser } from "./data_browser.js";
import { createDataViewer } from "./data_viewer.js";
import { createTimeline } from "./data_timeline.js";
import { createInspector } from "./data_inspector.js";
import { createComparison } from "./data_comparison.js";

export function createDataEngine(root) {
  root.innerHTML = `<aside class="panel de-browser" aria-label="Dataset browser"></aside>
    <div class="de-main">
      <header class="de-heading">
        ${iconButton("sidebar","side","Toggle datasets")}
        <div class="de-title"><div><span id="de-crumb"></span><span class="de-badge" hidden></span></div>
          <h2>Data Engine</h2><small id="de-subtitle"></small></div>
        <div class="de-actions" hidden>
          <label title="Include private simulator data in this episode">
            <input id="de-private" type="checkbox"> Private diagnostics</label>
          ${iconButton("share","link","Copy link to this step")}
          <button class="de-button de-primary" id="de-replay">${icon("cube")} Replay in sim</button>
        </div>
      </header>
      <div id="de-message" role="status" hidden></div>
      <div class="de-replay" hidden>
        <strong></strong><progress aria-label="Replay progress"></progress><span></span>
        <button class="de-link" data-jump hidden></button>
        <button class="de-button" data-cmd="pause">Pause</button>
        <button class="de-button" data-cmd="restart">Restart</button>
        <button class="de-button" data-cmd="stop">Stop</button>
      </div>
      <div data-de-player hidden>
        <div class="de-compare-bar" hidden>
          <select data-compare aria-label="Compare recorded episode"></select>
          <select data-align aria-label="Comparison alignment" hidden>
            <option value="progress">Match progress</option><option value="steps">Match step</option>
          </select>
          <button class="de-button" hidden>Inspect second episode ↗</button>
        </div>
        <div class="de-recorded-views">
          <div role="group" aria-label="Selected episode">
            <div class="de-primary-caption" hidden><strong></strong><small></small><output></output><b></b></div>
            <div id="de-views"></div>
          </div>
          <div class="de-second" role="group" aria-label="Comparison episode" hidden>
            <div class="de-secondary-caption"><strong></strong><small></small><output></output><b></b></div>
            <div class="de-views"></div>
          </div>
        </div>
        <div id="de-controls"></div>
      </div>
      <section class="panel de-inspector" aria-label="Episode inspector" hidden></section>
    </div>`;

  const find = selector => root.querySelector(selector);
  const player = find("[data-de-player]"), inspectorRoot = find(".de-inspector");
  const privacy = find("#de-private"), replayButton = find("#de-replay"), progress = find(".de-replay");
  const message = find("#de-message");
  const browser = createBrowser(find(".de-browser"), { select, openGroup, refresh: () => reload(null,true) });
  const seek = step => timeline.seek(step);
  const viewer = createDataViewer(find("#de-views"), { seek, openFile: target => inspector.openFile(target) });
  const comparison = createComparison(player, {
    viewer, seek, notice, replayButton, pause: () => timeline.pause(),
    select: (id,step,file) => select(id,step,false,true,null,file),
  });
  const inspector = createInspector(inspectorRoot, {
    select: (id,step) => select(id,step,false,true),
    seek, showCamera:viewer.showCamera, pause: () => timeline.pause(),
  });
  const timeline = createTimeline(find("#de-controls"), {
    paint(step) {
      inspector.synchronize(step);
      return comparison.paint(step,job);
    },
    prefetch: comparison.prefetch,
  });
  const poll = new StatusPoller(receive, error => {
    if (!job) return;
    notice(error.message,true);
    if (error.status === 400 || error.status === 404) {
      // The server restarted, or a different tab replaced a completed job.
      endReplay(false);
      return seek(timeline.step);
    }
    poll.schedule(`${base}/replays/${job.id}`,1200);
  });
  let active = false, catalog, item, job, loading, selection, replayTicket = 0;
  let saved, previousDeletion;

  function notice(text, error = false) {
    message.textContent = text;
    message.hidden = !text;
    message.dataset.error = String(error);
  }

  function receive(next) {
    notice("");
    const initial = !job || job.id !== next.id;
    const hasFirst = next.step >= 0 && (initial || job.step < 0);
    const caughtUp = !initial && job.step < timeline.step && next.step >= timeline.step;
    job = next;
    const { id, status, error, steps, step, divergence, maxError } = job;
    const ended = ["error","complete","cancelled"].includes(status);
    const paused = status === "paused";
    progress.hidden = false;
    progress.dataset.state = error || divergence ? "warning" : status;
    progress.querySelector("strong").textContent = `Simulation · ${status}`;
    const meter = progress.querySelector("progress");
    meter.max = steps || 1;
    meter.value = Math.max(0,step);
    progress.querySelector("span").textContent = error ||
      (step < 0 ? "Checking the recorded case…" :
        `${step} / ${steps} · ${divergence ? "Diverged" : "Matched"} · max error ${maxError.toPrecision(3)}`);
    const jump = find("[data-jump]");
    jump.hidden = !divergence;
    if (divergence) jump.textContent = `First difference at ${divergence.step} · ${divergence.field} ↗`;
    const toggle = find('[data-cmd="pause"]');
    toggle.hidden = ended;
    toggle.textContent = paused ? "Resume" : "Pause";
    for (const btn of progress.querySelectorAll("button")) btn.disabled = false;
    timeline.progress(next);
    if (initial) {
      replayButton.hidden = true;
      seek(0);
    }
    if (!initial && (caughtUp || error)) viewer.render(timeline.step,job);
    if (hasFirst && !timeline.step && !error && !paused && !timeline.playing) timeline.toggle();
    if (paused || error) timeline.pause();
    if (!ended && !paused) poll.schedule(`${base}/replays/${id}`,100);
  }

  function release(id) {
    previousDeletion = request(`${base}/replays/${id}`,{ method:"DELETE",keepalive:true })
      .catch(error => { if (active && !job) notice(error.message,true); });
    return previousDeletion;
  }
  function endReplay(releaseJob = true) {
    ++replayTicket;
    poll.cancel();
    if (job && releaseJob) release(job.id);
    job = null;
    progress.hidden = true;
    replayButton.hidden = false;
    replayButton.disabled = false;
    comparison.replay(false);
    timeline.pause();
    timeline.progress(null);
  }
  async function replay(command = "start") {
    const ticket = ++replayTicket;
    poll.cancel();
    if (command === "stop") {
      endReplay();
      return seek(timeline.step);
    }
    if (command === "pause" && job?.status === "paused") command = "resume";
    const start = command === "start";
    if (start || command === "restart") {
      comparison.replay(true);
      timeline.pause();
      notice("");
    }
    for (const btn of progress.querySelectorAll("button")) btn.disabled = true;
    replayButton.disabled = true;
    try {
      await previousDeletion;
      if (ticket !== replayTicket) return;
      const result = await request(start ? `${base}/replays` : `${base}/replays/${job.id}/command`,
        { method:"POST",body:start ? { episode:item.id } : { command },timeout:30000 });
      if (ticket !== replayTicket) {
        if (start || command === "restart") release(result.id);
        return;
      }
      receive(result);
      if (command === "resume" && !timeline.playing) timeline.toggle();
    } catch (error) {
      if (ticket !== replayTicket) return;
      notice(error.message,true);
      if (!job) comparison.replay(false);
      if (job) poll.schedule(`${base}/replays/${job.id}`,50);
    } finally {
      if (ticket === replayTicket) replayButton.disabled = false;
    }
  }
  replayButton.onclick = () => replay();
  progress.onclick = event => {
    const { cmd, jump } = event.target.dataset;
    if (jump !== undefined) seek(job.divergence.step);
    if (cmd) replay(cmd);
  };

  function showHead(row,group) {
    const outcome = verdict(row);
    const badge = find(".de-badge");
    badge.hidden = false;
    badge.dataset.outcome = outcome;
    badge.textContent = outcome;
    find("#de-crumb").textContent = [row.kind === "export" && group.name,envName(row.env),row.task,
      row.caseId || row.name, row.branch && "Branch " + row.branch].filter(Boolean).join("  /  ");
    find("#de-subtitle").textContent = [
      row.pairId && `Pair ${row.pairOrdinal} · Scene ${row.member}`, row.arm && "Group " + groupName(row.arm),
      row.run && row.run !== row.arm ? "Run · " + row.run : row.view, row.profile, row.phase, row.steps + " steps",
    ].filter(Boolean).join("   ·   ");
    find(".de-title h2").textContent = row.instruction || row.task || row.name;
    find(".de-actions").hidden = false;
    privacy.closest("label").hidden = row.kind !== "raw";
    const reason = row.offlineOnly ? "Paired runs, branches and held-out episodes use offline playback." :
      row.env === "behavior_1k" ? "Remote replay unavailable" :
      !row.steps ? "No actions to replay" :
      !row.sourceId ? (row.sourceCount ? "Multiple source matches" : "Requires a matching sealed raw episode") : "";
    replayButton.disabled = Boolean(reason);
    replayButton.title = reason || "Re-execute recorded native actions in a separate simulator";
  }

  function unload() {
    selection?.abort();
    endReplay();
    comparison.clear();
    viewer.clear();
    inspector.clear();
    find("#de-subtitle").textContent = "";
    privacy.checked = false;
    root.classList.remove("de-private-enabled");
    inspectorRoot.hidden = player.hidden = find(".de-actions").hidden = true;
    item = null;
  }

  function openGroup(group,path) {
    if (item?.groupId === group.id) {
      inspector.openFile({scope:"group",path});
    } else {
      unload();
      saved = {groupId:group.id,path};
      notice("");
      find("#de-crumb").textContent = "Exports  /  " + group.path;
      find(".de-badge").hidden = true;
      find(".de-title h2").textContent = group.name;
      find("#de-subtitle").textContent = [group.view,group.profile,group.episodes + " episodes",
        group.samples + " samples"].filter(Boolean).join("   ·   ");
      inspectorRoot.hidden = false;
      inspector.load(null,group,0,catalog,path);
      browser.focusGroup(group,path);
    }
    if (matchMedia("(max-width: 60rem)").matches) collapse(true);
    inspectorRoot.scrollIntoView({block:"nearest"});
  }

  async function select(id,step = 0,diagnostics = false,resetFilters = false,link = null,target = null) {
    const row = catalog.episodes.find(e => e.id === id);
    if (!row) return notice("Episode no longer available. Refresh the catalog.",true);
    const group = catalog.groups.find(g => g.id === row.groupId);
    const file = target || (item?.id === id && item.private !== diagnostics ? inspector.currentFile() : null);
    unload();
    const current = selection = new AbortController();
    privacy.checked = diagnostics && row.kind === "raw";
    root.classList.toggle("de-private-enabled",privacy.checked);
    browser.focus(row,resetFilters);
    showHead(row,group);
    notice("Reading episode…");
    replayButton.disabled = true;
    if (matchMedia("(max-width: 60rem)").matches) collapse(true);
    try {
      const data = await request(`${base}/episodes/${id}?private=${Number(privacy.checked)}`,
        { signal:current.signal, timeout:30000 });
      if (current.signal.aborted) return;
      item = data;
      saved = { id,step };
      showHead(row,group);
      notice(data.readError || (data.hasFrames ? "" : data.failure?.reason ||
        "No recorded frames. Inspect the metadata or enable private diagnostics."),Boolean(data.readError));
      if (data.readError) replayButton.disabled = true;
      inspectorRoot.hidden = false;
      inspector.load(data,group,step,catalog,null,file);
      timeline.load(data);
      if (data.frames.length && data.cameras.length) {
        player.hidden = false;
        viewer.load(item,item.private);
        await seek(step);
        if (!current.signal.aborted) await comparison.load(item,catalog,link);
      }
    } catch (error) {
      if (!current.signal.aborted) notice(error.message,true);
    }
  }

  async function reload(link,refresh = false) {
    const previous = item ? { id:item.id,step:timeline.step } : saved;
    const comparisonState = link || new URLSearchParams();
    if (refresh && item && !link) comparison.link(comparisonState);
    loading?.abort();
    const current = loading = new AbortController();
    const button = find("#de-refresh");
    button.disabled = true;
    try {
      if (!catalog || refresh) {
        notice("Indexing datasets…");
        const data = await request(base + "/catalog" + (refresh ? "?refresh=1" : ""),
          { timeout:60000, signal:current.signal });
        if (current.signal.aborted) return;
        catalog = data;
        browser.load(data);
      }
      const rows = catalog.episodes;
      const shared = catalog.groups.find(g => g.id === previous?.groupId);
      if (shared && !link?.has("episode")) return openGroup(shared,previous.path);
      const requested = link?.get("episode") || previous?.id;
      const primary = rows.find(e => e.id === requested) ||
        rows.find(e => e.hasMasks && e.hasDepth && e.success && e.steps > 0) ||
        rows.find(e => e.pairId && e.role === "search" && e.arm === "C" && e.member === "A" && e.hasFrames && e.success) ||
        rows.find(e => e.hasFrames && e.success) || rows.find(e => e.hasFrames) || rows[0];
      if (!primary) {
        const exported = catalog.groups.find(g => g.kind === "export");
        if (exported) return openGroup(exported,"manifest.json");
        unload();
        find(".de-title h2").textContent = "Data Engine";
        find(".de-badge").hidden = true;
        find("#de-crumb").textContent = "";
        return notice("No Data Engine datasets found. Place a raw run or exported dataset under outputs/ and refresh.");
      }
      const step = link ? Number(link.get("step")) : previous?.step;
      await select(primary.id,primary.id === requested ? step : 0,false,!!link,primary.id === requested ? comparisonState : null);
      if (requested && primary.id !== requested && !current.signal.aborted) notice("Linked episode not found. Showing another episode.",true);
    } catch (error) {
      if (!current.signal.aborted) notice(error.message,true);
    } finally {
      if (!current.signal.aborted) button.disabled = false;
    }
  }

  function collapse(value) {
    root.classList.toggle("de-folded",value);
    find("#de-sidebar").setAttribute("aria-expanded", String(!value));
  }
  find("#de-sidebar").onclick = () => collapse(!root.classList.contains("de-folded"));
  privacy.onchange = () => {
    const link = new URLSearchParams();
    comparison.link(link);
    select(item?.id || find("[aria-current]")?.dataset.episode,timeline.step,privacy.checked,false,link);
  };
  find("#de-share").onclick = event => {
    if (!item) return;
    const url = new URL(location.href);
    const params = new URLSearchParams({ view:"data-engine",episode:item.id,step:timeline.step });
    comparison.link(params);
    url.hash = params;
    copy(url.href,event.currentTarget);
  };

  document.addEventListener("keydown", event => {
    if (!active || !item?.frames.length || event.defaultPrevented || event.metaKey || event.altKey || event.ctrlKey ||
        event.target.closest("input,select,textarea,[contenteditable],.de-file-workspace")) return;
    if (event.key === " " && (!event.target.closest("button,summary") || event.target.id === "data-engine-tab")) timeline.toggle();
    else if (event.key === "ArrowRight") timeline.jump(1);
    else if (event.key === "ArrowLeft") timeline.jump(-1);
    else if (event.key.toLowerCase() === "f") {
      if (document.fullscreenElement) document.exitFullscreen();
      else player.requestFullscreen?.().catch(() => notice("Fullscreen unavailable.",true));
    } else return;
    event.preventDefault();
  });
  return {
    open(link) {
      active = true;
      return reload(link);
    },
    pause: timeline.pause,
    close() {
      active = false;
      loading?.abort();
      if (item) saved = { id:item.id,step:timeline.step };
      unload();
      privacy.checked = false;
      root.classList.remove("de-private-enabled");
    },
  };
}
