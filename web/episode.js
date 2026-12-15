export function showDiagnostics(session, profile, frameStep) {
  const panel = document.querySelector("#session-diagnostics");
  panel.hidden = !session || (!profile?.remote && !session.diagnostics);
  if (panel.hidden) return;
  const worker = profile?.runtime?.workerCase;
  const latency = (ms) => Number.isFinite(ms) ? `${Math.round(ms)} ms` : "Waiting for sample";
  const samples = {
    "Selected task": session.taskId,
    "Worker case": worker && [worker.taskId || worker.scene, worker.split, worker.instance].filter((s) => s != null).join(" · "),
    "Connection": profile?.remote ? session.state : null,
    "Worker": profile?.remote && typeof session.remoteReusable === "boolean" ? (session.remoteReusable ? "Reusable" : "Dedicated") : null,
    "Lease": session.remoteLeaseSeconds && `${session.remoteLeaseSeconds} s`,
    "Confirmed step": session.step ?? session.episode?.controlStep,
    "Camera step": frameStep,
    "Command to state": latency(session.diagnostics?.stateMs),
    "Command to frame": latency(session.diagnostics?.frameMs),
  };
  const rows = [];
  for (const [name, value] of Object.entries(samples)) {
    if (value == null || value === "") continue;
    const label = document.createElement("dt");
    const detail = document.createElement("dd");
    label.textContent = name;
    detail.textContent = value;
    rows.push(label, detail);
  }
  panel.querySelector("dl").replaceChildren(...rows);
}

export function episodeDetails() {
  const liveTask = document.querySelector("#live-task");
  const liveTaskId = document.querySelector("#live-task-id");
  const liveTaskInstruction = document.querySelector("#live-task-instruction");
  const liveTaskObjectives = document.querySelector("#live-task-objectives");
  const liveTaskProgress = document.querySelector("#live-task-progress");
  const liveTaskNotice = document.querySelector("#live-task-notice");
  const episodePanel = document.querySelector("#live-episode");
  const episodeResult = document.querySelector("#live-episode-result");
  const actionSummary = document.querySelector("#live-action-spec");
  const nativeMetrics = document.querySelector("#live-native-metrics");
  let lastTaskState = "";
  function showLiveTask(task) {
    const hasTask = Boolean(task && (task.taskId || task.instruction || task.objectives?.length || task.success || task.notice));
    const taskState = hasTask ? JSON.stringify(task) : "";
    if (taskState === lastTaskState) {
      return;
    }
    lastTaskState = taskState;
    liveTask.hidden = !hasTask;
    if (!hasTask) {
      return;
    }
    const objectives = Array.isArray(task.objectives) ? task.objectives : [];
    const done = objectives.filter((objective) => objective.done).length;
    liveTaskProgress.textContent = task.success ? "Task complete" : `${done} of ${objectives.length} complete`;
    liveTaskProgress.hidden = !objectives.length && !task.success;
    liveTaskProgress.dataset.success = String(Boolean(task.success));
    const metadata = [task.taskId, Number.isInteger(task.seed) ? `Seed ${task.seed}` : ""].filter(Boolean);
    liveTaskId.textContent = metadata.join(" · ");
    liveTaskId.hidden = !metadata.length;
    liveTaskInstruction.textContent = task.instruction || "";
    liveTaskInstruction.hidden = !task.instruction || (objectives.length === 1 && objectives[0].label === task.instruction);
    liveTaskObjectives.hidden = !objectives.length;
    liveTaskObjectives.replaceChildren(...objectives.map((objective) => {
      const item = document.createElement("li");
      item.dataset.done = String(Boolean(objective.done));
      const mark = document.createElement("span");
      mark.className = "objective-mark";
      mark.setAttribute("aria-hidden", "true");
      mark.textContent = objective.done ? "✓" : "";
      const label = document.createElement("span");
      label.textContent = objective.label;
      const status = document.createElement("span");
      status.className = "visually-hidden";
      status.textContent = objective.done ? "Complete. " : "Pending. ";
      item.append(mark, status, label);
      return item;
    }));
    liveTaskNotice.textContent = task.notice || "";
    liveTaskNotice.hidden = !task.notice;
  }

  function showEpisode(session) {
    const episode = session?.episode;
    episodePanel.hidden = !episode;
    if (!episode) {
      return;
    }
    const spec = session?.actionSpec;
    actionSummary.hidden = !spec;
    if (spec) {
      actionSummary.textContent = [spec.contract, spec.frame, spec.dtype, spec.shape?.join(" × ")].filter(Boolean).join(" · ");
    }
    nativeMetrics.hidden = !episode.nativeMetrics;
    if (episode.nativeMetrics) {
      nativeMetrics.querySelector("pre").textContent = JSON.stringify(episode.nativeMetrics, null, 2);
    }
    const status = [];
    if (episode.resetRequired) {
      status.push(session?.recovery === "reconnect" ? "Reconnect required" : "Reset required");
    }
    if (episode.terminated) {
      status.push("Terminated");
    }
    if (episode.truncated) {
      status.push("Truncated");
    }
    if (!status.length) {
      status.push("In progress");
    }
    if (episode.success === true) {
      status.push("Succeeded");
    } else if (episode.success === false) {
      status.push(episode.terminated || episode.truncated || episode.resetRequired ? "Goal incomplete" : "Goal pending");
    } else {
      status.push("Unscored");
    }
    if (Number.isFinite(episode.reward)) {
      status.push(`Reward ${Number(episode.reward.toPrecision(4))}`);
    }
    if (Number.isInteger(episode.controlStep)) {
      status.push(`Step ${episode.controlStep}`);
    }
    const result = status.join(" · ");
    if (episodeResult.textContent !== result) {
      episodeResult.textContent = result;
    }
    episodeResult.dataset.success = String(episode.success === true);
  }

  return (session, profile, frameStep) => {
    showLiveTask(session?.task);
    showEpisode(session);
    showDiagnostics(session, profile, frameStep);
    const details = document.querySelector("#episode-details");
    details.hidden = !session?.episode && document.querySelector("#session-diagnostics").hidden;
    if (!session) details.open = false;
  };
}
