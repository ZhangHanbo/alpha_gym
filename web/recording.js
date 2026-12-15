// A reset is only a request for a new scene. Never start a journal or an agent
// from that response until the new episode's step-zero image has been displayed.
export function recordingControls({ client, viewer, permissions, clearMotion, refresh, openTake }) {
  const start = document.querySelector("#record-start");
  const save = document.querySelector("#record-save");
  const open = document.querySelector("#open-take");
  const status = document.querySelector("#live-recording-status");
  const timer = document.querySelector("#recording-time");
  let pending;
  let clock;

  function updateClock(take) {
    clearInterval(clock);
    timer.hidden = !Number.isFinite(take?.createdAt);
    if (timer.hidden) return;
    function tick() {
      const seconds = Math.max(0, Math.floor(Date.now() / 1000 - take.createdAt));
      timer.textContent = [Math.floor(seconds / 60), seconds % 60].map(value => String(value).padStart(2, "0")).join(":");
    }
    tick();
    clock = setInterval(tick, 1000);
  }

  function render(state) {
    const session = client.current;
    const current = state.recording ? session.recording : null;
    const saved = session?.lastRecording;
    const take = current || saved;
    if (timer.dataset.id !== (current?.id || "")) {
      timer.dataset.id = current?.id || "";
      updateClock(current);
    }
    status.hidden = !take;
    if (take) {
      const label = current ? "Recording" : take.state === "partial" ? "Partial recording" : "Saved";
      const count = take.steps ?? 0;
      const message = `${label} · ${count} ${count === 1 ? "step" : "steps"}`;
      if (status.textContent !== message) status.textContent = message;
    }
    open.hidden = !saved?.id || state.recording;
    start.hidden = !session?.recordingAvailable || state.recording || !["ready", "busy"].includes(session.state);
    start.disabled = !state.canBegin;
    start.textContent = pending ? "Resetting…" : state.needsReset ? "Reset & record" : "Start recording";
    save.hidden = !state.recording;
    save.disabled = !state.canSend("record_save");
  }

  async function begin(instruction) {
    const state = permissions();
    if (!state.canBegin) return;
    clearMotion();
    const command = { action: "record_begin", frameVersion: viewer.version };
    if (instruction) command.instruction = instruction;
    if (!state.needsReset) return client.send(command);

    const previous = client.current;
    const intent = { previous, instruction };
    const response = client.send({ ...command, reset: true });
    pending = intent;
    refresh();
    const next = await response;
    if (pending !== intent) return;
    if (next) intent.token = next.controlToken;
    else pending = undefined;
    refresh();
  }

  function confirm() {
    if (!pending?.token || client.sending) return;
    const session = client.current;
    const { previous, token, instruction } = pending;
    if (!session || session.id !== previous.id || session.controlToken !== token ||
        session.state === "error" || session.state === "ended" || session.cameraError ||
        session.recording || session.agent?.owner === "agent" || !client.connected) {
      pending = undefined;
      return;
    }
    if (session.state === "busy") return;
    if (session.episodeId === previous.episodeId || session.step !== 0 || session.error) {
      pending = undefined;
      return;
    }
    if (!viewer.current) return;
    pending = undefined;
    if (session.recordingReady && session.frameStep === 0 && viewer.step === 0 &&
        viewer.version > previous.frameVersion && !document.hidden) {
      begin(instruction);
    }
  }

  start.addEventListener("click", () => begin());
  save.addEventListener("click", () => {
    clearMotion();
    client.send({ action: "record_save" });
  });
  open.addEventListener("click", () => openTake(client.current?.lastRecording?.id));
  return {
    render, begin, confirm,
    get pending() { return Boolean(pending); },
    cancel() { pending = undefined; },
  };
}
