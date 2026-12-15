import { boundedView, equalView, fittedImageSize, cameraGestures, neutralView, viewTransform } from "./camera_view.js";
import { sessionUrl } from "./session.js";
import { selectHasValue } from "./case_fields.js";

export function createViewer({ client, clearMotion, active, refresh, onFailure }) {
  const viewport = document.querySelector("#live-viewport");
  const cameraField = document.querySelector("#camera-field");
  const cameraSelect = document.querySelector("#simulator-camera");
  const camera = document.querySelector("#live-frame");
  const placeholder = document.querySelector("#camera-placeholder");
  const cameraMessage = document.querySelector("#camera-message");
  const cameraDetail = document.querySelector("#camera-detail");
  const cameraStep = document.querySelector("#live-frame-step");
  const cameraAge = document.querySelector("#live-frame-age");
  const viewerTools = document.querySelector("#viewer-tools");
  const viewerHelp = document.querySelector("#viewer-help");
  const viewerButtons = document.querySelector("#viewer-buttons");
  const viewerReset = document.querySelector("#viewer-reset");
  const cameraRetry = document.querySelector("#camera-retry");
  const viewLabels = { native: "Top-down camera", fixed: "Fixed top-down camera", onboard: "Onboard camera" };
  let displayedStep;
  let frameVersion = 0;
  let displayedVersion = 0;
  let cameraLoad;
  let cameraObjectUrl;
  let retryCameraNeeded = false;
  let viewerPose = { ...neutralView };
  let requestedView;
  let queuedView;
  let sentView;
  let viewerTimer;
  let session;
  let enabled = false;
  const clearGesture = cameraGestures({
    viewport, camera, enabled: canPanView, pose: () => viewerPose,
    apply: changeViewerPose, repaint: paintViewerPose, beforeGesture: clearMotion,
  });

  function showFrameAge(age) {
    cameraAge.hidden = camera.hidden || !Number.isFinite(age);
    cameraAge.textContent = cameraAge.hidden
      ? ""
      : `Frame ${age < 1 ? "less than 1" : Math.floor(age)} s old`;
  }

  function showPlaceholder(title, detail) {
    if (cameraMessage.textContent !== title) {
      cameraMessage.textContent = title;
    }
    if (cameraDetail.textContent !== detail) {
      cameraDetail.textContent = detail;
    }
    placeholder.hidden = false;
  }

  function updateFrameStatus() {
    const step = session?.step ?? session?.episode?.controlStep;
    cameraStep.hidden = camera.hidden || !Number.isInteger(displayedStep);
    const lag = step - displayedStep;
    if (!cameraStep.hidden) {
      cameraStep.textContent = lag > 0
        ? `Camera at step ${displayedStep} · ${lag} behind`
        : `Camera at step ${displayedStep}`;
      cameraStep.dataset.stale = String(lag > 0);
    }
  }

  function showCameras(names, current) {
    cameraField.hidden = !names.length;
    const canRetry = current === null && names.length > 0;
    const values = canRetry ? ["", ...names] : names;
    if (cameraSelect.options.length !== values.length || values.some((name, index) => cameraSelect.options[index].value !== name)) {
      const options = values.map((name) => new Option(name ? name.replaceAll("_", " ") : "Choose a camera", name));
      if (canRetry) {
        options[0].disabled = true;
      }
      cameraSelect.replaceChildren(...options);
    }
    if (canRetry) {
      cameraSelect.value = "";
    } else if (current && selectHasValue(cameraSelect, current)) {
      cameraSelect.value = current;
    }
  }

  function canPanView() {
    return enabled && Boolean(viewLabels[session?.viewer?.mode]) && !camera.hidden && !retryCameraNeeded;
  }

  function render(state) {
    const visible = Boolean(session) && session.state !== "error";
    enabled = active() && client.connected && (state.ready || state.busy || state.ended);
    cameraSelect.disabled = !state.canSend("camera");
    cameraRetry.disabled = !state.canSend("camera_retry");
    updateFrameStatus();
    const label = viewLabels[session?.viewer?.mode] || "";
    const canPan = canPanView();
    viewerTools.hidden = !visible || (!label && !retryCameraNeeded);
    viewerButtons.hidden = !canPan;
    document.querySelector("#viewer-gestures").hidden = !canPan;
    cameraRetry.hidden = !retryCameraNeeded;
    if (viewerHelp.textContent !== label) {
      viewerHelp.textContent = label;
    }
    viewport.dataset.pan = String(canPan);
    scheduleViewerPose();
  }

  function resetViewerState() {
    viewerPose = { ...neutralView };
    requestedView = undefined;
    queuedView = undefined;
    sentView = undefined;
    clearGesture();
    clearTimeout(viewerTimer);
    viewerTimer = undefined;
    camera.style.transform = "";
  }

  function paintViewerPose() {
    if (session?.viewer?.mode === "native" || camera.hidden) {
      camera.style.transform = "";
      return;
    }
    const size = fittedImageSize(viewport.getBoundingClientRect(), camera.naturalWidth, camera.naturalHeight);
    camera.style.transform = viewTransform(viewerPose, size);
  }

  function changeViewerPose(pose) {
    const next = boundedView(pose);
    if (!canPanView() || equalView(next, viewerPose)) {
      return;
    }
    viewerPose = next;
    if (session.viewer.mode === "native") {
      requestedView = next;
      queuedView = next;
      scheduleViewerPose();
      refresh();
    } else {
      paintViewerPose();
    }
  }

  function scheduleViewerPose() {
    if (queuedView && !sentView && viewerTimer === undefined && canPanView()) {
      viewerTimer = setTimeout(sendViewerPose, 75);
    }
  }

  async function sendViewerPose() {
    viewerTimer = undefined;
    if (!queuedView || sentView || !canPanView()) {
      return;
    }
    if (client.sending) {
      scheduleViewerPose();
      return;
    }
    const view = queuedView;
    const id = session.id;
    const command = { view, frameVersion };
    queuedView = undefined;
    sentView = command;
    const sent = await client.send({ action: "camera_view", ...view });
    if (!sent && id === session?.id && sentView === command) {
      sentView = undefined;
      if (!queuedView) {
        requestedView = undefined;
        viewerPose = session?.viewer?.view || { ...neutralView };
        refresh();
      }
      scheduleViewerPose();
    }
  }

  function showCameraRetry(detail) {
    retryCameraNeeded = true;
    onFailure();
    resetViewerState();
    showPlaceholder("Camera unavailable", detail || "Select Retry camera to request a fresh frame.");
    camera.hidden = true;
    refresh();
  }

  async function loadFrame(next) {
    cameraLoad?.abort();
    const controller = new AbortController();
    cameraLoad = controller;
    const timeout = setTimeout(() => controller.abort(), 10000);
    const isCurrent = () => cameraLoad === controller &&
      session?.id === next.id && frameVersion === next.frameVersion;
    let objectUrl;
    try {
      const response = await fetch(`${sessionUrl(next.id)}/frame.jpg?version=${next.frameVersion}`, {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) {
        throw new Error(response.status === 409 ? "The camera frame changed. Waiting for the next frame." : "");
      }
      objectUrl = URL.createObjectURL(await response.blob());
      clearTimeout(timeout);
      const image = new Image();
      image.src = objectUrl;
      await image.decode();
      if (!isCurrent()) {
        return;
      }
      const previous = cameraObjectUrl;
      cameraObjectUrl = objectUrl;
      objectUrl = undefined;
      camera.src = cameraObjectUrl;
      if (previous) {
        URL.revokeObjectURL(previous);
      }
      // Wait for the actual visible element, not just the detached decoder.
      camera.hidden = false;
      placeholder.hidden = true;
      await camera.decode();
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      if (!isCurrent()) return;
      displayedVersion = next.frameVersion;
      if (equalView(requestedView, next.viewer?.view) && !queuedView) {
        requestedView = undefined;
      }
      retryCameraNeeded = false;
      showFrameAge(session.frameAgeSeconds);
      displayedStep = next.frameStep;
      paintViewerPose();
      refresh();
    } catch (error) {
      if (isCurrent()) {
        showCameraRetry(controller.signal.aborted ? "Camera request timed out. Select Retry camera." : error.message);
      }
    } finally {
      clearTimeout(timeout);
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    }
  }

  function clear() {
    cameraLoad?.abort();
    cameraLoad = undefined;
    if (cameraObjectUrl) URL.revokeObjectURL(cameraObjectUrl);
    cameraObjectUrl = undefined;
    frameVersion = displayedVersion = 0;
    displayedStep = undefined;
    retryCameraNeeded = false;
    resetViewerState();
    camera.hidden = cameraStep.hidden = cameraAge.hidden = true;
    camera.removeAttribute("src");
  }

  function update(next) {
    const previous = session;
    session = next;
    showCameras(next?.cameras || [], next?.camera);
    if (!next || previous?.id !== next.id || previous?.episodeId !== next.episodeId ||
        (!next.frameVersion && frameVersion)) {
      clear();
      if (!next) return;
      showPlaceholder("Loading task", "Waiting for the first camera frame.");
    }
    if (next.state === "starting" && next.launchProgress) {
      showPlaceholder("Loading task", next.launchProgress);
    }
    if (next.state === "error") {
      clear();
      const busy = next.error?.startsWith("Busy.");
      const title = busy ? "Simulator busy" : next.episodeId ? "Simulation interrupted" : "Couldn’t load the task";
      showPlaceholder(title, busy ? next.error.slice(5).trim() : next.error || "Stop and try again.");
      return;
    }
    if (["ready", "ended"].includes(next.state) && (next.cameraError || !next.frameVersion)) {
      if (!retryCameraNeeded) showCameraRetry(next.cameraError);
      return;
    }
    if (next.frameVersion > frameVersion) {
      frameVersion = next.frameVersion;
      if (previous?.camera !== next.camera || previous?.viewer?.mode !== next.viewer?.mode) {
        resetViewerState();
      }
      const applied = next.viewer?.view;
      if (sentView && next.frameVersion > sentView.frameVersion && equalView(sentView.view, applied)) {
        sentView = undefined;
        if (equalView(queuedView, applied)) {
          queuedView = undefined;
        }
        scheduleViewerPose();
      }
      if (next.viewer?.mode === "native" && !requestedView && next.viewer.view) {
        viewerPose = next.viewer.view;
      }
      loadFrame(next);
    } else if (displayedVersion === next.frameVersion) {
      showFrameAge(next.frameAgeSeconds);
    }
  }

  cameraSelect.addEventListener("change", async () => {
    clearMotion();
    resetViewerState();
    if (!await client.send({ action: "camera", camera: cameraSelect.value })) {
      showCameras(session?.cameras || [], session?.camera);
    }
  });
  viewerReset.addEventListener("click", () => changeViewerPose(neutralView));
  for (const button of viewerButtons.querySelectorAll("button[data-pan-x], button[data-pan-y], button[data-zoom]")) {
    button.addEventListener("click", () => {
      changeViewerPose({
        panX: viewerPose.panX + Number(button.dataset.panX || 0) * 0.2 / viewerPose.zoom,
        panY: viewerPose.panY + Number(button.dataset.panY || 0) * 0.2 / viewerPose.zoom,
        zoom: viewerPose.zoom * Number(button.dataset.zoom || 1),
      });
    });
  }
  cameraRetry.addEventListener("click", () => {
    clearMotion();
    client.send({ action: "camera_retry" });
  });
  viewport.addEventListener("click", () => {
    if (viewport.tabIndex === 0) {
      viewport.focus();
    }
  });

  return {
    render, update, showPlaceholder, viewport, canPanView, resetViewerState,
    cancelGesture() {
      clearGesture();
      requestedView = queuedView = sentView = undefined;
      if (session?.viewer?.mode === "native") viewerPose = session.viewer.view || { ...neutralView };
    },
    get step() { return camera.hidden ? undefined : displayedStep; },
    get version() { return displayedVersion; },
    get visible() { return !camera.hidden && displayedVersion > 0 && !retryCameraNeeded; },
    get current() {
      return this.visible && !requestedView && displayedVersion === session?.frameVersion;
    },
    get waiting() {
      return !retryCameraNeeded && session && (requestedView || displayedVersion !== session.frameVersion ||
        (session.step > displayedStep && session.frameAgeSeconds < 3));
    },
  };
}
