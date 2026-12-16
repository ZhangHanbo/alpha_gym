const openButton = document.querySelector("#open-recording");
const fileInput = document.querySelector("#recording-file");
const openFolderButton = document.querySelector("#open-folder");
const folderInput = document.querySelector("#recording-folder");
const outputsButton = document.querySelector("#show-outputs");
const refreshOutputsButton = document.querySelector("#refresh-outputs");
const folderPath = document.querySelector("#folder-path");
const folderCrumbs = document.querySelector("#folder-crumbs");
const browserStatus = document.querySelector("#browser-status");
const fileList = document.querySelector("#file-list");
const recordingName = document.querySelector("#recording-name");
const recordingLocation = document.querySelector("#recording-location");
const message = document.querySelector("#player-message");
const messageTitle = document.querySelector("#message-title");
const messageDetail = document.querySelector("#message-detail");
const playbackStatus = document.querySelector("#playback-status");
const recordingsWorkspace = document.querySelector("#recordings-view");
const video = document.querySelector("#recording-video");
const takeList = document.querySelector("#take-list");
const takeBrowserStatus = document.querySelector("#take-browser-status");
const takePlayback = document.querySelector("#take-playback");
const takeFrame = document.querySelector("#recorded-frame");
const takeCameraField = document.querySelector("#take-camera-field");
const takeCamera = document.querySelector("#take-camera");
const takePlay = document.querySelector("#take-play");
const takeStep = document.querySelector("#take-step");
const takePosition = document.querySelector("#take-position");
const takeMarkers = document.querySelector("#take-markers");
const takeSource = document.querySelector("#take-source");
const sourceLabels = new Map([["agent", "Agent"], ["keyboard", "Keyboard"], ["native", "Native action"]]);
const download = document.querySelector("#take-download");
const takeTime = document.querySelector("#take-time");
const fileOrder = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
const takeStates = { recording: "Recording", partial: "Partial" };
const takeEnvironments = {
  "playground.autolife": "Autolife playground",
  "playground.franka": "Franka playground",
  "playground.flexiv": "Flexiv playground",
  "benchmark.libero_pro": "LIBERO-Pro",
  "benchmark.behavior_1k": "BEHAVIOR-1K",
  "benchmark.robocasa365": "RoboCasa365",
};
const takeTasks = {
  free_play: "Free play", block_transfer: "Block transfer", mobile_push: "MobilePush",
  composition: "Pick-and-place composition", t08: "T08 rearrangement",
};
const outputs = { name: "outputs", kind: "directory", serverPath: "" };
const supportsFolderInput = "webkitdirectory" in folderInput;
let useDirectoryHandles = typeof window.showDirectoryPicker === "function";
let recordingUrl;
let recordingRequest = 0;
let navigationRequest = 0;
let currentFolderPath = [outputs];
let recordingRoot;
let currentFileRow;
let activeTake;
let takeCatalogRequest = 0;
let takeTimer;

function isRecording(name) {
  return name.toLowerCase().endsWith(".mp4");
}

function clearVideo() {
  video.hidden = true;
  if (recordingUrl) {
    video.removeAttribute("src");
    video.load();
    if (recordingUrl.startsWith("blob:")) {
      URL.revokeObjectURL(recordingUrl);
    }
    recordingUrl = undefined;
  }
}

function mediaUrl(path) {
  return `/api/recording?${new URLSearchParams({ path })}`;
}

function takeTitle(take) {
  const { identity = {} } = take;
  const environment = identity.envLabel || takeEnvironments[identity.envId] || identity.envId;
  const task = identity.taskLabel || takeTasks[identity.taskId] || identity.taskId;
  return [environment, identity.programLabel || task].filter(Boolean).join(" · ") || "Recording";
}

function takeSummary(take) {
  const count = take.steps ?? 0;
  const date = new Date(typeof take.createdAt === "number" ? take.createdAt * 1000 : take.createdAt);
  const when = Number.isNaN(date.getTime()) ? "" : date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  const status = takeStates[take.state];
  return [when, `${count} ${count === 1 ? "step" : "steps"}`, status].filter(Boolean).join(" · ");
}

function showPlayer() {
  if (!recordingsWorkspace.hidden && window.matchMedia("(max-width: 60rem)").matches) {
    recordingName.scrollIntoView({ block: "start" });
  }
}

function pauseTake() {
  clearTimeout(takeTimer);
  takeTimer = undefined;
  takePlay.textContent = "Play";
}

function closeTake() {
  pauseTake();
  activeTake = undefined;
  takePlayback.hidden = true;
  takeFrame.hidden = true;
  takeFrame.removeAttribute("src");
  takeList.querySelector("[aria-current]")?.removeAttribute("aria-current");
}

function showMessage(title, detail) {
  messageTitle.textContent = title;
  messageDetail.textContent = detail;
  message.hidden = false;
  playbackStatus.textContent = `${title}. ${detail}`;
}

function showPlaybackError() {
  clearVideo();
  showMessage("Couldn’t play this recording", "Try another MP4 or export the recording with H.264 video.");
}

function setCurrentFileRow(row) {
  currentFileRow?.removeAttribute("aria-current");
  currentFileRow = row;
  currentFileRow?.setAttribute("aria-current", "true");
}

function displayPath(path) {
  return path.map((folder) => folder.name).join(" / ");
}

async function openRecording(entry, path = [], row) {
  const request = ++recordingRequest;
  clearVideo();
  closeTake();
  setCurrentFileRow(row);
  recordingRoot = path[0];
  recordingName.textContent = entry.name;
  recordingLocation.textContent = displayPath(path);
  recordingLocation.hidden = path.length === 0;
  if (!isRecording(entry.name)) {
    showMessage("Choose an MP4 recording", "Select a file with the .mp4 extension.");
    return;
  }

  showMessage("Opening recording", "Reading the video from your device.");
  try {
    if (typeof entry.serverPath === "string") {
      recordingUrl = mediaUrl(entry.serverPath);
    } else {
      const file = entry.kind === "file" ? await entry.getFile() : entry;
      if (request !== recordingRequest) {
        return;
      }
      recordingUrl = URL.createObjectURL(file);
    }
    video.src = recordingUrl;
    if (!recordingsWorkspace.hidden) {
      video.play().catch(() => {});
      showPlayer();
    }
  } catch {
    if (request === recordingRequest) {
      showMessage("Couldn’t open this file", "Choose another recording or reopen the folder.");
    }
  }
}

function setSelectedTakeRow(id) {
  for (const row of takeList.querySelectorAll("button")) {
    if (row.dataset.takeId === id) {
      row.setAttribute("aria-current", "true");
    } else {
      row.removeAttribute("aria-current");
    }
  }
}

async function loadTakes() {
  const request = ++takeCatalogRequest;
  try {
    const response = await fetch("/api/recordings/takes", { cache: "no-store" });
    if (!response.ok) {
      throw new Error("Take list unavailable");
    }
    const { takes } = await response.json();
    if (request !== takeCatalogRequest) {
      return;
    }
    showTakes(takes);
  } catch {
    if (request === takeCatalogRequest) {
      takeBrowserStatus.hidden = false;
      takeBrowserStatus.textContent = "Take list unavailable. Select Refresh to retry.";
    }
  }
}

function showTakes(takes) {
  takeList.replaceChildren(...takes.map((take) => {
    const item = document.createElement("li");
    const row = document.createElement("button");
    row.className = "file-entry take-entry";
    row.type = "button";
    row.dataset.takeId = take.id;
    const title = document.createElement("span");
    title.textContent = takeTitle(take);
    const subtitle = document.createElement("span");
    subtitle.className = "take-entry-caption";
    subtitle.textContent = takeSummary(take);
    row.replaceChildren(title, subtitle);
    row.addEventListener("click", () => openTake(take.id, { autoplay: true }));
    item.append(row);
    return item;
  }));
  setSelectedTakeRow(activeTake?.id);
  takeList.hidden = takes.length === 0;
  takeBrowserStatus.hidden = takes.length > 0;
  takeBrowserStatus.textContent = "No saved takes yet.";
}

function frameAt(frames, step) {
  let lower = 0;
  let upper = frames.length;
  while (lower < upper) {
    const middle = Math.floor((lower + upper) / 2);
    if (frames[middle].step <= step) {
      lower = middle + 1;
    } else {
      upper = middle;
    }
  }
  return lower - 1;
}

function showMarkers(markers, lastStep) {
  takeMarkers.hidden = !markers.length;
  takeMarkers.replaceChildren(...markers.map(({ step, source }, index) => {
    const segment = document.createElement("span");
    const end = (markers[index + 1]?.step ?? lastStep + 1) - 1;
    segment.style.flex = String(end - step + 1);
    segment.dataset.source = source;
    segment.title = `${sourceLabels.get(source) || source} · ${step === end ? step : step + "–" + end}`;
    return segment;
  }));
}

function seekTake(step, frameIndex) {
  if (!activeTake) {
    return;
  }
  const frames = activeTake.cameras.get(takeCamera.value);
  // Multiple camera frames may share the same simulator step.
  activeTake.frameIndex = frameIndex ?? frameAt(frames, step);
  const frame = frames[activeTake.frameIndex];
  takeStep.value = step;
  const position = [
    step ? `Step ${step} of ${takeStep.max}` : "Initial state",
    frame && frame.step !== step ? `Camera at step ${frame.step}` : "",
  ].filter(Boolean).join(" · ");
  takeTime.textContent = Number.isFinite(frame?.timestamp)
    ? `${(frame.timestamp - activeTake.start).toFixed(1)} / ${activeTake.duration.toFixed(1)} s` : "";
  const marker = activeTake.markers[frameAt(activeTake.markers, step)];
  const label = sourceLabels.get(marker?.source) || marker?.source || "";
  takeSource.hidden = !label;
  takeSource.textContent = label;
  takeSource.dataset.source = marker?.source || "";
  takeStep.setAttribute("aria-valuetext", [position, label].filter(Boolean).join(" · "));
  takePosition.textContent = position;
  takePlay.disabled = frames.length < 2;
  if (!frame) {
    takeFrame.hidden = true;
    takeFrame.removeAttribute("src");
    showMessage("Camera frame unavailable", "Try another camera or step.");
    return;
  }
  if (takeFrame.getAttribute("src") !== mediaUrl(frame.path)) {
    takeFrame.src = mediaUrl(frame.path);
  }
  takeFrame.hidden = false;
  message.hidden = true;
}

async function openTake(id, { preservePosition = false, autoplay = false } = {}) {
  const request = ++recordingRequest;
  const previousStep = preservePosition ? takeStep.valueAsNumber : 0;
  const previousCamera = preservePosition ? takeCamera.value : "";
  clearVideo();
  closeTake();
  setCurrentFileRow(undefined);
  setSelectedTakeRow(id);
  recordingRoot = undefined;
  recordingName.textContent = "Recording";
  recordingLocation.hidden = true;
  showMessage("Opening take", "Loading recorded frames.");
  try {
    const response = await fetch(`/api/recordings/takes/${encodeURIComponent(id)}`, { cache: "no-store" });
    if (!response.ok) {
      throw new Error("Take unavailable");
    }
    const take = await response.json();
    if (request !== recordingRequest) {
      return;
    }
    download.hidden = !take.trajectoryPath || take.state === "recording";
    if (!download.hidden) {
      download.href = mediaUrl(take.trajectoryPath);
      download.download = `trajectory-${id}.jsonl`;
    }
    const cameras = new Map();
    for (const frame of take.frames) {
      if (!cameras.has(frame.camera)) {
        cameras.set(frame.camera, []);
      }
      cameras.get(frame.camera).push(frame);
    }
    recordingName.textContent = takeTitle(take);
    if (!cameras.size) {
      showMessage("No recorded frames", "Choose another take or open an MP4.");
      return;
    }
    // A camera switch may leave just one saved frame in the first view.
    // Play the full sequence unless a particular camera is selected.
    takeCameraField.hidden = cameras.size < 2;
    takeCamera.replaceChildren(...Array.from(cameras.keys(), (name) => new Option(name, name)));
    if (!takeCameraField.hidden) {
      cameras.set("", take.frames);
      takeCamera.prepend(new Option("As recorded", ""));
      takeCamera.value = "";
    }
    if (cameras.has(previousCamera)) {
      takeCamera.value = previousCamera;
    }
    const start = take.frames[0].timestamp;
    const duration = take.frames.at(-1).timestamp - start;
    activeTake = { id, cameras, start, duration, markers: take.markers || [] };
    setSelectedTakeRow(id);
    const lastStep = Math.max(take.steps, take.frames.at(-1).step);
    showMarkers(activeTake.markers, lastStep);
    takeStep.max = lastStep;
    takeStep.disabled = lastStep === 0;
    takePlayback.hidden = false;
    seekTake(Math.min(previousStep, lastStep), preservePosition ? undefined : 0);
    playbackStatus.textContent = `Loaded ${recordingName.textContent}.`;
    showPlayer();
    if (autoplay && !recordingsWorkspace.hidden) {
      playTake();
    }
  } catch {
    if (request === recordingRequest) {
      showMessage("Couldn’t open this take", "Refresh the take list and try again.");
    }
  }
}

function playTake() {
  const frames = activeTake?.cameras.get(takeCamera.value);
  if (!frames || frames.length < 2) {
    return;
  }
  let index = activeTake.frameIndex;
  if (index >= frames.length - 1 || index < 0) {
    index = 0;
    seekTake(frames[index].step, index);
  }
  takePlay.textContent = "Pause";
  const advance = () => {
    if (index + 1 === frames.length) {
      pauseTake();
      seekTake(Number(takeStep.max));
      return;
    }
    const interval = (frames[index + 1].timestamp - frames[index].timestamp) * 1000;
    const delay = Number.isFinite(interval) ? Math.max(80, Math.min(2000, interval)) : 160;
    takeTimer = setTimeout(() => {
      index += 1;
      seekTake(frames[index].step, index);
      advance();
    }, delay);
  };
  advance();
}

takeStep.addEventListener("input", () => {
  pauseTake();
  seekTake(takeStep.valueAsNumber);
});
takeCamera.addEventListener("change", () => {
  pauseTake();
  const frames = activeTake.cameras.get(takeCamera.value);
  seekTake(Math.max(frames[0].step, takeStep.valueAsNumber));
});
takePlay.addEventListener("click", () => {
  if (takeTimer !== undefined) {
    pauseTake();
  } else {
    playTake();
  }
});
takeFrame.addEventListener("error", () => {
  if (activeTake && takeFrame.hasAttribute("src")) {
    takeFrame.hidden = true;
    showMessage("Couldn’t read this frame", "Choose another camera or step.");
  }
});
document.addEventListener("refresh-takes", loadTakes);
document.addEventListener("open-take", (event) => openTake(event.detail));
document.addEventListener("leave-recordings", () => {
  pauseTake();
  video.pause();
});

openButton.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileInput.value = "";
  if (file) {
    openRecording(file);
  }
});

video.addEventListener("loadedmetadata", () => {
  if (video.videoWidth === 0) {
    showPlaybackError();
    return;
  }

  message.hidden = true;
  video.hidden = false;
  playbackStatus.textContent = `Ready to play ${recordingName.textContent}.`;
});

video.addEventListener("error", () => {
  if (recordingUrl) {
    showPlaybackError();
  }
});

function showBrowserMessage(text) {
  browserStatus.textContent = text;
  browserStatus.hidden = false;
}

function renderPath(path) {
  const crumbs = path.map((folder, index) => {
    const item = document.createElement("li");
    if (index > 0) {
      const separator = document.createElement("span");
      separator.className = "path-separator";
      separator.setAttribute("aria-hidden", "true");
      separator.textContent = "/";
      item.append(separator);
    }

    const isCurrent = index === path.length - 1;
    const label = document.createElement(isCurrent ? "span" : "button");
    label.textContent = folder.name;
    if (isCurrent) {
      label.setAttribute("aria-current", "location");
    } else {
      label.type = "button";
      label.addEventListener("click", () => browseFolder(path.slice(0, index + 1)));
    }
    item.append(label);
    return item;
  });
  folderCrumbs.replaceChildren(...crumbs);
}

function renderEntries(entries, path) {
  entries.sort((left, right) => {
    const folderOrder = Number(right.kind === "directory") - Number(left.kind === "directory");
    return folderOrder || fileOrder.compare(left.name, right.name);
  });

  const items = document.createDocumentFragment();
  const inRecordingFolder = path[0] === recordingRoot && displayPath(path) === recordingLocation.textContent;
  setCurrentFileRow(undefined);

  for (const entry of entries) {
    const isFolder = entry.kind === "directory";
    const item = document.createElement("li");
    const row = document.createElement("button");
    row.type = "button";
    const icon = document.createElement("span");
    icon.className = isFolder ? "folder-icon" : "play-icon";
    icon.setAttribute("aria-hidden", "true");
    row.className = "file-entry";
    row.append(icon, document.createTextNode(entry.name));

    if (isFolder) {
      row.setAttribute("aria-label", `Open folder ${entry.name}`);
      row.addEventListener("click", () => browseFolder([...path, entry]));
    } else {
      row.setAttribute("aria-label", `Play ${entry.name}`);
      row.addEventListener("click", () => openRecording(entry, path, row));
      if (inRecordingFolder && entry.name === recordingName.textContent) {
        setCurrentFileRow(row);
      }
    }

    item.append(row);
    items.append(item);
  }

  fileList.replaceChildren(items);
  fileList.scrollTop = 0;
  fileList.hidden = entries.length === 0;
  if (entries.length === 0) {
    showBrowserMessage("No MP4 videos in this folder.");
  } else {
    browserStatus.hidden = true;
  }
}

async function browseFolder(path, focus = true) {
  const request = ++navigationRequest;
  const folder = path[path.length - 1];
  showBrowserMessage("Opening folder…");
  try {
    let entries = [];
    if (typeof folder.serverPath === "string") {
      const query = new URLSearchParams({ path: folder.serverPath });
      const response = await fetch(`/api/outputs?${query}`, { cache: "no-store" });
      if (!response.ok) {
        throw new Error(`Folder listing returned HTTP ${response.status}`);
      }
      const listing = await response.json();
      entries = listing.entries.map(({ name, kind, path: serverPath }) => ({ name, kind, serverPath }));
    } else {
      const children = folder.children ?? folder;
      for await (const entry of children.values()) {
        entries.push(entry);
      }
    }
    if (request !== navigationRequest) {
      return;
    }
    currentFolderPath = path;
    outputsButton.hidden = path[0] === outputs;
    renderPath(path);
    folderPath.hidden = path.length === 1 && path[0] === outputs;
    renderEntries(entries.filter((entry) => entry.kind === "directory" || isRecording(entry.name)), path);
    if (focus && !folderPath.closest("[hidden]")) {
      folderPath.focus();
    }
  } catch {
    if (request === navigationRequest) {
      showBrowserMessage(folder === outputs
        ? "Couldn’t read outputs. Start the alpha_gym dashboard server or choose a local folder."
        : "Couldn’t read this folder. Return to its parent or choose another folder.");
    }
  }
}

function createFolder(name) {
  return { kind: "directory", name, children: new Map() };
}

openFolderButton.addEventListener("click", async () => {
  if (useDirectoryHandles) {
    try {
      const folder = await window.showDirectoryPicker({ mode: "read" });
      await browseFolder([folder]);
      return;
    } catch (error) {
      if (error.name === "AbortError") {
        return;
      }
      useDirectoryHandles = false;
      if (supportsFolderInput && navigator.userActivation?.isActive === false) {
        showBrowserMessage("Select Choose folder again to open the file picker.");
        return;
      }
    }
  }

  if (supportsFolderInput) {
    folderInput.click();
  } else {
    showBrowserMessage("Folder selection is unavailable in this browser. Select Open MP4 instead.");
  }
});

folderInput.addEventListener("change", () => {
  const files = Array.from(folderInput.files);
  folderInput.value = "";
  if (files.length === 0) {
    return;
  }

  const root = createFolder(files[0].webkitRelativePath.split("/")[0]);
  for (const file of files) {
    const folders = file.webkitRelativePath.split("/").slice(1, -1);
    let current = root;
    for (const name of folders) {
      if (!current.children.has(name)) {
        current.children.set(name, createFolder(name));
      }
      current = current.children.get(name);
    }
    current.children.set(file.name, file);
  }
  browseFolder([root]);
});

outputsButton.addEventListener("click", () => browseFolder([outputs]));
refreshOutputsButton.addEventListener("click", () => {
  browseFolder(currentFolderPath, false);
  loadTakes();
  if (activeTake) {
    openTake(activeTake.id, { preservePosition: true });
  }
});
browseFolder([outputs], false);
loadTakes();
