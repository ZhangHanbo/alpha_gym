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
const fileOrder = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
const outputs = { name: "outputs", kind: "directory", serverPath: "" };
const supportsFolderInput = "webkitdirectory" in folderInput;
let useDirectoryHandles = typeof window.showDirectoryPicker === "function";
let recordingUrl;
let recordingRequest = 0;
let navigationRequest = 0;
let currentFolderPath = [outputs];
let recordingRoot;
let currentFileRow;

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
      recordingUrl = `/api/recording?${new URLSearchParams({ path: entry.serverPath })}`;
    } else {
      const file = entry.kind === "file" ? await entry.getFile() : entry;
      if (request !== recordingRequest) {
        return;
      }
      recordingUrl = URL.createObjectURL(file);
    }
    video.src = recordingUrl;
    if (row && !recordingsWorkspace.hidden) {
      video.play().catch(() => {});
      if (recordingName.getBoundingClientRect().top >= window.innerHeight) {
        recordingName.scrollIntoView({ block: "start" });
      }
    }
  } catch {
    if (request === recordingRequest) {
      showMessage("Couldn’t open this file", "Choose another recording or reopen the folder.");
    }
  }
}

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
  folderPath.hidden = false;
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
    const canPlay = !isFolder && isRecording(entry.name);
    const item = document.createElement("li");
    const row = document.createElement(isFolder || canPlay ? "button" : "span");
    const icon = document.createElement("span");
    icon.className = isFolder ? "folder-icon" : canPlay ? "play-icon" : "document-icon";
    icon.setAttribute("aria-hidden", "true");
    row.className = "file-entry";
    row.append(icon, document.createTextNode(entry.name));

    if (isFolder) {
      row.type = "button";
      row.setAttribute("aria-label", `Open folder ${entry.name}`);
      row.addEventListener("click", () => browseFolder([...path, entry]));
    } else if (canPlay) {
      row.type = "button";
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
    showBrowserMessage(path.length === 1 && path[0] === outputs
      ? "No recordings yet. From the repository root, run uv run --frozen --extra pybullet --extra video python -m tools.examples.causal_dual_franka_closed_loop --seed 0 --output outputs/dual_franka_closed_loop.mp4, then refresh."
      : "This folder is empty.");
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
    refreshOutputsButton.hidden = path[0] !== outputs;
    renderPath(path);
    renderEntries(entries, path);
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
    showBrowserMessage("Folder selection is unavailable in this browser. Use Open recording to choose an MP4.");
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
refreshOutputsButton.addEventListener("click", () => browseFolder(currentFolderPath, false));
browseFolder([outputs], false);
