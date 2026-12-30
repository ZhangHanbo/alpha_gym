import { base, esc } from "./data_ui.js";
import { request } from "./live_transport.js";
import { plot } from "./data_overview.js";
import { cloudRenderer, colorDepth } from "./data_viewer.js";

const shape = a => a.shape.join(" × ") || "scalar";
const format = v => v === null ? "null" : String(v);

function matrix(data) {
  const [height, width] = data.shape;
  const full = data.shape.length === 2 && width && width <= 32 && data.total === data.values.length;
  const columns = full ? width : Math.min(8, data.values.length);
  if (!columns) return '<p class="de-hint">No elements in this array.</p>';
  const heading = Array.from({length:columns}, (_, i) => `<th>${full ? "" : "+"}${i}</th>`).join("");
  const rows = [];
  for (let i = 0; i < data.values.length; i += columns) {
    const values = data.values.slice(i, i + columns);
    rows.push(`<tr><th>${full ? i / columns : i + data.offset}</th>${values.map((v, j) =>
      `<td title="Index ${data.offset + i + j}">${esc(format(v))}</td>`).join("")}</tr>`);
  }
  return `<div class="de-file-scroll"><table class="de-array-values"><thead><tr><th>${full ?
    height + " × " + width : "Index"}</th>${heading}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}

// Forecast indices belong to the model output, not the episode timeline.
function predictions(table, data) {
  const [length, width] = data.shape;
  if (!/(actions|predictions)$/.test(data.name) || data.shape.length !== 2 ||
      length < 2 || !width || width > 32 || data.total !== data.values.length) return;
  const vectors = Array.from({length}, (_, i) => data.values.slice(i * width, (i + 1) * width));
  const chart = document.createElement("div");
  table.prepend(chart);
  const rows = table.querySelectorAll("tbody tr");
  const select = index => {
    const i = Math.max(0, Math.min(length - 1, Math.round(index)));
    update(i);
    table.querySelector("tr[aria-selected]")?.removeAttribute("aria-selected");
    rows[i].setAttribute("aria-selected","true");
  };
  const update = plot(chart, `Predicted actions · rows 0–${length - 1}`, vectors, length - 1, select);
  rows.forEach((row,i) => { row.onclick = () => select(i); });
  select(0);
}

function orbit(canvas, values, camera, signal) {
  const renderer = cloudRenderer(canvas);
  renderer.update(values, camera);
  let pose;
  const draw = () => renderer.draw(pose);
  const reset = () => {
    pose = { turn: -0.32, pitch: 0.85, zoom: 1, panX: 0, panY: 0 };
    draw();
  };
  reset();
  const resize = new ResizeObserver(draw);
  resize.observe(canvas);
  signal.addEventListener("abort", () => { resize.disconnect(); renderer.destroy(); }, { once:true });
  canvas.onpointerdown = e => canvas.setPointerCapture(e.pointerId);
  canvas.onpointermove = e => {
    if (!canvas.hasPointerCapture(e.pointerId)) return;
    pose.turn += e.movementX / 100;
    pose.pitch = Math.max(-1.56, Math.min(1.56, pose.pitch + e.movementY / 100));
    draw();
  };
  canvas.onwheel = event => {
    event.preventDefault();
    pose.zoom = Math.max(0.2, Math.min(16, pose.zoom * Math.exp(-event.deltaY / 500)));
    draw();
  };
  canvas.ondblclick = reset;
}

export function createArrays(root, { item, file, address, showCamera, seek, selected }) {
  root.innerHTML = `<div class="de-file-bar">
    <label>Array <select class="de-file-array" aria-label="${esc(file.format)} array"></select></label>
    <span class="de-array-type"></span><span class="de-array-buttons"></span>
    </div><section class="de-array-media" hidden></section>
    <div class="de-file-bar de-array-slice">
      <label>Offset <input type="number" aria-label="Array offset" min="0" value="0"></label>
      <label>Length <input type="number" aria-label="Slice length" min="1" max="4096"></label>
      <span></span><button class="de-button" aria-label="Previous slice">‹</button>
      <button class="de-button" aria-label="Next slice">›</button>
    </div><div class="de-array-data"></div>`;
  const find = selector => root.querySelector(selector);
  const chooser = find(".de-file-array");
  const media = find(".de-array-media"), table = find(".de-array-data");
  const [offset, limit] = root.querySelectorAll(".de-array-slice input");
  const [prev, next] = root.querySelectorAll(".de-array-slice button");
  let array, endpoint, view, pixel, debounce, page;
  const recordedDepth = file.path.split("/").at(-1).startsWith("depth-");
  for (const a of file.arrays) chooser.add(new Option(a.name, a.name));
  // The model input image often precedes the prediction in the archive.
  const mask = item?.masks.find(m => m.callId === file.callId);
  const first = selected || (mask && "mask_" + mask.selected);
  const preferred = file.arrays.find(a => a.name === first) ||
    file.arrays.find(a => /^(actions|predictions|mask_\d+)$/.test(a.name));
  if (preferred) chooser.value = preferred.name;

  function destroy() {
    clearTimeout(debounce);
    for (const active of [view, pixel, page]) active?.abort();
  }

  async function slice(start) {
    page?.abort();
    const { signal } = page = new AbortController();
    const count = Math.max(1, Math.min(4096, Math.trunc(Number(limit.value)) || 128));
    const index = Math.max(0, Math.min(Number(offset.max), Math.trunc(start) || 0));
    offset.value = index;
    limit.value = count;
    try {
      const data = await request(address(endpoint,{offset:index,limit:count}), {signal});
      if (signal.aborted) return;
      table.innerHTML = matrix(data);
      predictions(table,data);
      offset.value = data.offset;
      prev.disabled = data.offset <= 0;
      next.disabled = data.offset + data.values.length >= data.total;
      const range = data.min != null && data.max != null ? ` · ${data.min} … ${data.max}` : "";
      find(".de-array-slice span").textContent = `${data.total.toLocaleString("en-US")} values${range}`;
    } catch (error) {
      if (!signal.aborted) table.textContent = error.message;
    }
  }

  function inspectPixels(canvas, status) {
    function inspect(e) {
      const box = canvas.getBoundingClientRect();
      const scale = Math.min(box.width / canvas.width, box.height / canvas.height);
      const x = Math.floor((e.clientX - box.left - box.width / 2) / scale + canvas.width / 2);
      const y = Math.floor((e.clientY - box.top - box.height / 2) / scale + canvas.height / 2);
      if (x < 0 || x >= canvas.width || y < 0 || y >= canvas.height) return;
      const channels = array.shape[2] || 1;
      const index = (y * canvas.width + x) * channels;
      clearTimeout(debounce);
      pixel?.abort();
      const { signal } = pixel = new AbortController();
      debounce = setTimeout(async () => {
        try {
          const data = await request(address(endpoint,{offset:index,limit:channels}), {signal});
          if (!signal.aborted) status.textContent = `(${x}, ${y}) · ${data.values.map(format).join(", ")} ${array.unit || ""}`;
        } catch (error) {
          if (!signal.aborted) status.textContent = error.message;
        }
      }, 70);
      if (e.type === "click") slice(index);
    }
    canvas.onpointermove = canvas.onclick = inspect;
  }

  async function preview(kind, camera) {
    clearTimeout(debounce);
    view?.abort();
    pixel?.abort();
    const { signal } = view = new AbortController();
    media.innerHTML = '<canvas class="de-file-preview"></canvas><div><span>Loading…</span><output></output></div>';
    const canvas = media.querySelector("canvas");
    const info = media.querySelector("span"), status = media.querySelector("output");
    canvas.dataset.kind = kind;
    const frame = recordedDepth && camera && item && file.step != null && item.depthSteps.includes(file.step);
    try {
      if (frame && ["cloud","depth"].includes(kind)) {
        const params = new URLSearchParams({ camera, private:Number(item.private) });
        const url = `${base}/episodes/${item.id}/frames/${file.step}/${kind}?${params}`;
        const response = await fetch(url, { signal });
        if (!response.ok) throw new Error("Calibrated depth is unavailable for this camera.");
        const data = new Float32Array(await response.arrayBuffer());
        if (signal.aborted) return;
        if (kind === "cloud") {
          orbit(canvas, data, camera, signal);
          info.textContent = `${(data.length / 6).toLocaleString("en-US")} points · Drag to orbit · Scroll to zoom · Double-click to fit`;
          return;
        }
        const range = colorDepth(canvas, data, { width:array.shape[1], height:array.shape[0] });
        info.textContent = `Depth · ${range[0].toFixed(2)} – ${range[1].toFixed(2)} m`;
      } else {
        const res = await fetch(address(endpoint + "/preview"), { signal });
        if (!res.ok) throw new Error("Image preview unavailable.");
        const image = await createImageBitmap(await res.blob());
        if (!signal.aborted) {
          canvas.width = image.width;
          canvas.height = image.height;
          canvas.getContext("2d").drawImage(image, 0, 0);
          const label = array.name.endsWith("/depth_valid") ? "Valid pixels" : kind === "mask" ? "Mask" : kind.toUpperCase();
          info.textContent = `${image.width} × ${image.height} · ${label}`;
        }
        image.close();
        if (signal.aborted) return;
      }
      status.textContent = "Click a pixel to inspect";
      inspectPixels(canvas, status);
    } catch (error) {
      if (!signal.aborted) {
        canvas.hidden = true;
        info.textContent = error.message;
      }
    }
  }

  function change() {
    destroy();
    array = file.arrays[chooser.selectedIndex];
    if (!array) return;
    endpoint = "/arrays/" + array.id;
    find(".de-array-type").textContent = [array.dtype,shape(array),array.unit].filter(Boolean).join(" · ");
    const total = array.shape.reduce((n, d) => n * d, 1);
    offset.max = Math.max(0,total - 1);
    limit.value = total <= 1024 ? Math.max(total,1) : 128;
    media.hidden = !array.preview;
    media.replaceChildren();
    table.replaceChildren();
    const camera = array.camera || item?.masks.find(m => m.callId === file.callId)?.camera;
    const buttons = find(".de-array-buttons");
    buttons.replaceChildren();
    const canProject = recordedDepth && array.preview === "depth" && camera && item?.depthSteps.includes(file.step);
    if (array.preview) preview(array.preview, camera);
    if (canProject) {
      const toggle = document.createElement("button");
      toggle.className = "de-button";
      toggle.textContent = "Point cloud";
      toggle.onclick = () => {
        const cloud = toggle.textContent === "Point cloud";
        toggle.textContent = cloud ? "Depth" : "Point cloud";
        preview(cloud ? "cloud" : "depth", camera);
      };
      buttons.append(toggle);
    }
    const step = array.step ?? file.step;
    if (step != null && item) {
      const jump = document.createElement("button");
      jump.className = "de-link";
      const kind = recordedDepth ? "depth" : array.preview;
      const available = kind === "mask" ? item.masks.some(m => m.step === step && m.camera === camera) :
        kind === "depth" ? recordedDepth && item.depthSteps.includes(step) : kind === "rgb";
      const stream = camera && available && item.cameras.some(c => c.name === camera);
      jump.textContent = (stream ? "View camera · " : "") + "Step " + step + " ↗";
      jump.onclick = async () => {
        if (document.fullscreenElement) await document.exitFullscreen();
        if (!stream) return seek(step);
        const view = media.querySelector("canvas")?.dataset.kind === "cloud" ? "cloud" : kind;
        showCamera(camera, step, view, file.callId, array.name);
      };
      buttons.append(jump);
    }
    slice(0);
  }
  chooser.onchange = change;
  prev.onclick = () => slice(+offset.value - +limit.value);
  next.onclick = () => slice(+offset.value + +limit.value);
  offset.onchange = limit.onchange = () => slice(+offset.value);
  change();
  return { destroy, selected: () => chooser.value };
}
