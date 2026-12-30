import { base, icon, rgbAsset } from "./data_ui.js";
import { boundedView, fittedImageSize, gestureView, neutralView, pointerCenterAndDistance, viewTransform } from "./camera_view.js";

const names = {
  rgb: "RGB", mask: "Segmentation", depth: "Depth", cloud: "Point cloud", sim: "Simulation",
};
const cameraNames = {
  agentview: "Agent view", robot0_eye_in_hand: "Wrist", base_0_rgb: "Base",
  left_wrist_0_rgb: "Left wrist", right_wrist_0_rgb: "Right wrist",
  robot0_agentview_left: "Left view", robot0_agentview_right: "Right view",
};
const glyphs = {
  hold: '<path d="M3 11a9 9 0 1 1 2.6 7.4M3 5v6h6M12 7v5l3 2"/>',
  streams: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="m3 15 5-5 5 5 3-3 5 5"/><circle cx="15.5" cy="8.5" r="1"/>',
  expand: '<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/>',
  shrink: '<path d="M9 3v6H3m18 0h-6V3M3 15h6v6m6 0v-6h6"/>',
  focus: '<path d="M14 4h6v6M4 14v6h6M20 4l-6 6M4 20l6-6"/>',
  reset: '<path d="M5 10a7 7 0 1 1 1 7M5 4v6h6"/>',
  gap: '<path d="M3 4h18v16H3zM3 15h5m4 0h3m4 0h2M8 4v3m8-3v3"/>',
  1: '<rect x="2" y="4" width="20" height="16" rx="2"/>',
  2: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M12 4v16"/>',
  3: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M9 4v16m6 0V4"/>',
  4: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M12 4v16M2 12h20"/>',
};
const svg = key => `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
  stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${glyphs[key]}</svg>`;
const button = (key, label) => `<button type="button" aria-label="${label}" title="${label}">${svg(key)}</button>`;
const clamp = (x, min, max) => Math.max(min, Math.min(max, x));

// Share pending requests across panes and prefetches. Only keep decoded frames for a short window.
function frameStore() {
  const cache = new Map();
  async function decode(url, binary, signal) {
    const res = await fetch(url, { cache: "no-store", signal });
    if (!res.ok) {
      const detail = await res.json().catch(() => null);
      throw new Error(detail?.error || `Frame unavailable (HTTP ${res.status})`);
    }
    if (binary) return new Float32Array(await res.arrayBuffer());
    return createImageBitmap(await res.blob());
  }
  function drop(url) {
    const item = cache.get(url);
    item.controller.abort();
    item.data?.close?.();
    cache.delete(url);
  }
  return {
    read(url, binary = false) {
      if (cache.has(url)) {
        const entry = cache.get(url);
        cache.delete(url);
        cache.set(url, entry);
        return entry.promise;
      }
      const controller = new AbortController();
      const entry = { controller };
      const limit = setTimeout(() => controller.abort(), 12000);
      entry.promise = decode(url, binary, controller.signal).then(data => {
        if (controller.signal.aborted) {
          data.close?.();
          throw new Error("Frame timed out");
        }
        entry.data = data;
        return data;
      }).catch(error => {
        if (cache.get(url) === entry) cache.delete(url);
        throw error;
      }).finally(() => clearTimeout(limit));
      cache.set(url, entry);
      return entry.promise;
    },
    retain(requests) {
      for (const [url, entry] of cache) {
        if (!requests.has(url) && (!entry.data || cache.size > 16)) drop(url);
      }
    },
    clear() {
      for (const url of cache.keys()) drop(url);
    },
  };
}

export function colorDepth(canvas, values, camera) {
  if (values.length !== camera.width * camera.height) throw new Error("Depth dimensions do not match RGB");
  let near = Infinity, far = 0;
  for (const d of values) {
    if (!Number.isFinite(d) || d <= 0) continue;
    near = Math.min(near, d);
    far = Math.max(far, d);
  }
  if (!far) throw new Error("No valid depth pixels");
  canvas.width = camera.width;
  canvas.height = camera.height;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(canvas.width, canvas.height);
  // Hold the scale across time, including when a new object enters the frame.
  camera.initialRange ??= [Math.floor(near * 100) / 100, Math.ceil(far * 100) / 100];
  if (camera.initialRange[0] === camera.initialRange[1]) camera.initialRange[1] += 0.01;
  camera.range ??= camera.initialRange;
  [near, far] = camera.range;
  const stops = [[252, 231, 118], [49, 206, 173], [31, 139, 181], [67, 66, 147], [39, 21, 77]];
  for (let i = 0; i < values.length; i++) {
    const d = values[i];
    if (!Number.isFinite(d) || d <= 0) continue;
    const value = clamp((d - near) / (far - near), 0, 1) * 4;
    const j = Math.min(3, Math.floor(value));
    for (let c = 0; c < 3; c++) {
      image.data[i * 4 + c] = stops[j][c] + (value - j) * (stops[j + 1][c] - stops[j][c]);
    }
    image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  return [near, far];
}

// Z-up, orthographic projection. The same matrix drives the WebGL and CPU paths.
export function cloudRenderer(canvas) {
  const gl = canvas.getContext("webgl2", { alpha: false });
  const ctx = gl ? null : canvas.getContext("2d");
  let points, center, diameter, extent, yaw, buffer, program;
  if (gl) {
    program = gl.createProgram();
    const shader = (type, source) => {
      const stage = gl.createShader(type);
      gl.shaderSource(stage, "#version 300 es\n" + source);
      gl.compileShader(stage);
      gl.attachShader(program, stage);
      gl.deleteShader(stage);
    };
    shader(gl.VERTEX_SHADER, `
      layout(location=0) in vec3 pos;
      layout(location=1) in vec3 rgb;
      uniform mat3 axes;
      uniform vec3 center;
      uniform vec2 offset;
      uniform float size;
      out vec3 color;
      void main() {
        vec3 p = axes * (pos - center);
        gl_Position = vec4(p.xy + offset, p.z, 1.);
        gl_PointSize = size;
        color = rgb;
      }`);
    shader(gl.FRAGMENT_SHADER, `
      precision mediump float;
      in vec3 color;
      out vec4 pixel;
      void main() { pixel = vec4(color, 1.); }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error("Unable to initialize WebGL");
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0.041, 0.066, 0.11, 1);
    buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    for (let i = 0; i < 2; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, i * 12);
    }
  }
  function fit(data) {
    // Center the initial view on the working area, not a distant wall.
    // Consecutive row-major points estimate the image's horizontal direction.
    const sample = [[], [], []];
    let dx = 0, dy = 0;
    const stride = Math.max(1, Math.ceil(data.length / (6 * 2048))) * 6;
    for (let i = 0; i < data.length; i += stride) {
      for (let j = 0; j < 3; j++) sample[j].push(data[i + j]);
      if (i + 6 >= data.length) continue;
      const x = data[i + 6] - data[i], y = data[i + 7] - data[i + 1];
      const length = Math.hypot(x, y) || 1;
      dx += x / length;
      dy += y / length;
    }
    yaw = Math.atan2(dy, dx);
    for (const axis of sample) axis.sort((a, b) => a - b);
    const percentile = (axis, fraction) => axis[Math.floor((axis.length - 1) * fraction)];
    center = sample.map(axis => percentile(axis, 0.5));
    extent = Math.max(0.001, ...sample.map(axis => axis.at(-1) - axis[0]));
    const spread = tail => Math.max(...sample.map(axis => percentile(axis, 1 - tail) - percentile(axis, tail)));
    // A distant background can fill a fifth of a fixed camera's image.
    diameter = Math.max(extent / 5, Math.min(spread(0.15), 1.45 * spread(0.25)));
  }
  // Keep the orbit center fixed between sparse frames in the same world coordinates.
  let source;
  function update(data, camera) {
    if (!data.length || data.length % 6) throw new Error("No valid points");
    if (camera !== source) fit(data);
    source = camera;
    points = data;
    if (gl) gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  }
  function draw({ turn, pitch, zoom, panX, panY }) {
    if (!points || !canvas.clientWidth || !canvas.clientHeight) return;
    const ratio = Math.min(devicePixelRatio || 1, gl ? 2 : 1);
    const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
    if (w !== canvas.width || h !== canvas.height) {
      canvas.width = w;
      canvas.height = h;
    }
    const x = 1.65 * zoom * Math.min(w, h) / (diameter * w), y = x * w / h, z = 0.5 / extent;
    const ca = Math.cos(yaw + turn), sa = Math.sin(yaw + turn), cb = Math.cos(pitch), sb = Math.sin(pitch);
    const m = [ca*x, -sa*sb*y, -sa*cb*z, sa*x, ca*sb*y, ca*cb*z, 0, cb*y, -sb*z];
    if (gl) {
      gl.viewport(0, 0, w, h);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const at = key => gl.getUniformLocation(program, key);
      gl.uniformMatrix3fv(at("axes"), false, m);
      gl.uniform3fv(at("center"), center);
      gl.uniform2f(at("offset"), panX, panY);
      gl.uniform1f(at("size"), clamp(Math.min(w, h) * zoom * 1.5 / Math.sqrt(points.length / 6), 1, 8));
      gl.drawArrays(gl.POINTS, 0, points.length / 6);
      return;
    }
    const image = ctx.createImageData(w, h);
    const depth = new Float32Array(w * h).fill(Infinity);
    for (let i = 0; i < points.length; i += 6) {
      const a = points[i] - center[0], b = points[i + 1] - center[1], c = points[i + 2] - center[2];
      const u = Math.floor((m[0]*a + m[3]*b + panX + 1) * w / 2);
      const v = Math.floor((1 - m[1]*a - m[4]*b - m[7]*c - panY) * h / 2);
      if (u < 0 || u >= w || v < 0 || v >= h) continue;
      const d = m[2]*a + m[5]*b + m[8]*c, k = v * w + u;
      if (d >= depth[k]) continue;
      depth[k] = d;
      for (let j = 0; j < 3; j++) image.data[k * 4 + j] = points[i + 3 + j] * 255;
      image.data[k * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }
  return {
    update, draw,
    reset() { if (points) fit(points); },
    destroy() {
      if (gl) {
        gl.deleteBuffer(buffer);
        gl.deleteProgram(program);
        gl.getExtension("WEBGL_lose_context")?.loseContext();
      }
    },
  };
}

function fitCloud() {
  return { turn: -0.32, pitch: 0.85, zoom: 1, panX: 0, panY: 0 };
}

function controls(pane, syncView, resetView) {
  const { stage, pixels, cursor } = pane;
  const pointers = new Map();
  function gesture(from, to, scale, shift = false) {
    const bounds = stage.getBoundingClientRect();
    if (pane.kind.value === "cloud") {
      const orbit = pane.orbit;
      orbit.zoom = clamp(orbit.zoom * scale, 0.2, 16);
      if (shift) {
        orbit.panX += 2 * (to.x - from.x) / bounds.width;
        orbit.panY -= 2 * (to.y - from.y) / bounds.height;
      } else {
        orbit.turn += (to.x - from.x) / 110;
        orbit.pitch = clamp(orbit.pitch + (to.y - from.y) / 110, -1.56, 1.56);
      }
      pane.cloud.draw(orbit);
    } else {
      const size = fittedImageSize(bounds, pixels.width, pixels.height);
      syncView(pane, boundedView(gestureView(pane.pose, from, to, scale, bounds, size)));
    }
  }
  stage.addEventListener("wheel", event => {
    if (!pane.ready || !event.deltaY) return;
    event.preventDefault();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? stage.clientHeight : 1);
    const point = { x: event.clientX, y: event.clientY };
    gesture(point, point, Math.exp(-clamp(delta, -160, 160) * 0.002));
  }, { passive: false });
  stage.addEventListener("pointerdown", event => {
    if (!pane.ready || event.button !== 0 || pointers.size >= 2) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    stage.setPointerCapture(event.pointerId);
  });
  stage.addEventListener("pointermove", event => {
    if (!pane.ready) return;
    if (pointers.has(event.pointerId)) {
      const from = pointerCenterAndDistance(pointers.values());
      pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      const to = pointerCenterAndDistance(pointers.values());
      gesture(from, to, from.distance && to.distance ? to.distance / from.distance : 1, event.shiftKey);
    }
    if (!pane.depth) return;
    const bounds = pixels.getBoundingClientRect();
    const size = fittedImageSize(bounds, pixels.width, pixels.height);
    const x = Math.floor(((event.clientX - bounds.left - bounds.width / 2) / size.width + 0.5) * pixels.width);
    const y = Math.floor(((event.clientY - bounds.top - bounds.height / 2) / size.height + 0.5) * pixels.height);
    cursor.hidden = x < 0 || y < 0 || x >= pixels.width || y >= pixels.height;
    if (!cursor.hidden) {
      const d = pane.depth[y * pixels.width + x];
      cursor.textContent = `(${x}, ${y})  ${d > 0 && Number.isFinite(d) ? d.toFixed(3) + " m" : "Invalid"}`;
    }
  });
  stage.addEventListener("lostpointercapture", e => pointers.delete(e.pointerId));
  stage.addEventListener("pointerleave", () => { cursor.hidden = true; });
  stage.addEventListener("dblclick", () => { if (pane.ready) resetView(pane); });
}

function paint(pane) {
  if (!pane.ready || pane.el.hidden) return;
  if (pane.kind.value === "cloud") {
    pane.cloud?.draw(pane.orbit);
  } else {
    const size = fittedImageSize(pane.stage.getBoundingClientRect(), pane.pixels.width, pane.pixels.height);
    pane.layer.style.transform = viewTransform(pane.pose, size);
  }
}

function display(pane, assets) {
  const { kind, pixels, mask, cloudCanvas, layer } = pane;
  const [value, overlay] = assets;
  // Reuse static canvases while advancing the clock. A new candidate or depth
  // range must still repaint the same source step.
  if (pane.ready && pane.value === value && pane.overlay === overlay && pane.rangeUsed === pane.camera.range) return;
  const isCloud = kind.value === "cloud";
  pane.depth = null;
  pane.legend.hidden = kind.value !== "depth";
  pane.maskBar.hidden = kind.value !== "mask";
  pane.meta.hidden = !pane.legend.hidden || !pane.maskBar.hidden;
  mask.hidden = kind.value !== "mask";
  cloudCanvas.hidden = !isCloud;
  layer.hidden = isCloud;
  if (isCloud) {
    pane.cloud ??= cloudRenderer(cloudCanvas);
    pane.cloud.update(value, pane.camera);
    pane.meta.textContent = `${(value.length / 6).toLocaleString("en-US")} pts · Drag to orbit`;
    pane.stage.title = "Z up · Drag to orbit · Shift + drag to pan · Scroll to zoom · Double-click to reset";
  } else {
    pane.stage.title = "Drag to pan · Scroll to zoom · Double-click to fit";
    if (kind.value === "depth") {
      const [near, far] = colorDepth(pixels, value, pane.camera);
      pane.legend.firstElementChild.textContent = near.toFixed(2);
      pane.legend.querySelector("span:last-of-type").textContent = far.toFixed(2) + " m";
      pane.depth = value;
    } else {
      pixels.width = value.width;
      pixels.height = value.height;
      pixels.getContext("2d").drawImage(value, 0, 0);
      pane.meta.textContent = `${value.width} × ${value.height}`;
      if (overlay) {
        if (overlay.width !== value.width || overlay.height !== value.height) throw new Error("Mask size mismatch");
        mask.width = value.width;
        mask.height = value.height;
        const ctx = mask.getContext("2d");
        ctx.drawImage(overlay, 0, 0);
        ctx.globalCompositeOperation = "source-in";
        ctx.fillStyle = "#1ff5ba";
        ctx.fillRect(0, 0, mask.width, mask.height);
      }
    }
  }
  pane.gap.hidden = true;
  pane.cursor.hidden = true;
  pane.value = value;
  pane.overlay = overlay;
  pane.rangeUsed = pane.camera.range;
  pane.ready = true;
  paint(pane);
}

function missing(pane, step, message, jumps = []) {
  pane.ready = false;
  pane.depth = null;
  pane.layer.hidden = pane.cloudCanvas.hidden = pane.cursor.hidden = true;
  pane.legend.hidden = pane.maskBar.hidden = pane.range.hidden = true;
  pane.meta.hidden = false;
  pane.meta.textContent = "No frame";
  pane.tick.textContent = `#${step}`;
  pane.tick.disabled = true;
  pane.tick.onclick = null;
  pane.tick.title = "";
  pane.el.removeAttribute("data-held");
  pane.stage.title = "";
  delete pane.el.dataset.step;
  pane.gap.hidden = false;
  pane.gap.querySelector("span").textContent = message;
  pane.gap.querySelector("div").replaceChildren(...jumps.map(([title, action]) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = title;
    btn.onclick = action;
    return btn;
  }));
}

export function createDataViewer(element, { seek, openFile }) {
  element.classList.add("de-viewer");
  const host = element.closest("[data-de-player]") || element;
  const store = frameStore();
  const panes = [];
  const observer = new ResizeObserver(() => panes.forEach(paint));
  let episode, privateMode, cameras, masks, available, grid, link, expand, layouts;
  let holdLast = true;
  let step = 0, version = 0, count = 0, linked, focus, replay, saved;

  function syncView(source, pose) {
    for (const pane of panes) {
      if (source === pane || (linked && source.camera === pane.camera)) {
        pane.pose = pose;
        paint(pane);
      }
    }
  }

  function resetView(pane) {
    pane.orbit = fitCloud();
    pane.cloud?.reset();
    syncView(pane, neutralView);
  }

  function changeCamera(pane, refresh = true) {
    for (const item of panes) {
      if (!linked && item !== pane) continue;
      item.ready = false;
      item.range.hidden = true;
      item.camera = cameras.get(pane.select.value);
      item.select.value = item.camera.name;
      item.select.title = item.camera.name;
      item.pose = neutralView;
      item.orbit = fitCloud();
    }
    if (refresh) redraw();
  }

  function showCamera(camera, index, kind = "rgb", callId, array) {
    if (!grid || !cameras.has(camera)) return;
    const visible = panes.filter(p => !p.el.hidden);
    const pane = visible.find(p => p.kind.value === kind) || visible[0];
    if (![...pane.kind.options].some(option => option.value === kind)) return seek(index);
    pane.kind.value = kind;
    pane.select.value = camera;
    if (kind === "mask") {
      const entries = masks.get(camera)?.get(index);
      pane.requestedMask = entries?.find(c => c.callId === callId && "mask_" + c.index === array);
    }
    changeCamera(pane, false);
    seek(index);
    host.scrollIntoView({ block: "nearest" });
  }

  function buildPane(index) {
    const el = document.createElement("section");
    el.className = "de-pane";
    const number = index + 1;
    el.setAttribute("aria-label", `Stream ${number}`);
    el.innerHTML = `
      <div class="de-pane-head">
        <select class="de-pane-kind" aria-label="Stream ${number} type"></select>
        <select class="de-pane-camera" aria-label="Stream ${number} camera"></select>
        ${button("focus", "Focus stream " + number)}
      </div>
      <div class="de-pane-stage">
        <div class="de-pane-layer" hidden><canvas></canvas><canvas hidden></canvas></div>
        <canvas class="de-pane-cloud" hidden></canvas>
        <output class="de-pane-cursor" hidden></output>
        <div class="de-pane-gap" hidden>${svg("gap")}<span></span><div></div></div>
        <form class="de-pane-range" hidden>
          <label>Near (m)<input type="number" min="0" step="0.01" required></label>
          <label>Far (m)<input type="number" min="0.01" step="0.01" required></label>
          <button type="button">Reset</button>
          <button type="submit">Apply</button>
        </form>
      </div>
      <div class="de-pane-foot">
        <button type="button" class="de-pane-step" disabled></button>
        <span class="de-pane-meta"></span>
        <button type="button" class="de-pane-scale" hidden aria-label="Stream ${number} depth range"
          title="Edit near and far limits · Fixed per camera"><span></span><i></i><span></span>
          <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true" fill="none" stroke="currentColor">
            <path d="M1 5h8m3 0h3M1 11h3m3 0h8"/><circle cx="10.5" cy="5" r="1.5"/><circle cx="5.5" cy="11" r="1.5"/>
          </svg>
        </button>
        <div class="de-pane-masks" hidden>
          <select aria-label="Stream ${number} mask candidate"></select>
          <input aria-label="Stream ${number} mask opacity" type="range" min="0" max="100" value="65">
        </div>
      </div>`;
    const get = selector => el.querySelector(selector);
    const pane = {
      el, kind: get(".de-pane-kind"), select: get(".de-pane-camera"), focus: get("button"),
      stage: get(".de-pane-stage"), layer: get(".de-pane-layer"), pixels: get("canvas"),
      mask: get("canvas + canvas"), cloudCanvas: get(".de-pane-cloud"), gap: get(".de-pane-gap"),
      tick: get(".de-pane-step"), meta: get(".de-pane-meta"), legend: get(".de-pane-scale"),
      maskBar: get(".de-pane-masks"), candidate: get(".de-pane-masks select"), cursor: get("output"),
      range: get(".de-pane-range"),
      pose: neutralView, orbit: fitCloud(), ready: false,
    };
    for (const name of cameras.keys()) pane.select.add(new Option(cameraNames[name] || name, name));
    pane.select.disabled = cameras.size === 1;
    pane.select.onchange = () => changeCamera(pane);
    pane.kind.onchange = () => {
      pane.ready = false;
      pane.range.hidden = true;
      if (pane.kind.value === "mask" && !masks.has(pane.camera.name)) {
        pane.select.value = masks.keys().next().value;
        changeCamera(pane);
      } else redraw();
    };
    pane.focus.onclick = () => {
      focus = focus === pane ? null : pane;
      layout(count);
    };
    pane.candidate.onchange = () => redraw();
    const [near, far] = pane.range.querySelectorAll("input");
    pane.range.onpointerdown = e => e.stopPropagation();
    pane.range.onwheel = e => e.stopPropagation();
    pane.range.ondblclick = e => e.stopPropagation();
    pane.range.onpointermove = e => e.stopPropagation();
    pane.range.onkeydown = e => { if (e.key === "Escape") pane.range.hidden = true; };
    pane.range.oninput = () => far.setCustomValidity("");
    pane.legend.onclick = () => {
      pane.range.hidden = !pane.range.hidden;
      if (pane.range.hidden) return;
      const limits = pane.camera.range;
      near.value = limits[0].toFixed(2);
      far.value = limits[1].toFixed(2);
      far.setCustomValidity("");
      near.focus();
    };
    pane.range.onsubmit = e => {
      e.preventDefault();
      if (near.valueAsNumber >= far.valueAsNumber) {
        far.setCustomValidity("Far must be greater than near.");
        far.reportValidity();
        return;
      }
      pane.camera.range = [near.valueAsNumber, far.valueAsNumber];
      pane.range.hidden = true;
      redraw();
    };
    pane.range.querySelector("button").onclick = () => {
      pane.camera.range = pane.camera.initialRange;
      pane.range.hidden = true;
      redraw();
    };
    const opacity = get(".de-pane-masks input");
    opacity.oninput = () => {
      pane.mask.style.opacity = opacity.valueAsNumber / 100;
      opacity.title = "Mask opacity " + opacity.value + "%";
    };
    opacity.oninput();
    controls(pane, syncView, resetView);
    observer.observe(pane.stage);
    grid.append(el);
    return pane;
  }

  function layout(n, refresh = true) {
    count = n;
    grid.dataset.count = String(focus ? 1 : n);
    layouts.forEach((btn, i) => btn.setAttribute("aria-pressed", String(i + 1 === n)));
    link.setAttribute("aria-pressed", String(linked));
    link.disabled = count < 2 || cameras.size === 1;
    panes.forEach((pane, i) => {
      pane.el.hidden = i >= count || Boolean(focus && focus !== pane);
      pane.focus.hidden = count < 2;
      pane.focus.title = focus ? "Restore layout" : "Focus stream " + (i + 1);
      pane.focus.setAttribute("aria-label", pane.focus.title);
      pane.focus.innerHTML = svg(focus ? "shrink" : "focus");
      if (pane.el.hidden) pane.ready = false;
    });
    if (refresh) redraw();
  }

  function configure(comparing) {
    const first = masks.keys().next().value ?? episode.cameras[0].name;
    const variants = [["rgb", first]];
    if (comparing) variants.push(["sim", first]);
    if (masks.size) variants.push(["mask", first]);
    if (episode.depthSteps.length) variants.push(["depth", first]);
    if (episode.depthSteps.length) variants.push(["cloud", first]);
    for (const camera of cameras.keys()) if (camera !== first) variants.push(["rgb", camera]);
    if (comparing) {
      saved = { count, linked, selection: panes.map(p => [p.kind.value, p.select.value]) };
    }
    const restore = comparing ? null : saved;
    count = restore?.count ?? Math.min(comparing ? 2 : 3, variants.length);
    linked = restore?.linked ?? (new Set(variants.slice(0, count).map(item => item[1])).size === 1);
    focus = null;
    element.querySelector(".de-view-title").textContent = comparing ? "Replay comparison" : "Streams";
    const kinds = [...new Set(variants.map(item => item[0]))];
    layouts.forEach((btn, i) => { btn.disabled = i >= cameras.size * kinds.length; });
    panes.forEach((pane, i) => {
      const [kind, camera] = restore?.selection[i] || variants[i % variants.length];
      pane.kind.replaceChildren(...kinds.map(key => new Option(comparing && key === "rgb" ? "Recorded" : names[key], key)));
      pane.kind.value = kind;
      pane.kind.disabled = kinds.length === 1;
      pane.camera = cameras.get(camera);
      pane.select.value = camera;
      pane.select.title = camera;
      pane.pose = neutralView;
      pane.orbit = fitCloud();
      pane.range.hidden = true;
      pane.ready = false;
    });
    if (restore) saved = null;
    layout(count, false);
  }

  function refreshFullscreen() {
    if (!expand) return;
    const active = document.fullscreenElement === host;
    expand.title = active ? "Exit fullscreen (F)" : "Fullscreen (F)";
    expand.setAttribute("aria-label", expand.title);
    expand.innerHTML = svg(active ? "shrink" : "expand");
  }
  document.addEventListener("fullscreenchange", refreshFullscreen);

  function load(data, visiblePrivate = false, single = false) {
    clear();
    episode = data;
    privateMode = visiblePrivate;
    cameras = new Map(episode.cameras.map(camera => [camera.name, { ...camera }]));
    if (!cameras.size || !episode.frames.length) {
      element.innerHTML = '<div class="de-view-empty">No camera frames recorded</div>';
      return;
    }
    masks = new Map();
    for (const item of data.masks) {
      if (!cameras.has(item.camera) || !item.candidates.length) continue;
      if (!masks.has(item.camera)) masks.set(item.camera, new Map());
      const entries = masks.get(item.camera);
      if (!entries.has(item.step)) entries.set(item.step, []);
      for (const c of item.candidates) entries.get(item.step).push({
        ...c, callId: item.callId, prompt: item.prompt, isSelected: c.index === item.selected,
      });
    }
    available = new Set(data.frames.map(f => f.step));
    element.innerHTML = `
      <div class="de-view-tools">
        ${svg("streams")}<strong class="de-view-title">Streams</strong>
        <div class="de-view-layout" role="group" aria-label="Stream layout">
          ${[1,2,3,4].map(n => button(n, n === 1 ? "1 view" : n + " views")).join("")}
        </div>
        <button type="button" class="de-view-hold" aria-label="Hold last frame" aria-pressed="${holdLast}"
          title="Keep the last recorded segmentation, depth and point cloud between samples"
          ${masks.size || episode.depthSteps.length ? "" : "hidden"}>${svg("hold")}<span>Hold last frame</span></button>
        <button type="button" class="de-view-link" aria-label="Link cameras"
          title="Link camera selection, pan and zoom">${icon("link")}<span>Link cameras</span></button>
        ${button("reset", "Reset all views")}
        ${button("expand", "Fullscreen (F)")}
      </div><div class="de-view-grid"></div>`;
    grid = element.querySelector(".de-view-grid");
    link = element.querySelector(".de-view-link");
    const hold = element.querySelector(".de-view-hold");
    hold.onclick = () => {
      holdLast = !holdLast;
      hold.setAttribute("aria-pressed", String(holdLast));
      redraw();
    };
    layouts = [...element.querySelectorAll(".de-view-layout button")];
    for (let i = 0; i < 4; i++) panes.push(buildPane(i));
    layouts.forEach((btn, i) => {
      btn.onclick = () => {
        focus = null;
        if (linked && i + 1 > count) {
          for (const pane of panes.slice(count, i + 1)) {
            if (pane.select.value !== panes[0].select.value) linked = false;
          }
        }
        layout(i + 1);
      };
    });
    link.onclick = () => {
      linked = !linked;
      link.setAttribute("aria-pressed", String(linked));
      if (linked) changeCamera(focus || panes[0]);
    };
    link.nextElementSibling.onclick = () => panes.forEach(resetView);
    expand = link.nextElementSibling.nextElementSibling;
    expand.hidden = !document.fullscreenEnabled;
    expand.onclick = () => {
      const action = document.fullscreenElement === host ? document.exitFullscreen() : host.requestFullscreen();
      action.catch(() => { expand.title = "Fullscreen unavailable"; });
    };
    refreshFullscreen();
    configure(false);
    if (single) layout(1, false);
  }

  function url(camera, index, type, candidate) {
    const params = new URLSearchParams({ camera });
    if (type === "sim") return `${base}/replays/${replay.id}/frames/${index}?${params}`;
    if (privateMode) params.set("private", "1");
    if (candidate) {
      params.set("call", candidate.callId);
      params.set("mask", candidate.index);
    }
    return `${base}/episodes/${episode.id}/frames/${index}/${type}?${params}`;
  }

  function gaps(steps) {
    let prev, next;
    for (const n of steps) {
      if (n < step && (prev === undefined || n > prev)) prev = n;
      if (n > step && (next === undefined || n < next)) next = n;
    }
    const jumps = [];
    if (prev !== undefined) jumps.push(["← #" + prev, () => seek(prev)]);
    if (next !== undefined && (!replay || next <= replay.step)) jumps.push(["#" + next + " →", () => seek(next)]);
    return jumps;
  }

  // Resolve from the timeline, independent of playback direction or seek history.
  function sourceAt(steps) {
    let previous;
    for (const n of steps) {
      if (n === step) return n;
      if (holdLast && n < step && (previous === undefined || n > previous)) previous = n;
    }
    return previous;
  }

  function requestFor(pane) {
    const kind = pane.kind.value, camera = pane.camera.name;
    pane.el.dataset.kind = kind;
    if (kind === "sim" && step > replay.step) {
      return { gap: replay.status === "error" ? "Replay unavailable" : "Waiting for simulation…" };
    }
    if (!available.has(step)) return { gap: "Frame not recorded", jumps: gaps(available) };
    if (kind === "depth" || kind === "cloud") {
      const source = sourceAt(episode.depthSteps);
      if (source === undefined) return { gap: "No depth at this step", jumps: gaps(episode.depthSteps) };
      return { source, urls: [url(camera, source, kind)], binary: true };
    }
    if (kind === "mask") {
      const entries = masks.get(camera);
      if (!entries) {
        const source = masks.keys().next().value;
        return { gap: "No masks for this camera", jumps: [[cameraNames[source] || source, () => {
          pane.select.value = source;
          changeCamera(pane);
        }]] };
      }
      const source = sourceAt(entries.keys());
      if (source === undefined) return { gap: "No mask at this step", jumps: gaps(entries.keys()) };
      const candidates = entries.get(source);
      if (pane.choices !== candidates) {
        pane.choices = candidates;
        pane.candidate.replaceChildren(...candidates.map((item, index) => {
          const score = Number.isFinite(item.score) ? ` · ${Math.round(item.score * 100)}%` : "";
          return new Option(`${item.prompt || "Mask"} ${item.index + 1}${score}${item.isSelected ? " ✓" : ""}`, index);
        }));
        pane.candidate.selectedIndex = Math.max(0, candidates.findIndex(item => item.isSelected));
      }
      if (pane.requestedMask) {
        const selected = candidates.indexOf(pane.requestedMask);
        if (selected >= 0) pane.candidate.selectedIndex = selected;
        pane.requestedMask = null;
      }
      const candidate = candidates[pane.candidate.selectedIndex];
      pane.candidate.title = `${pane.candidate.selectedOptions[0].text} · ${candidate.callId}`;
      // Freeze the matching RGB with its mask to keep the overlay registered.
      return { source, urls: [url(camera, source, "rgb"), url(camera, source, "mask", candidate)] };
    }
    return { source: step, urls: [url(camera, step, kind)] };
  }

  function sourceFile(pane, source) {
    const kind = pane.kind.value, camera = pane.camera.name;
    if (kind === "sim") return null;
    if (kind === "depth" || kind === "cloud") {
      return {path:episode.depthFiles[source], array:camera + "/depth"};
    }
    const prefix = episode.kind === "raw" ? "public/" : "";
    if (kind === "mask") {
      const choice = pane.choices[pane.candidate.selectedIndex];
      const ref = episode.receipts.find(r => r.call_id === choice.callId)?.result?.model_io;
      return ref && {path:prefix + ref.file, array:"mask_" + choice.index};
    }
    const {frame,frameBlocks} = episode.frames[source];
    return frame === "cameras.zarr" ? rgbAsset(prefix + frame, camera, source, frameBlocks?.[camera]) :
      {path:prefix + frame, array:camera};
  }

  async function render(index, job = null) {
    if (!grid) return;
    const ticket = ++version;
    step = index;
    const changed = Boolean(replay) !== Boolean(job);
    replay = job;
    if (changed) configure(Boolean(job));
    grid.setAttribute("aria-busy", "true");
    const requests = panes.filter(pane => !pane.el.hidden).map(pane => ({ pane, ...requestFor(pane) }));
    store.retain(new Set(requests.flatMap(req => req.urls || [])));
    const results = await Promise.all(requests.map(async ({ urls, binary }) => {
      if (!urls) return null;
      try {
        return await Promise.all(urls.map(path => store.read(path, binary)));
      } catch (error) {
        return error;
      }
    }));
    // Commit all panes together. A seek or camera switch invalidates the whole batch.
    if (ticket !== version) return;
    grid.setAttribute("aria-busy", "false");
    requests.forEach(({ pane, source, gap, jumps }, i) => {
      if (gap) return missing(pane, step, gap, jumps);
      try {
        if (results[i] instanceof Error) throw results[i];
        display(pane, results[i]);
        const held = source !== step;
        pane.el.dataset.step = String(source);
        pane.el.toggleAttribute("data-held", held);
        pane.tick.textContent = held ? `Held #${source}` : `#${source}`;
        const file = sourceFile(pane, source);
        pane.tick.disabled = !file;
        pane.tick.title = file ? `Inspect ${file.path} · ${file.array} at step ${source}` : "Simulation";
        pane.tick.onclick = file ? async () => {
          if (document.fullscreenElement === host) await document.exitFullscreen();
          openFile(file);
        } : null;
      } catch (error) {
        missing(pane, step, error.message, [["Retry", redraw]]);
      }
    });
  }

  function redraw() {
    return render(step, replay);
  }

  function prefetch(index) {
    if (!grid || !available.has(index)) return;
    for (const pane of panes) {
      const kind = pane.kind.value;
      if (pane.el.hidden || !["rgb", "sim", "mask"].includes(kind)) continue;
      if (kind === "sim" && index > replay.step) continue;
      if (kind === "mask" && !masks.get(pane.camera.name)?.has(index)) continue;
      store.read(url(pane.camera.name, index, kind === "sim" ? "sim" : "rgb")).catch(() => {});
    }
  }

  function clear() {
    ++version;
    step = 0;
    episode = privateMode = replay = saved = focus = grid = expand = masks = cameras = available = link = layouts = null;
    store.clear();
    observer.disconnect();
    panes.splice(0).forEach(p => p.cloud?.destroy());
    element.replaceChildren();
  }

  function destroy() {
    clear();
    document.removeEventListener("fullscreenchange", refreshFullscreen);
  }
  return { load, render, clear, prefetch, destroy, showCamera };
}
