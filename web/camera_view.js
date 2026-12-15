const minZoom = 0.65;
const maxZoom = 4;
const viewAxes = ["panX", "panY", "zoom"];

export const neutralView = Object.freeze({ panX: 0, panY: 0, zoom: 1 });

function clamp(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, value));
}

export function boundedView({ panX, panY, zoom }) {
  const bounded = (value, minimum, maximum) => Math.round(100000 * clamp(value, minimum, maximum)) / 100000;
  return {
    panX: bounded(panX, -1, 1),
    panY: bounded(panY, -1, 1),
    zoom: bounded(zoom, minZoom, maxZoom),
  };
}

export function equalView(left, right) {
  return Boolean(left && right) && viewAxes.every((axis) => Math.abs(left[axis] - right[axis]) < 0.00001);
}

export function fittedImageSize({ width, height }, naturalWidth, naturalHeight) {
  if (!naturalWidth || !naturalHeight) {
    return { width, height };
  }
  const scale = Math.min(width / naturalWidth, height / naturalHeight);
  return { width: naturalWidth * scale, height: naturalHeight * scale };
}

export function viewTransform({ panX, panY, zoom }, { width, height }) {
  return `translate(${-panX * width * zoom / 2}px, ${panY * height * zoom / 2}px) scale(${zoom})`;
}

export function pointerCenterAndDistance(points) {
  const [first, second] = points;
  if (!second) {
    return { ...first, distance: 0 };
  }
  return {
    x: (first.x + second.x) / 2,
    y: (first.y + second.y) / 2,
    distance: Math.hypot(first.x - second.x, first.y - second.y),
  };
}

export function gestureView(view, from, to, scale, bounds, image) {
  const x = bounds.left + bounds.width / 2;
  const y = bounds.top + bounds.height / 2;
  const zoom = clamp(view.zoom * scale, minZoom, maxZoom);
  return {
    zoom,
    panX: view.panX + 2 * ((from.x - x) / view.zoom - (to.x - x) / zoom) / image.width,
    panY: view.panY - 2 * ((from.y - y) / view.zoom - (to.y - y) / zoom) / image.height,
  };
}

export function cameraGestures({ viewport, camera, enabled, pose, apply, repaint, beforeGesture }) {
  const cameraPointers = new Map();
  viewport.addEventListener("pointerdown", (event) => {
    if (!enabled() || event.button !== 0 || cameraPointers.size === 2) {
      return;
    }
    beforeGesture();
    cameraPointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    viewport.setPointerCapture(event.pointerId);
    viewport.dataset.dragging = "true";
  });
  viewport.addEventListener("pointermove", (event) => {
    if (!cameraPointers.has(event.pointerId)) {
      return;
    }
    const previous = pointerCenterAndDistance(cameraPointers.values());
    cameraPointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    const next = pointerCenterAndDistance(cameraPointers.values());
    const scale = previous.distance > 0 && next.distance > 0 ? next.distance / previous.distance : 1;
    moveCameraView(previous, next, scale);
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    viewport.addEventListener(type, (event) => {
      if (cameraPointers.delete(event.pointerId) && !cameraPointers.size) {
        viewport.dataset.dragging = "false";
      }
    });
  }
  function moveCameraView(from, to, scale) {
    const bounds = viewport.getBoundingClientRect();
    const size = fittedImageSize(bounds, camera.naturalWidth, camera.naturalHeight);
    apply(gestureView(pose(), from, to, scale, bounds, size));
  }
  viewport.addEventListener("wheel", (event) => {
    if (!enabled() || !event.deltaY) {
      return;
    }
    event.preventDefault();
    const bounds = viewport.getBoundingClientRect();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? bounds.height : 1);
    const pointer = { x: event.clientX, y: event.clientY };
    moveCameraView(pointer, pointer, Math.exp(-delta * 0.002));
  }, { passive: false });
  window.addEventListener("resize", () => {
    if (enabled()) {
      repaint();
    }
  });

  return () => {
    cameraPointers.clear();
    viewport.dataset.dragging = "false";
  };
}
