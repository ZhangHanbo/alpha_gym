export const base = "/api/data-engine";

// The inventory counts physical files. A link also selects one logical frame.
export function rgbAsset(path, camera, step, block = 1) {
  const chunk = Math.floor(step / block);
  return {
    path: `${path}/${camera}/${chunk}.0.0.0`,
    array: block > 1 ? `${camera}@${step}` : camera,
  };
}

const symbols = {
  database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14a8 3 0 0 0 16 0V5M4 12a8 3 0 0 0 16 0"/>',
  folder: '<path d="M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  search: '<circle cx="10" cy="10" r="6.5"/><path d="m15 15 6 6"/>',
  filter: '<path d="M3 7h5m4 0h9M3 17h10m4 0h4"/><circle cx="10" cy="7" r="2"/><circle cx="15" cy="17" r="2"/>',
  refresh: '<path d="M20 10A8 8 0 1 0 20 16M20 4v6h-6"/>',
  side: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M10 4v16"/>',
  link: '<path d="m9 15 6-6m-4-3 2-2a5 5 0 0 1 7 7l-2 2m-12-2-2 2a5 5 0 0 0 7 7l2-2"/>',
  verify: '<path d="M12 2 4 5v6q0 7 8 11 8-4 8-11V5zM8.5 11.5l2.5 2.5 4.5-5"/>',
  cube: '<path d="m12 2 9 5v10l-9 5-9-5V7zm0 20V12m-9-5 9 5 9-5"/>',
  play: '<path fill="currentColor" d="M7 4v16l13-8z"/>',
  pause: '<path stroke-width="4" d="M8 5v14M16 5v14"/>',
  prev: '<path d="M5 5v14m13-14-9 7 9 7z"/>',
  next: '<path d="M19 5v14M6 5l9 7-9 7z"/>',
  loop: '<path d="M4 11V9a3 3 0 0 1 3-3h12m-3-3 3 3-3 3M20 13v2a3 3 0 0 1-3 3H5m3 3-3-3 3-3"/>',
  copy: '<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M4 16H3V3h12v1"/>',
};

export function icon(name) {
  return `<svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${symbols[name]}</svg>`;
}

export function iconButton(id, name, label) {
  return `<button type="button" id="de-${id}" class="de-button de-icon" title="${label}" aria-label="${label}">${icon(name)}</button>`;
}

export const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

export const envName = id => ({
  dual_franka: "Dual Franka", libero_classic: "LIBERO Classic", libero_pro: "LIBERO-Pro",
  robocasa365: "RoboCasa365", behavior_1k: "BEHAVIOR-1K",
})[id] || id || "Unspecified";

export function groupName(arm) {
  const strategy = {
    A:"Composite skill", B:"Selected fixed route", B0:"Fixed route 0", B1:"Fixed route 1",
    C:"Conditional", D:"Conditional + recovery", E:"Private teacher",
  }[arm];
  return [arm, strategy].filter(Boolean).join(" · ");
}

export function verdict(item) {
  if (item.kind === "export") return "Exported";
  if (item.status === "error") return "Error";
  if (item.success === true) return "Success";
  if (item.success === false) return "Failed";
  return "Partial";
}

export function pretty(value) {
  return JSON.stringify(value, null, 2) ?? "—";
}

export async function copy(text, button) {
  const label = button.innerHTML;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "Copied";
  } catch {
    button.textContent = "Copy failed";
  }
  button.disabled = true;
  setTimeout(() => {
    button.innerHTML = label;
    button.disabled = false;
  }, 1400);
}
