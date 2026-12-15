import { groupedOptions, selectHasValue } from "./case_fields.js";

function buildField(spec, index) {
  const field = document.createElement("label");
  const name = spec.components?.[index] || `Value ${index + 1}`;
  const unit = spec.units?.[index];
  field.textContent = unit && unit !== "1" ? `${name} (${unit})` : name;
  const input = document.createElement("input");
  input.type = "number";
  input.step = "any";
  input.required = true;
  input.autocomplete = "off";
  field.append(input);
  const low = spec.low?.[index];
  const high = spec.high?.[index];
  if (Number.isFinite(low) || Number.isFinite(high)) {
    const range = document.createElement("small");
    range.textContent = `${Number.isFinite(low) ? low : "−∞"} to ${Number.isFinite(high) ? high : "∞"}`;
    // Native validators retain authority, including coupled limits and tolerances.
    range.id = `native-range-${index}`;
    range.setAttribute("aria-hidden", "true");
    input.setAttribute("aria-describedby", range.id);
    field.append(range);
  }
  return { field, input };
}

function nativeEditor(submit) {
  const panel = document.querySelector("#native-panel");
  const form = document.querySelector("#native-action-form");
  const contract = document.querySelector("#native-action-contract");
  const fields = document.querySelector("#native-action-fields");
  const apply = document.querySelector("#native-apply");
  const hold = document.querySelector("#native-hold");
  const source = document.querySelector("#native-source");
  let inputs = [];
  let signature = "";
  let step = 0;
  let values;
  const edited = new Map();

  function updateSource() {
    const firstEdit = Math.min(...edited.values());
    source.dataset.stale = String(firstEdit < step);
    const notes = [];
    if (values) notes.push(`Hold at step ${step}`);
    if (edited.size) {
      notes.push(`${edited.size} edited at step ${firstEdit}`);
      if (firstEdit < step) notes.push("State changed. Review edits or fill the latest hold.");
    }
    source.textContent = notes.join(" · ");
    source.hidden = !notes.length;
  }

  function followHold() {
    if (values) {
      inputs.forEach((input, index) => {
        if (!edited.has(input)) input.value = values[index];
      });
    }
    updateSource();
  }

  function clear() {
    edited.clear();
    for (const input of inputs) input.value = "";
    values = undefined;
    updateSource();
  }

  function update(session) {
    const spec = session?.actionSpec;
    const count = spec?.shape?.length === 1 ? spec.shape[0] : 0;
    const key = count ? JSON.stringify([session.id, spec]) : "";
    panel.hidden = count === 0;
    if (key !== signature) {
      signature = key;
      clear();
      const entries = Array.from({ length: count }, (_, index) => buildField(spec, index));
      fields.replaceChildren(...entries.map(({ field }) => field));
      inputs = entries.map(({ input }) => input);
      contract.textContent = count ? [spec.contract, spec.frame, `${count} values`].filter(Boolean).join(" · ") : "";
      panel.open = false;
    }
    if (count && session.state === "ready") {
      step = session.step ?? session.episode?.controlStep ?? 0;
      values = session.holdAction?.length === count ? session.holdAction : undefined;
      followHold();
    }
  }

  fields.addEventListener("input", ({ target }) => {
    edited.set(target, step);
    updateSource();
  });
  hold.addEventListener("click", () => {
    edited.clear();
    followHold();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (apply.disabled) return;
    const action = inputs.map((input) => input.valueAsNumber);
    if (action.length && action.every(Number.isFinite)) submit(action);
  });
  return {
    update, clear,
    allow(enabled) {
      apply.disabled = !enabled || !inputs.length;
      hold.disabled = !enabled;
      hold.hidden = !values;
    },
  };
}

function keyboardControl({ viewport, escape, send, selectJoint, bindings, listening, enabled }) {
  const baseKeys = new Set(["w", "s", "a", "d"]);
  const strafeKeys = new Set(["q", "e"]);
  const eeKeys = new Set(["arrowup", "arrowdown", "arrowleft", "arrowright", "r", "f"]);
  const heldKeys = new Map();
  const motionInterval = 100;
  const chordDelay = 24;
  let motionTimer;
  let nextMotionAt = 0;
  function clearMotion() {
    heldKeys.clear();
    clearTimeout(motionTimer);
    motionTimer = undefined;
    nextMotionAt = 0;
  }

  function canMove() {
    return !document.hidden && document.activeElement === viewport && enabled();
  }

  function scheduleMotion() {
    if (motionTimer !== undefined || !canMove() || !heldKeys.size) {
      return;
    }
    motionTimer = setTimeout(sendMotion, Math.max(chordDelay, nextMotionAt - performance.now()));
  }

  function sendMotion() {
    motionTimer = undefined;
    if (!canMove()) {
      return;
    }

    const { shared, hasStrafe, hasJoints, usingEndEffector, arm, joint } = bindings();
    const keys = new Set(heldKeys.values());
    const direction = (positive, negative) => Number(keys.has(positive)) - Number(keys.has(negative));
    const command = { action: "move", forward: direction("w", "s"), turn: direction("a", "d") };
    if (hasStrafe) {
      command.strafe = direction("q", "e");
    }
    if (arm) {
      command.arm = arm;
    }
    const vertical = direction("arrowup", "arrowdown");
    if (usingEndEffector) {
      const ee = [vertical, direction("arrowleft", "arrowright"), direction("r", "f")];
      if (ee.some(Boolean)) {
        command.ee = ee;
      }
    } else if (vertical && hasJoints) {
      command.joint = joint;
      command.direction = vertical;
    }
    if (keys.has("[") !== keys.has("]")) {
      command.gripper = keys.has("[");
    }

    if (command.forward || command.turn || command.strafe || command.ee || command.joint || command.gripper !== undefined) {
      nextMotionAt = performance.now() + motionInterval;
      send(command);
      if (!shared) {
        for (const [code, key] of heldKeys) {
          if (key === "[" || key === "]") heldKeys.delete(code);
        }
      }
    }
  }

  viewport.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      clearMotion();
      escape();
      return;
    }
    if (!listening() || event.ctrlKey || event.metaKey || event.altKey) return;
    const { shared, hasBase, hasStrafe, hasJoints, hasGripper, usingEndEffector, joint, jointCount } = bindings();
    const key = event.key.toLowerCase();
    const gripperKey = hasGripper && (key === "[" || key === "]");
    const digit = /^[1-7]$/.test(key) ? Number(key) : 0;
    const jointKey = hasJoints && !usingEndEffector && digit > 0 && (!shared || digit <= jointCount);
    const movementKey = (hasBase && baseKeys.has(key)) || (hasStrafe && strafeKeys.has(key)) || (usingEndEffector
      ? eeKeys.has(key) : hasJoints && (!shared || joint) && (key === "arrowup" || key === "arrowdown"));
    if (!gripperKey && !jointKey && !movementKey) {
      return;
    }
    event.preventDefault();
    if (event.repeat) {
      return;
    }
    if (jointKey) {
      selectJoint(digit);
    } else {
      heldKeys.set(event.code || key, key);
    }
    scheduleMotion();
  });

  window.addEventListener("keyup", (event) => {
    if (heldKeys.delete(event.code || event.key.toLowerCase())) {
      scheduleMotion();
    }
  });
  viewport.addEventListener("blur", clearMotion);
  window.addEventListener("blur", clearMotion);
  return { clearMotion, scheduleMotion };
}

export function manualControls({ catalog, client, permissions, refresh, viewport }) {
  const legacyModeField = document.querySelector("#legacy-mode-field");
  const controlSelect = document.querySelector("#simulator-control-mode");
  const armField = document.querySelector("#arm-field");
  const armSelect = document.querySelector("#simulator-arm");
  const jointField = document.querySelector("#joint-field");
  const jointSelect = document.querySelector("#simulator-joint");
  const jointLabel = document.querySelector("#joint-selection");
  const keyboardPanel = document.querySelector("#keyboard-panel");
  const jointKeyHelp = document.querySelector("#joint-key-help");
  const jointKeys = document.querySelectorAll("[data-joint-key]");
  const cartesianKeys = document.querySelectorAll("[data-ee-key]");
  const cartesianNote = document.querySelector("#cartesian-note");
  const fetchKeys = document.querySelectorAll("[data-fetch-key]");
  const strafeKey = document.querySelector("[data-strafe-key]");
  const gripperKeyRow = document.querySelector("[data-gripper-key]");
  const manualControls = document.querySelector("#manual-controls");
  const armLabels = { left: "Left arm", right: "Right arm" };
  let arms = [];
  let joints = [];
  let jointChoices = [];
  let hasBase = false;
  let hasStrafe = false;
  let hasEndEffector = false;
  let hasJoints = false;
  let hasGripper = false;
  let preferredMode = "ee";
  let selectedJoint = 1;

  const editor = nativeEditor((values) => {
    clearMotion();
    client.send({ action: "native", values });
  });
  const { clearMotion, scheduleMotion } = keyboardControl({
    viewport, escape: () => document.querySelector("#live-tab").focus(), send: client.send,
    bindings: () => ({
      shared: catalog.profile?.shared, hasBase, hasStrafe, hasJoints, hasGripper, usingEndEffector: controlMode() === "ee",
      arm: arms.length ? armSelect.value : null, joint: catalog.profile?.shared ? jointSelect.value : selectedJoint,
      jointCount: jointChoices.length,
    }),
    listening: () => permissions().manual,
    enabled: () => permissions().canSend("move"),
    selectJoint(digit) {
      if (catalog.profile.shared) jointSelect.value = jointChoices[digit - 1].id;
      else selectedJoint = digit;
      refresh();
    },
  });

  function controlMode() {
    return catalog.profile?.shared ? client.current?.controls?.mode : controlSelect.value;
  }

  function keyboardAvailable() {
    return hasBase || hasStrafe || hasEndEffector || hasJoints || hasGripper;
  }

  function updateJointChoices() {
    const available = joints.filter((joint) => !joint.arm || joint.arm === armSelect.value);
    if (available.length !== jointChoices.length || available.some((joint, index) => joint.id !== jointChoices[index].id)) {
      const previous = jointSelect.value;
      jointChoices = available;
      jointSelect.replaceChildren(...groupedOptions(jointChoices));
      if (selectHasValue(jointSelect, previous)) {
        jointSelect.value = previous;
      }
    }
  }

  function updateKeyMap() {
    const shared = catalog.profile?.shared;
    const capabilities = client.current?.controls;
    if (shared) {
      hasBase = Boolean(capabilities?.base);
      hasStrafe = Boolean(capabilities?.strafe);
      hasEndEffector = capabilities?.mode === "ee";
      hasJoints = capabilities?.mode === "joint" && Boolean(capabilities.joints?.length);
      hasGripper = Boolean(capabilities?.gripper);
    } else {
      hasBase = Boolean(catalog.profile?.base);
      hasStrafe = false;
      hasEndEffector = Boolean(catalog.profile?.ee);
      hasJoints = Boolean(catalog.profile && catalog.profile.joint !== false);
      hasGripper = Boolean(catalog.profile && catalog.profile.gripper !== false);
      const modes = { ee: hasEndEffector, joint: hasJoints };
      for (const option of controlSelect.options) {
        option.disabled = !modes[option.value];
      }
      controlSelect.value = modes[preferredMode] ? preferredMode : Object.keys(modes).find((mode) => modes[mode]) || "";
    }
    const offeredArms = shared ? capabilities?.arms || [] : (catalog.profile?.arms || []).map((id) => ({ id, label: armLabels[id] }));
    if (offeredArms.length !== arms.length || offeredArms.some((arm, index) => arm.id !== arms[index].id)) {
      const previous = armSelect.value;
      arms = offeredArms;
      armSelect.replaceChildren(...groupedOptions(arms));
      if (selectHasValue(armSelect, previous)) {
        armSelect.value = previous;
      }
    }
    joints = shared ? capabilities?.joints || [] : [];
    updateJointChoices();
    armField.hidden = !arms.length;
    jointField.hidden = !shared || !hasJoints;
    legacyModeField.hidden = Boolean(shared);
    keyboardPanel.hidden = !client.current || !keyboardAvailable();
    const usingEndEffector = controlMode() === "ee";
    for (const row of jointKeys) {
      row.hidden = !hasJoints || usingEndEffector || (shared && !jointChoices.length);
    }
    jointKeyHelp.textContent = shared ? "Select one of the first seven joints" : "Select a joint";
    for (const row of cartesianKeys) {
      row.hidden = !usingEndEffector;
    }
    cartesianNote.hidden = !usingEndEffector || shared;
    cartesianNote.textContent = arms.length
      ? "The selected arm moves along the scene axes and holds its orientation."
      : "End-effector movement follows the robot’s base axes and holds its orientation.";
    for (const row of fetchKeys) {
      row.hidden = !hasBase;
    }
    strafeKey.hidden = !hasStrafe;
    gripperKeyRow.hidden = !hasGripper;
  }

  function render(state, canPan) {
    updateKeyMap();
    const shared = catalog.profile?.shared;
    const session = client.current;
    controlSelect.disabled = client.occupied || shared || !hasEndEffector || !hasJoints;
    armSelect.disabled = !state.manual || arms.length < 2;
    jointSelect.disabled = !state.manual || jointChoices.length < 2;
    manualControls.hidden = !session || (armField.hidden && jointField.hidden);
    editor.update(session);
    editor.allow(state.canSend("native"));
    const canFocus = state.manual && keyboardAvailable();
    viewport.tabIndex = canFocus || canPan ? 0 : -1;
    jointLabel.hidden = !canFocus;
    let mode = "Keyboard control";
    if (controlMode() === "ee") {
      mode = "End effector";
    } else if (hasJoints) {
      mode = shared ? jointSelect.selectedOptions[0]?.textContent || "Joint control" : `Joint ${selectedJoint} selected`;
    }
    const arm = arms.length ? armSelect.selectedOptions[0]?.textContent : "";
    jointLabel.textContent = arm ? `${arm} · ${mode}` : mode;
    scheduleMotion();
  }

  controlSelect.addEventListener("change", () => {
    preferredMode = controlSelect.value;
    refresh();
  });
  armSelect.addEventListener("change", () => {
    clearMotion();
    refresh();
  });
  jointSelect.addEventListener("change", () => {
    clearMotion();
    refresh();
  });

  return {
    render, clearMotion,
    get mode() { return controlSelect.value; },
    reset(session) {
      if (["ee", "joint"].includes(session?.controlMode)) preferredMode = session.controlMode;
      selectedJoint = 1;
      clearMotion();
      editor.clear();
    },
  };
}
