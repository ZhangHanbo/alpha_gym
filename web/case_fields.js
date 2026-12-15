// Native choices and launch options stay separate from browsing and runtime checks.
export function selectHasValue(select, value) {
  return Array.from(select.options).some((option) => option.value === String(value));
}

export function groupedOptions(items) {
  const groups = new Map();
  const options = [];
  for (const item of items) {
    const option = new Option(item.label || item.id, item.id);
    if (!item.group) {
      options.push(option);
      continue;
    }
    if (!groups.has(item.group)) {
      const group = document.createElement("optgroup");
      group.label = item.group;
      groups.set(item.group, group);
      options.push(group);
    }
    groups.get(item.group).append(option);
  }
  return options;
}

function integers(min, max, excluded = []) {
  return Array.from({ length: max - min + 1 }, (_, index) => index + min)
    .filter((id) => !excluded.includes(id))
    .map((id) => ({ id: String(id), label: String(id) }));
}

function optionsFor(task, previous) {
  const fields = task?.fields || [];
  const split = previous.get("split") ?? fields.find((field) => field.name === "split")?.default;
  const kitchen = fields.some((field) => field.name === "layout_id");
  const fixed = previous.get("kitchen") === "fixed" || previous.has("layout_id");
  const target = split === "target";
  const layouts = kitchen && (target
    ? integers(1, 10, [...task.exclude_layouts || [], ...task.exclude_styles || []])
    : integers(11, 60, task.exclude_layouts));
  const specs = [];
  for (const field of fields) {
    if (kitchen && field.name === "layout_id") {
      specs.push({
        name: "kitchen", label: "Kitchen", type: "select", local: true, default: fixed ? "fixed" : "auto",
        choices: [{ id: "auto", label: "Sample from seed" }, { id: "fixed", label: "Custom" }],
      });
      if (fixed) specs.push({ ...field, label: target ? "Layout and style" : field.label, choices: layouts, required: true });
    } else if (kitchen && field.name === "style_id") {
      if (fixed && !target) {
        specs.push({ ...field, choices: integers(11, 60, task.exclude_styles), required: true });
      }
    } else if (field.name === "instance" && task.train_start != null) {
      if (split === "train") {
        const min = task.train_start;
        specs.push({ ...field, min, max: min + 299, default: min });
      } else {
        const choices = integers(field.min, field.max).map((option) => ({
          ...option, group: Number(option.id) < 10 ? "Reporting instances" : "Additional instances",
        }));
        specs.push({ ...field, choices });
      }
    } else {
      specs.push(field);
    }
  }
  return specs;
}

function entryFor(spec, preferred) {
  const field = document.createElement("div");
  field.className = "simulator-field";
  const label = document.createElement("label");
  label.textContent = spec.label;
  const instance = ["instance", "instance_id", "replica_index"].includes(spec.name);
  let choices = spec.choices;
  if (instance && !choices && spec.type === "integer" && spec.max - spec.min <= 1000) {
    choices = integers(spec.min, spec.max);
  }
  const input = document.createElement(choices ? "select" : "input");
  input.id = "launch-" + spec.name;
  input.required = Boolean(spec.required);
  label.htmlFor = input.id;
  if (choices) {
    input.replaceChildren(...groupedOptions(choices));
    const value = selectHasValue(input, preferred) ? preferred : spec.default;
    if (value != null && selectHasValue(input, value)) input.value = String(value);
  } else {
    input.type = spec.type === "integer" ? "number" : "text";
    input.autocomplete = "off";
    input.value = preferred ?? spec.default ?? "";
    if (spec.type === "integer") {
      input.step = "1";
      if (spec.min !== undefined) input.min = spec.min;
      if (spec.max !== undefined) input.max = spec.max;
    }
  }
  field.append(label, input);
  const item = { spec, input, field };
  if (instance && choices?.length) addInstanceControls(item);
  return item;
}

function addInstanceControls(item) {
  const { input, field } = item;
  field.classList.add("instance-options");
  const controls = document.createElement("div");
  controls.className = "instance-picker";
  const count = document.createElement("span");
  count.id = input.id + "-count";
  input.setAttribute("aria-describedby", count.id);
  count.className = "instance-count";
  const jump = document.createElement("input");
  jump.type = "number";
  jump.setAttribute("aria-label", "Jump to instance");
  jump.placeholder = "Jump to";
  const numeric = item.spec.type === "integer";
  const length = input.options.length;
  const offset = numeric ? Number(input.options[0].value) : 1;
  jump.title = `Enter a number from ${offset} to ${offset + length - 1}`;
  jump.min = offset;
  jump.max = offset + length - 1;
  const choose = (index) => {
    if (!Number.isInteger(index) || index < 0 || index >= length) {
      jump.reportValidity();
      return;
    }
    jump.value = "";
    input.selectedIndex = index;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  };
  jump.addEventListener("change", () => {
    choose(jump.valueAsNumber - offset);
  });
  jump.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      jump.dispatchEvent(new Event("change"));
    }
  });
  function stepper(title, delta) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "utility-button";
    button.textContent = delta > 0 ? "→" : "←";
    button.setAttribute("aria-label", title);
    button.addEventListener("click", () => choose(input.selectedIndex + delta));
    return button;
  }
  const prev = stepper("Previous instance", -1);
  const next = stepper("Next instance", 1);
  controls.append(prev, input, next);
  if (length > 5) controls.append(jump);
  field.querySelector("label").after(count);
  field.append(controls);
  item.refresh = (disabled) => {
    count.textContent = numeric ? `IDs ${offset}–${offset + length - 1}` : `${input.selectedIndex + 1} of ${length}`;
    prev.disabled = disabled || input.selectedIndex <= 0;
    next.disabled = disabled || input.selectedIndex >= length - 1;
    jump.disabled = disabled;
  };
}

function valueOf({ spec, input }) {
  if (!input.value.trim()) return undefined;
  return spec.type === "integer" ? Number(input.value) : input.value.trim();
}

export function launchForm(onChange) {
  const primary = document.querySelector("#simulator-launch-fields");
  const advanced = document.querySelector("#advanced-fields");
  let entries = [];
  let task;

  function values() {
    return new Map(entries.map(({ spec, input }) => [spec.name, input.value]));
  }

  function render(next, previous = new Map()) {
    task = next;
    entries = optionsFor(task, previous).map((spec) => entryFor(spec, previous.get(spec.name)));
    primary.replaceChildren();
    advanced.replaceChildren();
    for (const { spec, field, input } of entries) {
      const secondary = ["control_mode", "controller", "archive_sha256"].includes(spec.name);
      (secondary ? advanced : primary).append(field);
      input.addEventListener(input.tagName === "SELECT" ? "change" : "input", () => {
        if (["split", "kitchen"].includes(spec.name)) {
          const options = values();
          for (const name of ["layout_id", "style_id", "instance"]) options.delete(name);
          render(task, options);
          document.getElementById(input.id)?.focus({ preventScroll: true });
        }
        onChange();
      });
    }
    primary.hidden = !primary.childElementCount;
    advanced.hidden = !advanced.childElementCount;
  }

  function lock(occupied) {
    const current = values();
    for (const entry of entries) {
      const { spec, field, input } = entry;
      field.hidden = Boolean(spec.when && current.get(spec.when.field) !== spec.when.value);
      input.disabled = occupied || field.hidden;
      entry.refresh?.(input.disabled);
    }
  }

  function options() {
    const result = {};
    for (const entry of entries) {
      if (!entry.spec.local && !entry.field.hidden && valueOf(entry) !== undefined) {
        result[entry.spec.name] = valueOf(entry);
      }
    }
    if (result.split === "target" && result.layout_id != null) result.style_id = result.layout_id;
    return result;
  }

  return {
    lock, render, options, values,
    get valid() {
      return entries.every(({ input, field }) => field.hidden ||
        (input.validity.valid && (!input.required || Boolean(input.value.trim()))));
    },
    get hasAdvanced() { return !advanced.hidden; },
    get summary() {
      return entries.filter(({ field, spec }) => !field.hidden && !spec.local && spec.name !== "archive_sha256")
        .map(({ input, spec }) => {
          const label = input.selectedOptions?.[0]?.textContent || input.value;
          return spec.type === "integer" ? `${spec.label} ${label}` : label;
        });
    },
  };
}
