"""Construct measured and commanded traces without importing a simulator."""

from __future__ import annotations


def samples(state, spec, command):
    """Yield matching physical quantities only. Normalized control values are not poses."""
    values = command.get("values", ())
    proprio = state.get("proprioception")
    components = spec.get("components") or []
    units = spec.get("units") or []
    if "robotStates" in state and len(values) in (14, 16, 18):
        # Older transfer takes alternate between force-aware Cartesian and
        # rate-limited joint commands. The outer action spec is Cartesian.
        stride = len(values) // 2
        joint = stride == 9
        for side, offset in (("left", 0), ("right", stride)):
            raw = state["robotStates"].get(side)
            if not raw or not raw.get("ee_pose_wxyz"):
                continue
            previous = command.get("before", {}).get("robotStates", {}).get(side, {})
            prior = previous.get("ee_pose_wxyz")
            for axis, label in enumerate("XYZ"):
                target = prior[axis] + values[offset + axis] if prior and not joint else None
                yield f"{side.title()} EE {label}", "m", raw["ee_pose_wxyz"][axis], target
            if "gripper_width_m" in raw:
                yield (
                    f"{side.title()} gripper",
                    "m",
                    raw["gripper_width_m"],
                    values[offset + (7 if joint else 6)],
                )
            if joint:
                for i, q in enumerate(raw.get("qpos", ())[:7]):
                    yield f"{side.title()} joint {i + 1}", "rad", q, values[offset + i]
    elif isinstance(proprio, list) and len(proprio) == 16 and len(values) == 18:
        for side, offset in (("left", 0), ("right", 1)):
            for i in range(8):
                component = 9 * offset + i
                label = components[component] if len(components) > component else f"{side} {i + 1}"
                target = (
                    values[component] if len(units) > component and units[component] in ("rad", "m") else None
                )
                yield label, ("m" if i == 7 else "rad"), proprio[8 * offset + i], target
    elif isinstance(proprio, dict) and "qpos" in proprio and len(values) == 2 * len(proprio["qpos"]):
        for index, value in enumerate(proprio["qpos"]):
            label = (
                components[index].removesuffix(".position") if len(components) > index else f"Joint {index}"
            )
            yield label, units[index] if len(units) > index else "", value, values[index]
    else:
        # Some benchmarks expose only relative or normalized inputs. Display the
        # measured state alone when an absolute target cannot be reconstructed.
        yield from _measurements(proprio, "")


def _measurements(item, path):
    if isinstance(item, dict):
        for name, value in item.items():
            if name not in {"qvel", "robot0_joint_vel"}:
                yield from _measurements(value, f"{path} {name}".strip())
    elif isinstance(item, list):
        for index, value in enumerate(item):
            yield from _measurements(value, f"{path or 'State'} {index + 1}")
    elif type(item) in (int, float):
        yield path, "", item, None


class TakeSeries:
    def __init__(self, manifest):
        self.spec = manifest["actionSpec"]
        self.steps = []
        self.times = []
        self.channels = {}
        self.single_contract = True
        self.pending = None

    def add(self, row):
        if row["kind"] == "intent":
            self.pending = row
        if row["kind"] != "result" or self.pending is None:
            return
        before = self.pending.get("before") or {}
        command = {**self.pending["action"], "before": before}
        if command.get("contract") != self.spec.get("contract"):
            self.single_contract = False
        after = row.get("after") or {}
        if not self.steps and before:
            self._add_measurement(0, before, command)
        self._add_measurement(row["step"], after, command)
        self.pending = None

    def _add_measurement(self, step, after, command):
        self.steps.append(step)
        self.times.append(after.get("sim_time"))
        for channel in self.channels.values():
            channel["actual"].append(None)
            channel["target"].append(None)
        for label, unit, actual, target in samples(after, self.spec, command):
            if label not in self.channels:
                self.channels[label] = {
                    "label": label,
                    "unit": unit,
                    "actual": [None] * len(self.steps),
                    "target": [None] * len(self.steps),
                }
            entry = self.channels[label]
            entry["actual"][-1] = actual
            entry["target"][-1] = target if step else None

    def result(self):
        return {"steps": self.steps, "time": self.times, "channels": list(self.channels.values())}
