"""Turn the indicated stove control with a fresh fit after moving the chassis."""

from __future__ import annotations

import numpy as np

from .kitchen_knobs import BURNERS, CENTRAL, estimate
from .kitchen_pull import Phase
from .kitchen_slide import RETREAT, base_actions

ON = "stove_burner_on"
ROW = "burner control row"
DIAL = "aligned burner knob"
TURN = (0.18, 0.36, 0.54, 0.72, 0.90, 1.08)
PATH = ("locate", "move_base", "locate", *("move_to_pose",) * (5 + len(TURN)))
INSTRUCTIONS = {f"turn on the {name} burner of the stove": name for name in (*BURNERS, *CENTRAL)}


def burner(instruction):
    return INSTRUCTIONS.get(" ".join(instruction.lower().split()).rstrip("."))


def translation(position):
    """Keep the target to the right, clear of the shoulder and the camera blind spot."""
    x, y, z = position
    if 0.63 < x < 0.84 and abs(y) < 0.37 and 0.32 < z < 0.51:
        return [0.0, 0.0]
    if 0.17 < x < 0.46 and abs(y) < 0.515 and 0.21 < z < 0.286:
        back = max(1, round((0.521 - float(x)) / RETREAT))
    elif 0.115 < x < 0.245 and abs(y) < 0.515 and 0.065 < z < 0.19:
        back = 4 if x > 0.187 else 5
    else:
        raise ValueError("unreachable_knob")
    side = int(round((float(y) + 0.30) / RETREAT))
    return [-back * RETREAT, side * RETREAT]


def displacements(dx, dy):
    """Each pulse is followed by a full braking interval, even when both axes move."""
    if not (np.isfinite([dx, dy]).all() and abs(dx) < 0.45 and abs(dy) < 0.85):
        raise ValueError("unsupported_base_delta")
    back = round(-dx / RETREAT)
    side = round(dy / RETREAT)
    if not 1 <= back <= 5 or not -3 <= side <= 10 or [dx, dy] != [-back * RETREAT, side * RETREAT]:
        raise ValueError("unsupported_base_delta")
    return [
        (-RETREAT if i < back else 0.0, float(np.sign(side)) * RETREAT if i < abs(side) else 0.0)
        for i in range(max(back, abs(side)))
    ]


def actions(dx, dy):
    for longitudinal, lateral in displacements(dx, dy):
        for action in base_actions():
            speed = -action[7]
            action[7] = -speed if longitudinal else 0
            action[8] = speed * np.sign(lateral)
            yield action


def reposition(ctx, *, dx, dy, dyaw):
    if dyaw != 0 or not burner(ctx.obs.get("instruction", "")):
        return dict(status="refused", reason="unsupported_base_delta")
    try:
        commands = list(actions(dx, dy))
    except (TypeError, ValueError):
        return dict(status="refused", reason="unsupported_base_delta")
    for command in commands:
        ctx.step(command)
    return dict(status="success", steps_executed=len(commands))


def locate(obs, query, *, profile, expected=None):
    name = burner(obs["instruction"])
    if not name or query not in (ROW, DIAL):
        return dict(status="refused", reason="inconsistent_fixture")
    try:
        if profile == "benchmark_rgb":
            from .kitchen_knob_rgb import estimate as stereo

            if any(set(view) != {"rgb"} for view in obs["cameras"].values()):
                raise ValueError("fixed_stereo_rgb_required")
            point = stereo(obs["cameras"], name, working=query == DIAL, expected=expected)
            method = "stereo_dial_v1"
        elif profile == "robot_rgbd":
            point = estimate(obs, name, working=query == DIAL, expected=expected)
            method = "burner_knob_v1"
        else:
            return dict(status="unsupported", reason="unknown_sensor_profile")
        if query == ROW:
            translation(point)
        elif not (
            0.42 < point[0] < 0.716
            and abs(point[1] + 0.30) < 0.05
            and (0.065 < point[2] < 0.19 or 0.21 < point[2] < 0.286)
        ):
            raise ValueError("unreachable_knob")
        return dict(status="success", method=method, position=point.tolist(), frame="robot_base")
    except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
        return dict(status="uncertain", reason=str(exc))


class Dial:
    """Use the previous public estimate only to associate a fresh observation."""

    def __init__(self):
        self.pending = None
        self.expected = None

    def read(self, ctx, query):
        expected = self.expected
        self.pending = self.expected = None
        if query == DIAL and expected is None:
            return dict(status="uncertain", reason="missing_dial_approach")
        result = locate(ctx.obs, query, profile=ctx.profile, expected=expected if query == DIAL else None)
        if result["status"] == "success":
            if query == ROW:
                self.pending = np.asarray(result["position"])
            elif expected is None or np.linalg.norm(np.subtract(result["position"], expected)) >= 0.017:
                return dict(status="uncertain", reason="inconsistent_stereo_dial")
        return result

    def move(self, ctx, *, dx, dy, dyaw):
        pending = self.pending
        self.pending = self.expected = None
        if pending is None or [dx, dy] != translation(pending):
            return dict(status="refused", reason="unsupported_base_delta")
        result = reposition(ctx, dx=dx, dy=dy, dyaw=dyaw)
        if result["status"] == "success":
            self.expected = pending - [dx, dy, 0]
        return result


def route(position, *, pitch=None, start=0.0):
    """Approach the near face of the cap, pinch the fin, then rotate about the wrist."""
    x, y, z = position
    if 0.21 < z < 0.286:
        # Countertop dial. Its rotation axis points up. Pinch across the fin.
        pitch = 0.0 if pitch is None else pitch
        yield Phase([0.338, -0.21, 0.506], 0.0, 0.0, 56, start, False, "clearance")
        yield Phase([x + 0.14 * np.sin(pitch), y, z + 0.14], pitch, 0.0, 56, start, False, "clearance")
        yield Phase([x + 0.044 * np.sin(pitch), y, z + 0.044], pitch, 0.0, 55, start, False, "approach")
    elif z > 0.30:
        # The high bank is at the rear of the stove, under a wall cabinet.
        # Rotate the wrist below the cabinet before reaching over the hob.
        yield Phase([0.32, -0.195, 0.441], -0.4, 0.0, 58, start, False, "clearance")
        yield Phase([x - 0.184, y, 0.383], -1.21, 0.0, 66, start, False, "clearance")
        pitch = -1.61 if pitch is None else pitch
    else:
        yield Phase([0.326, -0.195, 0.464], -0.70, 0.0, 48, start, False, "clearance")
        yield Phase([x - 0.072, y, 0.255], -0.96, 0.0, 62, start, False, "clearance")
        pitch = -1.35 if pitch is None else pitch
    if not 0.21 < z < 0.286:
        yield Phase([x - 0.049, y, z], pitch, 0.0, 55, start, False, "approach")
    yield Phase([x, y, z], pitch, 0.0, 49, start, False, "align")
    yield Phase([x, y, z], pitch, 0.0, 20, start, True, "grasp", True)
    for turn in TURN:
        yield Phase([x, y, z], pitch, turn, 21, start + turn, True, "turn")


def perform(ctx):
    initial = ctx.call("locate", query=ROW)
    if initial["status"] != "success":
        return initial["status"]
    position = np.array(initial["position"])
    dx, dy = translation(position)
    if dx or dy:
        moved = ctx.call("move_base", dx=dx, dy=dy, dyaw=0.0)
        if moved["status"] != "success":
            return moved["status"]
        current = ctx.call("locate", query=DIAL)
        if current["status"] != "success":
            return current["status"]
        measured = np.asarray(current["position"])
        expected = position - [dx, dy, 0]
        if not np.linalg.norm(measured - expected) < 0.017:
            return "uncertain"
        position = 0.5 * (measured + expected)
    for phase in route(position.tolist()):
        result = ctx.call(
            "move_to_pose",
            position=phase.position,
            yaw=phase.yaw,
            pitch=phase.pitch,
            closed=phase.closed,
            steps=phase.steps,
            settle=phase.hold,
            tolerance=0.004,
        )
        if phase.name == "grasp" and not 0.005 < result.get("gripper_width_m", 0) < 0.071:
            return "uncertain"
        if result["status"] == "success":
            continue
        margin = 0.10 if phase.name == "clearance" else 0.020
        if (
            result.get("reason") != "pose_not_reached"
            or result["position_error_m"] > margin
            or result["rotation_error_rad"] > 0.65
        ):
            return result["status"]
    # The native episode boundary provides the outcome, never the twist command.
    return "uncertain"
