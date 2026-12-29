"""Composition skills using only public frames, joint feedback and a separate Panda model."""

from __future__ import annotations

import math
import re
from contextlib import contextmanager

import numpy as np

from .franka_vision import locate

ATOMIC_PATH = ("locate", "plan_motion", "execute_trajectory", "check_placement")
TOOLS = ("carry", *ATOMIC_PATH)


@contextmanager
def _panda(arm):
    import pybullet as p
    import pybullet_data

    from alpha_gym.simulations.pybullet.config import DualFrankaConfig
    from alpha_gym.simulations.pybullet.franka import FrankaRobotRuntime

    model = DualFrankaConfig()
    client = p.connect(p.DIRECT)
    try:
        yield FrankaRobotRuntime(
            p,
            client,
            name=arm,
            urdf_path=pybullet_data.getDataPath() + "/franka_panda/panda.urdf",
            base_position=getattr(model, arm + "_base_position"),
            base_yaw=getattr(model, arm + "_base_yaw"),
            config=model,
        )
    finally:
        p.disconnect(physicsClientId=client)


def _down(yaw):
    return np.array([0, math.cos(yaw / 2), math.sin(yaw / 2), 0])


def _vertical(robot, xyz, yaw, start, radial_seed=False):
    """Solve from the contact pose upwards to keep the wrist branch continuous."""
    radial = xyz[:2] - robot.base_position[:2]
    radius = float(np.linalg.norm(radial))
    if radial_seed and radius < 0.29:
        phi = math.remainder(math.atan2(*radial[::-1]) - robot.base_yaw, math.tau)
        wrist = math.remainder(phi + math.pi / 4 - yaw + robot.base_yaw, math.tau)
        start = np.array([phi, 0.1, 0, -3, 0, 3.12, wrist])
    robot.reset(start)
    first = robot.solve_ik(xyz, _down(yaw), exhaustive=True, precise=True)
    if not first.valid:
        return None
    path = [first.qpos]
    for height in np.arange(xyz[2] + 0.008, 0.235, 0.008):
        robot.reset(path[-1])
        # Close to a shoulder the elbow folds to its joint stop. Lift clear
        # first, then move into the reachable annulus around the mount.
        offset = min(max(float(height) - 0.072, 0.0) * 0.45, max(0.28 - radius, 0.0))
        contact_xy = xyz[:2] + radial * (offset / max(radius, 1e-6)) if radial_seed else xyz[:2]
        pose = robot.solve_ik(np.r_[contact_xy, height], _down(yaw), local_only=True, precise=True)
        if not pose.valid or np.max(abs(path[-1] - pose.qpos)) > 0.12:
            if height < 0.155:
                return None
            break
        path.append(pose.qpos)
    return np.array(path)


def _plan(robot, source, target, start, radial_seed=False):
    height = source["size"] * 0.75
    p = np.r_[source["xy"], height]
    t = np.r_[target, height + 0.01]
    solutions = []
    for k in (0, 1, -1, 2):
        yaw = source["yaw"] + robot.base_yaw + k * math.pi / 2
        pick = _vertical(robot, p, yaw, start, radial_seed)
        if pick is None:
            continue
        place = _vertical(robot, t, yaw, pick[-1])
        if place is None:
            continue
        score = np.linalg.norm(pick[-1] - start) + 2 * np.linalg.norm(place[-1] - pick[-1])
        solutions.append((score, pick, place))
    if not solutions:
        return None if radial_seed else _plan(robot, source, target, start, True)
    _, pick, place = min(solutions, key=lambda s: s[0])
    return pick, place


def _commands(start, pick, place):
    """Interpolation speeds in radians per control tick, widths in m and forces in N."""

    def drive(q0, q1, speed):
        count = max(1, math.ceil(np.max(abs(q1 - q0)) / speed))
        return np.linspace(q0, q1, count + 1)[1:]

    for q in drive(start, pick[-1], 0.055):
        yield q, 0.08, 20, "approach"
    for q in pick[::-1]:
        yield q, 0.08, 20, "descend"
    for _ in range(24):
        yield pick[0], 0, 1.6, "close"
    for _ in range(5):
        yield pick[0], 0, 20, "secure"
    for q in pick[1:]:
        yield q, 0, 20, "lift"
    for q in drive(pick[-1], place[-1], 0.023):
        yield q, 0, 20, "transport"
    for q in place[::-1]:
        yield q, 0, 20, "lower"
    for _ in range(14):
        yield place[0], 0.08, 20, "release"
    for q in place[1:]:
        yield q, 0.08, 20, "retreat"
    for q in drive(place[-1], start, 0.055):
        yield q, 0.08, 20, "park"


def carry_arguments(instruction: str) -> dict:
    """Extract only order and object references stated in a public instruction."""
    clauses = []
    for text in instruction.lower().rstrip(".").split(", then "):
        match = re.fullmatch(
            r"move (the largest 1 blocks|any 1 (?:red|green|blue) blocks|every (?:red|green|blue) block)"
            r" to the (left|right) target zone",
            text,
        )
        if match is None:
            return {}
        selector, destination = match.groups()
        words = selector.split()
        clauses.append(
            dict(
                selector="largest" if words[0] == "the" else words[0],
                color=None if words[0] == "the" else words[-2],
                target=destination,
                count="all" if words[0] == "every" else 1,
            )
        )
    return dict(clauses=clauses)


class Franka:
    def __init__(self, ctx):
        self.ctx = ctx
        self._plans = {}
        self._serial = 0

    def execute(self, tool, **args):
        if tool not in TOOLS:
            return dict(status="unsupported", reason="unknown_tool")
        return getattr(self, tool)(**args)

    def locate(self):
        try:
            frame = self.ctx.obs["cameras"]["base_0_rgb"]
        except KeyError:
            return dict(status="unsupported", reason="missing_overhead_camera")
        return locate(frame, self.ctx.profile)

    def _state(self):
        return np.array(self.ctx.obs["proprioception"], dtype=float).reshape(2, 8)

    def plan_motion(self, source, target, arm):
        if arm not in ("left", "right"):
            return dict(status="refused", reason="invalid_arm")
        try:
            pose = np.array([*source["xy"], *target, source["size"], source["yaw"]], dtype=float)
            if (
                len(source["xy"]) != 2
                or pose.shape != (6,)
                or not np.isfinite(pose).all()
                or not 0.03 < source["size"] < 0.085
            ):
                return dict(status="refused", reason="invalid_pose")
        except (ValueError, TypeError, KeyError):
            return dict(status="refused", reason="invalid_pose")
        start = self._state()
        index = ("left", "right").index(arm)
        with _panda(arm) as model:
            plan = _plan(model, source, target, start[index, :7])
        if plan is None:
            return dict(status="refused", reason="unreachable")
        self._serial += 1
        plan_id = f"{arm}:{self.ctx.tick}:{self._serial}"
        self._plans[plan_id] = (self.ctx.tick, start, index, source["size"], plan)
        return dict(
            status="success",
            plan_id=plan_id,
            collision_scope="ik_only",
            frame="world",
            valid_at_tick=self.ctx.tick,
            start=start.tolist(),
            pick=plan[0].tolist(),
            place=plan[1].tolist(),
        )

    def execute_trajectory(self, plan_id):
        entry = self._plans.pop(plan_id, None)
        if entry is None or self.ctx.tick != entry[0] or not np.allclose(self._state(), entry[1]):
            return dict(status="refused", reason="stale_plan")
        self._plans.clear()
        _, start, index, size, plan = entry
        action = np.column_stack([start, [20, 20]])
        pick, place = plan
        targets = {
            "approach": pick[-1],
            "descend": pick[0],
            "close": pick[0],
            "secure": pick[0],
            "lift": pick[-1],
            "transport": place[-1],
            "lower": place[0],
            "release": place[0],
            "retreat": place[-1],
            "park": start[index, :7],
        }
        side = ("left", "right")[index]
        for q, width, force, phase in _commands(start[index, :7], *plan):
            action[index] = np.r_[q, width, force]
            if getattr(self.ctx, "record_turns", False):
                channels = [
                    dict(
                        controller="joint_path",
                        effector=side,
                        target=dict(q_rad=targets[phase].tolist(), path="requested_actions"),
                    ),
                    dict(
                        controller="gripper",
                        effector=side + "_hand",
                        target=dict(width_m=width, force_limit_n=force),
                    ),
                ]
                self.ctx.step(action.flatten(), control=dict(phase=phase, channels=channels))
            else:
                self.ctx.step(action.flatten())
            measured = self._state()[index]
            if phase in {"lift", "transport", "lower"} and measured[-1] < size * 0.65:
                return dict(status="failed", stage=phase, reason="grasp_lost")
            if np.max(abs(q - measured[:7])) > 0.11:
                return dict(status="failed", stage=phase, reason="tracking_error")
        return dict(status="success")

    def check_placement(self, target, color):
        result = self.ctx.call("locate")
        for b in result.get("blocks", ()):
            if color == b["color"] and np.linalg.norm(np.subtract(b["xy"], target)) < 0.055:
                return dict(status="success", block=b)
        return dict(status="uncertain", reason="placement_not_visible")

    def _move(self, source, target, arm):
        plan = self.ctx.call("plan_motion", source=source, target=target, arm=arm)
        if plan["status"] != "success":
            return plan
        result = self.ctx.call("execute_trajectory", plan_id=plan["plan_id"])
        if result["status"] != "success":
            return result
        return self.ctx.call("check_placement", target=target, color=source["color"])

    def carry(self, clauses=None):
        """Composite skill. All nested calls belong to this skill."""
        if clauses is not None and clauses != carry_arguments(self.ctx.obs["instruction"]).get("clauses"):
            return dict(status="refused", reason="instruction_mismatch")
        return self._program(compare_plans=False)

    def run_atomic(self) -> str:
        """Execute the public program as explicit agent decisions outside any skill.

        When the instruction accepts any matching block, compare direct IK
        plans before choosing a candidate. A stale plan is never replayed.
        """
        return self._program(compare_plans=True)["status"]

    def _cheapest_direct(self, eligible, target, arm):
        candidates = []
        for source in eligible:
            plan = self.ctx.call("plan_motion", source=source, target=target, arm=arm)
            if plan["status"] != "success":
                continue
            index = 0 if arm == "left" else 1
            start = plan["start"][index][:7]
            pick, place = np.asarray(plan["pick"]), np.asarray(plan["place"])
            path = np.vstack([start, pick[::-1], pick[1:], place[::-1], place[1:], start])
            cost = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            candidates.append((cost, source, plan["plan_id"]))
        if not candidates:
            return dict(status="refused", reason="unreachable")
        _, source, plan_id = min(candidates, key=lambda item: item[0])
        result = self.ctx.call("execute_trajectory", plan_id=plan_id)
        if result["status"] != "success":
            return result
        return self.ctx.call("check_placement", target=target, color=source["color"])

    def _program(self, *, compare_plans):
        """Re-ground each pick from vision, staging cross-table transfers at the midline."""
        requested = carry_arguments(self.ctx.obs["instruction"]).get("clauses")
        if not requested:
            return dict(status="unsupported", reason="instruction")
        for clause in requested:
            kind, color, destination = clause["selector"], clause["color"], clause["target"]
            sign = 1 if destination == "right" else -1
            dest_arm = destination
            count = 3 if kind == "every" else 1
            for offset in [(-sign * 0.09, -0.055), (sign * 0.075, -0.055), (0, 0.085)][:count]:
                scene = self.ctx.call("locate")
                if scene["status"] != "success":
                    return scene
                eligible = [
                    b for b in scene["blocks"] if b["xy"][1] > 0.06 and (not color or b["color"] == color)
                ]
                if not eligible or destination not in scene["pads"]:
                    return dict(status="uncertain", reason="object_not_visible")
                if kind == "largest":
                    block = max(eligible, key=lambda b: b["size"])
                else:
                    block = max(eligible, key=lambda b: b["xy"][0] * sign)
                target = (np.array(scene["pads"][destination]) + offset).tolist()
                if compare_plans and kind == "any":
                    direct = [b for b in eligible if sign * b["xy"][0] >= -0.03]
                    if direct:
                        result = self._cheapest_direct(direct, target, dest_arm)
                        if result["status"] != "success":
                            return result
                        continue
                if sign * block["xy"][0] < -0.03:
                    other = "left" if dest_arm == "right" else "right"
                    stage = self._move(block, [0.0, -0.035], other)
                    if stage["status"] != "success":
                        return stage
                    block = stage["block"]
                result = self._move(block, target, dest_arm)
                if result["status"] != "success":
                    return result
        return dict(status="success")
