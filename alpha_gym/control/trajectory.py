"""Validate model-generated waypoints and interpolate native simulator actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, isfinite, sin

import numpy as np

from alpha_gym.envs.catalog import agent_capability
from alpha_gym.simulations.isaac.autolife import DOF_NAMES
from alpha_gym.simulations.pybullet.action import (
    quat_multiply_wxyz,
    rotvec_to_quat_wxyz,
    world_rotation_delta,
)

from .native import AUTOLIFE, FRANKA, CommandError
from .schema import (
    AUTOLIFE_TRAJECTORY_TICKS,
    FRANKA_TRAJECTORY_TICKS,
    MAX_WAYPOINT_TICKS,
    MAX_WAYPOINTS,
)

_SIDES = ("left", "right")
_POSITION_LIMIT_M = 2.0
_MAX_CARTESIAN_DELTA_M = 0.05
_MAX_ROTATION_DELTA_RAD = 0.15
_GRIPPER_WIDTH_M = 0.08


class SkillInterrupted(Exception):
    """Control was revoked between simulator ticks."""


def available_skills(env_id, task_id, contract):
    capable = agent_capability(env_id, task_id) and contract in (AUTOLIFE, FRANKA)
    return ["run_trajectory"] if capable else []


def _joint_groups():
    groups: dict[str, dict[str, dict[str, int]]] = {"arms": {}, "grippers": {}}
    for side in _SIDES:
        names = [name for name in DOF_NAMES if name.startswith(f"Joint_{side.title()}_")]
        groups["arms"][side] = {name: DOF_NAMES.index(name) for name in names if "_Gripper" not in name}
        groups["grippers"][side] = {name: DOF_NAMES.index(name) for name in names if "_Gripper" in name}
    return groups


_JOINT_GROUPS = _joint_groups()


def trajectory_controls(session):
    """Describe the model's waypoint coordinate systems and available channels."""
    spec = session.env.action_spec
    limits = {"maxWaypoints": MAX_WAYPOINTS, "maxTicksPerWaypoint": MAX_WAYPOINT_TICKS}
    if spec.contract == FRANKA:
        return {
            **limits,
            "space": "franka_cartesian",
            "maxTotalTicks": FRANKA_TRAJECTORY_TICKS,
            "arms": {
                "sides": list(_SIDES),
                "positionFrame": "world",
                "positionLimitM": _POSITION_LIMIT_M,
                "translationPerAxisPerTickM": _MAX_CARTESIAN_DELTA_M,
                "rotationPerAxisPerTickRad": _MAX_ROTATION_DELTA_RAD,
                "orientationOrder": "wxyz",
            },
            "grippers": {"sides": list(_SIDES), "widthRangeM": [0, _GRIPPER_WIDTH_M]},
        }
    if spec.contract != AUTOLIFE:
        return None
    positions = session.observation.get("proprioception", {}).get("qpos")
    return {
        **limits,
        "space": "autolife_joints",
        "controlPeriodSeconds": getattr(session, "control_dt", None),
        "maxDeltaPerTick": _native_delta_limits(session, spec),
        "maxTotalTicks": AUTOLIFE_TRAJECTORY_TICKS,
        "base": {
            "frame": "relative to the preceding waypoint, initialized from measured ground joints",
            "fields": ["forward_m", "left_m", "yaw_rad"],
        },
        **{
            channel: {
                side: {
                    name: {
                        "positionRad": positions[index] if positions is not None else None,
                        "lowRad": spec.low[index] if spec.low is not None else None,
                        "highRad": spec.high[index] if spec.high is not None else None,
                    }
                    for name, index in names.items()
                }
                for side, names in sides.items()
            }
            for channel, sides in _JOINT_GROUPS.items()
        },
    }


@dataclass(frozen=True)
class _Waypoint:
    ticks: int
    target: np.ndarray
    explicit_hold: bool
    required: bool
    changed: np.ndarray


@dataclass(frozen=True)
class _PreparedTrajectory:
    initial: np.ndarray
    waypoints: tuple[_Waypoint, ...]


@dataclass
class TrajectoryCursor:
    """Confirmed ticks and endpoint measurements retained across control changes."""

    executed: int = 0
    history: list[dict] = field(default_factory=list)


def _native_delta_limits(session, spec):
    dt = getattr(session, "control_dt", None)
    if dt and spec.high is not None:
        return np.asarray(spec.high[len(DOF_NAMES) :]) * dt
    return None


def _object(value, keys, label):
    if not isinstance(value, dict) or not value or value.keys() - keys:
        raise CommandError(f"Provide {label} with fields from {', '.join(sorted(keys))}.")
    return value


def _number(value, label):
    try:
        if type(value) in (int, float) and isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise CommandError(f"Provide a finite number for {label}.")


def _vector(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise CommandError(f"Provide {length} numbers for {label}.")
    return np.asarray([_number(entry, label) for entry in value], dtype=np.float64)


class AgentTrajectory:
    """Apply explicit keyframes through the ordinary native simulator step path."""

    def __init__(self, session, execute, report_phase, after_tick=None):
        self.session = session
        self.execute = execute
        self.after_tick = after_tick
        self.report_phase = report_phase
        self.spec = session.env.action_spec
        self.cartesian = self.spec.contract == FRANKA

    def prepare(self, arguments):
        _object(arguments, {"waypoints"}, "a trajectory")
        waypoints = arguments.get("waypoints")
        if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= MAX_WAYPOINTS:
            raise CommandError(f"Provide between 1 and {MAX_WAYPOINTS} waypoints.")
        max_total = FRANKA_TRAJECTORY_TICKS if self.cartesian else AUTOLIFE_TRAJECTORY_TICKS
        initial = self._initial()
        previous = initial
        total = 0
        prepared: list[_Waypoint] = []
        keys = {"ticks", "arms", "grippers"} if self.cartesian else {"ticks", "arms", "grippers", "base"}
        for index, waypoint in enumerate(waypoints, 1):
            _object(waypoint, keys | {"pass_through"}, f"waypoint {index}")
            pass_through = waypoint.get("pass_through", False)
            if type(pass_through) is not bool or (pass_through and index == len(waypoints)):
                raise CommandError("Only an intermediate waypoint may be a pass-through point.")
            ticks = waypoint.get("ticks")
            if type(ticks) is not int or not 1 <= ticks <= MAX_WAYPOINT_TICKS:
                raise CommandError(f"Waypoint {index} needs 1–{MAX_WAYPOINT_TICKS} whole ticks.")
            total += ticks
            if total > max_total:
                raise CommandError(f"The trajectory exceeds the {max_total}-tick budget.")
            target = previous.copy()
            if self.cartesian:
                self._franka_target(target, waypoint)
            else:
                self._autolife_target(target, waypoint)
            self._check_rate(previous, target, ticks, index)
            changed = self._changed(waypoint, target)
            holding = not np.any(changed)
            if holding and pass_through:
                raise CommandError("A settling hold cannot be a pass-through point.")
            if holding and prepared:
                changed = prepared[-1].changed
            # A subsequent explicit hold gives the actuator its requested settling time.
            next_item = waypoints[index] if index < len(waypoints) else None
            settling = isinstance(next_item, dict) and set(next_item) <= {"ticks", "pass_through"}
            prepared.append(_Waypoint(ticks, target, holding, not pass_through and not settling, changed))
            previous = target
        return _PreparedTrajectory(initial, tuple(prepared))

    def _initial(self):
        if self.cartesian:
            poses = []
            gripper_targets = getattr(getattr(self.session, "controls", None), "grippers", {})
            for arm in _SIDES:
                state = self.session.env.robot_state(arm)
                width = np.clip(gripper_targets.get(arm, state["gripper_width_m"]), 0.0, _GRIPPER_WIDTH_M)
                poses.append(np.r_[state["ee_pose_wxyz"], width])
            initial = np.asarray(poses, dtype=np.float64)
            if initial.shape != (2, 8) or not np.isfinite(initial).all():
                raise CommandError("The simulator did not report valid Franka arm and gripper poses.")
            return initial
        if self.spec.contract == AUTOLIFE:
            proprioception = self.session.observation["proprioception"]
            return self.session.controls.hold(proprioception, self.spec)[: len(DOF_NAMES)].copy()
        raise CommandError("This simulator does not expose waypoint control.")

    @staticmethod
    def _franka_target(target, waypoint):
        if "arms" in waypoint:
            arms = _object(waypoint["arms"], set(_SIDES), "arm targets")
            for arm, inputs in arms.items():
                pose = target[_SIDES.index(arm)]
                _object(inputs, {"position_m", "orientation_wxyz"}, f"{arm} arm pose")
                if "position_m" in inputs:
                    pose[:3] = _vector(inputs["position_m"], 3, f"{arm} position_m")
                    if np.any(np.abs(pose[:3]) > _POSITION_LIMIT_M):
                        raise CommandError(
                            f"{arm.capitalize()} positions must be within ±{_POSITION_LIMIT_M:g} m."
                        )
                if "orientation_wxyz" in inputs:
                    orientation = _vector(inputs["orientation_wxyz"], 4, f"{arm} orientation_wxyz")
                    length = np.linalg.norm(orientation)
                    if not 0.95 <= length <= 1.05:
                        raise CommandError(f"{arm.capitalize()} orientation_wxyz must be a unit quaternion.")
                    pose[3:7] = orientation / length
        if "grippers" in waypoint:
            grippers = _object(waypoint["grippers"], set(_SIDES), "gripper targets")
            for arm, inputs in grippers.items():
                _object(inputs, {"width_m"}, f"{arm} gripper")
                width = _number(inputs["width_m"], f"{arm} width_m")
                if not 0.0 <= width <= _GRIPPER_WIDTH_M:
                    raise CommandError(f"{arm.capitalize()} gripper width must be between 0 and 0.08 m.")
                target[_SIDES.index(arm), 7] = width

    def _autolife_target(self, target, waypoint):
        if "base" in waypoint:
            axes = ("forward_m", "left_m", "yaw_rad")
            base = _object(waypoint["base"], set(axes), "relative base targets")
            forward, left, turn = (_number(base.get(axis, 0.0), axis) for axis in axes)
            heading = target[2]
            # The joint x and y axes are fixed to the asset root. Its yaw joint
            # rotates the relative forward/left vector into those same axes.
            target[:3] += (
                cos(heading) * forward - sin(heading) * left,
                sin(heading) * forward + cos(heading) * left,
                turn,
            )
        for channel, sides in _JOINT_GROUPS.items():
            if channel not in waypoint:
                continue
            for side, inputs in _object(waypoint[channel], set(_SIDES), f"{channel} targets").items():
                _object(inputs, {"joints_rad"}, f"{side} {channel}")
                group = sides[side]
                joints = _object(inputs["joints_rad"], group.keys(), f"{side} {channel} joints")
                for name, value in joints.items():
                    target[group[name]] = _number(value, name)
        count = len(DOF_NAMES)
        if (
            not np.isfinite(target).all()
            or (self.spec.low is not None and np.any(target < self.spec.low[:count]))
            or (self.spec.high is not None and np.any(target > self.spec.high[:count]))
        ):
            raise CommandError("A waypoint exceeds the native Autolife position limits.")

    def _changed(self, waypoint, target):
        changed = np.zeros_like(target, dtype=bool)
        if self.cartesian:
            for index, side in enumerate(_SIDES):
                fields = waypoint.get("arms", {}).get(side, {})
                changed[index, :3] = "position_m" in fields
                changed[index, 3:7] = "orientation_wxyz" in fields
                changed[index, 7] = side in waypoint.get("grippers", {})
        else:
            base = waypoint.get("base", {})
            changed[:2] = "forward_m" in base or "left_m" in base
            changed[2] = "yaw_rad" in base
            for channel, sides in _JOINT_GROUPS.items():
                for side, entry in waypoint.get(channel, {}).items():
                    for name in entry["joints_rad"]:
                        changed[sides[side][name]] = True
        return changed

    def _check_rate(self, start, target, ticks, index):
        message = f"Waypoint {index} exceeds the native per-tick limit. Allow more ticks."
        if self.cartesian:
            for a, b in zip(start, target, strict=True):
                translation = np.abs(b[:3] - a[:3])
                rotation = np.abs(world_rotation_delta(a[3:7], b[3:7]))
                if np.any(translation > ticks * _MAX_CARTESIAN_DELTA_M + 1e-9) or np.any(
                    rotation > ticks * _MAX_ROTATION_DELTA_RAD + 1e-9
                ):
                    raise CommandError(message)
        else:
            limits = _native_delta_limits(self.session, self.spec)
            if limits is not None and np.any(np.abs(target - start) > ticks * limits + 1e-7):
                raise CommandError(message)

    def _measured(self):
        if self.cartesian:
            states = [self.session.env.robot_state(side) for side in _SIDES]
            return np.asarray([np.r_[state["ee_pose_wxyz"], state["gripper_width_m"]] for state in states])
        return np.asarray(self.session.observation["proprioception"]["qpos"], dtype=float)

    def run(self, prepared, *, cursor=None, resume=False):
        """Continue a plan from measured state, preserving the original absolute goals."""
        if cursor is None:
            cursor = TrajectoryCursor()
        start = self._initial() if resume else prepared.initial
        count = len(prepared.waypoints)
        planned = sum(waypoint.ticks for waypoint in prepared.waypoints)
        skipped = cursor.executed
        changed = np.zeros_like(start, dtype=bool)
        for index, waypoint in enumerate(prepared.waypoints, 1):
            if skipped >= waypoint.ticks:
                skipped -= waypoint.ticks
                continue
            ticks = waypoint.ticks - skipped
            skipped = 0
            # Only re-assert channels that the remaining plan actually commands.
            # A manual gripper correction during a base move must remain in effect.
            changed |= waypoint.changed
            goal = np.where(changed, waypoint.target, start) if resume else waypoint.target
            if resume:
                self._check_rate(start, goal, ticks, index)
            self.report_phase(f"waypoint_{index}_of_{count}")
            rotations = (
                [world_rotation_delta(a[3:7], b[3:7]) for a, b in zip(start, goal, strict=True)]
                if self.cartesian
                else None
            )
            baseline = self._measured().copy()
            for tick in range(1, ticks + 1):
                fraction = tick / ticks
                target = (1.0 - fraction) * start + fraction * goal
                if self.cartesian:
                    action = self._franka_action(target, start, rotations, fraction)
                else:
                    action = np.r_[target, np.zeros_like(target)]
                if waypoint.explicit_hold:
                    self.execute(action, hold=True)
                else:
                    self.execute(action)
                cursor.executed += 1
                terminal = self.session.terminated or self.session.truncated
                stalled = False
                if tick % 12 == 0 and tick < ticks and waypoint.required and not waypoint.explicit_hold:
                    measured = self._measured()
                    stalled = np.max(np.abs(measured - baseline)) < 1e-5
                    baseline = measured.copy()
                if tick == ticks or terminal or stalled:
                    report = self._report(goal, cursor.executed, index, waypoint.required)
                    stalled = stalled and not report["withinTolerance"]
                    if tick == ticks or terminal or stalled:
                        cursor.history.append(report)
                if self.after_tick is not None:
                    self.after_tick()
                if terminal:
                    status = "terminated" if self.session.terminated else "truncated"
                    return self._result(
                        cursor, planned, status, f"The simulator ended during waypoint {index}."
                    )
                if stalled or (tick == ticks and waypoint.required and not report["withinTolerance"]):
                    detail = "made no measurable progress" if stalled else "missed its target"
                    return self._result(cursor, planned, "incomplete", f"Waypoint {index} {detail}.")
            start = goal
        message = f"Executed {count} waypoints over {cursor.executed} native ticks."
        return self._result(cursor, planned, "completed", message)

    def _report(self, target, executed, waypoint, required):
        measured = self._measured()
        if self.cartesian:
            errors: dict = {}
            for index, arm in enumerate(_SIDES):
                pose = measured[index]
                errors[arm] = {
                    "positionM": float(np.linalg.norm(target[index, :3] - pose[:3])),
                    "rotationRad": float(np.linalg.norm(world_rotation_delta(pose[3:7], target[index, 3:7]))),
                    "gripperWidthM": float(abs(pose[7] - target[index, 7])),
                }
            tolerance = {"positionM": 0.01, "rotationRad": 0.05, "gripperWidthM": 0.005}
            reached = all(
                error[channel] <= limit for error in errors.values() for channel, limit in tolerance.items()
            )
        else:
            residual = np.abs(target - measured)
            errors = {
                "basePositionM": float(np.linalg.norm(residual[:2])),
                "baseYawRad": float(residual[2]),
                "jointPositionRad": float(np.max(residual[3:])),
            }
            tolerance = {"basePositionM": 0.01, "baseYawRad": 0.05, "jointPositionRad": 0.05}
            reached = all(errors[channel] <= limit for channel, limit in tolerance.items())
        return {
            "waypoint": waypoint,
            "step": getattr(self.session, "step_index", executed),
            "executedTicks": executed,
            "required": required,
            "withinTolerance": reached,
            "target": target.tolist(),
            "measured": measured.tolist(),
            "endpointError": errors,
            "tolerances": tolerance,
        }

    @staticmethod
    def _result(cursor, planned, status, message):
        last = cursor.history[-1]
        missed = next(
            (row["waypoint"] for row in cursor.history if row["required"] and not row["withinTolerance"]),
            None,
        )
        return {
            "status": status,
            "message": message,
            "tracking": {
                "waypoint": last["waypoint"],
                "plannedTicks": planned,
                "executedTicks": cursor.executed,
                "withinTolerance": missed is None and last["withinTolerance"],
                "firstMissedWaypoint": missed,
                "waypoints": cursor.history,
                "endpointError": last["endpointError"],
                "tolerances": last["tolerances"],
            },
        }

    def _franka_action(self, target, start, rotations, fraction):
        values = np.zeros(14)
        for index, arm in enumerate(_SIDES):
            pose = self.session.env.robot_state(arm)["ee_pose_wxyz"]
            orientation = quat_multiply_wxyz(
                rotvec_to_quat_wxyz(rotations[index] * fraction), start[index, 3:7]
            )
            offset = 7 * index
            values[offset : offset + 3] = np.clip(
                target[index, :3] - pose[:3], -_MAX_CARTESIAN_DELTA_M, _MAX_CARTESIAN_DELTA_M
            )
            values[offset + 3 : offset + 6] = np.clip(
                world_rotation_delta(pose[3:7], orientation),
                -_MAX_ROTATION_DELTA_RAD,
                _MAX_ROTATION_DELTA_RAD,
            )
            values[offset + 6] = target[index, 7]
        return values
