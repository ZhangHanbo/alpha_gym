"""Portable, non-authorizing hardware descriptions for local and remote adapters.

Static profiles declare potential support. Only reset-time public measurements
bind camera roles, control rate and action layout. Skill qualification is
separate and never inferred from a simulator or robot name.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace

import numpy as np


@dataclass(frozen=True)
class SensorSpec:
    name: str
    role: str
    projection: str = "pinhole"
    resolution_wh: tuple[int, int] | None = None
    valid: bool = False
    depth_valid: bool = False
    clock: str = "observation.step"
    timestamp: str = "observation.time_ns"

    def bind(self, frame, profile, mobile):
        image = np.asarray(frame.get("rgb"))
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or not image.size:
            return self
        h, w = image.shape[:2]
        depth_ok = False
        if profile == "robot_rgbd" and "depth" in frame:
            if mobile and frame.get("frame") not in ("robot_base", "base"):
                raise ValueError("Mobile RGB-D requires camera coordinates relative to the robot")
            depth = np.asarray(frame["depth"])
            valid = np.asarray(frame.get("depth_valid", True), dtype=bool)
            depth_ok = bool(
                depth.shape == (h, w)
                and valid.shape in ((), depth.shape)
                and np.shape(frame.get("intrinsics")) == (3, 3)
                and np.shape(frame.get("extrinsics")) == (4, 4)
                and np.isfinite(frame["intrinsics"]).all()
                and np.isfinite(frame["extrinsics"]).all()
                and np.any(np.isfinite(depth) & (depth > 0) & valid)
            )
        return replace(self, resolution_wh=(w, h), valid=True, depth_valid=bool(depth_ok))


@dataclass(frozen=True)
class ControllerSpec:
    name: str
    frame: str
    units: str
    effectors: tuple[str, ...]


@dataclass(frozen=True)
class RobotCapabilities:
    robot: str
    contract: str
    dimension: int
    arms: tuple[str, ...]
    mobile: bool
    control_hz: float | None
    controllers: tuple[ControllerSpec, ...]
    sensors: tuple[SensorSpec, ...]
    # Bounds are unknown until the adapter supplies a measured model.
    joint_limits: tuple[tuple[float, float], ...] = ()
    joint_speed_limits: tuple[float, ...] = ()
    gripper_width_range_m: tuple[float, float] | None = None
    gripper_force_limit_n: float | None = None
    work_surface_xy_m: tuple[float, float, float, float] | None = None
    force_feedback: bool = False
    tactile_feedback: bool = False
    schema: str = "alpha_gym.hardware/v1"

    def require(self, *controllers, arms=1, views=(), depth=False, force_feedback=False):
        missing = set(controllers) - {c.name for c in self.controllers}
        if arms > len(self.arms):
            missing.add("arms")
        if force_feedback and not self.force_feedback:
            missing.add("force_feedback")
        observed = {s.role for s in self.sensors if s.valid and (not depth or s.depth_valid)}
        missing.update(set(views) - observed)
        if depth and not observed:
            missing.add("depth")
        if missing:
            raise ValueError("Missing capabilities: " + ", ".join(sorted(missing)))


_DUAL = (
    SensorSpec("base_0_rgb", "overhead"),
    SensorSpec("left_wrist_0_rgb", "left_wrist", "fisheye"),
    SensorSpec("right_wrist_0_rgb", "right_wrist", "fisheye"),
)
_LIBERO = (SensorSpec("agentview", "external"), SensorSpec("robot0_eye_in_hand", "wrist"))
_PROFILES = {
    "dual_franka": ("dual_franka_joint_position_width_force_v1", 18, ("left", "right"), _DUAL),
    "dual_flexiv": ("umi_dual_relative_tcp_rot6d_gripper_norm_v1", 20, ("right", "left"), _DUAL),
    "libero_classic": ("libero.normalized_delta7/v1", 7, ("arm",), _LIBERO),
    "libero_pro": ("libero_pro.osc_pose_delta.v1", 7, ("arm",), _LIBERO),
    "robocasa365": (
        "robocasa365.pandaomron.normalized12.v1",
        12,
        ("right",),
        (
            SensorSpec("robot0_agentview_left", "external_left"),
            SensorSpec("robot0_agentview_right", "external_right"),
            _LIBERO[-1],
        ),
    ),
    "behavior_1k": (
        "behavior_2026_r1pro_native_v1",
        23,
        ("left", "right"),
        tuple(SensorSpec(n, n) for n in ("head", "left_wrist", "right_wrist")),
    ),
    "autolife": (
        "autolife_joint_position_velocity_v1",
        72,
        ("left", "right"),
        (SensorSpec("base_0_rgb", "onboard"), SensorSpec("topdown_rgb", "overhead")),
    ),
}


def describe_robot(env_id: str, *, contract: str | None = None) -> RobotCapabilities:
    if env_id not in _PROFILES:
        raise ValueError("No hardware profile for " + env_id)
    native, dim, arms, cameras = _PROFILES[env_id]
    mobile = env_id in ("behavior_1k", "robocasa365", "autolife")
    joint = env_id in ("dual_franka", "behavior_1k", "autolife")
    if env_id == "dual_franka":
        if contract == "dual_franka_world_delta_rotvec_width_m_v1":
            native, dim, joint = contract, 14, False
        elif contract == "dual_franka_joint_velocity_width_force_v1":
            native = contract
    if contract and contract != native:
        raise ValueError("Unknown robot action contract")
    if joint:
        motion = ControllerSpec(
            "joint_path",
            "joint",
            "rad/s" if "joint_velocity_width" in native else "rad",
            arms + (("torso",) if mobile else ()),
        )
    else:
        frame = "base" if mobile else ("ee" if env_id == "dual_flexiv" else "world")
        motion = ControllerSpec("pose_path", frame, "m,rad", arms)
    grip_units = {"dual_franka": "m,N" if joint else "m", "autolife": "rad"}.get(env_id, "normalized")
    hand = ControllerSpec(
        "gripper", "joint", grip_units, tuple(a + "_hand" for a in arms) if len(arms) > 1 else ("hand",)
    )
    controls: tuple[ControllerSpec, ...] = (motion, hand)
    if mobile:
        controls += (ControllerSpec("base_path", "base", "m,rad", ("base",)),)
    return RobotCapabilities(env_id, native, dim, arms, mobile, None if mobile else 20.0, controls, cameras)


def _limits(env, robot):
    """Project only fixed robot joint limits. No body poses or scene IDs."""
    backend = env._backend
    if robot.robot in ("dual_franka", "dual_flexiv"):
        runtime = backend._runtime
        world = getattr(runtime, "world", runtime)
        config = world.config
        arms = [world.robots[n] for n in robot.arms]
        x, y, _ = config.table_center
        dx, dy, _ = config.table_half_extents
        return replace(
            robot,
            joint_limits=tuple(
                (float(lo), float(hi)) for a in arms for lo, hi in zip(a.lower_limits, a.upper_limits)
            ),
            joint_speed_limits=tuple(float(v) for a in arms for v in a.max_velocities),
            gripper_width_range_m=(0.0, getattr(config, "gripper_max_width_m", 0.08)),
            gripper_force_limit_n=getattr(config, "max_gripper_force_n", None)
            if robot.dimension == 18
            else None,
            work_surface_xy_m=(x - dx, y - dy, x + dx, y + dy),
        )
    if robot.robot in ("libero_classic", "libero_pro", "robocasa365"):
        if robot.robot == "robocasa365":
            sim = backend._sim
        else:
            native = backend.native if robot.robot == "libero_classic" else backend._native
            sim = native.sim
        model = sim.model._model
        bounds = tuple(
            tuple(float(v) for v in model.jnt_range[i])
            for i in range(model.njnt)
            if model.joint(i).name.startswith("robot0_joint") and model.jnt_limited[i]
        )
        return replace(robot, joint_limits=bounds)
    if robot.robot == "autolife":
        spec = env.action_spec
        if spec.low is not None and spec.high is not None:
            lo, hi = spec.low, spec.high
            if np.isfinite(lo[:36]).all() and np.isfinite(hi[:36]).all():
                speeds = tuple(float(v) for v in hi[36:]) if np.isfinite(hi[36:]).all() else ()
                return replace(
                    robot,
                    joint_limits=tuple(zip(lo[:36].tolist(), hi[:36].tolist())),
                    joint_speed_limits=speeds,
                )
    if robot.robot == "behavior_1k" and env.mobile_control_spec:
        arms = env.mobile_control_spec["arms"]
        widths = (
            max(a["closed_width_m"] for a in arms.values()),
            min(a["open_width_m"] for a in arms.values()),
        )
        return replace(robot, gripper_width_range_m=widths)
    return robot


def inspect_robot(env, reset_info, observation, profile):
    """Read public hardware metadata from an already reset, policy-projected episode."""
    if profile not in ("benchmark_rgb", "robot_rgbd"):
        raise ValueError("Invalid sensor profile")
    spec = env.action_spec
    robot = describe_robot(env.case.env_id, contract=spec.contract)
    if spec.shape != (robot.dimension,):
        raise ValueError("Robot action dimension mismatch")
    if (period := reset_info.get("control_dt")) is not None:
        if not np.isfinite(period) or period <= 0:
            raise ValueError("Invalid control period")
        robot = replace(robot, control_hz=1.0 / float(period))
    frames = observation["cameras"]
    sensors = tuple(s.bind(frames.get(s.name, {}), profile, robot.mobile) for s in robot.sensors)
    return _limits(env, replace(robot, sensors=sensors))


def validate_hardware(record, env_id, contract, shapes, profile):
    """Validate the public projection before copying hardware into a dataset."""
    robot = describe_robot(env_id, contract=contract)
    expected = asdict(robot)
    dynamic = {
        "control_hz",
        "joint_limits",
        "joint_speed_limits",
        "gripper_width_range_m",
        "gripper_force_limit_n",
        "work_surface_xy_m",
        "sensors",
    }
    # Compare the JSON representation (lists instead of immutable tuples).
    public = json.loads(json.dumps(expected))
    if set(record) != set(public) or any(record[k] != public[k] for k in public.keys() - dynamic):
        raise ValueError("Invalid hardware contract")
    sensors = record["sensors"]
    if len(sensors) != len(public["sensors"]):
        raise ValueError("Missing sensor metadata")
    for camera, spec in zip(sensors, public["sensors"]):
        height, width, _ = shapes[spec["name"]]
        depth = camera["depth_valid"]
        if (
            type(depth) is not bool
            or (profile == "benchmark_rgb" and depth)
            or camera != dict(spec, valid=True, resolution_wh=[width, height], depth_valid=depth)
        ):
            raise ValueError("Camera metadata differs from policy frames")
    for field in dynamic - {"sensors"}:
        value = record[field]
        if value is None:
            if expected[field] is not None:
                raise ValueError("Missing hardware limit")
            continue
        data = np.asarray(value)
        if data.dtype.kind not in "fiu" or not np.isfinite(data).all():
            raise ValueError("Non-numeric hardware measurements")
        if field == "joint_limits":
            valid = data.shape == (0,) or (
                data.ndim == 2 and data.shape[1] == 2 and (data[:, 0] <= data[:, 1]).all()
            )
        elif field == "joint_speed_limits":
            valid = data.shape in ((0,), (len(record["joint_limits"]),)) and (data >= 0).all()
        elif field in ("work_surface_xy_m", "gripper_width_range_m"):
            n = 2 if field == "work_surface_xy_m" else 1
            valid = data.shape == (n * 2,) and (data[:n] < data[n:]).all()
        else:
            valid = data.ndim == 0 and float(data) > 0
        if not valid:
            raise ValueError(f"Invalid hardware field {field}")
