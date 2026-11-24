"""The original 36-DOF Autolife USD articulation and its native motor contract."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .omnigibson_scene import plain

ROBOT_NAME = "autolife"
ACTION_CONTRACT = "autolife_joint_position_velocity_v1"
DOF_NAMES = (
    "Joint_Ground_Vehicle_X",
    "Joint_Ground_Vehicle_Y",
    "Joint_Ground_Vehicle_Z",
    "Joint_Ankle",
    "Joint_Knee",
    "Joint_Waist_Pitch",
    "Joint_Waist_Yaw",
    "Joint_Left_Shoulder_Inner",
    "Joint_Neck_Roll",
    "Joint_Right_Shoulder_Inner",
    "Joint_Left_Shoulder_Outer",
    "Joint_Neck_Pitch",
    "Joint_Right_Shoulder_Outer",
    "Joint_Left_UpperArm",
    "Joint_Neck_Yaw",
    "Joint_Right_UpperArm",
    "Joint_Left_Elbow",
    "Joint_Right_Elbow",
    "Joint_Left_Forearm",
    "Joint_Right_Forearm",
    "Joint_Left_Wrist_Upper",
    "Joint_Right_Wrist_Upper",
    "Joint_Left_Wrist_Lower",
    "Joint_Right_Wrist_Lower",
    "Joint_Left_Gripper",
    "Joint_Left_Gripper_Left_Inner_Knuckle",
    "Joint_Left_Gripper_Right_Inner_Knuckle",
    "Joint_Left_Gripper_Right_Outer_Knuckle",
    "Joint_Right_Gripper",
    "Joint_Right_Gripper_Left_Inner_Knuckle",
    "Joint_Right_Gripper_Right_Inner_Knuckle",
    "Joint_Right_Gripper_Right_Outer_Knuckle",
    "Joint_Left_Gripper_Left_Finger",
    "Joint_Left_Gripper_Right_Finger",
    "Joint_Right_Gripper_Left_Finger",
    "Joint_Right_Gripper_Right_Finger",
)
JOINT_COUNT = len(DOF_NAMES)
ACTION_DIM = 2 * JOINT_COUNT
BASE_LINK = "Link_Ground_Vehicle"
WRISTS = {side: f"Link_{side.title()}_Wrist_Lower_to_Gripper" for side in ("left", "right")}
FINGER_LINKS = ("Link_Right_Gripper_Left_Finger", "Link_Right_Gripper_Right_Finger")
POSITION_UNITS = ("m", "m", *("rad",) * (JOINT_COUNT - 2))
VELOCITY_UNITS = tuple(unit + "/s" for unit in POSITION_UNITS)
_POSE_WXYZ = [0, 1, 2, 6, 3, 4, 5]


def _native_array(articulation: Any, values: list[float]) -> Any:
    current = articulation.get_joint_positions()
    if hasattr(current, "detach"):
        import torch

        return torch.as_tensor([values], dtype=current.dtype, device=current.device)
    return np.asarray([values], dtype=current.dtype)


def _set_asset_root_pose(og: Any, prim_path: str, pose: dict) -> None:
    import omnigibson.lazy as lazy

    x, y, z, w = pose["orientation_xyzw"]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    prim = og.sim.stage.GetPrimAtPath(prim_path)
    with og.sim.editing_usd():
        transform = lazy.pxr.UsdGeom.Xformable(prim)
        ops = {}
        for name in ("translate", "orient", "scale"):
            attr = prim.GetAttribute("xformOp:" + name)
            ops[name] = lazy.pxr.UsdGeom.XformOp(attr) if attr else None
        translate = ops["translate"] or transform.AddTranslateOp(
            precision=lazy.pxr.UsdGeom.XformOp.PrecisionDouble
        )
        orient = ops["orient"] or transform.AddOrientOp(precision=lazy.pxr.UsdGeom.XformOp.PrecisionDouble)
        scale = ops["scale"] or transform.AddScaleOp(precision=lazy.pxr.UsdGeom.XformOp.PrecisionDouble)
        transform.SetXformOpOrder([translate, orient, scale])
        translate.Set(lazy.pxr.Gf.Vec3d(*pose["position_world_m"]))
        orient.Set(lazy.pxr.Gf.Quatd(math.cos(yaw / 2), lazy.pxr.Gf.Vec3d(0, 0, math.sin(yaw / 2))))
        scale.Set(lazy.pxr.Gf.Vec3d(1, 1, 1))


def add_original_robot(og: Any, asset_path: Path, root_prim_path: str, root_pose: dict) -> Any:
    """Mount the original USD at its recorded root, then initialize the native articulation."""
    import omnigibson.lazy as lazy
    from omnigibson.utils.usd_utils import add_asset_to_stage

    if og.sim.stage.GetPrimAtPath(root_prim_path).IsValid():
        raise ValueError("Robot prim already exists; refusing to replace it")
    add_asset_to_stage(asset_path=str(asset_path), prim_path=root_prim_path)
    _set_asset_root_pose(og, root_prim_path, root_pose)
    og.sim.play()
    try:
        with og.sim.editing_usd():
            articulation = lazy.isaacsim.core.prims.Articulation(
                prim_paths_expr=root_prim_path, name=ROBOT_NAME, reset_xform_properties=False
            )
            articulation.initialize(physics_sim_view=og.sim.physics_sim_view)
        if not articulation.is_physics_handle_valid():
            raise ValueError("Original Autolife articulation failed to initialize")
        if tuple(articulation.dof_names) != DOF_NAMES:
            raise ValueError("Original robot DOF layout differs from the frozen snapshot")
        return articulation
    finally:
        og.sim.pause()


def restore_robot(og: Any, articulation: Any, saved: dict) -> None:
    """Restore the archived state and drives while the scene owns the playing timeline."""
    import omnigibson.lazy as lazy

    if list(articulation.dof_names) != saved["dof_names"]:
        raise ValueError("Original robot DOF layout differs from the frozen snapshot")
    _set_asset_root_pose(og, saved["root_prim_path"], saved["asset_root_pose"])
    with og.sim.editing_usd():
        for definition in saved["usd_drives"]:
            prim = og.sim.stage.GetPrimAtPath(definition["prim_path"])
            drive = lazy.pxr.UsdPhysics.DriveAPI.Get(prim, definition["type"])
            if not drive:
                raise ValueError("Recorded original joint drive is missing")
            for field, method in (
                ("stiffness", "GetStiffnessAttr"),
                ("damping", "GetDampingAttr"),
                ("max_force", "GetMaxForceAttr"),
                ("target_position", "GetTargetPositionAttr"),
                ("target_velocity", "GetTargetVelocityAttr"),
            ):
                if definition[field] is not None:
                    getattr(drive, method)().Set(definition[field])

    root = saved["articulation_root_world_pose"]
    articulation.set_world_poses(
        positions=_native_array(articulation, root["position_world_m"]),
        orientations=_native_array(articulation, root["orientation_wxyz"]),
    )
    articulation.set_linear_velocities(_native_array(articulation, saved["root_linear_velocity_world_m_s"]))
    articulation.set_angular_velocities(
        _native_array(articulation, saved["root_angular_velocity_world_rad_s"])
    )
    articulation.set_joint_positions(_native_array(articulation, saved["joint_positions_rad_or_m"]))
    articulation.set_joint_velocities(_native_array(articulation, saved["joint_velocities_rad_or_m_s"]))
    articulation.set_gains(
        kps=_native_array(articulation, saved["gains"]["stiffness"]),
        kds=_native_array(articulation, saved["gains"]["damping"]),
        save_to_usd=False,
    )
    max_forces = {drive["name"]: drive["max_force"] for drive in saved["usd_drives"]}
    indices = [i for i, name in enumerate(saved["dof_names"]) if max_forces.get(name) is not None]
    if indices:
        articulation.set_max_efforts(
            _native_array(articulation, [max_forces[saved["dof_names"][i]] for i in indices]),
            joint_indices=indices,
        )
    zeros = [0.0] * len(saved["dof_names"])
    for key, setter in (
        ("position_targets_rad_or_m", articulation.set_joint_position_targets),
        ("velocity_targets_rad_or_m_s", articulation.set_joint_velocity_targets),
    ):
        values = saved[key]
        setter(_native_array(articulation, values if values is not None else zeros))
    articulation.set_joint_efforts(_native_array(articulation, zeros))


def robot_snapshot(og: Any, articulation: Any, asset_path: Path, root_prim_path: str) -> dict:
    """Capture the native state used to audit exact restoration of the archived robot."""
    import omnigibson.lazy as lazy

    root = og.sim.stage.GetPrimAtPath(root_prim_path)
    matrix = lazy.pxr.UsdGeom.XformCache().GetLocalToWorldTransform(root)
    transform = lazy.pxr.Gf.Transform(matrix)
    quaternion = transform.GetRotation().GetQuat()
    root_pose = {
        "position_world_m": list(transform.GetTranslation()),
        "orientation_xyzw": [*quaternion.GetImaginary(), quaternion.GetReal()],
    }
    positions = plain(articulation.get_joint_positions())[0]
    velocities = plain(articulation.get_joint_velocities())[0]
    root_positions, root_orientations = articulation.get_world_poses()
    gains = articulation.get_gains()
    actions = articulation.get_applied_actions()
    drives = []
    joints = []
    for prim in lazy.pxr.Usd.PrimRange(root):
        if prim.IsA(lazy.pxr.UsdPhysics.RevoluteJoint) or prim.IsA(lazy.pxr.UsdPhysics.PrismaticJoint):
            kind = "angular" if prim.IsA(lazy.pxr.UsdPhysics.RevoluteJoint) else "linear"
            joint = {
                "name": prim.GetName(),
                "prim_path": str(prim.GetPath()),
                "type": kind,
                "usd_angle_unit": "degrees" if kind == "angular" else "meters",
            }
            joints.append(joint)
            drive = lazy.pxr.UsdPhysics.DriveAPI.Get(prim, kind)
            if drive:
                drives.append(
                    {
                        **joint,
                        "stiffness": drive.GetStiffnessAttr().Get(),
                        "damping": drive.GetDampingAttr().Get(),
                        "max_force": drive.GetMaxForceAttr().Get(),
                        "target_position": drive.GetTargetPositionAttr().Get(),
                        "target_velocity": drive.GetTargetVelocityAttr().Get(),
                    }
                )
    if len(positions) != len(articulation.dof_names) or len(velocities) != len(positions):
        raise ValueError("Incomplete robot DOF snapshot")
    efforts = plain(actions.joint_efforts)[0]
    return {
        "schema_version": 1,
        "robot_name": ROBOT_NAME,
        "asset_path": str(asset_path),
        "asset_kind": "original_usd_no_derived_gripper",
        "root_prim_path": root_prim_path,
        "asset_root_pose": root_pose,
        "articulation_root_world_pose": {
            "position_world_m": plain(root_positions)[0],
            "orientation_wxyz": plain(root_orientations)[0],
        },
        "root_linear_velocity_world_m_s": plain(articulation.get_linear_velocities())[0],
        "root_angular_velocity_world_rad_s": plain(articulation.get_angular_velocities())[0],
        "dof_names": list(articulation.dof_names),
        "joint_positions_rad_or_m": positions,
        "joint_velocities_rad_or_m_s": velocities,
        "dof_limits_rad_or_m": plain(articulation.get_dof_limits())[0],
        "position_targets_rad_or_m": plain(actions.joint_positions)[0]
        if actions.joint_positions is not None
        else None,
        "velocity_targets_rad_or_m_s": plain(actions.joint_velocities)[0]
        if actions.joint_velocities is not None
        else None,
        "gains": {"stiffness": plain(gains[0])[0], "damping": plain(gains[1])[0]},
        "joint_definitions": joints,
        "usd_drives": drives,
        "posture": "authored_asset",
        "gripper_dofs_preserved": True,
        "successful_execution_trajectory_required": False,
        "initial_state_time": "after_articulation_initialization_without_task_execution",
        "dynamic_stability_audited": False,
        "transient_effort_target_max_abs": max(map(abs, efforts), default=0.0),
    }


def apply_autolife_motion_drives(
    og: Any, articulation: Any, autolife_root: Path, root_prim_path: str
) -> dict:
    """Apply the existing Autolife runtime motion drives after restoring the archived state."""
    source = autolife_root / "src/autolife_simulation/scripts/load_behavior_scene_with_autolife.py"
    config = autolife_root / "src/autolife_simulation/config/autolife.json"
    spec = importlib.util.spec_from_file_location("autolife_external_loader", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the Autolife drive helper from {source}")
    loader = importlib.util.module_from_spec(spec)
    # The external script imports its sibling isaac_runtime helper.
    original_path = list(sys.path)
    try:
        sys.path.insert(0, str(source.parent))
        spec.loader.exec_module(loader)
    finally:
        sys.path[:] = original_path

    with og.sim.editing_usd():
        counts = loader._apply_autolife_drive_config(og.sim.stage, root_prim_path, config)
    # Angular USD gains are per degree, while native articulation gains are per radian.
    kp, kd = (plain(value)[0] for value in articulation.get_gains())
    names = list(articulation.dof_names)
    for group, joints in loader.PID_JOINT_MAP.items():
        values = loader.TUNED_PID_VALUES[group]
        for name, p, d in zip(joints, values["Kp"], values["Kd"]):
            index = names.index(name)
            factor = 1.0 if name in DOF_NAMES[:2] else 180.0 / math.pi
            kp[index], kd[index] = p * factor, d * factor
    articulation.set_gains(
        kps=_native_array(articulation, kp), kds=_native_array(articulation, kd), save_to_usd=False
    )
    force = {**loader.GV_FORCE_LIMITS, **loader.GRIPPER_FORCE_LIMITS}
    articulation.set_max_efforts(
        _native_array(articulation, list(force.values())), joint_indices=[names.index(name) for name in force]
    )
    speed = loader._load_speed_limit_values(config)
    limits, indices = [], []
    for group, joints in loader.SPEED_LIMIT_JOINT_MAP.items():
        for name, limit in zip(joints, speed[group]):
            limits.append(limit if name in DOF_NAMES[:2] else math.radians(limit))
            indices.append(names.index(name))
    articulation.set_max_joint_velocities(_native_array(articulation, limits), joint_indices=indices)
    return {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "config": str(config),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "counts": counts,
        "base_and_gripper_max_efforts": force,
        "session_only": True,
        "evaluation_protocol_frozen": False,
    }


def _native_vector(values: Any, label: str) -> np.ndarray:
    result = np.asarray(plain(values), dtype=np.float64)
    if result.shape != (1, JOINT_COUNT) or not np.isfinite(result).all():
        raise RuntimeError(f"Invalid native {label}")
    return result[0]


def read_limits(articulation: Any) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(plain(articulation.get_dof_limits()), dtype=np.float64)
    velocity = np.asarray(plain(articulation.get_joint_max_velocities()), dtype=np.float64)
    if position.shape != (1, JOINT_COUNT, 2):
        raise RuntimeError("Invalid native Autolife position limit shape")
    if velocity.shape != (1, JOINT_COUNT):
        raise RuntimeError("Invalid native Autolife velocity limit shape")
    position, velocity = position[0], velocity[0]
    if (
        not np.isfinite(position).all()
        or np.any(position[:, 0] > position[:, 1])
        or np.isnan(velocity).any()
        or np.any(velocity < 0)
    ):
        raise RuntimeError("Invalid native Autolife actuator limits")
    return position, velocity


def validate_action(
    values: np.ndarray, contract: str, frame: str, position_limits: np.ndarray, velocity_limits: np.ndarray
) -> None:
    if contract != ACTION_CONTRACT or frame != "joint":
        raise ValueError("Expected the Autolife position/velocity contract in the joint frame")
    values = np.asarray(values)
    if values.shape != (ACTION_DIM,) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"Autolife commands must contain {ACTION_DIM} finite numbers")
    positions, velocities = np.split(values, 2)
    if np.any(positions < position_limits[:, 0]) or np.any(positions > position_limits[:, 1]):
        raise ValueError("Autolife position target exceeds a native joint limit")
    velocity_limit = np.minimum(velocity_limits, np.finfo(np.float32).max)
    if np.any(np.abs(velocities.astype(np.float64)) > velocity_limit):
        raise ValueError("Autolife velocity feedforward exceeds a native joint limit")


def read_targets(articulation: Any) -> np.ndarray:
    actions = articulation.get_applied_actions()
    return np.concatenate(
        (
            _native_vector(actions.joint_positions, "position targets"),
            _native_vector(actions.joint_velocities, "velocity targets"),
        )
    )


def apply_targets(articulation: Any, values: np.ndarray) -> None:
    """Apply validated absolute targets, leaving unchanged native drives alone."""
    if not np.array_equal(values, read_targets(articulation)):
        articulation.set_joint_position_targets(_native_array(articulation, values[:JOINT_COUNT].tolist()))
        articulation.set_joint_velocity_targets(_native_array(articulation, values[JOINT_COUNT:].tolist()))


def read_robot_state(articulation: Any) -> tuple[dict, np.ndarray, dict[str, np.ndarray]]:
    """Return measured joint, base, wrist and finger state from PhysX."""
    transforms = np.asarray(plain(articulation._physics_view.get_link_transforms()), dtype=np.float64)
    link_names = list(articulation.body_names)
    if transforms.shape != (1, len(link_names), 7) or not np.isfinite(transforms).all():
        raise RuntimeError("Invalid native Autolife link transforms")
    links = dict(zip(link_names, transforms[0], strict=True))
    wrists = {side: links[name][_POSE_WXYZ] for side, name in WRISTS.items()}
    finger_a, finger_b = (links[name][:3] for name in FINGER_LINKS)
    fields = {
        "name": ROBOT_NAME,
        "qpos": _native_vector(articulation.get_joint_positions(), "joint positions"),
        "qvel": _native_vector(articulation.get_joint_velocities(), "joint velocities"),
        "ee_pose_wxyz": wrists["right"],
        "gripper_width_m": float(np.linalg.norm(finger_a - finger_b)),
    }
    return fields, links[BASE_LINK][_POSE_WXYZ], wrists
