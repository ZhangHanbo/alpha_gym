"""Named PyBullet adapter for the combined R1 dual-Flexiv/UMI3 model."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from alpha_gym.scenes.spec import canonicalize_quat_wxyz, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz
from alpha_gym.simulations.pybullet.flexiv_config import DualFlexivConfig
from alpha_gym.simulations.pybullet.flexiv_umi_action import quat_wxyz_to_matrix
from alpha_gym.simulations.runtime_v2 import RobotState

MODEL_DIRECTORY_NAME = "r1_dual_flexiv_umi3"
MODEL_URDF_RELATIVE_PATH = Path("urdf/r1_dual_flexiv_umi3.urdf")
MODEL_MANIFEST_RELATIVE_PATH = Path("manifest.json")
SOURCE_MANIFEST_SCHEMA = "umi3.r1_dual_flexiv_umi3.urdf_export.v1"
VISUAL_LOD_MANIFEST_SCHEMA = "umi3.r1_dual_flexiv_umi3.visual_lod.v1"
EXPECTED_SOURCE_URDF_SHA256 = "c79351b02350e561cf18dae2ae1a62b3370ac8391b8ca27089118045a5ee19a5"
EXPECTED_URDF_SHA256 = "f8e5323c8c018e1b0550f1587da38c0fdea9521ff721afe24fa2fc6751ead9b0"
GRIPPER_OPENING_LIMIT_RAD = 1.03319227879
ARM_ORDER = ("right", "left")
ARM_JOINT_NAMES = {side: tuple(f"{side}_joint{index}" for index in range(1, 8)) for side in ("left", "right")}
GRIPPER_JOINT_NAMES = {side: f"{side}_gripper_joint" for side in ("left", "right")}
FLANGE_LINK_NAMES = {side: f"{side}_flange" for side in ("left", "right")}
GRIPPER_BASE_LINK_NAMES = {side: f"{side}_gripper_base" for side in ("left", "right")}
MOVING_FINGER_LINK_NAMES = {side: f"{side}_gripper_moving_finger" for side in ("left", "right")}


def resolve_r1_dual_flexiv_asset_root(explicit: str | Path | None = None) -> Path:
    """Locate the packaged model or an explicitly configured replacement."""

    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    configured = os.environ.get("ALPHA_GYM_R1_DUAL_FLEXIV_ASSET_DIR")
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(Path(__file__).resolve().parents[2] / "assets/r1_dual_flexiv_umi3_lod_v1")
    hive_root = os.environ.get("HIVE_UMI_POLICY_ROOT")
    if hive_root:
        candidates.append(Path(hive_root).expanduser() / "simulation" / MODEL_DIRECTORY_NAME)
    checked: list[str] = []
    for candidate in candidates:
        root = candidate.resolve()
        if str(root) in checked:
            continue
        checked.append(str(root))
        if (root / MODEL_URDF_RELATIVE_PATH).is_file() and (root / MODEL_MANIFEST_RELATIVE_PATH).is_file():
            return root
    raise FileNotFoundError(
        "R1 dual-Flexiv/UMI3 asset was not found. Install the package data, pass "
        "DualFlexivConfig(asset_root=...), or set ALPHA_GYM_R1_DUAL_FLEXIV_ASSET_DIR. Checked: "
        + ", ".join(checked)
    )


def load_model_manifest(asset_root: str | Path) -> dict[str, Any]:
    root = Path(asset_root)
    manifest = json.loads((root / MODEL_MANIFEST_RELATIVE_PATH).read_text(encoding="utf-8"))
    if manifest.get("schema") not in {SOURCE_MANIFEST_SCHEMA, VISUAL_LOD_MANIFEST_SCHEMA}:
        raise RuntimeError(f"unexpected R1 dual-Flexiv manifest schema: {manifest.get('schema')!r}")
    if manifest.get("dof", {}).get("total") != 16:
        raise RuntimeError("R1 dual-Flexiv manifest must declare exactly 16 independent DOF")
    return manifest


def verify_model_asset(asset_root: str | Path) -> str:
    """Verify the frozen URDF identity and required mesh roots; return its SHA-256."""

    root = Path(asset_root)
    manifest = load_model_manifest(root)
    urdf_path = root / MODEL_URDF_RELATIVE_PATH
    actual = hashlib.sha256(urdf_path.read_bytes()).hexdigest()
    declared = str(manifest.get("urdf_sha256", "")).lower()
    schema = manifest["schema"]
    expected = EXPECTED_URDF_SHA256 if schema == VISUAL_LOD_MANIFEST_SCHEMA else EXPECTED_SOURCE_URDF_SHA256
    if actual != expected or declared != expected:
        raise RuntimeError(
            "R1 dual-Flexiv URDF identity mismatch: "
            f"expected={expected}, declared={declared or '<missing>'}, actual={actual}"
        )
    if schema == VISUAL_LOD_MANIFEST_SCHEMA:
        source_sha256 = str(manifest.get("source_urdf_sha256", "")).lower()
        if source_sha256 != EXPECTED_SOURCE_URDF_SHA256:
            raise RuntimeError(
                "R1 dual-Flexiv LOD provenance mismatch: "
                f"expected source={EXPECTED_SOURCE_URDF_SHA256}, declared={source_sha256 or '<missing>'}"
            )
        lod = manifest.get("visual_lod")
        if (
            not isinstance(lod, dict)
            or lod.get("collision_meshes") != "separate_per_link"
            or lod.get("kinematics_identical_to_source") is not True
            or lod.get("geometry_lod_revision") != 5
            or lod.get("fingertip_adapters_embedded_in_urdf") is not True
            or lod.get("fingertip_adapter_body_count") != 0
            or lod.get("fingertip_adapter_constraint_count") != 0
        ):
            raise RuntimeError(
                "R1 dual-Flexiv LOD manifest must declare kinematically identical "
                "collision meshes that are separate from its visual meshes"
            )
        entries = lod.get("meshes")
        if not isinstance(entries, list) or len(entries) != 5:
            raise RuntimeError("R1 dual-Flexiv LOD manifest must declare exactly five visual meshes")
        for entry in entries:
            relative = Path(str(entry.get("output", "")))
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"R1 dual-Flexiv LOD mesh path must be relative: {relative}")
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            mesh_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if mesh_sha256 != str(entry.get("output_sha256", "")).lower():
                raise RuntimeError(f"R1 dual-Flexiv LOD mesh hash mismatch: {relative}")
            output_faces = int(entry.get("output_faces", 0))
            target_faces = int(entry.get("target_faces", 0))
            if output_faces <= 0 or target_faces <= 0 or output_faces > int(target_faces * 1.02):
                raise RuntimeError(f"R1 dual-Flexiv LOD face budget invalid: {relative}")
        collisions = lod.get("collisions")
        if not isinstance(collisions, list) or len(collisions) != 5:
            raise RuntimeError("R1 dual-Flexiv LOD manifest must declare five collision meshes")
        for entry in collisions:
            relative = Path(str(entry.get("output", "")))
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"R1 dual-Flexiv collision path must be relative: {relative}")
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            mesh_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if mesh_sha256 != str(entry.get("output_sha256", "")).lower():
                raise RuntimeError(f"R1 dual-Flexiv collision mesh hash mismatch: {relative}")
            strategy = entry.get("strategy")
            if strategy not in {
                "per_source_object_convex_hulls",
                "simplified_per_source_object_convex_hulls",
            }:
                raise RuntimeError(f"R1 dual-Flexiv collision strategy mismatch: {relative}")
            output_faces = int(entry.get("output_faces", 0))
            target_faces = int(entry.get("target_faces", 0))
            if output_faces <= 0 or target_faces <= 0 or output_faces > int(target_faces * 1.02):
                raise RuntimeError(f"R1 dual-Flexiv collision face budget invalid: {relative}")
            if int(entry.get("source_objects", 0)) != int(entry.get("output_objects", -1)):
                raise RuntimeError(f"R1 dual-Flexiv collision part count mismatch: {relative}")
        adapter_visuals = lod.get("fingertip_adapter_visuals")
        if not isinstance(adapter_visuals, dict) or set(adapter_visuals) != {
            "compact",
            "support_negative",
            "support_positive_connected",
        }:
            raise RuntimeError("R1 dual-Flexiv LOD manifest is missing fingertip adapter visuals")
        for entry in adapter_visuals.values():
            relative = Path(str(entry.get("output", "")))
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"fingertip adapter visual path must be relative: {relative}")
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != str(
                entry.get("output_sha256", "")
            ).lower():
                raise RuntimeError(f"fingertip adapter visual hash mismatch: {relative}")
    required_mesh_roots = (
        root / "meshes/r1",
        root / "meshes/flexiv/Rizon4",
        root / "meshes/flexiv/Rizon4R",
        root / "meshes/grippers",
    )
    missing = [str(path) for path in required_mesh_roots if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"R1 dual-Flexiv asset is missing mesh directories: {missing}")
    required_notices = (
        root / "LICENSES/FLEXIV_LICENSE",
        root / "LICENSES/FLEXIV_ASSET_SOURCE.md",
        root / "LICENSES/R1_UMI3_SOURCE_NOTE.txt",
    )
    missing_notices = [str(path) for path in required_notices if not path.is_file()]
    if missing_notices:
        raise FileNotFoundError(f"R1 dual-Flexiv asset is missing source/license notices: {missing_notices}")
    return actual


def _quat_angle_xyzw(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= max(float(np.linalg.norm(first)), 1e-12)
    second /= max(float(np.linalg.norm(second)), 1e-12)
    dot = min(1.0, abs(float(np.dot(first, second))))
    return float(2.0 * math.acos(dot))


@dataclass(frozen=True)
class FlexivIKSolution:
    qpos: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    joint_margin_rad: float
    valid: bool
    reason: str = ""


class FlexivArmRuntime:
    """One named arm view into a shared :class:`R1DualFlexivModel` body."""

    def __init__(self, model: R1DualFlexivModel, name: str) -> None:
        if name not in ARM_JOINT_NAMES:
            raise KeyError(name)
        self.model = model
        self.name = name
        self.arm_joint_names = ARM_JOINT_NAMES[name]
        self.arm_joint_ids = tuple(model.joint_index[joint] for joint in self.arm_joint_names)
        self.gripper_joint_name = GRIPPER_JOINT_NAMES[name]
        self.gripper_joint_id = model.joint_index[self.gripper_joint_name]
        self.flange_link_name = FLANGE_LINK_NAMES[name]
        self.flange_link_id = model.link_index[self.flange_link_name]
        self.gripper_base_link_name = GRIPPER_BASE_LINK_NAMES[name]
        self.moving_finger_link_name = MOVING_FINGER_LINK_NAMES[name]
        self.lower_limits = np.asarray([model.joint_lower[joint] for joint in self.arm_joint_names])
        self.upper_limits = np.asarray([model.joint_upper[joint] for joint in self.arm_joint_names])
        margin = model.config.joint_limit_margin_rad
        self.lower_limits += margin
        self.upper_limits -= margin
        self.joint_ranges = self.upper_limits - self.lower_limits
        self.max_forces = np.asarray([model.joint_force[joint] for joint in self.arm_joint_names])
        self.max_velocities = np.asarray([model.joint_velocity[joint] for joint in self.arm_joint_names])
        self.home_qpos = np.asarray([model.home_pose[joint] for joint in self.arm_joint_names])

    def arm_qpos(self) -> np.ndarray:
        states = self.model.p.getJointStates(
            self.model.body_id,
            self.arm_joint_ids,
            physicsClientId=self.model.client,
        )
        return np.asarray([state[0] for state in states], dtype=np.float64)

    def arm_qvel(self) -> np.ndarray:
        states = self.model.p.getJointStates(
            self.model.body_id,
            self.arm_joint_ids,
            physicsClientId=self.model.client,
        )
        return np.asarray([state[1] for state in states], dtype=np.float64)

    def gripper_position_rad(self) -> float:
        return float(
            self.model.p.getJointState(
                self.model.body_id,
                self.gripper_joint_id,
                physicsClientId=self.model.client,
            )[0]
        )

    def gripper_width_normalized(self) -> float:
        return float(np.clip(self.gripper_position_rad() / self.model.gripper_opening_limit_rad, 0.0, 1.0))

    def gripper_width_m(self) -> float:
        config = self.model.config
        fraction = self.gripper_width_normalized()
        return float(
            config.gripper_min_width_m + fraction * (config.gripper_max_width_m - config.gripper_min_width_m)
        )

    def flange_pose_xyzw(self) -> tuple[np.ndarray, np.ndarray]:
        return self.model.link_pose_xyzw(self.flange_link_name)

    def tcp_pose_xyzw(self) -> tuple[np.ndarray, np.ndarray]:
        flange_position, flange_orientation = self.flange_pose_xyzw()
        flange_rotation = np.asarray(
            self.model.p.getMatrixFromQuaternion(flange_orientation),
            dtype=np.float64,
        ).reshape(3, 3)
        offset = np.asarray(self.model.config.tcp_offset_from_flange_m, dtype=np.float64)
        return flange_position + flange_rotation @ offset, flange_orientation

    def tcp_pose_wxyz(self) -> np.ndarray:
        position, quaternion_xyzw = self.tcp_pose_xyzw()
        return np.concatenate((position, canonicalize_quat_wxyz(quat_xyzw_to_wxyz(quaternion_xyzw))))

    def _flange_target_from_tcp(
        self,
        tcp_position_world: np.ndarray,
        tcp_orientation_wxyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        rotation = quat_wxyz_to_matrix(tcp_orientation_wxyz)
        offset = np.asarray(self.model.config.tcp_offset_from_flange_m, dtype=np.float64)
        flange_position = np.asarray(tcp_position_world, dtype=np.float64) - rotation @ offset
        return flange_position, quat_wxyz_to_xyzw(tcp_orientation_wxyz)

    def solve_ik(
        self,
        tcp_position_world: np.ndarray,
        tcp_orientation_wxyz: np.ndarray,
    ) -> FlexivIKSolution:
        """Solve one branch while preserving all 16 DOF of the combined body."""

        tcp_position_world = np.asarray(tcp_position_world, dtype=np.float64).reshape(3)
        tcp_orientation_wxyz = canonicalize_quat_wxyz(
            np.asarray(tcp_orientation_wxyz, dtype=np.float64).reshape(4)
        )
        flange_position, flange_orientation_xyzw = self._flange_target_from_tcp(
            tcp_position_world,
            tcp_orientation_wxyz,
        )
        old_qpos, old_qvel = self.model.movable_state()
        current_arm = self.arm_qpos()
        candidates: list[FlexivIKSolution] = []
        rests = (old_qpos.copy(), self.model.home_movable_qpos.copy())
        try:
            for rest in rests:
                self.model.reset_movable_state(rest, np.zeros_like(rest))
                result = self.model.p.calculateInverseKinematics(
                    self.model.body_id,
                    self.flange_link_id,
                    targetPosition=flange_position.tolist(),
                    targetOrientation=flange_orientation_xyzw.tolist(),
                    lowerLimits=self.model.ik_lower_limits.tolist(),
                    upperLimits=self.model.ik_upper_limits.tolist(),
                    jointRanges=self.model.ik_joint_ranges.tolist(),
                    restPoses=rest.tolist(),
                    jointDamping=[0.01] * len(self.model.movable_joint_ids),
                    solver=self.model.p.IK_DLS,
                    maxNumIterations=300,
                    residualThreshold=1e-6,
                    physicsClientId=self.model.client,
                )
                if len(result) != len(self.model.movable_joint_ids):
                    candidates.append(
                        FlexivIKSolution(
                            np.full(7, np.nan),
                            math.inf,
                            math.inf,
                            -math.inf,
                            False,
                            f"IK_DOF_MISMATCH:{len(result)}",
                        )
                    )
                    continue
                by_joint_id = dict(zip(self.model.movable_joint_ids, result, strict=True))
                qpos = np.asarray(
                    [by_joint_id[joint_id] for joint_id in self.arm_joint_ids], dtype=np.float64
                )
                if not np.isfinite(qpos).all():
                    candidates.append(
                        FlexivIKSolution(qpos, math.inf, math.inf, -math.inf, False, "IK_NONFINITE")
                    )
                    continue
                qpos = np.clip(qpos, self.lower_limits, self.upper_limits)
                self.model.reset_movable_state(old_qpos, np.zeros_like(old_qpos))
                for joint_id, value in zip(self.arm_joint_ids, qpos, strict=True):
                    self.model.p.resetJointState(
                        self.model.body_id,
                        joint_id,
                        targetValue=float(value),
                        targetVelocity=0.0,
                        physicsClientId=self.model.client,
                    )
                actual_position, actual_orientation = self.tcp_pose_xyzw()
                position_error = float(np.linalg.norm(actual_position - tcp_position_world))
                target_orientation_xyzw = quat_wxyz_to_xyzw(tcp_orientation_wxyz)
                orientation_error = _quat_angle_xyzw(actual_orientation, target_orientation_xyzw)
                joint_margin = float(np.min(np.minimum(qpos - self.lower_limits, self.upper_limits - qpos)))
                valid = (
                    position_error <= self.model.config.ik_position_tolerance_m
                    and orientation_error <= self.model.config.ik_orientation_tolerance_rad
                    and joint_margin >= -1e-8
                )
                candidates.append(
                    FlexivIKSolution(
                        qpos=qpos,
                        position_error_m=position_error,
                        orientation_error_rad=orientation_error,
                        joint_margin_rad=joint_margin,
                        valid=valid,
                        reason="" if valid else "FK_RESIDUAL",
                    )
                )
        finally:
            self.model.reset_movable_state(old_qpos, old_qvel)
        return max(
            candidates,
            key=lambda solution: (
                solution.valid,
                solution.joint_margin_rad >= 0.03,
                -float(np.linalg.norm(solution.qpos - current_arm))
                if np.isfinite(solution.qpos).all()
                else -math.inf,
                -(solution.position_error_m + solution.orientation_error_rad),
            ),
        )

    def set_targets(self, qpos: np.ndarray, gripper_width_normalized: float) -> None:
        self.model.set_arm_target(self.name, qpos)
        self.model.set_gripper_target(self.name, gripper_width_normalized)

    def state(self) -> RobotState:
        return RobotState(
            name=self.name,
            qpos=self.arm_qpos(),
            qvel=self.arm_qvel(),
            ee_pose_wxyz=self.tcp_pose_wxyz(),
            gripper_width_m=self.gripper_width_m(),
        )


class R1DualFlexivModel:
    """The complete R1 rack, two Rizon branches and two UMI3 grippers."""

    def __init__(self, p: Any, client: int, *, config: DualFlexivConfig | None = None) -> None:
        self.p = p
        self.client = int(client)
        self.config = config or DualFlexivConfig()
        self.asset_root = resolve_r1_dual_flexiv_asset_root(self.config.asset_root)
        self.manifest = load_model_manifest(self.asset_root)
        if self.config.verify_asset_sha256:
            self.model_sha256 = verify_model_asset(self.asset_root)
        else:
            self.model_sha256 = hashlib.sha256(
                (self.asset_root / MODEL_URDF_RELATIVE_PATH).read_bytes()
            ).hexdigest()
        self.urdf_path = self.asset_root / MODEL_URDF_RELATIVE_PATH
        base_quaternion = p.getQuaternionFromEuler(self.config.base_rpy)
        flags = (
            p.URDF_USE_INERTIA_FROM_FILE | p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES | p.URDF_MAINTAIN_LINK_ORDER
        )
        if self.config.enable_self_collision:
            flags |= p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT
        self.body_id = int(
            p.loadURDF(
                str(self.urdf_path),
                basePosition=self.config.base_position,
                baseOrientation=base_quaternion,
                useFixedBase=True,
                flags=flags,
                physicsClientId=self.client,
            )
        )
        self.joint_index: dict[str, int] = {}
        self.link_index: dict[str, int] = {"r1_rack": -1}
        self.link_name_by_index: dict[int, str] = {-1: "r1_rack"}
        self.joint_lower: dict[str, float] = {}
        self.joint_upper: dict[str, float] = {}
        self.joint_force: dict[str, float] = {}
        self.joint_velocity: dict[str, float] = {}
        self._joint_q_index: dict[int, int] = {}
        self._discover_model()
        self.movable_joint_ids = tuple(
            joint_id for joint_id, _ in sorted(self._joint_q_index.items(), key=lambda item: item[1])
        )
        self.movable_joint_names = tuple(self._joint_name(joint_id) for joint_id in self.movable_joint_ids)
        if len(self.movable_joint_ids) != 16:
            raise RuntimeError(
                f"R1 dual-Flexiv URDF exposed {len(self.movable_joint_ids)} movable DOF, expected 16"
            )
        self.gripper_opening_limit_rad = float(self.joint_upper[GRIPPER_JOINT_NAMES["left"]])
        if not math.isclose(self.gripper_opening_limit_rad, GRIPPER_OPENING_LIMIT_RAD, abs_tol=1e-10):
            raise RuntimeError(
                f"unexpected UMI3 opening limit {self.gripper_opening_limit_rad}; "
                f"expected {GRIPPER_OPENING_LIMIT_RAD}"
            )
        self.home_pose = {
            name: float(value) for name, value in self.manifest["pose_frames"][self.config.pose_frame].items()
        }
        self.home_movable_qpos = np.asarray(
            [self.home_pose[name] for name in self.movable_joint_names], dtype=np.float64
        )
        self.ik_lower_limits = np.asarray(
            [self.joint_lower[name] for name in self.movable_joint_names], dtype=np.float64
        )
        self.ik_upper_limits = np.asarray(
            [self.joint_upper[name] for name in self.movable_joint_names], dtype=np.float64
        )
        arm_names = set(ARM_JOINT_NAMES["left"] + ARM_JOINT_NAMES["right"])
        for index, name in enumerate(self.movable_joint_names):
            if name in arm_names:
                self.ik_lower_limits[index] += self.config.joint_limit_margin_rad
                self.ik_upper_limits[index] -= self.config.joint_limit_margin_rad
        self.ik_joint_ranges = self.ik_upper_limits - self.ik_lower_limits
        self.arms = {name: FlexivArmRuntime(self, name) for name in ARM_ORDER}
        self.target_qpos = {name: self.arms[name].home_qpos.copy() for name in ARM_ORDER}
        self.target_gripper_normalized = {
            name: float(
                np.clip(
                    self.home_pose[GRIPPER_JOINT_NAMES[name]] / self.gripper_opening_limit_rad,
                    0.0,
                    1.0,
                )
            )
            for name in ARM_ORDER
        }
        self._configure_dynamics()
        self._configure_visuals()
        self.reset()

    def _joint_name(self, joint_id: int) -> str:
        return self.p.getJointInfo(self.body_id, joint_id, physicsClientId=self.client)[1].decode("utf-8")

    def _discover_model(self) -> None:
        for joint_id in range(self.p.getNumJoints(self.body_id, physicsClientId=self.client)):
            info = self.p.getJointInfo(self.body_id, joint_id, physicsClientId=self.client)
            joint_name = info[1].decode("utf-8")
            link_name = info[12].decode("utf-8")
            self.joint_index[joint_name] = joint_id
            self.link_index[link_name] = joint_id
            self.link_name_by_index[joint_id] = link_name
            self.joint_lower[joint_name] = float(info[8])
            self.joint_upper[joint_name] = float(info[9])
            self.joint_force[joint_name] = float(info[10])
            self.joint_velocity[joint_name] = float(info[11])
            if int(info[3]) >= 0:
                self._joint_q_index[joint_id] = int(info[3])
        expected_joints = set(
            ARM_JOINT_NAMES["left"]
            + ARM_JOINT_NAMES["right"]
            + (GRIPPER_JOINT_NAMES["left"], GRIPPER_JOINT_NAMES["right"])
        )
        expected_links = set(FLANGE_LINK_NAMES.values())
        expected_links.update(GRIPPER_BASE_LINK_NAMES.values())
        expected_links.update(MOVING_FINGER_LINK_NAMES.values())
        missing_joints = expected_joints - self.joint_index.keys()
        missing_links = expected_links - self.link_index.keys()
        if missing_joints or missing_links:
            raise RuntimeError(
                "R1 dual-Flexiv URDF contract mismatch; "
                f"missing joints={sorted(missing_joints)}, links={sorted(missing_links)}"
            )

    def _configure_dynamics(self) -> None:
        for link_id in range(-1, self.p.getNumJoints(self.body_id, physicsClientId=self.client)):
            self.p.changeDynamics(
                self.body_id,
                link_id,
                linearDamping=0.0,
                angularDamping=0.0,
                physicsClientId=self.client,
            )
        for name in ARM_ORDER:
            if self.config.use_gripper_surrogate_inertias:
                self.p.changeDynamics(
                    self.body_id,
                    self.link_index[GRIPPER_BASE_LINK_NAMES[name]],
                    mass=self.config.gripper_base_mass_kg,
                    localInertiaDiagonal=self.config.gripper_base_inertia_kg_m2,
                    physicsClientId=self.client,
                )
                self.p.changeDynamics(
                    self.body_id,
                    self.link_index[MOVING_FINGER_LINK_NAMES[name]],
                    mass=self.config.gripper_moving_mass_kg,
                    localInertiaDiagonal=self.config.gripper_moving_inertia_kg_m2,
                    physicsClientId=self.client,
                )
            for link_name in (
                GRIPPER_BASE_LINK_NAMES[name],
                MOVING_FINGER_LINK_NAMES[name],
            ):
                self.p.changeDynamics(
                    self.body_id,
                    self.link_index[link_name],
                    lateralFriction=self.config.gripper_lateral_friction,
                    spinningFriction=0.02,
                    rollingFriction=0.001,
                    frictionAnchor=1,
                    restitution=0.0,
                    physicsClientId=self.client,
                )

    def _configure_visuals(self) -> None:
        self.arm_surface_texture_id: int | None = None
        self.arm_surface_texture_path: Path | None = None
        if not self.config.enable_arm_surface_texture:
            return
        texture_path = (
            Path(self.config.arm_surface_texture_path).expanduser()
            if self.config.arm_surface_texture_path is not None
            else Path(__file__).resolve().parents[2] / "assets" / "textures" / "flexiv_powder_coat_v1.png"
        )
        if not texture_path.is_file():
            raise FileNotFoundError(f"Flexiv arm surface texture not found: {texture_path}")
        texture_id = int(
            self.p.loadTexture(
                str(texture_path),
                physicsClientId=self.client,
            )
        )
        if texture_id < 0:
            raise RuntimeError(f"PyBullet could not load Flexiv arm surface texture: {texture_path}")
        for link_name, link_id in self.link_index.items():
            if link_name.startswith(("left_link", "right_link")):
                self.p.changeVisualShape(
                    self.body_id,
                    link_id,
                    textureUniqueId=texture_id,
                    specularColor=(0.22, 0.24, 0.26),
                    physicsClientId=self.client,
                )
        self.arm_surface_texture_id = texture_id
        self.arm_surface_texture_path = texture_path.resolve()

    def movable_state(self) -> tuple[np.ndarray, np.ndarray]:
        states = self.p.getJointStates(
            self.body_id,
            self.movable_joint_ids,
            physicsClientId=self.client,
        )
        return (
            np.asarray([state[0] for state in states], dtype=np.float64),
            np.asarray([state[1] for state in states], dtype=np.float64),
        )

    def reset_movable_state(self, qpos: np.ndarray, qvel: np.ndarray | None = None) -> None:
        positions = np.asarray(qpos, dtype=np.float64).reshape(len(self.movable_joint_ids))
        velocities = (
            np.zeros_like(positions)
            if qvel is None
            else np.asarray(qvel, dtype=np.float64).reshape(positions.shape)
        )
        for joint_id, position, velocity in zip(
            self.movable_joint_ids,
            positions,
            velocities,
            strict=True,
        ):
            self.p.resetJointState(
                self.body_id,
                joint_id,
                targetValue=float(position),
                targetVelocity=float(velocity),
                physicsClientId=self.client,
            )

    def reset(self) -> None:
        self.reset_movable_state(self.home_movable_qpos)
        for name in ARM_ORDER:
            self.target_qpos[name] = self.arms[name].home_qpos.copy()
            self.target_gripper_normalized[name] = float(
                np.clip(
                    self.home_pose[GRIPPER_JOINT_NAMES[name]] / self.gripper_opening_limit_rad,
                    0.0,
                    1.0,
                )
            )
        self.apply_motor_targets()

    def set_arm_target(self, name: str, qpos: np.ndarray) -> None:
        arm = self.arms[name]
        target = np.asarray(qpos, dtype=np.float64).reshape(7)
        if not np.isfinite(target).all():
            raise ValueError(f"{name} arm target must be finite")
        if np.any(target < arm.lower_limits) or np.any(target > arm.upper_limits):
            raise ValueError(f"{name} arm target violates joint limits")
        self.target_qpos[name] = target.copy()

    def set_gripper_target(self, name: str, normalized_width: float) -> None:
        normalized_width = float(normalized_width)
        if not math.isfinite(normalized_width) or not 0.0 <= normalized_width <= 1.0:
            raise ValueError(f"{name} gripper target must be finite and in [0, 1]")
        self.target_gripper_normalized[name] = normalized_width

    def set_joint_targets(
        self,
        *,
        right_qpos: np.ndarray,
        left_qpos: np.ndarray,
        right_gripper_normalized: float,
        left_gripper_normalized: float,
    ) -> None:
        staged_qpos = {"right": np.asarray(right_qpos), "left": np.asarray(left_qpos)}
        staged_grippers = {
            "right": float(right_gripper_normalized),
            "left": float(left_gripper_normalized),
        }
        for name in ARM_ORDER:
            arm = self.arms[name]
            qpos = np.asarray(staged_qpos[name], dtype=np.float64).reshape(7)
            if (
                not np.isfinite(qpos).all()
                or np.any(qpos < arm.lower_limits)
                or np.any(qpos > arm.upper_limits)
            ):
                raise ValueError(f"{name} arm target violates its finite joint-limit contract")
            gripper = staged_grippers[name]
            if not math.isfinite(gripper) or not 0.0 <= gripper <= 1.0:
                raise ValueError(f"{name} gripper target must be finite and in [0, 1]")
        for name in ARM_ORDER:
            self.target_qpos[name] = np.asarray(staged_qpos[name], dtype=np.float64).copy()
            self.target_gripper_normalized[name] = staged_grippers[name]

    def apply_motor_targets(self) -> None:
        arm_joint_ids: list[int] = []
        target_positions: list[float] = []
        forces: list[float] = []
        for name in ARM_ORDER:
            arm = self.arms[name]
            arm_joint_ids.extend(arm.arm_joint_ids)
            target_positions.extend(self.target_qpos[name])
            forces.extend(arm.max_forces * self.config.arm_force_scale)
        self.p.setJointMotorControlArray(
            self.body_id,
            arm_joint_ids,
            controlMode=self.p.POSITION_CONTROL,
            targetPositions=target_positions,
            targetVelocities=[0.0] * len(arm_joint_ids),
            forces=forces,
            positionGains=[self.config.arm_position_gain] * len(arm_joint_ids),
            velocityGains=[self.config.arm_velocity_gain] * len(arm_joint_ids),
            physicsClientId=self.client,
        )
        for name in ARM_ORDER:
            self.p.setJointMotorControl2(
                self.body_id,
                self.arms[name].gripper_joint_id,
                controlMode=self.p.POSITION_CONTROL,
                targetPosition=self.target_gripper_normalized[name] * self.gripper_opening_limit_rad,
                targetVelocity=0.0,
                force=self.config.gripper_force_n,
                positionGain=self.config.gripper_position_gain,
                velocityGain=self.config.gripper_velocity_gain,
                physicsClientId=self.client,
            )

    def link_pose_xyzw(self, link_name: str) -> tuple[np.ndarray, np.ndarray]:
        link_id = self.link_index[link_name]
        if link_id == -1:
            position, quaternion = self.p.getBasePositionAndOrientation(
                self.body_id,
                physicsClientId=self.client,
            )
            return np.asarray(position, dtype=np.float64), np.asarray(quaternion, dtype=np.float64)
        state = self.p.getLinkState(
            self.body_id,
            link_id,
            computeForwardKinematics=True,
            physicsClientId=self.client,
        )
        return np.asarray(state[4], dtype=np.float64), np.asarray(state[5], dtype=np.float64)


__all__ = [
    "ARM_JOINT_NAMES",
    "ARM_ORDER",
    "EXPECTED_SOURCE_URDF_SHA256",
    "EXPECTED_URDF_SHA256",
    "FLANGE_LINK_NAMES",
    "FlexivArmRuntime",
    "FlexivIKSolution",
    "GRIPPER_BASE_LINK_NAMES",
    "GRIPPER_JOINT_NAMES",
    "GRIPPER_OPENING_LIMIT_RAD",
    "MODEL_DIRECTORY_NAME",
    "MODEL_URDF_RELATIVE_PATH",
    "MOVING_FINGER_LINK_NAMES",
    "R1DualFlexivModel",
    "SOURCE_MANIFEST_SCHEMA",
    "VISUAL_LOD_MANIFEST_SCHEMA",
    "load_model_manifest",
    "resolve_r1_dual_flexiv_asset_root",
    "verify_model_asset",
]
