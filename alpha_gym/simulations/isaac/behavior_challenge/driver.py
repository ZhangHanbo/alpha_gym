"""Run a single stock R1Pro case with the pinned upstream evaluator."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import subprocess
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from ..omnigibson_scene import plain
from . import (
    ACTION_COMPONENTS,
    ACTION_CONTRACT,
    ACTION_DIM,
    ACTION_FRAME,
    ACTION_UNITS,
    CAMERAS,
    REVISION,
    ROBOT,
    SCENE,
    TASKS,
    VERSION,
    WRAPPER,
    Case,
    native_action,
    validate_seed,
)
from .mobile import measure as measure_mobile
from .mobile import mobile_spec

_TASK_CATALOG = Path("docs/challenge/task_data.json")
_DATA_CATALOG = Path("2026-challenge-task-instances/metadata/B100_task_misc.csv")
_DATA_DIRS = ("behavior-1k-assets", "omnigibson-robot-assets")
_OPENGL_FROM_OPTICAL = np.diag([1, -1, -1])
_LOG = logging.getLogger(__name__)
_ACTION_SLICES = {
    "base": (0, 3),
    "trunk": (3, 7),
    "arm_left": (7, 14),
    "gripper_left": (14, 15),
    "arm_right": (15, 22),
    "gripper_right": (22, 23),
}


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _normalized_gripper_hold(robot: Any) -> dict[str, float]:
    """Map measured finger positions to the stock smooth controller input."""
    if getattr(robot, "_grasping_direction", None) not in {"lower", "upper"}:
        return {}
    positions = _array(robot.get_joint_positions())
    lower = _array(robot.joint_lower_limits)
    upper = _array(robot.joint_upper_limits)
    fingers = robot.gripper_control_idx
    polarity = 1.0 if robot._grasping_direction == "lower" else -1.0
    hold = {}
    for arm in ("left", "right"):
        indices = _array(fingers[arm])
        # The pinned smooth controller scales its normalized input between the
        # mean limits of the two finger joints and applies one target to both.
        low, high = float(lower[indices].mean()), float(upper[indices].mean())
        target = float(positions[indices].mean())
        if not all(math.isfinite(value) for value in (low, high, target)) or high <= low:
            return {}
        hold[arm] = polarity * float(np.clip(2.0 * (target - low) / (high - low) - 1.0, -1.0, 1.0))
    return hold


def _base_from_camera(pose: np.ndarray) -> np.ndarray:
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError("Invalid native BEHAVIOR camera pose")
    rotation = pose[3:]
    norm = np.linalg.norm(rotation)
    if norm <= 0:
        raise ValueError("Native BEHAVIOR camera pose has a zero quaternion")
    x, y, z, w = rotation / norm
    matrix = np.eye(4)
    matrix[:3, :3] = (
        np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        @ _OPENGL_FROM_OPTICAL
    )
    matrix[:3, 3] = pose[:3]
    return matrix


def _observation(raw: dict, sensor_names: dict, intrinsics: dict, instruction: str | None) -> dict:
    """Project only native onboard policy observations into public fields."""
    proprioception = _array(raw[f"{ROBOT}::proprio"]).reshape(-1)
    if proprioception.shape != (61,) or not np.all(np.isfinite(proprioception)):
        raise ValueError("Expected 61 finite values in the stock BEHAVIOR R1Pro proprioception")
    poses = _array(raw[f"{ROBOT}::cam_rel_poses"]).reshape(-1, 7)
    if len(poses) != len(CAMERAS) or set(sensor_names) != set(CAMERAS):
        raise ValueError("Expected the three stock BEHAVIOR R1Pro onboard camera roles")
    cameras = {}
    for (role, sensor), pose in zip(sensor_names.items(), poses, strict=True):
        rgb = _array(raw[f"{sensor}::rgb"])
        depth = _array(raw[f"{sensor}::depth_linear"])
        if rgb.ndim != 3 or rgb.shape[2] not in {3, 4} or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid native BEHAVIOR {role} RGB frame")
        if depth.shape == (*rgb.shape[:2], 1):
            depth = depth[..., 0]
        if depth.shape != rgb.shape[:2] or depth.dtype != np.float32:
            raise ValueError(f"Invalid native BEHAVIOR {role} depth frame")
        cameras[role] = {
            "rgb": rgb[..., :3].copy(),
            "depth": depth.copy(),
            "intrinsics": intrinsics[role].copy(),
            "extrinsics": _base_from_camera(pose),
            "frame": "base",
        }
    return {"instruction": instruction, "proprioception": proprioception.copy(), "cameras": cameras}


def _check_checkout(source_root: Path) -> None:
    git = ["git", "--no-optional-locks", "-C", str(source_root)]
    try:
        revision = subprocess.check_output(
            [*git, "rev-parse", "--verify", "HEAD"], text=True, stderr=subprocess.PIPE
        ).strip()
        changed = subprocess.check_output(
            [
                *git,
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                "OmniGibson/omnigibson",
                "bddl3/bddl",
                str(_TASK_CATALOG),
            ],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Expected an editable BEHAVIOR-1K checkout at {source_root}") from exc
    if revision != REVISION or changed:
        raise ValueError(f"Expected unchanged BEHAVIOR-1K evaluator sources at {VERSION} ({REVISION})")
    for package, directory in (("omnigibson", "OmniGibson"), ("bddl", "bddl3")):
        spec = find_spec(package)
        if (
            spec is None
            or spec.origin is None
            or not Path(spec.origin).resolve().is_relative_to(source_root / directory)
        ):
            raise ValueError(f"Install {package} from the pinned checkout in this Python environment")


def _missing_data(data_root: Path) -> list[Path]:
    missing = [data_root / directory for directory in _DATA_DIRS if not (data_root / directory).is_dir()]
    return missing + [
        data_root / filename
        for filename in (_DATA_CATALOG, _DATA_CATALOG.with_name("task.jsonl"), "omnigibson.key")
        if not (data_root / filename).is_file()
    ]


def inspect_preflight(*, source_root: Path, data_root: Path) -> dict:
    """Check the dedicated host and installed inputs without importing the simulator."""
    from ..preflight import inspect_environment

    source = source_root.expanduser().resolve()
    data = data_root.expanduser().resolve()
    report = inspect_environment()
    blockers = report["blockers"]
    if platform.machine().lower() not in {"amd64", "x86_64"}:
        blockers.append("BEHAVIOR-1K challenge requires an x86-64 simulator host")
    try:
        _check_checkout(source)
    except ValueError as exc:
        blockers.append(str(exc))
    blockers.extend(f"missing BEHAVIOR-1K data input: {path}" for path in _missing_data(data))
    for module in ("torch", "omegaconf"):
        if find_spec(module) is None:
            blockers.append(f"missing BEHAVIOR-1K evaluator dependency: {module}")
    return {
        **report,
        "behavior_version": VERSION,
        "behavior_revision": REVISION,
        "source_root": str(source),
        "data_root": str(data),
        "can_attempt_launch": not blockers,
    }


def open_episode(
    case: Case, *, source_root: str | Path, data_root: str | Path, mobile_control: bool = False
) -> OfficialEpisode:
    source = Path(source_root).expanduser().resolve()
    data = Path(data_root).expanduser().resolve()
    _check_checkout(source)
    task_catalog = source / _TASK_CATALOG
    data_catalog = data / _DATA_CATALOG
    missing_data = _missing_data(data)
    if missing_data:
        raise FileNotFoundError(f"BEHAVIOR-1K data inputs are missing: {', '.join(map(str, missing_data))}")
    task_rows = {row["id"]: row for row in json.loads(task_catalog.read_text(encoding="utf-8"))["tasks"]}
    task_row = task_rows[case.task]
    instruction = task_row.get("instruction") or task_row.get("name")
    os.environ["OMNIGIBSON_DATA_PATH"] = str(data)

    import omnigibson as og
    import torch
    from omegaconf import OmegaConf
    from omnigibson.eval import evaluator as official
    from omnigibson.eval.utils import eval_utils
    from omnigibson.macros import gm

    if Path(gm.DATA_PATH).resolve() != data:
        raise ValueError("Load BEHAVIOR-1K in a dedicated process with the requested data root")
    if og.sim is not None and og.sim.scenes:
        raise ValueError("BEHAVIOR-1K requires a dedicated simulator process")
    if set(eval_utils.TASK_NAMES_TO_INDICES) != set(TASKS):
        raise ValueError("Installed BEHAVIOR-1K metadata differs from the 2026 challenge task catalog")
    gm.HEADLESS = True
    gm.RENDER_VIEWER_CAMERA = False
    eval_utils.seed_everything(eval_utils.DEFAULT_EVAL_SEED)
    (native_instance,) = official.resolve_instance_ids(case.task, [case.instance], mode=case.split)
    cfg = OmegaConf.create(
        {
            "env_wrapper": {"_target_": WRAPPER},
            "policy_name": "local",
            "model": {"_target_": "omnigibson.eval.policies.LocalPolicy", "action_dim": None},
            "headless": True,
            "partial_scene_load": True,
            "max_steps": None,
            "write_video": False,
            "mode": case.split,
            "seed": eval_utils.DEFAULT_EVAL_SEED,
            "num_envs": 1,
            "task": {"name": case.task},
            "robot": None,
        }
    )
    try:
        return OfficialEpisode(
            case,
            native_instance=native_instance,
            evaluator=official.BatchedEvaluator(cfg),
            og=og,
            torch=torch,
            utils=eval_utils,
            instruction=instruction,
            catalog_hash=hashlib.sha256(data_catalog.read_bytes()).hexdigest(),
            mobile_control=mobile_control,
        )
    except Exception:
        _LOG.exception("The native BEHAVIOR-1K evaluator could not start")
        if og.app is not None:
            og.shutdown()
        raise


class OfficialEpisode:
    """Keep native evaluator state, observations, clocks, and metrics synchronized."""

    def __init__(
        self,
        case: Case,
        *,
        native_instance: int,
        evaluator: Any,
        og: Any,
        torch: Any,
        utils: Any,
        instruction: str | None,
        catalog_hash: str,
        mobile_control: bool = False,
    ) -> None:
        self.case = case
        self.native_instance = native_instance
        self.evaluator = evaluator
        self.og = og
        self.torch = torch
        self.utils = utils
        self.instruction = instruction
        self.catalog_hash = catalog_hash
        state = evaluator.instance_eval_states[0]
        robot = state.env_accessor.robot
        if robot.name != ROBOT or robot.model != "r1pro" or robot.action_dim != ACTION_DIM:
            raise ValueError("Loaded simulator does not use the stock BEHAVIOR R1Pro")
        for name, span in _ACTION_SLICES.items():
            if not np.array_equal(_array(robot.controller_action_idx[name]), np.arange(*span)):
                raise ValueError("Loaded BEHAVIOR evaluator has a different R1Pro action layout")
        self.camera_names = dict(evaluator.robot_camera_names)
        self.intrinsics = utils.CAMERA_INTRINSICS["R1Pro"]
        self.configured_timeout_steps = int(evaluator.human_stats["length"] * utils.EVAL_TIMEOUT_MULTIPLIER)
        # The pinned Timeout condition reads the counter before the environment increments it.
        self.horizon = self.configured_timeout_steps + 1
        self.physics_dt = float(og.sim.get_physics_dt())
        self.control_dt = float(og.sim.get_sim_step_dt())
        if not all(math.isfinite(dt) and dt > 0 for dt in (self.physics_dt, self.control_dt)):
            raise RuntimeError("Invalid BEHAVIOR-1K native clock configuration")
        self.substeps = round(self.control_dt / self.physics_dt)
        if (
            self.configured_timeout_steps <= 0
            or self.substeps < 1
            or not math.isclose(self.substeps * self.physics_dt, self.control_dt, abs_tol=1e-7)
        ):
            raise RuntimeError("Invalid BEHAVIOR-1K native timeout or substep configuration")
        self.mobile_control_spec = mobile_spec(robot, self.control_dt) if mobile_control else None
        self._origin = self._native_clock()
        self._steps = 0
        self._ready = False
        self._closed = False

    def describe(self) -> dict:
        mobile = self.mobile_control_spec is not None
        return {
            "backend": "isaacsim",
            "scene": SCENE,
            **self.case.identity(),
            "native_instance": self.native_instance,
            "version": VERSION,
            "revision": REVISION,
            "task_catalog_sha256": self.catalog_hash,
            "wrapper": WRAPPER,
            "robot_names": (ROBOT,),
            "entity_names": (),
            "action": {
                "contract": ACTION_CONTRACT,
                "frame": ACTION_FRAME,
                "dim": ACTION_DIM,
                "dtype": "float32",
                "components": ACTION_COMPONENTS,
                "units": ACTION_UNITS,
            },
            "horizon": self.horizon,
            "configured_timeout_steps": self.configured_timeout_steps,
            "physics_dt": self.physics_dt,
            "control_dt": self.control_dt,
            "substeps_per_control": self.substeps,
            "observation_cameras": CAMERAS,
            "cameras": {},
            "capabilities": {
                "snapshot": False,
                "robot_state": "measured" if mobile else "unsupported",
                "contacts": "native_grasp_state" if mobile else "unsupported",
            },
            **({"mobile_control": self.mobile_control_spec} if mobile else {}),
        }

    def _native_clock(self) -> tuple[int, float]:
        return int(self.og.sim.current_time_step_index), float(self.og.sim.current_time)

    def clock(self) -> tuple[int, int, float]:
        step, time = self._native_clock()
        return self._steps, step - self._origin[0], time - self._origin[1]

    def _observe(self) -> dict:
        state = self.evaluator.instance_eval_states[0]
        observation = _observation(state.obs, self.camera_names, self.intrinsics, self.instruction)
        if self.mobile_control_spec is not None:
            sample = measure_mobile(state.env_accessor.robot)
            for frame in observation["cameras"].values():
                frame["extrinsics"] = sample["world_from_base"] @ frame["extrinsics"]
                frame["frame"] = "world"
            observation["r1pro_control_sample"] = sample
        return observation

    def reset(self, seed: int | None = None) -> tuple[dict, dict]:
        if self._closed:
            raise RuntimeError("BEHAVIOR-1K episode is closed")
        validate_seed(seed)
        self._ready = False
        self.utils.seed_everything(self.utils.DEFAULT_EVAL_SEED)
        self.evaluator.load_batch({0: self.native_instance})
        self._origin = self._native_clock()
        self._steps = 0
        observation = self._observe()
        robot = self.evaluator.instance_eval_states[0].env_accessor.robot
        gripper_hold = _normalized_gripper_hold(robot)
        self._ready = True
        return observation, {
            "success": None,
            "control_step": 0,
            "physics_step": 0,
            "sim_time": 0.0,
            "reward_available": False,
            **self.case.identity(),
            "native_instance": self.native_instance,
            "horizon": self.horizon,
            "configured_timeout_steps": self.configured_timeout_steps,
            **({"gripper_hold": gripper_hold} if gripper_hold else {}),
        }

    def step(self, values: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        if not self._ready:
            raise RuntimeError("Reset the BEHAVIOR-1K episode before stepping")
        action = native_action(values)
        _, before_step, before_time = self.clock()
        self._ready = False
        action_tensor = self.torch.as_tensor(action[None], dtype=self.torch.float32)
        # The pinned evaluator hook also refreshes policy observations and accumulates official metrics.
        terminated, truncated, _ = self.evaluator._apply_actions(action_tensor, [0])
        self._steps += 1
        control_step, physics_step, sim_time = self.clock()
        if physics_step - before_step != self.substeps or not math.isclose(
            sim_time - before_time, self.control_dt, abs_tol=1e-6
        ):
            raise RuntimeError("BEHAVIOR-1K Step did not advance exactly one native control tick")
        observation = self._observe()
        state = self.evaluator.instance_eval_states[0]
        info: dict[str, Any] = {
            "success": bool(state.env_accessor.success),
            "control_step": control_step,
            "physics_step": physics_step,
            "sim_time": sim_time,
            "reward_available": False,
        }
        terminal, timeout = bool(terminated[0]), bool(truncated[0])
        if terminal or timeout:
            metrics: dict[str, Any] = {}
            for metric in state.metrics:
                metrics.update(plain(metric.aggregate()))
            info["native_metrics"] = metrics
        self._ready = not (terminal or timeout)
        # The challenge evaluator's policy loop does not publish a per-step reward.
        return observation, 0.0, terminal, timeout, info

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ready = False
            try:
                self.evaluator.env.close()
            finally:
                self.og.shutdown()
