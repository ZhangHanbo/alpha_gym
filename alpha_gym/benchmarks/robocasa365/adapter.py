"""Native RoboCasa365 control through the common Alpha Gym environment API."""

from __future__ import annotations

import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache, partial
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import numpy as np

from alpha_gym.benchmarks.robocasa365 import (
    EXPLORATION_HORIZON,
    SPLITS,
    dataset_horizon,
    kitchen_pairs,
    scenario_seed,
)
from alpha_gym.benchmarks.robocasa365 import list_tasks as list_tasks
from alpha_gym.core.contracts import ActionSpec, EnvCapabilities, Frame, Observation, StepRejectedError

ROBOCASA_REVISION = "7bfc60c9d26c02506d4265cbe0e86b35e6e25d42"
ROBOSUITE_REVISION = "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"
MUJOCO_VERSION = "3.3.1"
_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
_PROPRIO = (
    "gripper_qpos",
    "base_position",
    "base_rotation",
    "end_effector_position_relative",
    "end_effector_rotation_relative",
)
_ARM_STEP_M = 0.015
_ARM_STEP_RAD = 0.10
_BASE_STEP_M = 0.012
_BASE_STEP_RAD = 0.020
_OPEN_WIDTH_M = 0.08
_TORSO_STEP_M = 0.025
_TORSO_RANGE_M = (0.0, 0.34)
_RANGE_SIZE = 64
_RANGE_PITCH = np.deg2rad(40.0)
_RANGE_OFFSET_M = 0.35
_RANGE_DIRECTIONS = {"front": 0.0, "left": np.pi / 2, "back": np.pi, "right": -np.pi / 2}
_ACTION = ActionSpec(
    "robocasa365.pandaomron.normalized12.v1",
    (12,),
    "float32",
    "base",
    (
        "arm_dx",
        "arm_dy",
        "arm_dz",
        "arm_rx",
        "arm_ry",
        "arm_rz",
        "gripper",
        "base_forward",
        "base_lateral",
        "base_yaw",
        "torso",
        "base_mode",
    ),
    ("normalized",) * 12,
    low=np.full(12, -1.0),
    high=np.ones(12),
)


def _registry():
    try:
        # Initialize RoboSuite before RoboCasa's fallback macro logger uses it.
        import_module("robosuite")
        return import_module("robocasa.utils.dataset_registry")
    except ImportError as error:
        raise RuntimeError(
            "RoboCasa365 requires the pinned RoboCasa simulator environment and assets"
        ) from error


def _tasks(registry):
    return registry.ATOMIC_TASK_DATASETS | registry.COMPOSITE_TASK_DATASETS


@contextmanager
def _kitchen_assets():
    """Explain the upstream object sampler failure without changing its selection."""
    try:
        yield
    except ValueError as error:
        if "probabilities contain nan" not in str(error).lower():
            raise
        raise RuntimeError(
            "RoboCasa365 sampling failed. Check the kitchen object assets, including the "
            "AIGen categories in docs/ROBOCASA.md."
        ) from error


_COLLECTION_RESET = ContextVar("robocasa_collection_order", default=False)


@contextmanager
def collection_reset_order():
    """Opt in only while building a custom training kitchen inside the collector."""
    token = _COLLECTION_RESET.set(True)
    try:
        yield
    finally:
        _COLLECTION_RESET.reset(token)


def _ordered_regions(original, *args, **kwargs):
    regions = original(*args, **kwargs)
    if len(regions) < 2:
        return regions

    # Preserve each candidate, including its native name and object identity.
    # The fixture samples by integer index after filtering by size.
    def key(item):
        name, region = item
        return tuple(region["offset"]), tuple(region["size"]), name

    return dict(sorted(regions.items(), key=key))


@contextmanager
def _training_counter_order(kitchen, counter_type):
    """Make explicit pretraining layouts repeatable in separate processes.

    The pinned Counter.get_reset_regions enumerates a set of XML elements.
    Their order varies with memory addresses, even with a fixed hash seed.
    Each hard reset (including a placement retry) constructs fresh counters.
    Scope the hook to this kitchen and leave upstream classes untouched.
    """
    setup = kitchen._setup_model
    override = "_setup_model" in vars(kitchen)

    def prepare(*args, **kwargs):
        result = setup(*args, **kwargs)
        for fixture in kitchen.fixtures.values():
            if isinstance(fixture, counter_type) and "get_reset_regions" not in vars(fixture):
                fixture.get_reset_regions = partial(_ordered_regions, fixture.get_reset_regions)
        return result

    kitchen._setup_model = prepare
    try:
        yield
    finally:
        if override:
            kitchen._setup_model = setup
        else:
            del kitchen._setup_model
        for fixture in getattr(kitchen, "fixtures", {}).values():
            hook = getattr(fixture, "get_reset_regions", None)
            if isinstance(hook, partial) and hook.func is _ordered_regions:
                del fixture.get_reset_regions


def _checkout(module, revision, requested):
    package = Path(module.__file__).resolve().parent
    root = package.parent
    if requested is not None and root != Path(requested).expanduser().resolve():
        raise ValueError(f"{module.__name__} was imported from {root}, outside the configured checkout")

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE, timeout=10
        ).strip()

    try:
        clean = not git("status", "--porcelain", "--untracked-files=no", "--", package.name)
        pinned = (
            git("rev-parse", "HEAD") == revision
            and Path(git("rev-parse", "--show-toplevel")).resolve() == root
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"{module.__name__} needs a source checkout at {revision}") from error
    if not clean or not pinned:
        raise ValueError(f"{module.__name__} needs clean tracked source at {revision} in {root}")
    return {"source_root": str(root), "commit": revision}


def _retire_renderer(previous, current):
    # A hard reset replaces MjSim. Its old renderer can survive in a reference
    # cycle. robosuite frees GL names on whichever context is current at GC,
    # which can destroy the *new* kitchen's framebuffer. Empty the old MjrContext
    # on its owner now. Its subsequent native free is idempotent.
    if previous is None or previous is current:
        return
    try:
        previous.gl_ctx.make_current()
        previous.con.free()
    finally:
        if current is not None:
            current.gl_ctx.make_current()


def _check_framebuffer(renderer):
    if renderer is None:
        return
    # A failed glReadPixels leaves the native wrapper's np.empty arrays
    # uninitialized. RGB has no range check that could catch this afterwards.
    get_error = import_module("mujoco").mjr_getError
    for _ in range(16):
        error = get_error()
        if not error:
            return
        if error == 0x0506:  # GL_INVALID_FRAMEBUFFER_OPERATION
            raise RuntimeError("RoboCasa365 framebuffer read failed")
    raise RuntimeError("RoboCasa365 persistent renderer error")


def _reset_sha256(sim):
    digest = sha256()
    for value in (sim.data.qpos, sim.data.qvel, sim.model.body_pos, sim.model.body_quat, sim.model.geom_size):
        array = np.asarray(value, dtype="<f8")
        if not array.size or not np.isfinite(array).all():
            raise ValueError("RoboCasa365 reset produced invalid native state")
        digest.update(np.asarray((array.ndim, *array.shape), dtype="<u8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _vector(value, *, name, size=3):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"RoboCasa365 {name} must be a finite vector of size {size}")
    return result


def _controller_action(controller, physical):
    low, high = np.asarray(controller.output_min), np.asarray(controller.output_max)
    action_low, action_high = np.asarray(controller.input_min), np.asarray(controller.input_max)
    if np.any(high <= low):
        raise ValueError("RoboCasa365 controller has invalid physical bounds")
    fraction = np.clip((physical - low) / (high - low), 0, 1)
    return action_low + fraction * (action_high - action_low)


def _rotate_planar(vector, yaw):
    sine, cosine = np.sin(yaw), np.cos(yaw)
    return np.array([cosine * vector[0] - sine * vector[1], sine * vector[0] + cosine * vector[1]])


@lru_cache(maxsize=1)
def _range_sensor_grid():
    focal = _RANGE_SIZE / (2 * np.tan(np.deg2rad(50.0)))
    middle = (_RANGE_SIZE - 1) / 2
    intrinsics = np.array([[focal, 0.0, middle], [0.0, focal, middle], [0.0, 0.0, 1.0]])
    rows, columns = np.indices((_RANGE_SIZE, _RANGE_SIZE), dtype=float)
    rays = np.stack(((columns - middle) / focal, (rows - middle) / focal, np.ones_like(rows)), axis=-1)
    rays = rays.reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return intrinsics, rays


class _RoboCasa365:
    action_spec = _ACTION
    camera_names = _CAMERAS
    default_camera = _CAMERAS[0]

    def __init__(
        self,
        native,
        *,
        codec,
        camera_utils,
        cameras,
        depth,
        horizon,
        split,
        identity,
        task=None,
        instance=None,
        frozen_seed=None,
        pair=None,
        exploration_only=False,
    ):
        self._task = task
        self._instance = instance
        self._frozen_seed = frozen_seed
        self._pair = pair
        self._exploration_only = exploration_only
        self._native = native
        self._codec = codec
        self._camera_utils = camera_utils
        self._cameras = cameras
        self._depth = depth
        self._horizon = horizon
        self._split = split
        self._identity = identity
        self._frames: dict[str, Frame] = {}
        self._raw: Observation = {}
        self._steps = 0
        self._gripper_command = 0.0
        self._navigation_cache = None
        self._robot_geom_mask = None

    @property
    def _sim(self):
        return self._native.unwrapped.env.sim

    @property
    def _renderer(self):
        return getattr(self._sim, "_render_context_offscreen", None)

    @property
    def _robot(self):
        return self._native.unwrapped.env.robots[0]

    @property
    def mobile_control_spec(self):
        return {
            "contract": "mobile_cartesian_delta/v1",
            "arms": {"right": {"open_width_m": _OPEN_WIDTH_M}},
            "arm_step_m": _ARM_STEP_M,
            "arm_step_rad": _ARM_STEP_RAD,
            "base_step_m": _BASE_STEP_M,
            "base_yaw_step_rad": _BASE_STEP_RAD,
            "torso": {"lower_m": _TORSO_RANGE_M[0], "upper_m": _TORSO_RANGE_M[1], "step_m": _TORSO_STEP_M},
        }

    @property
    def capabilities(self) -> EnvCapabilities:
        return EnvCapabilities(robot_state=True, mobile_control=True, navigation_frames=self._depth)

    def _state(self, name):
        return self._raw[f"state.{name}"]

    def _base_rotation(self):
        from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

        return Rotation.from_quat(self._state("base_rotation"))

    def _base_action(self, delta):
        from scipy.spatial.transform import Rotation

        controller = self._controller("base")
        model = self._sim.model
        robot_base = self._robot.robot_model.base
        actuator_ids = [
            model.actuator_name2id(robot_base.correct_naming(f"actuator_mobile_{axis}"))
            for axis in ("forward", "side", "yaw")
        ]
        velocities = delta * self._native.unwrapped.env.control_freq
        previous = Rotation.from_matrix(controller.init_ori).as_euler("xyz")[2]
        current = Rotation.from_matrix(controller.get_base_pose()[1]).as_euler("xyz")[2]
        turn = current - previous
        # RoboSuite rotates its planar command into the reset-pose actuator frame.
        velocities[:2] = _rotate_planar(velocities[:2], -turn)
        velocities[np.abs(velocities) < 1e-9] = 0
        deadband = model.dof_frictionloss[controller.qvel_index] / model.actuator_gainprm[actuator_ids, 0]
        velocities += np.sign(velocities) * deadband
        lower, upper = model.actuator_ctrlrange[actuator_ids].T
        action = 2 * (velocities - lower) / (upper - lower) - 1
        action[:2] = _rotate_planar(action[:2], turn)
        return np.clip(action, -1, 1)

    def robot_state(self, name):
        from scipy.spatial.transform import Rotation

        if name not in {"base", "right", "torso"}:
            raise ValueError(f"Unknown RoboCasa365 robot part {name!r}")
        if name == "torso":
            sim = self._sim
            joint = self._robot.robot_model.base.correct_naming("joint_torso_height")
            joint_id = sim.model.joint_name2id(joint)
            return {"height_m": float(sim.data.qpos[sim.model.jnt_qposadr[joint_id]]), "frame": "base"}
        if name == "base":
            yaw = float(self._base_rotation().as_euler("xyz")[2])
            name = self._robot.robot_model.base.correct_naming("wheeled_base")
            chassis = self._sim.data.get_body_xpos(name)
            return {"position": [*chassis[:2].tolist(), 0.0], "yaw_rad": yaw, "frame": "world"}
        # Dataset proprioception retains a legacy body quaternion. The controller follows the grip site.
        site = self._robot.eef_site_id["right"]
        position = self._sim.data.site_xpos[site]
        rotation = self._sim.data.site_xmat[site].reshape(3, 3)
        x, y, z, w = Rotation.from_matrix(rotation).as_quat().tolist()
        return {
            "ee_pose_wxyz": [*position.tolist(), w, x, y, z],
            "gripper_width_m": float(np.abs(self._state("gripper_qpos")).sum()),
            "frame": "world",
        }

    def encode_mobile_action(
        self,
        *,
        arm=None,
        translation_m=None,
        rotation_rad=None,
        base_delta=None,
        gripper_widths=None,
        torso_delta_m=None,
    ):
        moving_arm = translation_m is not None or rotation_rad is not None
        if arm not in {None, "right"} or (arm is None and moving_arm):
            raise ValueError("RoboCasa365 arm motion must name the right arm")
        action = np.zeros(12, dtype=np.float32)
        action[6] = self._gripper_command
        if gripper_widths is not None:
            if gripper_widths.keys() - {"right"}:
                raise ValueError("RoboCasa365 gripper targets must name the right arm")
            if "right" in gripper_widths:
                width = float(gripper_widths["right"])
                if not 0 <= width <= _OPEN_WIDTH_M:
                    raise ValueError("RoboCasa365 gripper width is outside [0, 0.08] metres")
                action[6] = float(width < _OPEN_WIDTH_M / 2)
        if arm is not None:
            movement = np.zeros(3) if translation_m is None else _vector(translation_m, name="translation")
            rotation = np.zeros(3) if rotation_rad is None else _vector(rotation_rad, name="rotation")
            if (
                np.linalg.norm(movement) > _ARM_STEP_M + 1e-9
                or np.linalg.norm(rotation) > _ARM_STEP_RAD + 1e-9
            ):
                raise ValueError("RoboCasa365 arm delta exceeds the per-tick limit")
            to_base = self._base_rotation().inv()
            physical = np.r_[to_base.apply(movement), to_base.apply(rotation)]
            action[:6] = _controller_action(self._controller("right"), physical)
        if base_delta is not None:
            delta = _vector(base_delta, name="base delta")
            if np.linalg.norm(delta[:2]) > _BASE_STEP_M + 1e-9 or abs(delta[2]) > _BASE_STEP_RAD + 1e-9:
                raise ValueError("RoboCasa365 base delta exceeds the per-tick limit")
            if np.any(delta):
                action[7:10] = self._base_action(delta)
                action[11] = 1
        if torso_delta_m is not None:
            delta = float(torso_delta_m)
            if not -_TORSO_STEP_M - 1e-9 <= delta <= _TORSO_STEP_M + 1e-9:
                raise ValueError("RoboCasa365 torso delta exceeds the per-tick limit")
            action[10] = _controller_action(self._controller("torso"), np.array([delta]))[0]
        return action

    def _controller(self, part):
        return self._robot.composite_controller.part_controllers[part]

    def navigation_frames(self):
        """Measure depth from four chassis-mounted virtual imagers without advancing physics."""
        if not self._depth:
            return {}
        if self._navigation_cache is None:
            base = self.robot_state("base")
            position = np.asarray(base["position"])
            yaw = base["yaw_rad"]
            self._navigation_cache = {
                f"navigation_{name}": self._navigation_frame(position, yaw + turn)
                for name, turn in _RANGE_DIRECTIONS.items()
            }
        return deepcopy(self._navigation_cache)

    def _navigation_frame(self, position, heading):
        mj_multiRay = import_module("mujoco").mj_multiRay

        forward = np.array([np.cos(heading), np.sin(heading), 0.0])
        origin = position + _RANGE_OFFSET_M * forward + [0.0, 0.0, 0.38]
        optical = np.cos(_RANGE_PITCH) * forward - [0.0, 0.0, np.sin(_RANGE_PITCH)]
        right = np.array([forward[1], -forward[0], 0.0])
        basis = np.column_stack((right, np.cross(optical, right), optical))
        extrinsics = np.eye(4)
        extrinsics[:3, :3], extrinsics[:3, 3] = basis, origin
        intrinsics, rays = _range_sensor_grid()
        distance = np.empty(len(rays), dtype=np.float64)
        hit = np.empty(len(rays), dtype=np.int32)
        sim = self._sim
        directions = np.einsum("nj,kj->nk", rays, basis)
        mj_multiRay(
            sim.model._model,
            sim.data._data,
            origin,
            directions.ravel(),
            None,
            1,
            -1,
            hit,
            distance,
            len(rays),
            3.0,
        )
        valid = (hit >= 0) & (distance > 0) & np.isfinite(distance)
        valid[valid] &= ~self._own_geometries()[hit[valid]]
        depth = np.where(valid, rays[:, 2] * distance, np.nan).reshape(_RANGE_SIZE, _RANGE_SIZE)
        return {
            "depth": depth,
            "depth_valid": valid.reshape(depth.shape),
            "intrinsics": intrinsics,
            "extrinsics": extrinsics,
            "frame": "world",
        }

    def _own_geometries(self):
        if self._robot_geom_mask is None:
            model = self._sim.model
            root = model.body_name2id(self._robot.robot_model.base.correct_naming("base"))
            owns_body = np.zeros(model.nbody, dtype=bool)
            owns_body[root] = True
            for body in range(root + 1, model.nbody):
                owns_body[body] = owns_body[model.body_parentid[body]]
            self._robot_geom_mask = owns_body[model.geom_bodyid]
        return self._robot_geom_mask

    def _observation(self):
        if self._cameras:
            _check_framebuffer(self._renderer)
        if not np.isfinite(self._raw["state.base_position"]).all():
            raise ValueError("RoboCasa365 returned a non-finite base position")
        return {
            "instruction": self._raw["annotation.human.task_description"],
            "proprioception": {name: np.array(self._raw[f"state.{name}"], copy=True) for name in _PROPRIO},
            "cameras": {name: self.render(name) for name in self._cameras},
        }

    def reset(self, *, seed=None):
        if self._frozen_seed is not None:
            if seed is not None and seed != self._frozen_seed:
                raise ValueError("Reset seed differs from the frozen RoboCasa365 scenario seed")
            seed = self._frozen_seed
        previous = self._renderer
        try:
            with _kitchen_assets():
                if self._identity.get("counter_region_order") == "offset_size/v1":
                    counter = import_module("robocasa.models.fixtures.counter").Counter
                    with _training_counter_order(self._native.unwrapped.env, counter):
                        self._raw, _ = self._native.reset(seed=seed)
                else:
                    self._raw, _ = self._native.reset(seed=seed)
        finally:
            _retire_renderer(previous, self._renderer)
        kitchen = self._native.unwrapped.env
        actual = (int(kitchen.layout_id), int(kitchen.style_id))
        if self._pair is not None and actual != self._pair:
            raise RuntimeError(f"Requested RoboCasa365 kitchen {self._pair} but reset returned {actual}")
        if self._task is not None and (
            actual not in kitchen_pairs(self._task, self._split) or kitchen.obj_instance_split != self._split
        ):
            raise RuntimeError(f"RoboCasa365 reset disagrees with {self._task} on {self._split}: {actual}")
        self._frames.clear()
        self._steps = 0
        self._gripper_command = 0.0
        self._navigation_cache = self._robot_geom_mask = None
        return self._observation(), {
            "success": False,
            "split": self._split,
            "layout_id": actual[0],
            "style_id": actual[1],
            "instance": self._instance,
            "exploration_only": self._exploration_only,
            "seed": seed,
            "control_step": 0,
            "horizon": self._horizon,
            "control_dt": 1.0 / self._native.unwrapped.env.control_freq,
            "reset_sha256": _reset_sha256(self._sim),
            "identity": self._identity,
        }

    def step(self, action):
        if np.any(np.abs(action) > 1):
            raise StepRejectedError("RoboCasa365 native action is outside [-1, 1]")
        self._raw, reward, terminated, truncated, info = self._native.step(self._codec(action))
        self._steps += 1
        self._gripper_command = float(action[6])
        self._navigation_cache = None
        self._frames.clear()
        success = bool(info["success"])
        terminated = bool(terminated or success)
        truncated = not terminated and (bool(truncated) or self._steps >= self._horizon)
        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            {
                "success": success,
                "exploration_only": self._exploration_only,
                "control_step": self._steps,
                "horizon": self._horizon,
                "sim_time": self._steps / self._native.unwrapped.env.control_freq,
            },
        )

    def render(self, camera):
        if camera not in self._frames:
            key = f"video.{camera}"
            rgb = np.array(self._raw[key], copy=True)
            frame: Frame = {"rgb": rgb}
            if self._depth:
                raw_depth = self._raw[f"{key}_depth"][..., 0]
                if not (raw_depth.min() >= 0 and raw_depth.max() <= 1):
                    raise ValueError("RoboCasa365 invalid depth buffer")
                depth = self._camera_utils.get_real_depth_map(self._sim, raw_depth)
                frame.update(
                    depth=depth,
                    depth_valid=np.isfinite(depth) & (depth > 0),
                    intrinsics=self._camera_utils.get_camera_intrinsic_matrix(
                        self._sim, camera, *rgb.shape[:2]
                    ),
                    extrinsics=self._camera_utils.get_camera_extrinsic_matrix(self._sim, camera),
                    frame="world",
                )
            self._frames[camera] = frame
        return dict(self._frames[camera])

    def close(self):
        self._frames.clear()
        self._navigation_cache = self._robot_geom_mask = None
        try:
            _retire_renderer(self._renderer, None)
        finally:
            self._native.close()


def runtime_identity(*, source_root=None, robosuite_root=None):
    """Check the simulator installation without creating a native episode."""
    try:
        gym = import_module("gymnasium")
        casa = import_module("robocasa")
        suite = import_module("robosuite")
        mujoco = import_module("mujoco")
        import_module("robocasa.wrappers.gym_wrapper")
    except ImportError as error:
        raise RuntimeError("RoboCasa365 requires the pinned RoboCasa and RoboSuite environment") from error
    if mujoco.__version__ != MUJOCO_VERSION:
        raise ValueError(f"RoboCasa365 requires MuJoCo {MUJOCO_VERSION}")
    return {
        "robocasa": _checkout(casa, ROBOCASA_REVISION, source_root),
        "robosuite": _checkout(suite, ROBOSUITE_REVISION, robosuite_root),
        "mujoco": mujoco.__version__,
        "gymnasium": gym.__version__,
    }


def _resolve(
    *,
    task,
    split,
    cameras=None,
    camera_depths=True,
    source_root=None,
    robosuite_root=None,
    instance=None,
    layout_id=None,
    style_id=None,
):
    if split not in SPLITS:
        raise ValueError("RoboCasa365 requires a pretrain or target kitchen split")
    if isinstance(cameras, str):
        raise TypeError("RoboCasa365 cameras must be a sequence of names")
    selected = _CAMERAS if cameras is None else tuple(cameras)
    if len(set(selected)) != len(selected) or set(selected) - set(_CAMERAS):
        raise ValueError(f"RoboCasa365 cameras must be distinct choices from {_CAMERAS}")
    if type(camera_depths) is not bool:
        raise TypeError("RoboCasa365 camera_depths must be Boolean")
    horizon = dataset_horizon(task)
    frozen_seed = scenario_seed(task, split, instance) if instance is not None else None
    kitchen_options = {"split": split}
    pair = None
    if layout_id is not None or style_id is not None:
        if instance is not None:
            raise ValueError("A frozen RoboCasa365 scenario cannot override its kitchen")
        if type(layout_id) is not int or type(style_id) is not int:
            raise ValueError("Provide both layout_id and style_id as integers")
        pair = (layout_id, style_id)
        if pair not in kitchen_pairs(task, split):
            raise ValueError(f"Unsupported RoboCasa365 kitchen {pair} for {task} on {split}")
        # Upstream create_env replaces layout_and_style_ids whenever split is non-null.
        kitchen_options = {"split": None, "obj_instance_split": split, "layout_and_style_ids": [pair]}

    identity = runtime_identity(source_root=source_root, robosuite_root=robosuite_root)
    if _COLLECTION_RESET.get() and split == "pretrain" and pair is not None and instance is None:
        identity = dict(identity, counter_region_order="offset_size/v1")
    import_module("gymnasium").spec(f"robocasa/{task}")
    datasets = _tasks(_registry())
    if (task in datasets) != (horizon is not None) or datasets.get(task, {}).get("horizon") != horizon:
        raise ValueError(f"RoboCasa365 native horizon does not match the pinned catalog for {task}")
    return kitchen_options, dict(
        task=task,
        instance=instance,
        frozen_seed=frozen_seed,
        pair=pair,
        exploration_only=horizon is None,
        cameras=selected,
        depth=camera_depths,
        horizon=horizon if horizon is not None else EXPLORATION_HORIZON,
        split=split,
        identity=identity,
    )


def preflight(**options):
    """Check installed revisions, registration and horizon without opening a kitchen."""
    _, settings = _resolve(**options)
    return {
        "identity": settings["identity"],
        "action_contract": _ACTION.contract,
        "horizon": settings["horizon"],
        "exploration_only": settings["exploration_only"],
    }


def make(**options):
    kitchen_options, settings = _resolve(**options)
    gym = import_module("gymnasium")
    codec = import_module("robocasa.utils.env_utils").convert_action
    camera_utils = import_module("robosuite.utils.camera_utils")
    with _kitchen_assets():
        # The pinned wrapper renders all three views even when a private
        # training controller requests no camera observations. Limit its
        # unobserved render targets without altering the public camera rigs.
        if not settings["cameras"] and not settings["depth"] and settings["split"] == "pretrain":
            kitchen_options.update(camera_widths=32, camera_heights=32)
        native = gym.make(f"robocasa/{settings['task']}", **kitchen_options, camera_depths=settings["depth"])
    # The pinned wrapper declares all state channels in [-1, 1]. Base position is
    # measured in world metres and can exceed this range. Correct the descriptor
    # on this instance only, preserving raw coordinates and Gymnasium checks.
    native.unwrapped.observation_space["state.base_position"] = gym.spaces.Box(
        low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
    )
    # Several composite instructions contain hyphenated or slash-separated words.
    description = "annotation.human.task_description"
    declared = native.unwrapped.observation_space[description]
    native.unwrapped.observation_space[description] = gym.spaces.Text(
        max_length=declared.max_length, charset=declared.characters + "-/"
    )
    return _RoboCasa365(native, codec=codec, camera_utils=camera_utils, **settings)
