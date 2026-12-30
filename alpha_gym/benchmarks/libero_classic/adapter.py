"""Classic LIBERO Panda episodes in a dedicated, pinned native interpreter."""

from __future__ import annotations

import os
import sys
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np

from alpha_gym.benchmarks.libero_assets import check_checkout, check_files
from alpha_gym.benchmarks.libero_reset import bounded_reset as _native_reset
from alpha_gym.benchmarks.libero_reset import prepare_seeded_reset
from alpha_gym.core.contracts import ActionSpec, EnvCapabilities, StepRejectedError

REVISION = "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c"
CAMERAS = ("agentview", "robot0_eye_in_hand")
HORIZONS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
SETTLE = 10
SCALE = (0.05,) * 3 + (0.5,) * 3
ACTION = ActionSpec(
    contract="libero.normalized_delta7/v1",
    shape=(7,),
    dtype="float64",
    frame="world",
    components=("dx", "dy", "dz", "rx", "ry", "rz", "gripper"),
    units=("normalized",) * 7,
    low=-np.ones(7),
    high=np.ones(7),
)


def _runtime(source_root=None, config_root=None):
    root = source_root or os.getenv("ALPHA_GYM_LIBERO_CLASSIC_ROOT") or os.getenv("RIGO_SIM_LIBERO_ROOT")
    if not root:
        raise ValueError("Run tools/libero_classic/install.sh and use the printed Python launcher.")
    source = Path(root).expanduser().resolve()
    config = (
        Path(
            config_root
            or os.getenv("ALPHA_GYM_LIBERO_CLASSIC_CONFIG_ROOT")
            or os.getenv("RIGO_SIM_LIBERO_CONFIG_ROOT")
            or source.parent / "rigo-libero-config"
        )
        .expanduser()
        .resolve()
    )
    check_checkout(source, "libero", REVISION)
    if not (config / "config.yaml").is_file():
        raise ValueError(f"Missing Classic LIBERO configuration in {config}")
    # Import in the isolated simulator process. The native module would otherwise
    # prompt for a configuration and might use an unrelated LIBERO-Pro runtime.
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    if sys.platform == "darwin":
        # MuJoCo 2.3.7 looks for CGL at the wrong path. RoboSuite creates its own GLFW context.
        previous = os.environ.get("MUJOCO_GL")
        os.environ["MUJOCO_GL"] = "disable"
        try:
            import_module("mujoco")
        finally:
            if previous is None:
                del os.environ["MUJOCO_GL"]
            else:
                os.environ["MUJOCO_GL"] = previous
    from libero import libero
    from libero.libero import benchmark
    from robosuite import macros

    package = source / "libero" / "libero"
    if Path(libero.__file__).resolve() != package / "__init__.py":
        raise ValueError("Classic LIBERO was imported from outside the pinned checkout")
    for key, folder in (("assets", "assets"), ("bddl_files", "bddl_files"), ("init_states", "init_files")):
        actual = Path(libero.get_libero_path(key)).resolve()
        if actual != package / folder or not actual.is_dir():
            raise ValueError(f"Classic LIBERO {key} must come from the pinned checkout")
    versions = {name: version(name) for name in ("robosuite", "mujoco", "torch", "scipy", "numpy")}
    if versions["robosuite"] != "1.4.1" or versions["mujoco"] != "2.3.7":
        raise ValueError("Classic LIBERO requires RoboSuite 1.4.1 and MuJoCo 2.3.7")
    macros.IMAGE_CONVENTION = "opencv"
    return benchmark.get_benchmark_dict(), package, versions


def task_descriptions(*, suite=None, source_root=None, config_root=None):
    if suite is not None and suite not in HORIZONS:
        raise ValueError(f"Unknown Classic LIBERO suite {suite!r}")
    catalog, _, _ = _runtime(source_root, config_root)
    descriptions = {}
    for name in HORIZONS if suite is None else (suite,):
        entry = catalog[name]()
        descriptions.update({f"{name}/{i}": entry.get_task(i).language for i in range(entry.n_tasks)})
    return descriptions


def list_tasks(**options):
    return list(task_descriptions(**options))


def _init_table(entry, task_id):
    import torch

    with torch.serialization.safe_globals(
        [
            np.ndarray,
            np.dtype,
            getattr(np.core.multiarray, "_reconstruct"),
            type(np.dtype(np.float32)),
            type(np.dtype(np.float64)),
        ]
    ):
        return entry.get_task_init_states(task_id)


def _resolve(*, task, instance=None, image_size=128, source_root=None, config_root=None, init_mode="saved"):
    suite, _, index = task.partition("/")
    if suite not in HORIZONS or not index.isascii() or not index.isdecimal() or str(int(index)) != index:
        raise ValueError("Classic LIBERO requires a suite/index task such as libero_spatial/0")
    if init_mode not in ("seeded", "saved"):
        raise ValueError("Choose saved or seeded initialization")
    if init_mode == "seeded" and instance is not None:
        raise ValueError("A seeded reset cannot select a saved instance")
    if init_mode == "saved" and (type(instance) is not int or instance < 0):
        raise ValueError("Classic LIBERO requires an explicit nonnegative saved instance")
    if type(image_size) is not int or not 64 <= image_size <= 512:
        raise ValueError("Classic LIBERO image_size must be an integer in [64, 512]")
    catalog, package, versions = _runtime(source_root, config_root)
    entry, task_id = catalog[suite](), int(index)
    if task_id >= entry.n_tasks:
        raise ValueError(f"Unknown task {task}")
    definition = entry.get_task(task_id)
    bddl = package / "bddl_files" / definition.problem_folder / definition.bddl_file
    archive = package / "init_files" / definition.problem_folder / definition.init_states_file
    row = check_files("libero_classic", task, bddl, archive if instance is not None else None)
    if row["label"] != definition.language or row["revision"] != REVISION:
        raise ValueError(f"Classic LIBERO definition differs from the published task {task}")
    state = None
    if instance is not None:
        states = _init_table(entry, task_id)
        if instance >= len(states):
            raise ValueError(f"{task} has no saved instance {instance}")
        state = np.array(states[instance], dtype="<f8", copy=True)
        if state.ndim != 1 or not np.isfinite(state).all():
            raise ValueError(f"Invalid initial state for {task} instance {instance}")
    identity = {
        "commit": REVISION,
        **versions,
        "image_size": image_size,
        "camera_convention": "opencv",
        "suite": suite,
        "task_id": task_id,
        "initial_state_index": instance,
        "bddl_sha256": row["bddl_sha256"],
        "initial_state_sha256": sha256(state.tobytes()).hexdigest() if state is not None else None,
        "controller": "OSC_POSE",
        "settle_steps": SETTLE,
        "action_contract": ACTION.contract,
    }
    return identity, bddl, state, str(definition.language)


def preflight(**options):
    identity, *_ = _resolve(**options)
    return {"identity": identity, "action_contract": ACTION.contract, "horizon": HORIZONS[identity["suite"]]}


def _check_controller(native):
    (robot,) = native.robots
    controller = robot.controller
    if (
        controller.name != "OSC_POSE"
        or controller.use_delta is not True
        or controller.impedance_mode != "fixed"
        or controller.control_dim != 6
        or robot.action_dim != 7
        or robot.control_freq != 20
        or not np.array_equal(controller.input_max, np.ones(6))
        or not np.array_equal(controller.input_min, -np.ones(6))
        or not np.array_equal(controller.output_max, SCALE)
        or not np.array_equal(controller.output_min, -np.array(SCALE))
    ):
        raise ValueError("Classic LIBERO requires the calibrated Panda 20 Hz OSC_POSE delta controller")


class ClassicLibero:
    action_spec = ACTION
    camera_names = CAMERAS
    default_camera = CAMERAS[0]
    capabilities = EnvCapabilities(robot_state=True)

    def __init__(self, identity, bddl, state, instruction):
        self.identity, self.bddl, self.state = identity, bddl, state
        self.instruction = instruction
        self.horizon = HORIZONS[identity["suite"]]
        self.native = None

    def reset(self, *, seed=None):
        from libero.libero.envs import OffScreenRenderEnv

        seed = 0 if seed is None else seed
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Classic LIBERO requires a seed in [0, 2**32)")
        self.close()
        size = self.identity["image_size"]
        self.native = OffScreenRenderEnv(
            bddl_file_name=str(self.bddl),
            camera_names=list(CAMERAS),
            camera_depths=True,
            camera_heights=size,
            camera_widths=size,
            hard_reset=False,
            horizon=self.horizon + SETTLE,
        )
        try:
            self.native.seed(seed)
            if self.state is None:
                prepare_seeded_reset(self.native)
            _native_reset(self.native)
            if self.state is not None:
                self.native.set_init_state(self.state.copy())
            else:
                # Audit against native archives before the ten settling ticks.
                self.sampled_initial_qpos = self.native.sim.data.qpos.copy()
            _check_controller(self.native)
            for _ in range(SETTLE):
                self.raw, _, done, _ = self.native.step(np.r_[np.zeros(6), -1.0])
                if done or self.native.check_success():
                    raise RuntimeError("Classic LIBERO terminated during settling")
            self.tick = 0
            info = {
                "seed": seed,
                "init_mode": "saved" if self.state is not None else "seeded",
                "instance": self.identity["initial_state_index"],
                "identity": {"libero": dict(self.identity)},
                "libero_revision": REVISION,
                "horizon": self.horizon,
                "control_dt": 0.05,
                "control_step": 0,
                "sim_time": 0.0,
                "workspace_origin": np.array(self.native.env.workspace_offset, dtype=float),
                "controller_scale": SCALE,
                "success": False,
            }
            return self._observation(), info
        except BaseException:
            self.close()
            raise

    def step(self, action):
        if self.native is None:
            raise RuntimeError("Reset Classic LIBERO before using the simulator")
        if np.any(np.abs(action) > 1):
            raise StepRejectedError("Classic LIBERO normalized action outside [-1, 1]")
        self.raw, reward, done, _ = self.native.step(action)
        self.tick += 1
        success = bool(self.native.check_success())
        truncated = self.tick >= self.horizon and not success
        info = {
            "success": success,
            "control_step": self.tick,
            "sim_time": self.tick / 20,
            "executed_action": action.copy(),
        }
        return self._observation(), reward, success or (bool(done) and not truncated), truncated, info

    def render(self, camera):
        from robosuite.utils.camera_utils import (
            get_camera_extrinsic_matrix,
            get_camera_intrinsic_matrix,
            get_real_depth_map,
        )

        if self.native is None:
            raise RuntimeError("Reset Classic LIBERO before using the simulator")
        rgb = np.ascontiguousarray(self.raw[f"{camera}_image"])
        depth = np.asarray(self.raw[f"{camera}_depth"])[..., 0]
        sim = self.native.sim
        return {
            "rgb": rgb,
            "depth": get_real_depth_map(sim, depth),
            "intrinsics": get_camera_intrinsic_matrix(sim, camera, *rgb.shape[:2]),
            "extrinsics": get_camera_extrinsic_matrix(sim, camera),
            "frame": "world",
        }

    def _observation(self):
        proprio = {
            name: self.raw[name].copy()
            for name in (
                "robot0_eef_pos",
                "robot0_eef_quat",
                "robot0_gripper_qpos",
                "robot0_joint_pos",
            )
        }
        return {
            "instruction": self.instruction,
            "proprioception": proprio,
            "cameras": {camera: self.render(camera) for camera in CAMERAS},
        }

    def robot_state(self, name):
        if name != "arm":
            raise ValueError("Classic LIBERO exposes a single Panda arm named 'arm'")
        if self.native is None:
            raise RuntimeError("Reset Classic LIBERO before using the simulator")
        robot = self.native.robots[0]
        sim = self.native.sim
        gripper = robot.gripper
        pads = [
            set(map(sim.model.geom_name2id, gripper.important_geoms[f"{side}_fingerpad"]))
            for side in ("left", "right")
        ]
        touched: list[set[int]] = [set(), set()]
        gripper_geoms = set(map(sim.model.geom_name2id, gripper.contact_geoms))
        for contact in sim.data.contact[: sim.data.ncon]:
            for pad_ids, bodies in zip(pads, touched, strict=True):
                for pad, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                    if pad in pad_ids and other not in gripper_geoms:
                        bodies.add(sim.model.geom_bodyid[other])
        xyzw = self.raw["robot0_eef_quat"]
        left, right = self.raw["robot0_gripper_qpos"]
        width = float(np.clip(left - right, 0.0, 0.08))
        return {
            "ee_pose_wxyz": np.r_[self.raw["robot0_eef_pos"], xyzw[3], xyzw[:3]].tolist(),
            "gripper_width_m": width,
            "gripper_open": width >= 0.07,
            "frame": "world",
            "bilateral_contact": bool(touched[0] & touched[1]),
        }

    def close(self):
        native, self.native = self.native, None
        if native is not None:
            native.close()


def make(*, task, instance=None, **options):
    return ClassicLibero(*_resolve(task=task, instance=instance, **options))
