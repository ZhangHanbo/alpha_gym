"""Direct adapter for the four published LIBERO-Pro perturbation families."""

from __future__ import annotations

import os
import pickle
from collections.abc import Iterator, Sequence
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

from alpha_gym.benchmarks import libero_reset
from alpha_gym.benchmarks.libero_assets import check_checkout, check_files
from alpha_gym.core.contracts import ActionSpec, EnvCapabilities, Frame, Info, Observation, Transition

REVISION = "47aaa8038930bcdc84ab9ea2867e2ffc8039ab4a"
ROBOSUITE_REVISION = "a498b087d4bc5a3981e3d27030d09bc537a537f3"
PERTURBATIONS = {"swap": "position", "task": "task", "object": "object", "lan": "language"}
_FAMILY_HORIZONS = {"goal": 300, "object": 280, "spatial": 220, "10": 520}
_HORIZONS = {
    f"libero_{family}_{variant}": horizon
    for family, horizon in _FAMILY_HORIZONS.items()
    for variant in PERTURBATIONS
}
_CAMERAS = ("agentview", "robot0_eye_in_hand")
_SETTLE_STEPS = 5
_SETUP = "Run tools/libero_pro/install.sh and use its printed Python launcher."
_ACTION_SPEC = ActionSpec(
    contract="libero_pro.osc_pose_delta.v1",
    shape=(7,),
    dtype="float64",
    frame="world",
    components=("dx", "dy", "dz", "rx", "ry", "rz", "gripper"),
    units=("normalized",) * 7,
    low=np.full(7, -1.0),
    high=np.ones(7),
)


def _catalog() -> dict[str, Any]:
    config = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser() / "config.yaml"
    if not config.is_file():
        # The upstream package prompts on import if its configuration is missing.
        raise RuntimeError(f"LIBERO-Pro configuration is missing at {config}. {_SETUP}")
    try:
        from libero import get_libero_path
        from libero.benchmark import get_benchmark_dict
    except ImportError as exc:
        raise RuntimeError(f"LIBERO-Pro dependencies are unavailable. {_SETUP}") from exc
    for module, depth, revision in (("libero", 2, REVISION), ("robosuite", 1, ROBOSUITE_REVISION)):
        spec = find_spec(module)
        if spec is None or not spec.origin:
            raise RuntimeError(f"LIBERO-Pro requires pinned {module}. {_SETUP}")
        source = Path(spec.origin).resolve().parents[depth]
        check_checkout(source, module, revision)
        if module == "libero":
            package = source / "libero" / "libero"
            for key, folder in (
                ("assets", "assets"),
                ("bddl_files", "bddl_files"),
                ("init_states", "init_files"),
            ):
                if (
                    Path(get_libero_path(key)).resolve() != package / folder
                    or not (package / folder).is_dir()
                ):
                    raise ValueError(f"LIBERO-Pro {key} must come from the pinned checkout")
    if version("mujoco") != "3.3.0":
        raise ValueError("LIBERO-Pro requires MuJoCo 3.3.0")
    catalog = get_benchmark_dict()
    if missing := sorted(_HORIZONS.keys() - catalog.keys()):
        raise RuntimeError(f"Installed LIBERO lacks the required Pro suites {missing}. {_SETUP}")
    return catalog


def _catalog_suites(suite: str | None) -> Iterator[tuple[str, Any]]:
    if suite is not None and suite not in _HORIZONS:
        raise ValueError(f"Unknown LIBERO-Pro suite {suite!r}. Available suites: {tuple(_HORIZONS)}")
    catalog = _catalog()
    names = _HORIZONS if suite is None else (suite,)
    return ((name, catalog[name]()) for name in names)


def list_tasks(*, suite: str | None = None) -> list[str]:
    """List native suite/index pairs without constructing a simulator or loading saved states."""
    return [f"{name}/{index}" for name, entry in _catalog_suites(suite) for index in range(entry.n_tasks)]


def _task_descriptions() -> dict[str, str]:
    # Native task.language is inferred from the original file name. Perturbed
    # tasks can have a different goal, described by the BDDL instruction.
    from alpha_gym.catalog import rows

    labels = {row["id"]: row["label"] for row in rows("libero_pro")}
    return {task: labels[task] for task in list_tasks()}


class _InitStateUnpickler(pickle.Unpickler):
    # The shipped states are protocol-4 NumPy arrays in Torch zip containers.
    # Torch's weights-only loader cannot read these archives.
    def find_class(self, module: str, name: str) -> Any:
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): getattr(np.core.multiarray, "_reconstruct"),
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected LIBERO-Pro saved-state type {module}.{name}")
        return allowed[module, name]


def _load_init_table(path: Path) -> np.ndarray:
    with ZipFile(path) as archive:
        payloads = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(payloads) != 1:
            raise ValueError(f"Invalid LIBERO-Pro initial-state archive: {path}")
        with archive.open(payloads[0]) as payload:
            states = _InitStateUnpickler(payload).load()
    if (
        not isinstance(states, np.ndarray)
        or states.ndim != 2
        or states.dtype != np.dtype("float64")
        or not np.isfinite(states).all()
    ):
        raise ValueError(f"Invalid LIBERO-Pro initial-state table: {path}")
    return states


def _state_path(suite: Any, index: int) -> Path:
    from libero import get_libero_path

    task = suite.get_task(index)
    return Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file


def _saved_state(path: Path, instance: int) -> np.ndarray:
    states = _load_init_table(path)
    if not 0 <= instance < len(states):
        raise ValueError(
            f"LIBERO-Pro instance {instance} is outside the saved-state range [0, {len(states)})"
        )
    return np.asarray(states[instance], dtype=np.float64).copy()


def _make_native(bddl_path: Path, horizon: int) -> Any:
    from libero.envs.env_wrapper import ControlEnv

    native = ControlEnv(
        bddl_file_name=str(bddl_path),
        robots=["Panda"],
        controller="OSC_POSE",
        control_freq=20,
        horizon=horizon + _SETTLE_STEPS,
        hard_reset=False,
        use_camera_obs=False,
        has_offscreen_renderer=False,
    )
    return native


def _native_reset(env: Any) -> dict[str, Any]:
    from robosuite.utils.errors import RandomizationError

    # ControlEnv.reset retries indefinitely and suppresses unrelated errors in a finally block.
    for _ in range(9):
        try:
            return env.env.reset()
        except RandomizationError:
            continue
    return env.env.reset()


def _offscreen_context(env: Any) -> Any:
    from robosuite.utils.binding_utils import MjRenderContextOffscreen

    sim = env.sim
    if sim._render_context_offscreen is None:
        context = MjRenderContextOffscreen(sim, device_id=env.env.render_gpu_device_id)
        context.vopt.geomgroup[0] = int(env.env.render_collision_mesh)
        context.vopt.geomgroup[1] = int(env.env.render_visual_mesh)
    return sim._render_context_offscreen


def _render_frame(env: Any, camera: str, width: int, height: int, with_depth: bool) -> Frame:
    sim = env.sim
    _offscreen_context(env)
    image = sim.render(camera_name=camera, width=width, height=height, depth=with_depth)
    rgb, depth = image if with_depth else (image, None)
    camera_id = sim.model.camera_name2id(camera)
    focal = height / (2 * np.tan(np.deg2rad(sim.model.cam_fovy[camera_id]) / 2))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    extrinsics = np.eye(4)
    # Publish world-from-optical coordinates (+X right, +Y down, +Z forward).
    extrinsics[:3, :3] = sim.data.cam_xmat[camera_id].reshape(3, 3) * (1, -1, -1)
    extrinsics[:3, 3] = sim.data.cam_xpos[camera_id]
    frame: Frame = {
        "rgb": np.ascontiguousarray(rgb[::-1]),
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "frame": "world",
    }
    if depth is not None:
        extent = sim.model.stat.extent
        near = sim.model.vis.map.znear * extent
        far = sim.model.vis.map.zfar * extent
        depth_m = near / (1 - depth[::-1] * (1 - near / far))
        frame["depth"] = np.ascontiguousarray(depth_m, dtype=np.float32)
    for array in frame.values():
        if isinstance(array, np.ndarray):
            array.setflags(write=False)
    return frame


def _render_overhead(env: Any, pan_x: float, pan_y: float, zoom: float) -> Frame:
    from robosuite.utils.binding_utils import _MjSim_render_lock

    mujoco = import_module("mujoco")
    width, height = 640, 480
    sim = env.sim
    model = sim.model
    camera_id = model.camera_name2id("birdview")
    eye = np.array(sim.data.cam_xpos[camera_id], dtype=float, copy=True)
    table_z = (
        sim.data.site_xpos[model.site_name2id("table_top"), 2] if "table_top" in model.site_names else 0.0
    )
    distance = eye[2] - table_z
    base_fov = float(model.cam_fovy[camera_id])
    half_height = distance * np.tan(np.deg2rad(base_fov) / 2)
    eye[:2] += (pan_x * half_height * width / height, pan_y * half_height)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 90.0
    camera.elevation = -90.0
    camera.distance = distance
    camera.lookat[:] = (eye[0], eye[1], table_z)
    tangent = half_height / distance / zoom
    with _MjSim_render_lock:
        context = _offscreen_context(env)
        context.gl_ctx.make_current()
        if width > context.con.offWidth or height > context.con.offHeight:
            context.update_offscreen_size(
                max(width, context.con.offWidth), max(height, context.con.offHeight)
            )
        mujoco.mjv_updateScene(
            model._model,
            sim.data._data,
            context.vopt,
            context.pert,
            camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            context.scn,
        )
        # Zoom the spectator frustum at a safe altitude. The named camera
        # model and robosuite's camera object remain untouched.
        for lens in context.scn.camera:
            lens.frustum_top = lens.frustum_near * tangent
            lens.frustum_bottom = -lens.frustum_top
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), context.scn, context.con)
        rgb = np.ascontiguousarray(context.read_pixels(width, height)[::-1])
    focal = height / (2 * tangent)
    intrinsics = np.array(((focal, 0, width / 2), (0, focal, height / 2), (0, 0, 1)))
    extrinsics = np.diag((1.0, -1.0, -1.0, 1.0))
    extrinsics[:3, 3] = eye
    for array in (rgb, intrinsics, extrinsics):
        array.setflags(write=False)
    return {"rgb": rgb, "intrinsics": intrinsics, "extrinsics": extrinsics, "frame": "world"}


class _LiberoPro:
    camera_names = _CAMERAS
    default_camera = _CAMERAS[0]

    def __init__(
        self,
        native: Any,
        horizon: int,
        instance: int | None,
        state: np.ndarray | None,
        cameras: tuple[str, ...],
        camera_width: int,
        camera_height: int,
        camera_depths: bool,
        provenance: Info,
    ) -> None:
        self._native = native
        self._horizon = horizon
        self._instance = instance
        self._state = state
        self._cameras = cameras
        self._camera_width = camera_width
        self._camera_height = camera_height
        self._camera_depths = camera_depths
        self._provenance = provenance
        self._frames: dict[str, Frame] = {}
        self._control_step = 0
        self._sim_time_origin = 0.0

    @property
    def action_spec(self) -> ActionSpec:
        return _ACTION_SPEC

    def _observation(self, raw: dict[str, Any]) -> Observation:
        return {
            "instruction": self._native.language_instruction,
            "proprioception": {
                key: np.array(value, copy=True) for key, value in raw.items() if key.startswith("robot0_")
            },
            "cameras": {camera: self.render(camera) for camera in self._cameras},
        }

    def reset(self, *, seed: int | None = None) -> tuple[Observation, Info]:
        if seed is not None:
            if not 0 <= seed < 2**32:
                raise ValueError("LIBERO-Pro requires a seed in [0, 2**32)")
            self._native.seed(seed)
        if self._state is None and libero_reset.selected(self):
            libero_reset.reset_training(self._native)
        else:
            _native_reset(self._native)
        if self._state is not None:
            self._native.set_init_state(self._state.copy())
        else:
            # Keep pre-settle qpos private for auditing against the native saved-state layout.
            self.sampled_initial_qpos = np.array(getattr(self._native.sim.data, "qpos", ()), copy=True)
        for _ in range(_SETTLE_STEPS):
            raw, _, _, _ = self._native.step(np.zeros(7))
        self._sim_time_origin = float(self._native.sim.data.time)
        self._control_step = 0
        self._frames.clear()
        return self._observation(raw), {
            **self._provenance,
            "success": bool(self._native.check_success()),
            "control_step": 0,
            "sim_time": 0.0,
            "horizon": self._horizon,
            "instance": self._instance,
            "init_mode": "saved" if self._instance is not None else "seeded",
            "seed": seed,
        }

    def step(self, action: np.ndarray) -> Transition:
        # The pinned BDDL domain sets the native done flag to its goal predicate.
        raw, reward, done, info = self._native.step(action)
        success = bool(done)
        self._control_step += 1
        self._frames.clear()
        truncated = self._control_step >= self._horizon and not success
        return (
            self._observation(raw),
            float(reward),
            success,
            truncated,
            {
                **info,
                **self._provenance,
                "success": success,
                "control_step": self._control_step,
                "sim_time": float(self._native.sim.data.time) - self._sim_time_origin,
            },
        )

    def render(self, camera: str) -> Frame:
        if camera not in self._frames:
            self._frames[camera] = _render_frame(
                self._native,
                camera,
                self._camera_width,
                self._camera_height,
                self._camera_depths,
            )
        return dict(self._frames[camera])

    @property
    def viewer_camera(self) -> bool:
        model = getattr(self._native.sim, "model", None)
        return "birdview" in getattr(model, "camera_names", ())

    @property
    def capabilities(self) -> EnvCapabilities:
        return EnvCapabilities(viewer_camera=self.viewer_camera)

    def render_view(self, pan_x: float, pan_y: float, zoom: float) -> Frame:
        return _render_overhead(self._native, pan_x, pan_y, zoom)

    def close(self) -> None:
        self._native.close()
        self._frames.clear()


def _resolve(
    *,
    task: str | None,
    instance: int | None = None,
    init_mode: str = "saved",
    cameras: Sequence[str] | None = None,
    camera_width: int = 128,
    camera_height: int = 128,
    camera_depths: bool = False,
) -> tuple[Path, np.ndarray | None, tuple[str, ...], dict[str, Any], Info]:
    if not isinstance(task, str):
        raise ValueError("LIBERO-Pro requires a task ID in suite/index format, such as libero_goal_swap/0")
    suite_name, separator, index_text = task.partition("/")
    if (
        not separator
        or suite_name not in _HORIZONS
        or not index_text.isascii()
        or not index_text.isdecimal()
        or str(int(index_text)) != index_text
    ):
        raise ValueError(f"Unknown LIBERO-Pro task {task!r}. Expected a supported suite and index")
    if init_mode not in ("saved", "seeded"):
        raise ValueError("LIBERO-Pro init_mode must be 'saved' or 'seeded'")
    if init_mode == "saved" and (type(instance) is not int or instance < 0):
        raise ValueError("LIBERO-Pro saved reset requires an explicit nonnegative integer instance")
    if init_mode == "seeded" and instance is not None:
        raise ValueError("LIBERO-Pro seeded reset cannot select a saved instance")
    if isinstance(cameras, str):
        raise ValueError("LIBERO-Pro cameras must be a sequence of camera names")
    selected = tuple(cameras) if cameras is not None else ()
    if any(name not in _CAMERAS for name in selected) or len(set(selected)) != len(selected):
        raise ValueError(f"LIBERO-Pro cameras must be distinct choices from {_CAMERAS}")
    if any(type(size) is not int or size <= 0 for size in (camera_width, camera_height)):
        raise ValueError("LIBERO-Pro camera width and height must be positive integers")
    if type(camera_depths) is not bool:
        raise ValueError("LIBERO-Pro camera_depths must be a boolean")

    suite = _catalog()[suite_name]()
    index = int(index_text)
    if not 0 <= index < suite.n_tasks:
        raise ValueError(
            f"Unknown LIBERO-Pro task {task!r}. Suite indices range from 0 to {suite.n_tasks - 1}"
        )
    bddl_path = Path(suite.get_task_bddl_file_path(index))
    if not bddl_path.is_file():
        raise RuntimeError(f"LIBERO-Pro task BDDL is missing at {bddl_path}. {_SETUP}")
    archive = _state_path(suite, index) if instance is not None else None
    row = check_files("libero_pro", task, bddl_path, archive)
    if row["revision"] != REVISION or row["robosuite_revision"] != ROBOSUITE_REVISION:
        raise ValueError(f"LIBERO-Pro revisions differ from the published task {task}")
    state = _saved_state(archive, instance) if archive is not None and instance is not None else None
    identity = {
        "suite": suite_name,
        "task_id": index,
        "initial_state_index": instance,
        "bddl_sha256": row["bddl_sha256"],
        "initial_state_sha256": sha256(state.astype("<f8", copy=False).tobytes()).hexdigest()
        if state is not None
        else None,
        "settle_steps": _SETTLE_STEPS,
        "action_contract": _ACTION_SPEC.contract,
    }
    provenance = {
        "libero_revision": REVISION,
        "robosuite_revision": ROBOSUITE_REVISION,
        "identity": {"libero_pro": identity},
    }
    return bddl_path, state, selected, row, provenance


def preflight(**options: Any) -> Info:
    *_, row, provenance = _resolve(**options)
    return {**provenance, "action_contract": _ACTION_SPEC.contract, "horizon": row["horizon"]}


def make(
    *,
    task: str | None,
    instance: int | None = None,
    init_mode: str = "saved",
    cameras: Sequence[str] | None = None,
    camera_width: int = 128,
    camera_height: int = 128,
    camera_depths: bool = False,
) -> _LiberoPro:
    bddl_path, state, selected, row, provenance = _resolve(
        task=task,
        instance=instance,
        init_mode=init_mode,
        cameras=cameras,
        camera_width=camera_width,
        camera_height=camera_height,
        camera_depths=camera_depths,
    )
    horizon = row["horizon"]
    native = _make_native(bddl_path, horizon)
    if native.language_instruction != row["label"]:
        native.close()
        raise ValueError(f"LIBERO-Pro instruction differs from the published task {task}")
    return _LiberoPro(
        native,
        horizon,
        instance,
        state,
        selected,
        camera_width,
        camera_height,
        camera_depths,
        provenance,
    )
