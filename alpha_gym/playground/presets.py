"""Adapt the native AlphaGym playground presets without changing their runtimes."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from alpha_gym.envs._contract import (
    ActionSpec,
    EnvCapabilities,
    Frame,
    Info,
    Observation,
    StepRejectedError,
    Transition,
)
from alpha_gym.envs._remote import propagate_step_error, reset_provenance
from alpha_gym.simulations.runtime_v2 import (
    ActionCommand,
    CameraFrame,
    RuntimeActionRejectedError,
    RuntimeContractError,
    SimRuntimeV2,
    StepResult,
)

if TYPE_CHECKING:
    from alpha_gym.remote.runtime import RemoteRuntimeV2
    from alpha_gym.simulations.isaac.mobile_push.runtime_tasks import ArchivedTask

Proprioception = dict[str, Any] | np.ndarray
_OPENGL_FROM_OPTICAL = np.diag([1.0, -1.0, -1.0, 1.0])


class _PlaygroundStepRejected(StepRejectedError, RuntimeContractError):
    """Preserve the native runtime error contract for existing playground callers."""


def _camera_frame(frame: CameraFrame, *, opengl: bool) -> Frame:
    extrinsics = frame.extrinsics_world_from_camera
    if opengl:
        extrinsics = extrinsics @ _OPENGL_FROM_OPTICAL
        extrinsics.setflags(write=False)
    result = {
        "rgb": frame.rgb,
        "intrinsics": frame.intrinsics,
        "extrinsics": extrinsics,
        "frame": "world",
    }
    if frame.depth_m is not None:
        result["depth"] = frame.depth_m
    if frame.depth_valid is not None:
        result["depth_valid"] = frame.depth_valid
    return result


def _native_proprioception(raw: Observation) -> Proprioception:
    if "policy" in raw:
        return raw["policy"]["proprio"]
    return {
        name: {
            "qpos": state.qpos,
            "qvel": state.qvel,
            "ee_pose_wxyz": state.ee_pose_wxyz,
            "gripper_width_m": state.gripper_width_m,
        }
        for name, state in raw["robots"].items()
    }


class _NativePlayground:
    def __init__(
        self,
        *,
        build: Callable[[int], SimRuntimeV2],
        action_spec: ActionSpec,
        camera_names: tuple[str, ...],
        cameras: Sequence[str] | None,
        seed: int,
        seeded_scene: bool,
        goal: bool,
        instruction: str | None = None,
        runtime: SimRuntimeV2 | None = None,
        opengl_cameras: bool = True,
        physics_hz: int | None = None,
        reset_identity: Mapping[str, Any] | None = None,
        configured_transfer: bool = False,
        frozen_seed: bool = False,
    ) -> None:
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative integer below 2**63")
        self.action_spec = action_spec
        self._physics_hz = physics_hz
        self._physics_origin: int | float | None = None
        self._reset_identity = dict(reset_identity or {})
        self._configured_transfer = configured_transfer
        self.camera_names = camera_names
        self.default_camera = camera_names[0] if camera_names else None
        if "base_0_rgb" in camera_names:
            self.default_camera = "base_0_rgb"
        if isinstance(cameras, (str, bytes)):
            raise ValueError("cameras must be a sequence of camera names")
        self._observation_cameras = () if cameras is None else tuple(cameras)
        if len(set(self._observation_cameras)) != len(self._observation_cameras):
            raise ValueError("cameras must contain unique names")
        for name in self._observation_cameras:
            if name not in camera_names:
                raise ValueError(f"Unknown camera {name!r}; available: {camera_names}")
        self._build = build
        self._seed = seed
        self._frozen_seed = frozen_seed
        self._seeded_scene = seeded_scene
        self._goal = goal
        self._instruction = instruction
        self._runtime = runtime
        self._ready = False
        self._opengl_cameras = opengl_cameras
        self._frames: dict[str, Frame] = {}

    def _ready_runtime(self) -> SimRuntimeV2:
        if self._runtime is None or not self._ready:
            raise RuntimeError("Reset the playground before stepping or rendering")
        return self._runtime

    def _proprioception(self, raw: Observation) -> Proprioception:
        return _native_proprioception(raw)

    def _observation(self, runtime: SimRuntimeV2, raw: Observation) -> Observation:
        self._frames.clear()
        return {
            "instruction": (self._instruction or raw.get("policy", {}).get("language"))
            if self._goal
            else None,
            "proprioception": self._proprioception(raw),
            "cameras": {name: self._frame(runtime, name) for name in self._observation_cameras},
        }

    def _measurements(self, raw: Observation, *, reset: bool = False) -> Info:
        state = raw.get("debug", raw)
        info: Info = {key: int(state[key]) for key in ("control_step", "physics_step") if key in state}
        step = info.get("physics_step")
        if reset:
            self._physics_origin = step
        if step is not None and self._physics_origin is not None and self._physics_hz is not None:
            info["sim_time"] = (step - self._physics_origin) / self._physics_hz
        if "objects" in state:
            info["object_poses"] = {
                name: entity.pose_wxyz.copy() for name, entity in state["objects"].items()
            }
        return info

    def _reset_info(self, runtime: SimRuntimeV2, raw: Observation) -> Info:
        config = getattr(runtime, "config")
        task_info: Info = {}
        if self._frozen_seed and self._reset_identity.get("split") in ("dev", "eval"):
            from alpha_gym.benchmarks.franka_dual_pnp_compose.protocol import physical_digest

            task_info["reset_sha256"] = physical_digest(raw["debug"])
        if self._configured_transfer:
            task = getattr(runtime, "task")
            task_info = {"object_name": task.object_name, "target_position": task.target_position.tolist()}
        return {
            **self._reset_identity,
            **task_info,
            "horizon": config.max_control_steps,
            "control_dt": 1.0 / config.physics.control_hz,
            "physics_dt": 1.0 / config.physics.sim_hz,
            "success": False if self._goal else None,
            "reward_available": self._goal,
            "seed_modifies_layout": self._seeded_scene,
        }

    def reset(self, *, seed: int | None = None) -> tuple[Observation, Info]:
        selected = self._seed if seed is None else seed
        if self._frozen_seed and selected != self._seed:
            raise ValueError(f"This frozen composition replica requires seed {self._seed}")
        self._ready = False
        if self._seeded_scene and selected != self._seed:
            # PyBullet allows only one in-process GUI connection at a time.
            self.close()
        runtime = self._runtime
        created = runtime is None
        if runtime is None:
            runtime = self._build(selected)
        try:
            raw = runtime.reset(seed=selected)
            obs = self._observation(runtime, raw)
            info = {**self._reset_info(runtime, raw), **self._measurements(raw, reset=True), "seed": selected}
        except BaseException:
            if created:
                runtime.close()
            raise
        self._runtime = runtime
        self._seed = selected
        self._ready = True
        return obs, info

    def step(self, action: np.ndarray) -> Transition:
        runtime = self._ready_runtime()
        frame = cast(Literal["world", "base", "ee", "joint"], self.action_spec.frame)
        try:
            result = runtime.step(ActionCommand(action, self.action_spec.contract, frame))
        except RuntimeActionRejectedError as error:
            raise _PlaygroundStepRejected(str(error)) from error
        return self._transition(runtime, result)

    def _transition(self, runtime: SimRuntimeV2, result: StepResult) -> Transition:
        info = {**result.info, **self._measurements(result.observation)}
        info["success"] = result.info.get("success") if self._goal else None
        if not self._goal:
            info["reward_available"] = False
        try:
            observation = self._observation(runtime, result.observation)
        except Exception:
            self._ready = False
            raise
        return (
            observation,
            result.reward,
            result.terminated,
            result.truncated,
            info,
        )

    def _frame(self, runtime: SimRuntimeV2, camera: str) -> Frame:
        if camera not in self._frames:
            self._frames[camera] = _camera_frame(runtime.render(camera), opengl=self._opengl_cameras)
        return dict(self._frames[camera])

    def render(self, camera: str) -> Frame:
        return self._frame(self._ready_runtime(), camera)

    @property
    def viewer_camera(self) -> bool:
        return self._ready and callable(getattr(self._runtime, "render_view", None))

    @property
    def capabilities(self) -> EnvCapabilities:
        runtime = self._ready_runtime()
        return EnvCapabilities(
            viewer_camera=self.viewer_camera,
            robot_state=True,
            simulation_geometry=callable(getattr(runtime, "simulation_geometry", None)),
            pose_path=callable(getattr(runtime, "check_pose_path", None)),
            reset_task_geometry=self._configured_transfer,
            configured_transfer=self._configured_transfer,
        )

    def render_view(self, pan_x: float, pan_y: float, zoom: float) -> Frame:
        render = getattr(self._ready_runtime(), "render_view")
        return _camera_frame(render(pan_x, pan_y, zoom), opengl=True)

    def robot_state(self, name: str) -> dict[str, Any]:
        state = self._ready_runtime().robot_state(name)
        return {
            "qpos": state.qpos,
            "qvel": state.qvel,
            "ee_pose_wxyz": state.ee_pose_wxyz,
            "gripper_width_m": state.gripper_width_m,
            "frame": "world",
        }

    def simulation_geometry(self) -> dict[str, Any]:
        read = getattr(self._ready_runtime(), "simulation_geometry", None)
        return {} if read is None else read()

    def check_pose_path(self, arm, position, orientation_wxyz, *, start_pose_wxyz=None, other_pose_wxyz=None):
        check = getattr(self._ready_runtime(), "check_pose_path", None)
        if check is None:
            raise NotImplementedError("This native playground runtime has no pose-path check")
        options = {} if other_pose_wxyz is None else {"other_pose_wxyz": other_pose_wxyz}
        return check(arm, position, orientation_wxyz, start_pose_wxyz=start_pose_wxyz, **options)

    def reset_task_geometry(self) -> dict[str, Any]:
        read = getattr(self._ready_runtime(), "reset_task_geometry", None)
        if read is None:
            raise NotImplementedError("This native playground runtime has no reset task geometry")
        return read()

    def replay_transfer_tick(self, command: ActionCommand, *, rate_scale: float) -> Transition:
        from alpha_gym.benchmarks.franka_dual_pnp.env import FrankaDualPnPEnv
        from alpha_gym.simulations.controllers import (
            CARTESIAN_DELTA_FORCE,
            JOINT_POSITION,
            decode_joint_command,
        )

        runtime = self._ready_runtime()
        if not self._configured_transfer or not isinstance(runtime, FrankaDualPnPEnv):
            raise StepRejectedError("Replay requires a configured Franka transfer.")
        if command.contract == CARTESIAN_DELTA_FORCE and rate_scale == 1.0:
            result = runtime.step(command)
        elif command.contract == JOINT_POSITION and 0 < rate_scale <= 1:
            targets = decode_joint_command(command, maximum_force_n=runtime.config.max_gripper_force_n)
            result = runtime.step_joint_targets(
                {name: item.values for name, item in targets.items()},
                {name: item.width_m for name, item in targets.items()},
                forces={name: item.force_n for name, item in targets.items()},
                rate_scale=rate_scale,
            )
        else:
            raise StepRejectedError("Invalid transfer command or joint rate.")
        return self._transition(runtime, result)

    def run_configured_transfer(self, execute_tick, report_phase):
        from alpha_gym.benchmarks.franka_dual_pnp.env import FrankaDualPnPEnv
        from alpha_gym.benchmarks.franka_dual_pnp.expert import ClosedLoopDualFrankaExpert

        runtime = self._ready_runtime()
        if not isinstance(runtime, FrankaDualPnPEnv) or runtime.task is None:
            raise NotImplementedError("The existing task is not a configured Franka block transfer.")
        if not runtime.task.requires_handover:
            raise NotImplementedError("The existing task is not a configured Franka block transfer.")

        def observe_tick(command, parameters, apply):
            result = None

            def transition():
                nonlocal result
                result = apply()
                return self._transition(runtime, result)

            execute_tick(command, parameters, transition)
            assert result is not None
            return result

        expert = ClosedLoopDualFrankaExpert(
            runtime,
            execute_tick=observe_tick,
            frame_callback=lambda phase, _detail, entered: report_phase(phase) if entered else None,
        )
        return expert.run(runtime.task)

    def close(self) -> None:
        self._ready = False
        self._frames.clear()
        runtime, self._runtime = self._runtime, None
        if runtime is not None:
            runtime.close()


def _arm_entries(order: tuple[str, str], per_arm: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{side}.{name}" for side in order for name in per_arm)


def _franka_action_spec(control_mode: str) -> ActionSpec:
    from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY, ROBOT_ORDER
    from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT

    if control_mode == "cartesian":
        components = _arm_entries(ROBOT_ORDER, ("dx", "dy", "dz", "rx", "ry", "rz", "gripper_width"))
        units = ("m", "m", "m", "rad", "rad", "rad", "m")
        return ActionSpec(
            ACTION_CONTRACT,
            (14,),
            "float64",
            "world",
            components,
            units * 2,
        )
    if control_mode not in {"position", "velocity"}:
        raise ValueError("Franka control_mode must be 'cartesian', 'position', or 'velocity'")
    components = _arm_entries(
        ROBOT_ORDER, tuple(f"joint_{index}" for index in range(1, 8)) + ("gripper_width", "finger_force")
    )
    contract, unit = (JOINT_POSITION, "rad") if control_mode == "position" else (JOINT_VELOCITY, "rad/s")
    return ActionSpec(contract, (18,), "float64", "joint", components, ((unit,) * 7 + ("m", "N")) * 2)


def _franka(
    preset: str,
    /,
    *,
    control_mode: str = "cartesian",
    cameras: Sequence[str] | None = None,
    seed: int = 0,
    direction: str = "left_to_right",
    gui: bool = False,
    max_episode_steps: int | None = None,
) -> _NativePlayground:
    from alpha_gym.benchmarks.franka_dual_pnp import FrankaDualPnPEnv
    from alpha_gym.benchmarks.franka_dual_pnp.programs import make_cross_table_task
    from alpha_gym.benchmarks.franka_dual_pnp.scene import make_scene_spec
    from alpha_gym.simulations.pybullet.config import DualFrankaConfig
    from alpha_gym.simulations.pybullet.world import DualFrankaWorld

    goal = preset == "block_transfer"
    if direction not in {"left_to_right", "right_to_left"}:
        raise ValueError("direction must be left_to_right or right_to_left")
    config = DualFrankaConfig(terminate_on_success=goal)
    if max_episode_steps is not None:
        config = replace(config, max_control_steps=max_episode_steps)

    class FreePlayFranka(FrankaDualPnPEnv):
        def reset(
            self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
        ) -> dict[str, Any]:
            observation = super().reset(seed=seed, options=options)
            for name in self.robot_names:
                self.supervisor.collisions.allowed_contact_objects[name] = set(self.world.object_names)
            return observation

        def _observe_grasps(self) -> None:
            self._observe_allowed_object_grasps()

    def build(selected: int) -> FrankaDualPnPEnv:
        scene = make_scene_spec(selected)
        if not goal:
            return FreePlayFranka(scene=scene, config=config, gui=gui)
        task = make_cross_table_task(scene, direction=direction)
        env = FrankaDualPnPEnv(scene=scene, config=config, gui=gui)
        env.set_task(task)
        return env

    return _NativePlayground(
        build=build,
        action_spec=_franka_action_spec(control_mode),
        camera_names=DualFrankaWorld.CAMERA_NAMES,
        cameras=cameras,
        seed=seed,
        seeded_scene=True,
        goal=goal,
        physics_hz=config.physics.sim_hz,
        configured_transfer=goal,
        reset_identity={"direction": direction} if goal else None,
    )


def _composition(
    *,
    control_mode: str = "position",
    task_id: str = "train_pair_00",
    replica_index: int = 0,
    cameras: Sequence[str] | None = None,
    seed: int | None = None,
    max_episode_steps: int | None = None,
) -> _NativePlayground:
    from alpha_gym.benchmarks.franka_dual_pnp_compose import protocol
    from alpha_gym.benchmarks.franka_dual_pnp_compose.episode import get_composition_episode_plan
    from alpha_gym.benchmarks.franka_dual_pnp_compose.rollout import composition_sim_config
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv
    from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene
    from alpha_gym.simulations.pybullet.world import DualFrankaWorld

    if control_mode not in {"position", "velocity"}:
        raise ValueError("Composition control_mode must be 'position' or 'velocity'")
    if protocol.is_protocol_task(task_id):
        plan = protocol.resolve(task_id, replica_index)
        if control_mode != "position" or max_episode_steps not in (None, protocol.HORIZON):
            raise ValueError(
                f"{protocol.PROTOCOL_ID} fixes position control and a {protocol.HORIZON}-step horizon"
            )
        if cameras is not None and tuple(cameras) != protocol.CAMERAS:
            raise ValueError(f"{protocol.PROTOCOL_ID} requires all three native cameras in protocol order")
        cameras = protocol.CAMERAS
    else:
        plan = get_composition_episode_plan(task_id, replica_index=replica_index)
    if seed is not None and (type(seed) is not int or seed != plan.scene_seed):
        raise ValueError(f"This frozen composition replica requires seed {plan.scene_seed}")
    config = composition_sim_config()
    if max_episode_steps is not None:
        config = replace(config, max_control_steps=max_episode_steps)

    def build(selected: int) -> CompositionProgramEnv:
        return CompositionProgramEnv(
            scene=make_composition_scene(selected, domain=plan.scene_domain),
            program=plan.program,
            instruction=plan.task_name_en,
            config=config,
        )

    return _NativePlayground(
        build=build,
        action_spec=_franka_action_spec(control_mode),
        camera_names=DualFrankaWorld.CAMERA_NAMES,
        cameras=cameras,
        seed=plan.scene_seed,
        seeded_scene=False,
        frozen_seed=True,
        goal=True,
        physics_hz=config.physics.sim_hz,
        reset_identity={"program_id": task_id, "replica_index": replica_index, "split": plan.split},
    )


def _flexiv(
    preset: str,
    /,
    *,
    cameras: Sequence[str] | None = None,
    seed: int = 0,
    gui: bool = False,
    max_episode_steps: int | None = None,
) -> _NativePlayground:
    from alpha_gym.benchmarks.flexiv_rearrange.world import (
        TabletopRearrangementWorld,
    )
    from alpha_gym.simulations.pybullet.flexiv_config import DualFlexivConfig
    from alpha_gym.simulations.pybullet.flexiv_umi_action import (
        ACTION_CONTRACT,
        ACTION_DIM,
        ACTION_FRAME,
        ARM_ORDER,
    )
    from alpha_gym.simulations.pybullet.flexiv_world import DualFlexivWorld, FlexivBoxObjectSpec

    goal = preset == "t08"
    world_cls = TabletopRearrangementWorld if goal else DualFlexivWorld
    if max_episode_steps is not None and (type(max_episode_steps) is not int or max_episode_steps < 1):
        raise ValueError("max_episode_steps must be a positive integer")

    def build(_seed: int) -> DualFlexivWorld:
        world: DualFlexivWorld
        if goal:
            world = TabletopRearrangementWorld(gui=gui)
        else:
            config = DualFlexivConfig(enable_robot_scene_collisions=True)
            x, y, z = config.table_center
            height = z + config.table_half_extents[2] + 0.025
            blocks = tuple(
                FlexivBoxObjectSpec(name, (0.025, 0.025, 0.025), (x + offset, y, height), rgba=color)
                for name, offset, color in (
                    ("red_block", -0.2, (0.8, 0.15, 0.15, 1.0)),
                    ("blue_block", 0.2, (0.15, 0.24, 0.78, 1.0)),
                )
            )
            world = DualFlexivWorld(objects=blocks, config=config, gui=gui)
        if max_episode_steps is not None:
            world.config = replace(world.config, max_control_steps=max_episode_steps)
        return world

    components = _arm_entries(
        ARM_ORDER, ("dx", "dy", "dz", "rx1", "ry1", "rz1", "rx2", "ry2", "rz2", "gripper")
    )
    from alpha_gym.benchmarks.flexiv_rearrange.scene import DEFAULT_SCENE

    return _NativePlayground(
        build=build,
        action_spec=ActionSpec(
            ACTION_CONTRACT, (ACTION_DIM,), "float64", ACTION_FRAME, components, (("m",) * 3 + ("1",) * 7) * 2
        ),
        camera_names=world_cls.CAMERA_NAMES,
        cameras=cameras,
        seed=seed,
        seeded_scene=False,
        goal=goal,
        instruction=f"{DEFAULT_SCENE.instruction_en} Close the drawer afterwards." if goal else None,
    )


class _AutolifePlayground(_NativePlayground):
    def __init__(self, *, runtime: RemoteRuntimeV2, **kwargs: Any) -> None:
        self._remote = runtime
        super().__init__(
            runtime=runtime, build=lambda _seed: runtime, seeded_scene=False, opengl_cameras=False, **kwargs
        )

    def _proprioception(self, raw: Observation) -> Proprioception:
        self._base_position_xy = np.asarray(raw["base_pose_wxyz"][:2], dtype=np.float64)
        return {key: raw[key] for key in ("qpos", "qvel", "base_pose_wxyz", "wrist_poses_wxyz")}

    @property
    def capabilities(self) -> EnvCapabilities:
        return replace(super().capabilities, simulation_geometry=True, terminal_evaluation=self._goal)

    def _reset_info(self, runtime: SimRuntimeV2, raw: Observation) -> Info:
        descriptor = self._remote.client.descriptor
        limits = raw["action_limits"]
        position = np.asarray(limits["position"], dtype=np.float64)
        velocity = np.asarray(
            [np.inf if value is None else value for value in limits["velocity_abs"]], dtype=np.float64
        )
        self.action_spec = replace(
            self.action_spec,
            low=np.r_[position[:, 0], -velocity],
            high=np.r_[position[:, 1], velocity],
        )
        return {
            **reset_provenance(self._remote.client),
            "success": None,
            "seed_modifies_layout": False,
            "reward_available": False,
            "instance_id": raw["instance_id"],
            "archive_sha256": raw["archive_sha256"],
            "evaluation_ready": descriptor["evaluation_ready"],
            "reset_audit": raw["reset_audit"],
        }

    def step(self, action: np.ndarray) -> Transition:
        from alpha_gym.remote import RemoteError

        try:
            obs, reward, terminated, truncated, info = super().step(action)
        except RemoteError as error:
            propagate_step_error(error)
            raise
        info["reward_available"] = False
        return obs, reward, terminated, truncated, info

    def simulation_geometry(self) -> dict[str, Any]:
        """Read nearby entity roots already received with the latest native state."""
        runtime = self._ready_runtime()
        states = [runtime.entity_state(name) for name in runtime.entity_names]
        states.sort(key=lambda state: float(np.linalg.norm(state.pose_wxyz[:2] - self._base_position_xy)))
        return {
            "frame": "world",
            "controlDtS": self._remote.client.descriptor["control_dt"],
            "objects": {state.name: {"poseWxyz": state.pose_wxyz} for state in states[:24]},
        }

    def evaluate_terminal(self, *, archived_task: ArchivedTask, **kwargs: Any) -> dict[str, Any]:
        if not self._goal:
            raise NotImplementedError("Free play has no MobilePush goal to evaluate")
        from alpha_gym.benchmarks.mobile_push.evaluation import check_terminal_success

        self._ready_runtime()
        try:
            return check_terminal_success(self._remote, archived_task, **kwargs)
        finally:
            self._frames.clear()

    def close(self) -> None:
        if self._runtime is not None and not self._remote.client.episode_id:
            self._runtime = None
            self._remote.client.channel.close()
            return
        super().close()


def _autolife(
    preset: str,
    /,
    *,
    endpoint: str,
    instance_id: str | None = None,
    archive_sha256: str | None = None,
    max_episode_steps: int | None = None,
    cameras: Sequence[str] | None = None,
    seed: int = 0,
    timeout: float = 30.0,
    reset_timeout: float | None = None,
) -> _NativePlayground:
    from alpha_gym.remote import connect
    from alpha_gym.simulations.isaac.autolife import POSITION_UNITS, VELOCITY_UNITS
    from alpha_gym.simulations.isaac.mobile_push.contract import (
        ACTION_CONTRACT,
        ACTION_DIM,
        BACKEND,
        DOF_NAMES,
        ROBOT_NAME,
        TASK_ID,
    )

    goal = preset == "mobile_push"
    if not endpoint.strip():
        raise ValueError("Autolife requires an explicit RemoteSim endpoint")
    if goal and (not instance_id or not archive_sha256):
        raise ValueError("MobilePush requires instance_id and archive_sha256")
    if archive_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", archive_sha256):
        raise ValueError("archive_sha256 must be a lowercase SHA-256 digest")

    runtime = connect(endpoint, timeout=timeout, reset_timeout=reset_timeout)
    try:
        descriptor = runtime.client.descriptor
        expected = {
            "backend": BACKEND,
            "scene": TASK_ID,
            "instance_id": instance_id,
            "archive_sha256": archive_sha256,
            "horizon": max_episode_steps,
        }
        for key, value in expected.items():
            if value is not None and descriptor.get(key) != value:
                raise RuntimeContractError(f"Autolife server descriptor has unexpected {key}")
        if tuple(descriptor["robot_names"]) != (ROBOT_NAME,):
            raise RuntimeContractError("Autolife server robot name mismatch")
        if tuple(descriptor["joint_names"][ROBOT_NAME]) != DOF_NAMES:
            raise RuntimeContractError("Autolife server DOF order mismatch")
        action = descriptor["action"]
        if (action["contract"], action["frame"], action["dim"]) != (ACTION_CONTRACT, "joint", ACTION_DIM):
            raise RuntimeContractError("Autolife server action contract mismatch")
        components = tuple(f"{name}.{kind}" for kind in ("position", "velocity") for name in DOF_NAMES)
        return _AutolifePlayground(
            runtime=runtime,
            action_spec=ActionSpec(
                ACTION_CONTRACT,
                (ACTION_DIM,),
                "float64",
                "joint",
                components,
                POSITION_UNITS + VELOCITY_UNITS,
            ),
            camera_names=tuple(descriptor["cameras"]),
            cameras=cameras,
            seed=seed,
            goal=goal,
            instruction="Rearrange the furniture to match the selected MobilePush goal." if goal else None,
        )
    except BaseException:
        # Failed validation must not close a remote episode owned by another client.
        runtime.client.channel.close()
        raise


_PRESETS: dict[str, dict[str, Callable[..., _NativePlayground]]] = {
    "playground.franka": {
        "free_play": partial(_franka, "free_play"),
        "block_transfer": partial(_franka, "block_transfer"),
        "composition": _composition,
    },
    "playground.flexiv": {
        "free_play": partial(_flexiv, "free_play"),
        "t08": partial(_flexiv, "t08"),
    },
    "playground.autolife": {
        "free_play": partial(_autolife, "free_play"),
        "mobile_push": partial(_autolife, "mobile_push"),
    },
}


def presets(env_id: str) -> dict[str, Callable[..., _NativePlayground]]:
    return dict(_PRESETS.get(env_id, {}))
