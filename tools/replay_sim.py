"""One isolated keyboard-driven simulator session for the local replay server."""

from __future__ import annotations

import io
import logging
import multiprocessing
import signal
from contextlib import redirect_stderr, redirect_stdout, suppress
from dataclasses import dataclass
from multiprocessing.connection import Connection
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

_PROFILES = {
    "tabletop": {
        "id": "tabletop", "label": "Franka tabletop", "robot": {"id": "panda", "label": "Franka Panda"},
        "base": False, "ee": True, "joint": True,
        "tasks": [{"id": "PickCube-v1", "label": "Pick and place the cube"}],
    },
    "uplook": {
        "id": "uplook", "label": "Franka Uplook", "robot": {"id": "panda", "label": "Franka Panda"},
        "base": False, "ee": True, "joint": True, "tasks": [],
    },
    "fetch": {
        "id": "fetch", "label": "Fetch ReplicaCAD", "robot": {"id": "fetch", "label": "Fetch"},
        "base": True, "ee": True, "joint": True, "tasks": [],
    },
}

_BASE_MOTIONS = {
    "forward": (1, 0),
    "back": (-1, 0),
    "left": (0, 1),
    "right": (0, -1),
}
_BASE_SPEEDS = (0.3, 0.25)

_EE_STEP_METERS = 0.0125
_MAX_EE_JOINT_STEP = 0.10

log = logging.getLogger(__name__)


class LiveError(Exception):
    """A request error the loopback server can present to its client."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _is_direction(value, *, allow_zero: bool = False) -> bool:
    return type(value) is int and (value in (-1, 1) or (allow_zero and value == 0))


def _validate_move(payload: dict, config: dict, control_mode: str) -> dict:
    forward, turn = payload.get("forward", 0), payload.get("turn", 0)
    if not (_is_direction(forward, allow_zero=True) and _is_direction(turn, allow_zero=True)):
        raise LiveError(400, "Base directions must be -1, 0 or 1.")
    if (forward or turn) and not config["base"]:
        raise LiveError(400, "This simulation has no movable base.")

    command = {"action": "move", "forward": forward, "turn": turn}
    if "ee" in payload:
        vector = payload["ee"]
        if (
            control_mode != "ee"
            or not isinstance(vector, list)
            or len(vector) != 3
            or not all(_is_direction(value, allow_zero=True) for value in vector)
        ):
            raise LiveError(400, "Provide three signed axes in end-effector mode.")
        if any(vector):
            command["ee"] = list(vector)
    if "joint" in payload or "direction" in payload:
        joint, direction = payload.get("joint"), payload.get("direction")
        if (
            control_mode != "joint"
            or type(joint) is not int
            or not 1 <= joint <= 7
            or not _is_direction(direction)
        ):
            raise LiveError(400, "Provide a joint from 1 to 7 and a direction in joint mode.")
        command.update(joint=joint, direction=direction)
    if "gripper" in payload:
        if not isinstance(payload["gripper"], bool):
            raise LiveError(400, "The gripper state must be a boolean.")
        command["gripper"] = payload["gripper"]
    if not (forward or turn or any(part in command for part in ("joint", "ee", "gripper"))):
        raise LiveError(400, "Provide a movement or gripper command.")
    return command


def _validate_command(payload, profile: str, control_mode: str, *, config: dict | None = None) -> dict:
    if not isinstance(payload, dict):
        raise LiveError(400, "Expected a live command object.")

    action = payload.get("action")
    if action == "reset":
        return {"action": action}
    if config is None:
        config = _PROFILES[profile]
    arm = {}
    if "arm" in payload:
        if payload["arm"] not in config.get("arms", ()):
            raise LiveError(400, "Choose an available robot arm.")
        arm["arm"] = payload["arm"]
    if action == "move":
        return _validate_move(payload, config, control_mode) | arm
    direction = payload.get("direction")
    valid_direction = _is_direction(direction)
    if action == "joint" and control_mode == "joint":
        joint = payload.get("joint")
        if type(joint) is int and 1 <= joint <= 7 and valid_direction:
            return {"action": action, "joint": joint, "direction": direction}
    if action == "ee" and control_mode == "ee":
        axis = payload.get("axis")
        if axis in ("x", "y", "z") and valid_direction:
            return {"action": action, "axis": axis, "direction": direction, **arm}
    if action == "gripper":
        is_open = payload.get("open")
        if isinstance(is_open, bool):
            return {"action": action, "open": is_open, **arm}
    if action == "base" and config["base"]:
        motion = payload.get("motion")
        if isinstance(motion, str) and motion in _BASE_MOTIONS:
            return {"action": action, "motion": motion}
    raise LiveError(400, "Invalid command for this simulation.")


class _EndEffectorControl:
    """Calculate bounded Cartesian nudges using ManiSkill's robot URDFs."""

    def __init__(self, agent):
        import numpy as np
        import pytorch_kinematics as kinematics
        import torch

        # Fetch's arm model starts at the torso, whose axes align with its base.
        urdf_path = getattr(agent, "urdf_arm_ik_path", agent.urdf_path)
        with open(urdf_path, "rb") as urdf:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.chain = kinematics.build_serial_chain_from_urdf(urdf.read(), agent.ee_link_name)
        chain_joints = self.chain.get_joint_parameter_names()
        self.arm_joints = [chain_joints.index(name) for name in agent.arm_joint_names]
        if sorted(self.arm_joints) != list(range(len(chain_joints))):
            raise RuntimeError("The robot arm kinematic model has unsupported joints.")
        self.np = np
        self.torch = torch
        self.damping = 0.04**2 * np.eye(6)

    def target(self, arm_position, translation):
        np = self.np
        positions = np.asarray(arm_position, dtype=np.float32)
        chain_positions = np.empty_like(positions)
        chain_positions[self.arm_joints] = positions
        with self.torch.no_grad():
            jacobian = self.chain.jacobian(self.torch.from_numpy(chain_positions))[0].numpy()
        jacobian = jacobian[:, self.arm_joints]
        delta = np.zeros(6)
        delta[:3] = np.asarray(translation) * (_EE_STEP_METERS / max(1.0, np.linalg.norm(translation)))
        joint_delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + self.damping, delta)
        return positions + np.clip(joint_delta, -_MAX_EE_JOINT_STEP, _MAX_EE_JOINT_STEP)


class _LiveRobot:
    """Run a few physics steps per command on the existing robot wrappers."""

    def __init__(self, profile: str, seed: int, control_mode: str = "joint"):
        import numpy as np
        from mani_skill import ASSET_DIR

        from risegym import ManiSkillEnv, TableEnv, UplookEnv

        self.np = np
        self.profile = profile
        self.seed = seed
        self.control_mode = control_mode
        self.follow_camera = None
        cameras = {"camera_width": 480, "camera_height": 360}
        if profile == "tabletop":
            self.env = TableEnv(max_episode_steps=1000, **cameras)
        elif profile == "uplook":
            if not (ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").is_file():
                raise FileNotFoundError(
                    "Uplook requires YCB assets. Run python -m mani_skill.utils.download_asset ycb."
                )
            self.env = UplookEnv(seed=seed, max_episode_steps=-1, **cameras)
        else:
            if not (ASSET_DIR / "scene_datasets/replica_cad_dataset/configs/scenes").is_dir():
                raise FileNotFoundError(
                    "Fetch requires ReplicaCAD assets. "
                    "Run python -m mani_skill.utils.download_asset ReplicaCAD."
                )
            # Pin the lightest ordinary ReplicaCAD apartment and reuse it on reset.
            self.env = ManiSkillEnv(
                env_id="ReplicaCAD_SceneManipulation-v1",
                robot_uids="fetch",
                obs_mode="state_dict",
                control_mode="pd_joint_pos",
                auto_step=False,
                reconfiguration_freq=0,
                build_config_idxs=0,
                render_shader_pack="minimal",
                max_episode_steps=-1,
                **cameras,
            )
        try:
            self.reset()
            if profile == "fetch":
                from tools.replay_camera import ReplicaCADCamera

                self.follow_camera = ReplicaCADCamera(self.env.env.unwrapped)
            if control_mode == "ee":
                self.ee_control = _EndEffectorControl(self.env.env.unwrapped.agent)
        except Exception:
            self.close()
            raise

    def reset(self) -> None:
        if self.profile == "uplook":
            self.env.setup_scene(seed=self.seed, hold_arm_pose=self.control_mode == "ee")
        else:
            self.env.reset(seed=self.seed)
        if self.follow_camera is not None:
            self.follow_camera.reset()
        arm_slice = self.env.action_slices["arm"]
        action_space = self.env.env.action_space
        self.arm_low = action_space.low[arm_slice]
        self.arm_high = action_space.high[arm_slice]
        arm_position = self.env.get_arm_joint_positions()
        self.arm_target = self.np.clip(arm_position, self.arm_low, self.arm_high).astype(self.np.float32)
        self.gripper_target = 1.0
        self.ended = False
        self.task_success = False

    def command(self, command: dict) -> None:
        action = command["action"]
        if action == "reset":
            self.reset()
            return

        translation = command.get("ee")
        if action == "ee":
            translation = [0, 0, 0]
            translation["xyz".index(command["axis"])] = command["direction"]
        if "joint" in command:
            joint = command["joint"] - 1
            target = self.arm_target[joint] + 0.05 * command["direction"]
            self.arm_target[joint] = self.np.clip(
                target, self.arm_low[joint], self.arm_high[joint]
            )
        elif translation is not None:
            arm_position = self.env.get_arm_joint_positions()
            target = self.ee_control.target(arm_position, translation)
            self.arm_target = self.np.clip(target, self.arm_low, self.arm_high).astype(self.np.float32)
        gripper = command["open"] if action == "gripper" else command.get("gripper")
        if gripper is not None:
            self.gripper_target = 1.0 if gripper else -1.0

        moving_base = False
        if self.profile == "fetch":
            slices = self.env.action_slices
            robot_action = self.np.zeros(self.env.env.action_space.shape, dtype=self.np.float32)
            robot_action[slices["arm"]] = self.arm_target
            robot_action[slices["gripper"]] = self.gripper_target
            base = (command.get("forward", 0), command.get("turn", 0))
            if action == "base":
                base = _BASE_MOTIONS[command["motion"]]
            moving_base = any(base)
            if moving_base:
                speed = self.np.multiply(base, _BASE_SPEEDS) / max(1.0, self.np.linalg.norm(base))
                robot_action[slices["base"]] = speed
        else:
            robot_action = self.env.build_action(arm=self.arm_target, gripper=self.gripper_target)

        for _ in range(4):
            if self._step(robot_action):
                return
        if moving_base:
            robot_action[self.env.action_slices["base"]] = 0.0
            self._step(robot_action)

    def _step(self, action) -> bool:
        _, _, terminated, truncated, info = self.env.step(action)
        if self.follow_camera is not None:
            self.follow_camera.advance()
        if self.profile == "tabletop":
            self.task_success = bool(info.get("success", False))
        self.ended = bool(terminated) or bool(truncated)
        return self.ended

    def get_rgb(self):
        if self.follow_camera is not None:
            frame = self.follow_camera.render()
        else:
            frame = self.env.env.render()
        if frame is None:
            raise RuntimeError("The simulator returned no RGB frame.")
        if hasattr(frame, "detach"):
            frame = frame.detach().cpu().numpy()
        frame = self.np.asarray(frame)
        if frame.ndim == 4:
            frame = frame[0]
        if frame.dtype != self.np.uint8:
            if self.np.issubdtype(frame.dtype, self.np.floating) and frame.max() <= 1.0:
                frame = frame * 255
            frame = self.np.clip(frame, 0, 255).astype(self.np.uint8)
        return frame

    def close(self) -> None:
        self.env.close()


def _run_worker(connection: Connection, profile: str, seed: int, control_mode: str = "joint") -> None:
    robot = None
    try:
        from PIL import Image

        if profile == "fetch":
            import sapien

            # ReplicaCAD needs more descriptor capacity than SAPIEN's default.
            sapien.render.set_global_config(max_num_materials=512, max_num_textures=1024)
        robot = _LiveRobot(profile, seed, control_mode)
        while True:
            with io.BytesIO() as image:
                frame = Image.fromarray(robot.get_rgb())
                frame.thumbnail((640, 640))
                frame.save(image, format="JPEG", quality=85)
                packet = ("ended" if robot.ended else "ready", image.getvalue(), None)
                if profile == "tabletop":
                    packet += ({
                        "taskId": "PickCube-v1",
                        "instruction": "Pick up the cube and place it at the goal.",
                        "objectives": [
                            {"label": "Cube at goal with the arm stationary", "done": robot.task_success},
                        ],
                        "success": robot.task_success,
                    },)
                connection.send(packet)
            command = connection.recv()
            if command is None:
                return
            robot.command(command)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        log.exception("Live %s simulation failed", profile)
        message = str(error) or "The simulator could not produce a frame."
        if isinstance(error, ImportError):
            message = f"Launch the server from the simulation environment described in README.md. {message}"
        elif not isinstance(error, FileNotFoundError):
            message = f"{message} See the simulator and rendering setup in README.md."
        with suppress(OSError):
            connection.send(("error", None, message))
    finally:
        try:
            if robot is not None:
                robot.close()
        finally:
            connection.close()


@dataclass
class _Session:
    id: str
    profile: str
    connection: Connection
    process: multiprocessing.Process
    last_request: float
    control_mode: str = "joint"
    state: str = "starting"
    frame: bytes | None = None
    frame_version: int = 0
    error: str | None = None
    config: dict | None = None
    task: dict | None = None

    def status(self) -> dict:
        status = {"id": self.id, "state": self.state, "frameVersion": self.frame_version, "error": self.error}
        if self.task is not None:
            status["task"] = self.task
        return status


class LiveManager:
    """Serialize requests to one spawned worker and reap it after inactivity."""

    def __init__(
        self, *, idle_timeout: float = 30, worker=_run_worker, launcher=None, benchmark_runtime=None,
    ):
        self._context = multiprocessing.get_context("spawn")
        self._worker = worker
        self._launcher = launcher
        self._benchmark_runtime = benchmark_runtime
        self._idle_timeout = idle_timeout
        self._session: _Session | None = None
        self._lock = Lock()
        self._closed = Event()
        self._reaper = Thread(target=self._reap_idle, name="live-simulation-reaper", daemon=True)
        self._reaper.start()

    def profiles(self) -> list[dict]:
        benchmarks = self._benchmark_runtime.profiles() if self._benchmark_runtime is not None else []
        return [dict(profile) for profile in _PROFILES.values()] + benchmarks

    def create(
        self, profile: str, *, control_mode: str | None = None,
        seed: int | None = None, task_id: str | None = None,
    ) -> dict:
        settings = _PROFILES.get(profile) if isinstance(profile, str) else None
        benchmark = settings is None and isinstance(profile, str) and self._benchmark_runtime is not None
        if benchmark:
            profiles = self._benchmark_runtime.profiles()
            settings = next((entry for entry in profiles if entry["id"] == profile), None)
        if settings is None:
            raise LiveError(400, "Unknown simulation profile.")
        if control_mode is None:
            control_mode = "ee" if benchmark else "joint"
        if control_mode not in ("joint", "ee") or not settings[control_mode]:
            raise LiveError(400, "Control mode is unavailable for this simulation.")
        if seed is None:
            seed = 0 if benchmark else 42
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise LiveError(400, "The seed must be an integer from 0 to 4294967295.")
        tasks = settings["tasks"]
        if task_id is None and len(tasks) == 1:
            task_id = tasks[0]["id"]
        if (task_id is not None or tasks) and not any(t["id"] == task_id for t in tasks):
            raise LiveError(400, "Choose a task ID available in this environment.")

        with self._lock:
            if self._closed.is_set():
                raise LiveError(503, "The live simulation service is closed.")
            if self._session is not None:
                raise LiveError(409, "Stop the current live simulation first.")
            parent, child = self._context.Pipe()
            worker_args = (child, profile, seed, control_mode)
            launcher = self._launcher
            if benchmark:
                launcher = self._benchmark_runtime.launch
                worker_args += (task_id,)
            process = None
            try:
                if launcher is None:
                    process = self._context.Process(target=self._worker, args=worker_args, daemon=True)
                else:
                    process = launcher(self._worker, worker_args)
                process.start()
            except Exception as error:
                parent.close()
                if process is not None:
                    with suppress(OSError, AttributeError, ValueError):
                        process.close()
                if isinstance(error, LiveError):
                    raise
                log.exception("Could not launch live %s simulation in %s control mode", profile, control_mode)
                raise LiveError(503, "Could not launch the live simulation.") from error
            finally:
                child.close()
            self._session = _Session(
                uuid4().hex, profile, parent, process, monotonic(), control_mode, config=settings,
            )
            return self._session.status()

    def _get_session(self, session_id: str) -> _Session:
        session = self._session
        if session is None or session.id != session_id:
            raise LiveError(404, "Live simulation session not found.")
        session.last_request = monotonic()
        # Once the worker has exited, any final message is already in the pipe.
        # A pipe EOF can precede the process status, so wait for the next poll.
        exitcode = session.process.exitcode
        try:
            if session.connection.poll():
                session.state, frame, session.error, *metadata = session.connection.recv()
                if metadata:
                    session.task = metadata[0]
                if frame is not None:
                    session.frame = frame
                    session.frame_version += 1
        except (EOFError, OSError):
            pass
        if exitcode is not None:
            self._mark_exited(session, exitcode)
        return session

    @staticmethod
    def _mark_exited(session: _Session, exitcode: int | None) -> None:
        if session.state == "error":
            return
        phase = " before the first camera frame" if session.frame_version == 0 else ""
        reason = f"exit status {exitcode}"
        if exitcode is None:
            reason = "worker connection closed"
        elif exitcode < 0:
            number = -exitcode
            reason = f"signal {number}"
            with suppress(ValueError):
                reason = f"{signal.Signals(number).name} ({reason})"
        session.state = "error"
        session.error = (
            f"The simulator process stopped{phase}: {reason}. Check the server terminal for details."
        )
        log.error("Live %s simulation stopped%s: %s", session.profile, phase, reason)

    def status(self, session_id: str) -> dict:
        with self._lock:
            return self._get_session(session_id).status()

    def command(self, session_id: str, payload: dict) -> dict:
        with self._lock:
            session = self._get_session(session_id)
            command = _validate_command(payload, session.profile, session.control_mode, config=session.config)
            if session.state != "ready" and not (session.state == "ended" and command["action"] == "reset"):
                raise LiveError(409, "This live session cannot accept that command right now.")
            try:
                session.connection.send(command)
            except (EOFError, OSError):
                self._mark_exited(session, session.process.exitcode)
            else:
                session.state = "busy"
            return session.status()

    def frame(self, session_id: str) -> bytes | None:
        with self._lock:
            return self._get_session(session_id).frame

    def delete(self, session_id: str) -> None:
        with self._lock:
            session = self._get_session(session_id)
            self._stop(session)

    def _stop(self, session: _Session) -> None:
        self._session = None
        with suppress(OSError):
            session.connection.send(None)
        session.connection.close()
        session.process.join(timeout=1)
        if session.process.is_alive():
            session.process.terminate()
            session.process.join(timeout=1)
        if session.process.is_alive():
            session.process.kill()
            session.process.join()
        session.process.close()

    def _reap_idle(self) -> None:
        while not self._closed.wait(timeout=min(self._idle_timeout, 1)):
            with self._lock:
                session = self._session
                if session is not None and monotonic() - session.last_request >= self._idle_timeout:
                    self._stop(session)

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            if self._session is not None:
                self._stop(self._session)
        self._reaper.join()
