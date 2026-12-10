"""Run a local replay simulator in an isolated worker process."""

from __future__ import annotations

import argparse
import io
import logging
import os
from contextlib import redirect_stderr, redirect_stdout, suppress
from importlib import import_module
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .camera import ReplicaCADCamera
    from .maniskill_env import ManiSkillEnv
    from .table_env import TableEnv
    from .uplook_env import UplookEnv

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

    def __init__(self, profile: str, seed: int, control_mode: str = "joint", *, legacy: bool = False):
        import numpy as np
        from mani_skill import ASSET_DIR

        self.np = np
        self.profile = profile
        self.seed = seed
        self.control_mode = control_mode
        self.follow_camera: ReplicaCADCamera | None = None
        cameras: dict[str, Any] = {"camera_width": 480, "camera_height": 360}
        legacy_package = import_module("risegym") if legacy else None
        if not legacy:
            cameras["render_backend"] = os.environ.get("ALPHA_GYM_REPLAY_RENDER_BACKEND", "gpu")
        self.env: ManiSkillEnv | TableEnv | UplookEnv
        if profile == "tabletop":
            table_module = legacy_package or import_module(".table_env", __package__)
            self.env = table_module.TableEnv(max_episode_steps=1000, **cameras)
        elif profile == "uplook":
            if not (ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").is_file():
                raise FileNotFoundError(
                    "Uplook requires YCB assets. Run python -m mani_skill.utils.download_asset ycb."
                )
            uplook_module = legacy_package or import_module(".uplook_env", __package__)
            self.env = uplook_module.UplookEnv(seed=seed, max_episode_steps=-1, **cameras)
        else:
            if not (ASSET_DIR / "scene_datasets/replica_cad_dataset/configs/scenes").is_dir():
                raise FileNotFoundError(
                    "Fetch requires ReplicaCAD assets. "
                    "Run python -m mani_skill.utils.download_asset ReplicaCAD."
                )
            maniskill_module = legacy_package or import_module(".maniskill_env", __package__)
            # Pin the lightest ordinary ReplicaCAD apartment and reuse it on reset.
            self.env = maniskill_module.ManiSkillEnv(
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
                from .camera import ReplicaCADCamera

                self.follow_camera = ReplicaCADCamera(self._simulator.unwrapped)
            if control_mode == "ee":
                self.ee_control = _EndEffectorControl(self._simulator.unwrapped.agent)
        except Exception:
            self.close()
            raise

    def reset(self) -> None:
        if self.profile == "uplook":
            cast("UplookEnv", self.env).setup_scene(seed=self.seed, hold_arm_pose=self.control_mode == "ee")
        else:
            self.env.reset(seed=self.seed)
        if self.follow_camera is not None:
            self.follow_camera.reset()
        arm_slice = self.env.action_slices["arm"]
        action_space = self._simulator.action_space
        self.arm_low = action_space.low[arm_slice]
        self.arm_high = action_space.high[arm_slice]
        arm_position = self.env.get_arm_joint_positions()
        self.arm_target = self.np.clip(arm_position, self.arm_low, self.arm_high).astype(self.np.float32)
        self.gripper_target = 1.0
        self.ended = False
        self.task_success = False

    @property
    def _simulator(self) -> Any:
        # Gym's generic Env interface does not describe ManiSkill's extensions.
        return self.env.env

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
            self.arm_target[joint] = self.np.clip(target, self.arm_low[joint], self.arm_high[joint])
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
            robot_action = self.np.zeros(self._simulator.action_space.shape, dtype=self.np.float32)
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
            robot_action = cast("TableEnv | UplookEnv", self.env).build_action(
                arm=self.arm_target, gripper=self.gripper_target
            )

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
        frame = self.follow_camera.render() if self.follow_camera is not None else self._simulator.render()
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


def _run_worker(
    connection: Connection, profile: str, seed: int, control_mode: str = "joint", *, legacy: bool = False
) -> None:
    robot = None
    try:
        from PIL import Image

        if profile == "fetch":
            import sapien

            # ReplicaCAD needs more descriptor capacity than SAPIEN's default.
            sapien.render.set_global_config(max_num_materials=512, max_num_textures=1024)
        robot = _LiveRobot(profile, seed, control_mode, legacy=legacy)
        while True:
            with io.BytesIO() as image:
                frame = Image.fromarray(robot.get_rgb())
                frame.thumbnail((640, 640))
                frame.save(image, format="JPEG", quality=85)
                packet: tuple = ("ended" if robot.ended else "ready", image.getvalue(), None)
                if profile == "tabletop":
                    packet += (
                        {
                            "taskId": "PickCube-v1",
                            "instruction": "Pick up the cube and place it at the goal.",
                            "objectives": [
                                {"label": "Cube at goal with the arm stationary", "done": robot.task_success},
                            ],
                            "success": robot.task_success,
                        },
                    )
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
            message = f"Install the maniskill-replay extra in the worker Python environment. {message}"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("descriptor", type=int)
    parser.add_argument("profile", choices=("tabletop", "uplook", "fetch"))
    parser.add_argument("seed", type=int)
    parser.add_argument("control_mode", choices=("joint", "ee"))
    args = parser.parse_args()
    _run_worker(Connection(args.descriptor), args.profile, args.seed, args.control_mode)


if __name__ == "__main__":
    main()
