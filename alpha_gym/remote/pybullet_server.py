"""Run a fixed registered PyBullet task through five synchronous RPCs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import signal
import threading
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from alpha_gym.benchmarks import get
from alpha_gym.benchmarks._spec import make_backend
from alpha_gym.benchmarks.flexiv_rearrange.spec import TASK_ID as FLEXIV
from alpha_gym.benchmarks.franka_dual_pnp.spec import TASK_ID as FRANKA
from alpha_gym.remote.mapping import to_wire
from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY, decode_joint_command
from alpha_gym.simulations.runtime_v2 import ActionCommand

from .codec import Record
from .server import serve


class PyBulletProvider:
    def __init__(
        self, task_id: str = FRANKA, *, horizon: int | None = None, control_mode: str = "cartesian"
    ) -> None:
        if control_mode not in {"cartesian", "position", "velocity"}:
            raise ValueError("unsupported control mode")
        self.spec = get(task_id)
        if self.spec.task_id not in {FRANKA, FLEXIV}:
            raise ValueError("only the two registered PyBullet tasks are supported")
        if self.spec.task_id != FRANKA and control_mode != "cartesian":
            raise ValueError("explicit joint modes currently support the Franka backend")
        self.control_mode = control_mode
        self.horizon = self.spec.horizon if horizon is None else horizon
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        self.env: Any = None
        self._build(0)

    def _build(self, seed: int) -> None:
        self.close()
        self.env = make_backend(
            self.spec,
            sim_kwargs_override={
                "seed": seed,
                "max_episode_steps": self.horizon,
            },
        )
        self.runtime = self.env.runtime
        self.world = getattr(self.runtime, "world", self.runtime)

    def describe(self) -> dict[str, Any]:
        franka = self.spec.task_id == FRANKA
        action = {
            "contract": self.spec.metadata["action_contract"],
            "frame": "world" if franka else "ee",
            "dim": 14 if franka else 20,
            "arm_order": ("left", "right") if franka else ("right", "left"),
            "translation_unit": "m",
            "rotation": "rotvec_rad" if franka else "rot6d",
            "gripper_unit": "m" if franka else "normalized_0_closed_1_open",
        }
        if self.control_mode in {"position", "velocity"}:
            action = {
                "contract": JOINT_POSITION if self.control_mode == "position" else JOINT_VELOCITY,
                "frame": "joint",
                "dim": 18,
                "arm_order": ("left", "right"),
                "joint_unit": "rad" if self.control_mode == "position" else "rad/s",
                "gripper_unit": "m",
                "gripper_force_unit": "N",
                "per_arm_layout": ("joint_1..7", "width", "force_limit"),
            }
        physics = self.world.config.physics
        return {
            "backend": "pybullet",
            "scene": self.spec.task_id,
            "action": action,
            "robot_names": self.runtime.robot_names,
            "entity_names": self.runtime.entity_names,
            "joint_names": {
                name: tuple(
                    joint
                    for joint, index in self.world.robots[name].joint_index.items()
                    if index in self.world.robots[name].arm_joint_ids
                )
                if franka
                else self.world.robots[name].arm_joint_names
                for name in self.runtime.robot_names
            },
            "state_units": {"position": "m", "joint_position": "rad", "quaternion": "wxyz"},
            "cameras": {
                "base_0_rgb": {
                    "width": self.world.config.camera_width,
                    "height": self.world.config.camera_height,
                    "rgb_dtype": "uint8",
                    "depth_dtype": "float32",
                    "depth_unit": "m",
                    "invalid_depth": 0,
                }
            },
            "physics_dt": 1.0 / physics.sim_hz,
            "control_dt": 1.0 / physics.control_hz,
            "substeps_per_control": physics.substeps_per_control,
            "horizon": self.horizon,
            "capabilities": {"snapshot": False, "realtime": False, "contacts": "global_pairs"},
            "versions": {
                name: importlib.metadata.version(name)
                for name in (
                    "alpha_gym",
                    "pybullet",
                    "numpy",
                    "grpcio",
                    "protobuf",
                )
            },
            "server_pid": os.getpid(),
        }

    def _states(self) -> dict[str, Any]:
        return {
            "robots": {name: to_wire(self.runtime.robot_state(name)) for name in self.runtime.robot_names},
            "entities": {
                name: to_wire(self.runtime.entity_state(name)) for name in self.runtime.entity_names
            },
            "contacts": to_wire(self.runtime.contacts()),
        }

    def reset(self, seed: int) -> dict[str, Any]:
        self._build(seed)
        observation = self.env.reset(seed=seed)
        return {"observation": to_wire(observation), **self._states()}

    def validate_action(self, values: np.ndarray, contract: str, frame: str) -> None:
        command = ActionCommand(values, contract, cast(Literal["world", "base", "ee", "joint"], frame))
        if self.control_mode in {"position", "velocity"}:
            spec = self.describe()["action"]
            if contract != spec["contract"]:
                raise ValueError("action contract differs from the configured controller")
            decode_joint_command(command, maximum_force_n=self.world.config.max_gripper_force_n)
        elif self.spec.task_id == FRANKA:
            from alpha_gym.simulations.pybullet.action import decode_action

            decode_action(command)
        else:
            from alpha_gym.simulations.pybullet.flexiv_umi_action import decode_umi_action

            decode_umi_action(command)

    def step(self, values: np.ndarray, contract: str, frame: str) -> dict[str, Any]:
        command = ActionCommand(values, contract, cast(Literal["world", "base", "ee", "joint"], frame))
        result = self.runtime.step(command)
        return {"result": to_wire(result), **self._states()}

    def render(self, camera: str) -> Record:
        return to_wire(self.runtime.render(camera))

    def clock(self) -> tuple[int, int, float]:
        return (
            self.world.control_step,
            self.world.physics_step,
            self.world.physics_step / self.world.config.physics.sim_hz,
        )

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None


def _registered_task_id(value: str) -> str:
    try:
        return get(value).task_id
    except KeyError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=FRANKA, choices=(FRANKA, FLEXIV), type=_registered_task_id)
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--control-mode", choices=("cartesian", "position", "velocity"), default="cartesian")
    parser.add_argument("--ready-file", type=Path, help="write bound endpoint after initialization")
    args = parser.parse_args()
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())

    def ready(port: int, boot_id: str) -> None:
        info = {"endpoint": f"127.0.0.1:{port}", "boot_id": boot_id, "pid": os.getpid()}
        if args.ready_file:
            args.ready_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.ready_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(info) + "\n")
            temporary.replace(args.ready_file)
        print(json.dumps({"ready": True, **info}), flush=True)

    serve(
        lambda: PyBulletProvider(args.task, horizon=args.horizon, control_mode=args.control_mode),
        f"127.0.0.1:{args.port}",
        ready=ready,
        stop=stop,
    )


if __name__ == "__main__":
    main()
