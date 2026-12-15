"""Client for a stock 2026 BEHAVIOR-1K evaluation case."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from alpha_gym.core.contracts import ActionSpec, EnvCapabilities
from alpha_gym.envs._remote import propagate_step_error, reset_provenance
from alpha_gym.simulations.isaac.behavior_challenge import (
    ACTION_COMPONENTS,
    ACTION_CONTRACT,
    ACTION_DIM,
    ACTION_FRAME,
    ACTION_UNITS,
    CAMERAS,
    REVISION,
    SCENE,
    TASKS,
    WRAPPER,
    Case,
    native_action,
    validate_seed,
)
from alpha_gym.simulations.isaac.behavior_challenge.mobile import MOBILE_CONTRACT, encode_action


def list_tasks(**options) -> list[str]:
    if options:
        raise TypeError(f"The frozen BEHAVIOR-1K catalog takes no options, got {sorted(options)}")
    return list(TASKS)


class BehaviorEnv:
    action_spec = ActionSpec(
        ACTION_CONTRACT, (ACTION_DIM,), "float32", ACTION_FRAME, ACTION_COMPONENTS, ACTION_UNITS
    )
    camera_names = CAMERAS
    default_camera = "head"

    def __init__(self, case: Case, *, endpoint: str, timeout: float) -> None:
        from alpha_gym.remote import Client

        self._client = Client(endpoint, timeout=timeout)
        self._frames: dict[str, dict] = {}
        self._mobile_sample: dict | None = None
        try:
            descriptor = self._client.descriptor
            expected = {
                "backend": "isaacsim",
                "scene": SCENE,
                **case.identity(),
                "revision": REVISION,
                "wrapper": WRAPPER,
                "observation_cameras": CAMERAS,
            }
            for field, value in expected.items():
                if descriptor.get(field) != value:
                    raise ValueError(f"BEHAVIOR-1K server descriptor has unexpected {field}")
            action = descriptor["action"]
            if (
                action["contract"],
                action["dim"],
                action["frame"],
                action["dtype"],
                tuple(action["components"]),
                tuple(action["units"]),
            ) != (ACTION_CONTRACT, ACTION_DIM, ACTION_FRAME, "float32", ACTION_COMPONENTS, ACTION_UNITS):
                raise ValueError("BEHAVIOR-1K server action contract differs from the stock R1Pro layout")
            self._mobile_spec = descriptor.get("mobile_control")
            if self._mobile_spec is not None and self._mobile_spec.get("contract") != MOBILE_CONTRACT:
                raise ValueError("BEHAVIOR-1K server mobile control contract is unsupported")
        except Exception:
            self._client.channel.close()
            raise

    def _observation(self, observation: dict) -> dict:
        sample = observation.get("r1pro_control_sample")
        if self._mobile_spec is not None and not isinstance(sample, dict):
            raise ValueError("BEHAVIOR-1K omitted the declared measured R1Pro control sample")
        self._mobile_sample = sample
        self._frames = {name: dict(frame) for name, frame in observation["cameras"].items()}
        return {key: value for key, value in observation.items() if key != "r1pro_control_sample"}

    @property
    def mobile_control_spec(self) -> dict | None:
        return deepcopy(self._mobile_spec)

    @property
    def capabilities(self) -> EnvCapabilities:
        available = (
            self._mobile_spec is not None
            and self._mobile_sample is not None
            and not self._client.failed
            and not self._client.closed
        )
        return EnvCapabilities(robot_state=available, mobile_control=available)

    def _control_sample(self) -> tuple[dict, dict]:
        if self._mobile_spec is None:
            raise NotImplementedError("Start the stock BEHAVIOR-1K server with --mobile-control")
        if self._mobile_sample is None or self._client.failed or self._client.closed:
            raise RuntimeError("BEHAVIOR-1K needs an active measured control sample")
        return self._mobile_spec, self._mobile_sample

    def robot_state(self, name: str) -> dict:
        _, sample = self._control_sample()
        if name not in sample["states"]:
            raise ValueError(f"Unknown stock BEHAVIOR-1K robot link {name!r}")
        return deepcopy(sample["states"][name])

    def encode_mobile_action(self, **command) -> np.ndarray:
        spec, sample = self._control_sample()
        return encode_action(spec, sample, **command)

    def reset(self, *, seed: int | None = None) -> tuple[dict, dict]:
        validate_seed(seed)
        self._frames.clear()
        self._mobile_sample = None
        payload = self._client.reset(seed=0)
        return self._observation(payload["observation"]), {
            **reset_provenance(self._client),
            **payload["info"],
        }

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        from alpha_gym.remote import RemoteError
        from alpha_gym.remote.mapping import from_wire

        values = native_action(action)
        try:
            payload = self._client.step(values, contract=ACTION_CONTRACT, frame=ACTION_FRAME)
        except RemoteError as error:
            propagate_step_error(error)
            raise
        result = from_wire(payload["result"])
        return (
            self._observation(result.observation),
            result.reward,
            result.terminated,
            result.truncated,
            result.info,
        )

    def render(self, camera: str) -> dict:
        if camera not in self.camera_names:
            raise ValueError(f"Unknown BEHAVIOR-1K camera {camera!r}")
        if self._client.failed or self._client.closed or not self._frames:
            raise RuntimeError("BEHAVIOR-1K needs an active reset or step observation before rendering")
        return dict(self._frames[camera])

    def close(self) -> None:
        self._frames.clear()
        self._mobile_sample = None
        if self._client.episode_id:
            self._client.close()
        elif not self._client.closed:
            self._client.channel.close()
            self._client.closed = True


def make(
    *, task: str | None, split: str, instance: int, endpoint: str, timeout: float = 120.0
) -> BehaviorEnv:
    if task is None:
        raise ValueError("BEHAVIOR-1K requires an explicit task from list_tasks()")
    return BehaviorEnv(Case(task, split, instance), endpoint=endpoint, timeout=timeout)
