"""Client for a stock 2026 BEHAVIOR-1K evaluation case."""

from __future__ import annotations

import numpy as np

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

from ._contract import ActionSpec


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
        except Exception:
            self._client.channel.close()
            raise

    def _observation(self, observation: dict) -> dict:
        self._frames = {name: dict(frame) for name, frame in observation["cameras"].items()}
        return observation

    def reset(self, *, seed: int | None = None) -> tuple[dict, dict]:
        validate_seed(seed)
        self._frames.clear()
        payload = self._client.reset(seed=0)
        return self._observation(payload["observation"]), payload["info"]

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        from alpha_gym.remote.mapping import from_wire

        values = native_action(action)
        payload = self._client.step(values, contract=ACTION_CONTRACT, frame=ACTION_FRAME)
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
