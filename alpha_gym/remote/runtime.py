"""Runtime V2 proxy with named state reads from the latest synchronous reply."""

from collections.abc import Mapping
from typing import Any

from alpha_gym.remote.mapping import from_wire
from alpha_gym.simulations.runtime_v2 import (
    ActionCommand,
    CameraFrame,
    Contact,
    EntityState,
    RobotState,
    StepResult,
)

from .client import Client, RemoteError


class RemoteRuntimeV2:
    def __init__(self, endpoint: str, *, timeout: float = 30.0, reset_timeout: float | None = None) -> None:
        self.client = Client(endpoint, timeout=timeout, reset_timeout=reset_timeout)

    @property
    def robot_names(self) -> tuple[str, ...]:
        return tuple(self.client.descriptor["robot_names"])

    @property
    def entity_names(self) -> tuple[str, ...]:
        return tuple(self.client.descriptor["entity_names"])

    def _payload(self) -> dict[str, Any]:
        self.client._ensure_usable()
        if self.client.payload is None:
            raise RemoteError("NOT_RESET", "reset before reading states")
        return self.client.payload

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if options:
            raise NotImplementedError("remote reset supports seed and empty options only")
        payload = self.client.reset(seed=0 if seed is None else seed)
        return from_wire(payload["observation"])

    def step(self, command: ActionCommand) -> StepResult:
        payload = self.client.step(command.values, contract=command.contract, frame=command.frame)
        return from_wire(payload["result"])

    def robot_state(self, name: str) -> RobotState:
        return from_wire(self._payload()["robots"][name])

    def entity_state(self, name: str) -> EntityState:
        return from_wire(self._payload()["entities"][name])

    def contacts(self) -> tuple[Contact, ...]:
        payload = self._payload()
        if self.client.descriptor.get("capabilities", {}).get("contacts") == "unsupported":
            raise NotImplementedError("this provider does not expose contact records")
        return from_wire(payload["contacts"])

    def render(self, camera: str = "base_0_rgb") -> CameraFrame:
        return from_wire(self.client.render(camera))

    def get_state(self) -> dict[str, Any]:
        raise NotImplementedError("remote snapshots are outside protocol v1")

    def set_state(self, state: Mapping[str, Any]) -> None:
        raise NotImplementedError("remote snapshots are outside protocol v1")

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "RemoteRuntimeV2":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.client.__exit__(exc_type, exc, tb)


def connect(endpoint: str, *, timeout: float = 30.0, reset_timeout: float | None = None) -> RemoteRuntimeV2:
    return RemoteRuntimeV2(endpoint, timeout=timeout, reset_timeout=reset_timeout)
