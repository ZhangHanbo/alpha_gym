"""Opt-in registration for the frozen Autolife furniture rearrangement benchmark."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np

from alpha_gym.benchmarks import REGISTRY, SuccessSpec, TaskSpec, register, success_registry
from alpha_gym.simulations.base import ControllerLayout, EmbodimentSpec
from alpha_gym.simulations.embodiments import REGISTRY as EMBODIMENTS
from alpha_gym.simulations.isaac.mobile_push.contract import (
    ACTION_CONTRACT,
    ACTION_DIM,
    BACKEND,
    DEFAULT_CAMERA,
    DIAGNOSTIC_HORIZON,
    DOF_NAMES,
    JOINT_COUNT,
    ROBOT_NAME,
    TASK_ID,
)
from alpha_gym.simulations.runtime_registry import RuntimeFactorySpec, register_runtime
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError

if TYPE_CHECKING:
    from alpha_gym.remote.runtime import RemoteRuntimeV2

RUNTIME_ID = "mobile_push.isaacsim.v2"
SUCCESS_NAME = "mobile_push_stable_terminal_v1"


def _autolife_spec() -> EmbodimentSpec:
    return EmbodimentSpec(
        name=ROBOT_NAME,
        urdf_path="",
        base_link="Link_Ground_Vehicle",
        ee_link="Link_Right_Wrist_Lower_to_Gripper",
        controller_layout=ControllerLayout(
            name=ACTION_CONTRACT,
            slices={"position_targets": (0, JOINT_COUNT), "velocity_targets": (JOINT_COUNT, ACTION_DIM)},
            action_dim=ACTION_DIM,
        ),
        extras={"asset_format": "usd", "dof_names": DOF_NAMES},
    )


def _action(values: np.ndarray) -> ActionCommand:
    command = ActionCommand(values, ACTION_CONTRACT, "joint")
    if command.values.shape != (ACTION_DIM,):
        raise RuntimeContractError(f"Autolife action requires {ACTION_DIM} values")
    return command


def _build_runtime(
    *,
    backend: str,
    endpoint: str,
    instance_id: str,
    archive_sha256: str,
    seed: int = 0,
    max_episode_steps: int | None = None,
    timeout: float = 30.0,
) -> RemoteRuntimeV2:
    from alpha_gym.remote import connect

    if not instance_id or not re.fullmatch(r"[0-9a-f]{64}", archive_sha256):
        raise ValueError("MobilePush requires the instance ID and lowercase manifest SHA-256")
    if not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative int64")
    runtime = connect(endpoint, timeout=timeout)
    try:
        descriptor = runtime.client.descriptor
        expected = {
            "backend": backend,
            "scene": TASK_ID,
            "instance_id": instance_id,
            "archive_sha256": archive_sha256,
        }
        for key, value in expected.items():
            if descriptor.get(key) != value:
                raise RuntimeContractError(f"MobilePush server descriptor has unexpected {key}")
        if tuple(descriptor["robot_names"]) != (ROBOT_NAME,):
            raise RuntimeContractError("MobilePush server robot name mismatch")
        action = descriptor["action"]
        if (action["contract"], action["frame"], action["dim"]) != (ACTION_CONTRACT, "joint", ACTION_DIM):
            raise RuntimeContractError("MobilePush server action contract mismatch")
        if tuple(descriptor["joint_names"][ROBOT_NAME]) != DOF_NAMES:
            raise RuntimeContractError("MobilePush server DOF order mismatch")
        if max_episode_steps is not None and descriptor["horizon"] != max_episode_steps:
            raise RuntimeContractError("MobilePush max_episode_steps must match the server horizon")
    except Exception:
        # A mismatched server may be running a different task for another caller.
        runtime.client.channel.close()
        raise
    return runtime


def _terminal_success(_obs: dict[str, Any], info: dict[str, Any], _extras: dict[str, Any]) -> bool:
    success = info.get("task_success")
    if info.get("task_success_evaluated") is not True or not isinstance(success, bool):
        raise success_registry.MissingSuccessInputError("MobilePush requires a completed terminal evaluation")
    return success


SPEC = TaskSpec(
    task_id=TASK_ID,
    direction="mobile",
    embodiment_name=ROBOT_NAME,
    implementation_status="implemented",
    sim_backend=BACKEND,
    runtime_id=RUNTIME_ID,
    success=SuccessSpec(name=SUCCESS_NAME),
    horizon=DIAGNOSTIC_HORIZON,
    tier="long_horizon",
    contact_richness="dense",
    prehensile="non_prehensile",
    mobile_base="wheeled",
    bimanual="bimanual",
    metadata={"benchmark_version": "v1", "evaluation_ready": False, "action_contract": ACTION_CONTRACT},
)


def register_mobile_push() -> None:
    """Make the optional Isaac task available to the normal benchmark factories."""
    if TASK_ID in REGISTRY:
        return
    EMBODIMENTS[ROBOT_NAME] = _autolife_spec
    success_registry.register(SUCCESS_NAME, _terminal_success)
    register_runtime(
        RuntimeFactorySpec(
            runtime_id=RUNTIME_ID,
            api_version=2,
            supported_backends=(BACKEND,),
            build_runtime=_build_runtime,
            action_adapter=_action,
            primary_robot=ROBOT_NAME,
            default_camera=DEFAULT_CAMERA,
        )
    )
    register(SPEC)


__all__ = ["ACTION_CONTRACT", "TASK_ID", "register_mobile_push"]
