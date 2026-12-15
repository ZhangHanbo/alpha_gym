"""Shared identity and stock R1Pro action contract for the 2026 challenge."""

from dataclasses import dataclass

import numpy as np

VERSION = "v3.9.3-post2"
REVISION = "a8247a8cc1633fe1ca0cc66aa07243d46c64f155"
SCENE = "benchmark.behavior_1k"
WRAPPER = "omnigibson.eval.wrappers.RGBDFullResWrapper"
ROBOT = "robot_r1"
ACTION_CONTRACT = "behavior_2026_r1pro_native_v1"
ACTION_FRAME = "joint"
ACTION_COMPONENTS = (
    "base_forward",
    "base_lateral",
    "base_yaw",
    *(f"torso_{index}" for index in range(1, 5)),
    *(f"left_arm_{index}" for index in range(1, 8)),
    "left_gripper",
    *(f"right_arm_{index}" for index in range(1, 8)),
    "right_gripper",
)
ACTION_UNITS = ("normalized",) * 3 + ("rad",) * 11 + ("normalized",) + ("rad",) * 7 + ("normalized",)
ACTION_DIM = len(ACTION_COMPONENTS)
CAMERAS = ("head", "left_wrist", "right_wrist")


@dataclass(frozen=True)
class Case:
    task: str
    split: str
    instance: int

    def __post_init__(self):
        if not isinstance(self.task, str) or self.task not in TASKS:
            raise ValueError(f"Unknown 2026 BEHAVIOR-1K task: {self.task!r}")
        if self.split not in {"train", "public_test"}:
            raise ValueError("BEHAVIOR-1K split must be 'train' or 'public_test'")
        if type(self.instance) is not int or self.instance < 0:
            raise ValueError("BEHAVIOR-1K requires a nonnegative native instance index")
        if self.split == "train":
            from alpha_gym.catalog import list_instances

            if self.instance not in list_instances("behavior_1k", task=self.task, split=self.split):
                raise ValueError("Unknown BEHAVIOR training instance for the selected activity")
        if self.split == "public_test" and self.instance >= 20:
            raise ValueError("BEHAVIOR-1K public_test instance indices are 0 through 19")

    def identity(self) -> dict:
        return {"task": self.task, "split": self.split, "instance": self.instance}


def validate_seed(seed: int | None) -> None:
    if seed is not None and (type(seed) is not int or seed != 0):
        raise ValueError("The BEHAVIOR-1K challenge evaluator uses seed 0")


def native_action(values: np.ndarray) -> np.ndarray:
    action = np.asarray(values)
    if action.shape != (ACTION_DIM,) or action.dtype.kind not in "fiu":
        raise ValueError(f"BEHAVIOR-1K requires a real action vector of shape ({ACTION_DIM},)")
    with np.errstate(over="ignore", invalid="ignore"):
        action = action.astype(np.float32, copy=True)
    if not np.isfinite(action).all():
        raise ValueError("BEHAVIOR-1K actions must be finite float32 values")
    return action


def _tasks():
    from alpha_gym.catalog import list_tasks

    return tuple(list_tasks("behavior_1k"))


TASKS = _tasks()
