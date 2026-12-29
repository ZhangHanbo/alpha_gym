"""Controller-aligned action batches for PyTorch and Hive ACT.

The training archive retains the original sensor frames. This adapter reproduces
the existing LIBERO policy input, and uses robot-relative measurements and
native camera orientation on mobile platforms. No action is resampled.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

import numpy as np

from ..execution.observations import CAMERAS, public_measurements
from ..harness.providers.inference import policy_input


@dataclass(frozen=True)
class ActionLayout:
    robot: str
    contract: str
    fps: int
    cameras: tuple[str, ...]
    size: tuple[int, int]
    states: int
    actions: int

    def hive_spec(self):
        """Optional conversion. Keep the measured simulator rate, including 20 Hz LIBERO."""
        spec = import_module("hive.data.spec").DatasetSpec
        return spec(
            name=self.robot,
            repo_id=f"rua/{self.robot}",
            fps=self.fps,
            camera_keys=self.cameras,
            image_size=self.size,
            state_key="state",
            action_key="actions",
            state_dim=self.states,
            action_dim=self.actions,
        )


def _inputs(robot, obs):
    state = public_measurements(robot, obs["proprioception"])
    if robot in ("libero_classic", "libero_pro"):
        features = policy_input({**obs, "proprioception": state})
        return features["state"], {k: features[k] for k in ("image", "wrist_image")}
    if robot == "robocasa365":
        state = np.concatenate(
            [
                state["end_effector_position_relative"],
                state["end_effector_rotation_relative"],
                state["gripper_qpos"],
            ]
        )
    return np.asarray(state, np.float32), {k: obs["cameras"][k]["rgb"] for k in CAMERAS[robot]}


def layout(episode):
    state, cameras = _inputs(episode.robot, episode.observation(0))
    sizes = {image.shape[:2] for image in cameras.values()}
    rate = episode.control_hz
    if len(sizes) != 1 or not rate or int(rate) != rate or rate < 1:
        raise ValueError("Hive requires one image size and an integer control rate")
    return ActionLayout(
        episode.robot,
        episode.contract,
        int(rate),
        tuple(cameras),
        sizes.pop(),
        len(state),
        episode.action_dim,
    )


def collate(samples, spec, horizon, *, embed=None):
    """Return B,T,C,H,W RGB, robot state, prompts, action targets and a right-padding mask.

    Pass a frozen text encoder as embed(list_of_prompts) for a text-conditioned policy.
    Tool arguments are available separately for policies that condition on the active skill.
    The mask and targets are kept out of the observation dictionary.
    """
    if type(horizon) is not int or not 1 <= horizon <= 4096 or not samples:
        raise ValueError("Expected a nonempty minibatch and positive bounded horizon")
    torch = import_module("torch")
    states, prompts, calls = [], [], []
    views: dict[str, list] = {k: [] for k in spec.cameras}
    actions = np.zeros((len(samples), horizon, spec.actions), np.float32)
    pad = np.ones((len(samples), horizon), bool)
    for i, sample in enumerate(samples):
        current = sample["input"]
        obs = current["observation"]
        state, cameras = _inputs(spec.robot, obs)
        if state.shape != (spec.states,) or tuple(cameras) != spec.cameras:
            raise ValueError("Incompatible state or camera keys")
        for name, rgb in cameras.items():
            if rgb.dtype != np.uint8 or rgb.shape != (*spec.size, 3):
                raise ValueError("Incompatible image")
            views[name].append(rgb)
        y = sample["target"]
        if (
            not 1 <= len(y) <= horizon
            or y.shape != (len(y), spec.actions)
            or obs["step"] != sample["step"]
            or not np.isfinite(y).all()
        ):
            raise ValueError("Invalid native action window")
        actions[i, : len(y)] = y
        pad[i, : len(y)] = False
        states.append(state)
        prompts.append(obs["instruction"])
        calls.append(current["call"])
    obs_batch = {
        name: torch.from_numpy(np.stack(values)).permute(0, 3, 1, 2).unsqueeze(1)
        for name, values in views.items()
    }
    obs_batch["state"] = torch.from_numpy(np.stack(states)).unsqueeze(1)
    batch = dict(
        obs=obs_batch,
        actions=torch.from_numpy(actions),
        action_is_pad=torch.from_numpy(pad),
        task=prompts,
        tool=calls,
    )
    if embed is not None:
        features = torch.as_tensor(embed(prompts), dtype=torch.float32)
        if features.ndim != 2 or features.shape[0] != len(samples) or not torch.isfinite(features).all():
            raise ValueError("Expected one finite text vector per prompt")
        batch["task_emb"] = features
    return batch


def batches(dataset, *, batch_size=8, horizon=16, rank=0, workers=1, embed=None):
    """Read aligned, non-overlapping windows once per epoch, without crossing controller boundaries."""
    if (
        not all(type(i) is int for i in (rank, workers, batch_size))
        or not 0 <= rank < workers
        or batch_size < 1
    ):
        raise ValueError("Invalid batch partition")
    if type(horizon) is not int or not 1 <= horizon <= 4096:
        raise ValueError("Invalid horizon")
    buffer: list[dict] = []
    spec = None
    for index in range(rank, len(dataset), workers):
        with dataset.open(index) as episode:
            current = layout(episode)
            if buffer and current != spec:
                yield spec, collate(buffer, spec, horizon, embed=embed)
                buffer.clear()
            spec = current
            for sample in episode.action_windows(horizon):
                buffer.append(sample)
                if len(buffer) == batch_size:
                    yield spec, collate(buffer, spec, horizon, embed=embed)
                    buffer.clear()
    if buffer:
        yield spec, collate(buffer, spec, horizon, embed=embed)
