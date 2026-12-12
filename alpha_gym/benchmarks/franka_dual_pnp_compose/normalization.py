"""Training-only actuator normalization; evaluation data never fit statistics."""

from __future__ import annotations

import numpy as np

from alpha_gym.simulations.controllers import JOINT_ACTION_DIM


def training_sums(episode_statistics: list[dict]) -> dict:
    train = [row for row in episode_statistics if row["split"] == "train"]
    return {
        "train_actions": sum(int(row["actions"]) for row in train),
        "train_action_sum": sum(
            (np.asarray(row["action_sum"], dtype=np.float64) for row in train), np.zeros(JOINT_ACTION_DIM)
        ).tolist(),
        "train_action_square_sum": sum(
            (np.asarray(row["action_square_sum"], dtype=np.float64) for row in train),
            np.zeros(JOINT_ACTION_DIM),
        ).tolist(),
    }


def training_normalizer(manifests: list[dict]) -> dict:
    count = sum(int(row["train_actions"]) for row in manifests)
    if count == 0:
        return {"fit_split": "train", "count": 0, "status": "no_training_samples"}
    total = np.sum([row["train_action_sum"] for row in manifests], axis=0, dtype=np.float64)
    square = np.sum([row["train_action_square_sum"] for row in manifests], axis=0, dtype=np.float64)
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean**2, 0))
    constant = std <= 1e-8
    return {
        "fit_split": "train",
        "count": count,
        "status": "fitted",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": np.where(constant, 1.0, std).tolist(),
        "constant_dimensions": np.flatnonzero(constant).tolist(),
    }
