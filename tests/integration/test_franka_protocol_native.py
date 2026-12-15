"""Exercise a single dev reset and hold. The evaluation set remains unscored."""

from __future__ import annotations

import numpy as np
import pytest

import alpha_gym as gym
from alpha_gym.benchmarks.franka_dual_pnp_compose import protocol
from alpha_gym.benchmarks.reproducibility import file_sha256
from alpha_gym.evaluation import qualification

pytestmark = pytest.mark.requires_pybullet


def test_frozen_dev_case_and_hold():
    pytest.importorskip("pybullet")
    plan = protocol.population()[0]
    case = gym.resolve_case(protocol.PROTOCOL_ID, task="composition/" + plan.task_id, instance=0, split="dev")
    reference = qualification.verify()
    with gym.make_env(case) as env:
        obs, info = env.reset()
        assert info["manifest_sha256"] == file_sha256(qualification.REFERENCE)
        assert info["horizon"] == 20_000 and info["seed"] == plan.scene_seed
        assert tuple(obs["cameras"]) == protocol.CAMERAS
        assert obs["instruction"] == plan.task_name_en and info["control_step"] == 0
        assert qualification.qualify_reset(plan) == {
            "episode_id": plan.episode_id,
            "reset_sha256": info["reset_sha256"],
        }
        if qualification.engine_identity() == reference["engine"]:
            assert info["reset_sha256"] == reference["qualification"]["reset_sha256"][plan.episode_id]
        p = obs["proprioception"]
        assert p.shape == (16,) and env.action_spec.shape == (18,)
        _, _, terminated, truncated, measured = env.step(np.r_[p[:8], 20.0, p[8:], 20.0])
        assert not terminated and not truncated and not measured["success"]
        assert measured["control_step"] == 1
        assert measured["program"]["required_counts"] == [3] * 3
        with pytest.raises(ValueError):
            env.reset(seed=plan.scene_seed + 1)
