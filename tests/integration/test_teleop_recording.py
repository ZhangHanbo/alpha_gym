"""End-to-end teleop record loop using the ScriptedReplayDriver.

Doesn't require any sim — uses a tiny in-process Env stub. Verifies the
record_episode → save → load round trip emits an identically-sized dataset.
"""

import numpy as np
import pytest

from alpha_gym.baselines.dataset_io import Episode, AlphaGymDataset
from alpha_gym.baselines.teleop import ScriptedReplayDriver, record_episode


class _StubEnv:
    """Minimal env that records actions and returns scripted observations."""

    def __init__(self, qdim: int = 7, adim: int = 8, max_steps: int = 4):
        self.qdim = qdim
        self.adim = adim
        self.max_steps = max_steps
        self.t = 0

    def reset(self, seed: int = 0):
        self.t = 0
        return {"qpos": np.zeros(self.qdim, dtype=np.float32)}

    def step(self, action):
        self.t += 1
        obs = {"qpos": np.full(self.qdim, float(self.t), dtype=np.float32)}
        terminated = self.t >= self.max_steps
        return obs, 1.0 if terminated else 0.0, terminated, False, {}


def test_record_episode_roundtrip(tmp_path):
    # Step 1: write a seed dataset.
    src = tmp_path / "seed"
    seed_ds = AlphaGymDataset(root=src)
    seed_ds.add(Episode(
        qpos=np.zeros((4, 7), dtype=np.float32),
        action=np.tile(np.array([0.1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32), (4, 1)),
        rewards=np.zeros(4, dtype=np.float32),
    ))
    seed_ds.save()

    # Step 2: replay through the driver into a stub env.
    drv = ScriptedReplayDriver(src=src, action_dim=8)
    out = tmp_path / "out"
    ep = record_episode(_StubEnv(qdim=7, adim=8, max_steps=4),
                        drv, max_steps=10, out_root=out)
    assert ep.length == 4
    assert ep.action.shape == (4, 8)

    # Step 3: load + verify
    loaded = AlphaGymDataset.load(out)
    assert len(loaded.episodes) == 1
    np.testing.assert_allclose(loaded.episodes[0].action, ep.action)
