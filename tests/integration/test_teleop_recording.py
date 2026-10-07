"""Teleop collection through the ONE validated path (TeleopGenerator+Recorder).

No sim needed — a stub backend is injected via `backend_factory`. Verifies
the full loop: driver replay → rollout → validation → provenance tagging →
LeRobot v2 round trip. (The old bare `record_episode` helper bypassed
validation and provenance; it was deleted.)
"""

import numpy as np

from alpha_gym.baselines.data_gen.generators import TeleopGenerator
from alpha_gym.baselines.data_gen.recorder import Recorder
from alpha_gym.baselines.dataset_io import AlphaGymDataset, Episode
from alpha_gym.baselines.teleop import ScriptedReplayDriver
from alpha_gym.benchmarks._spec import TaskSpec


class _StubBackend:
    """Minimal backend: records actions, returns scripted observations."""

    def __init__(self, qdim: int = 7, max_steps: int = 4):
        self.qdim = qdim
        self.max_steps = max_steps
        self.t = 0

    def reset(self, seed=None, **kwargs):
        self.t = 0
        return {"qpos": np.zeros(self.qdim, dtype=np.float32)}

    def step(self, action):
        self.t += 1
        obs = {"qpos": np.full(self.qdim, float(self.t), dtype=np.float32)}
        terminated = self.t >= self.max_steps
        return obs, 1.0 if terminated else 0.0, terminated, False, {}

    def close(self):
        pass


def _spec() -> TaskSpec:
    return TaskSpec(
        task_id="test.stub",
        direction="object_centric",
        embodiment_name="franka",
        horizon=10,
    )


def test_teleop_collection_roundtrip(tmp_path):
    # Step 1: write a seed dataset for the replay driver.
    src = tmp_path / "seed"
    seed_ds = AlphaGymDataset(root=src)
    seed_ds.add(
        Episode(
            qpos=np.zeros((4, 7), dtype=np.float32),
            action=np.tile(np.array([0.1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32), (4, 1)),
            rewards=np.zeros(4, dtype=np.float32),
        )
    )
    seed_ds.save()

    # Step 2: replay through TeleopGenerator + Recorder (validated path).
    gen = TeleopGenerator(
        spec=_spec(),
        driver=ScriptedReplayDriver(src=src, action_dim=8),
        backend_factory=lambda: _StubBackend(qdim=7, max_steps=4),
    )
    out = tmp_path / "out"
    ds = Recorder(out_root=out, generator=gen).record(n_episodes=1)
    assert len(ds.episodes) == 1
    ep = ds.episodes[0]
    assert ep.length == 4
    assert ep.action.shape == (4, 8)

    # Provenance was tagged by the Recorder (the bare path never did this).
    assert ep.sim_version is not None
    assert ep.generation_method.startswith("teleop:")

    # Per-step success recorded; terminal reward>0 → legacy fallback fired.
    assert ep.successes is not None
    assert bool(ep.successes[-1]) is True
    assert ep.success is True

    # Step 3: load + verify round trip.
    loaded = AlphaGymDataset.load(out)
    assert len(loaded.episodes) == 1
    np.testing.assert_allclose(loaded.episodes[0].action, ep.action)
    assert loaded.episodes[0].successes.tolist() == ep.successes.tolist()
