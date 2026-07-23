"""data_gen.collect end-to-end with a stub generator.

Doesn't require any real sim backend — installs a fake TaskSpec + a stub
backend, then runs the Recorder + validator + LeRobot writer pipeline.
"""

import numpy as np
import pytest

from alpha_gym.baselines.data_gen.recorder import Recorder
from alpha_gym.baselines.data_gen.generators import Generator
from alpha_gym.baselines.dataset_io import Episode, AlphaGymDataset


class _StubGen:
    """A bare Generator that emits one canned Episode each call."""

    name = "stub"

    class _Spec:
        task_id = "object_centric.franka_tabletop"
        embodiment_name = "franka"
        sim_backend = "maniskill"

    spec = _Spec()

    def generate(self, *, seed: int, language_instruction=None) -> Episode:
        T, qdim, adim = 5, 7, 8
        return Episode(
            qpos=np.full((T, qdim), float(seed), dtype=np.float32),
            action=np.zeros((T, adim), dtype=np.float32),
            rewards=np.zeros(T, dtype=np.float32),
            success=True,
            seed=seed,
            language_instruction=language_instruction,
            generation_method="stub",
        )


def test_recorder_writes_lerobot_layout(tmp_path):
    rec = Recorder(out_root=tmp_path / "out", generator=_StubGen())
    ds = rec.record(n_episodes=3, language_instruction="grab cube",
                    accept_failed=False)
    assert len(ds.episodes) == 3
    # Round-trip
    loaded = AlphaGymDataset.load(tmp_path / "out")
    assert len(loaded.episodes) == 3
    assert all(e.language_instruction == "grab cube" for e in loaded.episodes)


def test_recorder_rejects_failed_when_strict(tmp_path):
    class _AlwaysFail(_StubGen):
        def generate(self, *, seed, language_instruction=None):
            ep = super().generate(seed=seed, language_instruction=language_instruction)
            ep.success = False
            return ep

    rec = Recorder(out_root=tmp_path / "out", generator=_AlwaysFail())
    ds = rec.record(n_episodes=3, accept_failed=False)
    # All rejected → empty dataset, but meta file still written
    assert len(ds.episodes) == 0
    rejects = list((tmp_path / "out" / "_rejected").glob("*.txt"))
    assert len(rejects) == 3
