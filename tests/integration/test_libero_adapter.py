"""LIBERO HDF5 adapter — schema-level test using a synthetic file.

Doesn't require the real LIBERO datasets. We synthesize a tiny HDF5 file
that mirrors the LIBERO v1 schema, run the adapter, and verify the
canonical Episode is well-formed.
"""

import numpy as np
import pytest


def _make_synthetic_libero_h5(path, n_demos: int = 2, T: int = 6):
    h5py = pytest.importorskip("h5py")
    with h5py.File(str(path), "w") as f:
        data = f.create_group("data")
        f.attrs["language_instruction"] = "pick the alphabet soup"
        for i in range(n_demos):
            grp = data.create_group(f"demo_{i}")
            grp.create_dataset("actions", data=np.zeros((T, 7), dtype=np.float32))
            grp.create_dataset("rewards", data=np.zeros(T, dtype=np.float32))
            grp.create_dataset("dones", data=np.array([False] * (T - 1) + [True]))
            obs = grp.create_group("obs")
            obs.create_dataset("joint_states", data=np.zeros((T, 7), dtype=np.float32))
            obs.create_dataset("gripper_states", data=np.zeros((T, 1), dtype=np.float32))
            obs.create_dataset("agentview_rgb",
                               data=np.zeros((T, 8, 8, 3), dtype=np.uint8))
            obs.create_dataset("eye_in_hand_rgb",
                               data=np.zeros((T, 8, 8, 3), dtype=np.uint8))


@pytest.mark.requires_h5py
def test_libero_adapter_reads_episode(tmp_path):
    pytest.importorskip("h5py")
    from alpha_gym.baselines.data_gen.adapters import libero_hdf5

    p = tmp_path / "synth.hdf5"
    _make_synthetic_libero_h5(p, n_demos=2, T=6)

    previews = libero_hdf5.list_episodes(p)
    assert len(previews) == 2
    assert previews[0]["length"] == 6

    ep = libero_hdf5.read_episode(p, episode_index=0)
    assert ep.qpos.shape == (6, 7)
    assert ep.action.shape == (6, 7)
    assert ep.rgb is not None      # agentview promoted to primary
    assert "eye_in_hand" in ep.rgbs
    assert ep.language_instruction == "pick the alphabet soup"
    assert ep.generation_method == "ingest:libero_hdf5"
