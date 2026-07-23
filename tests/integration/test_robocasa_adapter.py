"""RoboCasa robomimic HDF5 adapter — schema-level test."""

import numpy as np
import pytest


def _make_synthetic_robocasa_h5(path, n_demos: int = 1, T: int = 5):
    h5py = pytest.importorskip("h5py")
    with h5py.File(str(path), "w") as f:
        data = f.create_group("data")
        for i in range(n_demos):
            grp = data.create_group(f"demo_{i}")
            grp.create_dataset("actions", data=np.zeros((T, 7), dtype=np.float32))
            grp.create_dataset("rewards", data=np.zeros(T, dtype=np.float32))
            grp.create_dataset("dones", data=np.array([False] * (T - 1) + [True]))
            grp.create_dataset("states", data=np.zeros((T, 60), dtype=np.float32))
            obs = grp.create_group("obs")
            obs.create_dataset("robot0_joint_pos", data=np.zeros((T, 7), dtype=np.float32))
            obs.create_dataset("robot0_gripper_qpos", data=np.zeros((T, 2), dtype=np.float32))
            obs.create_dataset("agentview_image",
                               data=np.zeros((T, 16, 16, 3), dtype=np.uint8))


@pytest.mark.requires_h5py
def test_robocasa_adapter_reads_episode(tmp_path):
    pytest.importorskip("h5py")
    from alpha_gym.baselines.data_gen.adapters import robocasa_hdf5

    p = tmp_path / "rc.hdf5"
    _make_synthetic_robocasa_h5(p)
    ep = robocasa_hdf5.read_episode(p, 0)
    assert ep.qpos.shape == (5, 7)
    assert ep.rgb is not None
    assert "robosuite_sim_state" in ep.extras
    assert ep.generation_method == "ingest:robocasa_hdf5"
