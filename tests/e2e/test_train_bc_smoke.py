"""BC train smoke: tiny synthetic dataset → 1 epoch → checkpoint loads."""

import numpy as np
import pytest

from alpha_gym.baselines.dataset_io import AlphaGymDataset, Episode


@pytest.mark.e2e
def test_train_bc_round_trip(tmp_path):
    pytest.importorskip("torch")
    from alpha_gym.baselines.train_bc import train

    ds = AlphaGymDataset(root=tmp_path / "ds")
    rng = np.random.default_rng(42)
    for i in range(3):
        T = 8
        ds.add(
            Episode(
                qpos=rng.standard_normal((T, 7)).astype(np.float32),
                action=rng.standard_normal((T, 8)).astype(np.float32),
                rewards=np.zeros(T, dtype=np.float32),
                terminated=np.array([False] * (T - 1) + [True]),
                success=True,
                task_id="t",
            )
        )
    ds.save()

    ckpt = train(tmp_path / "ds", epochs=1, batch_size=4, lr=1e-3, out_path=tmp_path / "bc.pt", device="cpu")
    assert ckpt.exists()

    # Load back via the eval runner's BC loader
    from alpha_gym.benchmarks.evaluation.runner import load_policy

    policy_factory, label = load_policy(f"bc:{ckpt}")
    assert label.startswith("bc:")
    policy_fn = policy_factory(None)  # bc policies are task-independent
    obs = {"qpos": np.zeros(7, dtype=np.float32)}
    out = policy_fn(obs)
    assert out.shape == (8,)
