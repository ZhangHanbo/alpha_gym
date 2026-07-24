"""train_bc v2: seeded determinism, embedded normalization, resume."""

import numpy as np
import pytest

from alpha_gym.baselines.dataset_io import AlphaGymDataset, Episode, load_stats

pytestmark = pytest.mark.e2e


def _make_dataset(root, n_eps=4, T=16, offset=5.0, scale=10.0, seed=0):
    """action = (qpos - offset) * scale — linear map with big raw magnitudes,
    unlearnable in few epochs without normalization."""
    rng = np.random.default_rng(seed)
    ds = AlphaGymDataset(root=root)
    for _ in range(n_eps):
        qpos = (rng.standard_normal((T, 3)) + offset).astype(np.float32)
        action = ((qpos - offset) * scale).astype(np.float32)
        ds.add(Episode(qpos=qpos, action=action, task_id="t", success=True))
    ds.save()
    return ds


def test_checkpoint_v2_schema_and_norm(tmp_path):
    torch = pytest.importorskip("torch")
    from alpha_gym.baselines.train_bc import train

    _make_dataset(tmp_path / "ds")
    ckpt_path = train(tmp_path / "ds", epochs=1, batch_size=8,
                      out_path=tmp_path / "bc.pt", seed=0)
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    assert blob["format_version"] == 2
    assert set(blob["norm"]) >= {"qpos_mean", "qpos_std", "action_mean", "action_std", "eps"}
    assert blob["train_meta"]["seed"] == 0
    assert blob["train_meta"]["n_val_episodes"] >= 1
    # Norm constants come from meta/stats.json (pure std).
    stats = load_stats(tmp_path / "ds")
    np.testing.assert_allclose(blob["norm"]["action_std"], stats["action"]["std"], atol=1e-6)
    # .last.pt carries optimizer state for resume.
    last = torch.load(str(ckpt_path.with_suffix(".last.pt")), map_location="cpu",
                      weights_only=False)
    assert "optimizer_state" in last and last["epoch"] == 1


def test_same_seed_same_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from alpha_gym.baselines.train_bc import train

    _make_dataset(tmp_path / "ds")
    p1 = train(tmp_path / "ds", epochs=2, batch_size=8, out_path=tmp_path / "a.pt", seed=7)
    p2 = train(tmp_path / "ds", epochs=2, batch_size=8, out_path=tmp_path / "b.pt", seed=7)
    w1 = torch.load(str(p1), map_location="cpu", weights_only=False)["state_dict"]
    w2 = torch.load(str(p2), map_location="cpu", weights_only=False)["state_dict"]
    for k in w1:
        assert torch.equal(w1[k], w2[k]), f"weights differ at {k} for identical seeds"


def test_resume_continues(tmp_path):
    pytest.importorskip("torch")
    from alpha_gym.baselines.train_bc import train

    _make_dataset(tmp_path / "ds")
    train(tmp_path / "ds", epochs=1, batch_size=8, out_path=tmp_path / "bc.pt", seed=0)
    # Resume for one more epoch — must not crash and must keep the ckpt valid.
    out = train(tmp_path / "ds", epochs=2, batch_size=8, out_path=tmp_path / "bc.pt",
                seed=0, resume=True)
    assert out.exists()


def test_normalization_learns_offset_scale_map(tmp_path):
    pytest.importorskip("torch")
    from alpha_gym.baselines.train_bc import train
    from alpha_gym.benchmarks.evaluation.runner import load_policy

    _make_dataset(tmp_path / "ds", n_eps=6, T=64)
    ckpt = train(tmp_path / "ds", epochs=40, batch_size=64, lr=1e-3,
                 out_path=tmp_path / "bc.pt", seed=0)
    policy_factory, _label = load_policy(f"bc:{ckpt}")
    policy_fn = policy_factory(None)  # bc policies are task-independent

    # Raw-unit prediction check through the runner's loader (denormalized):
    # qpos = offset → true action is exactly 0 in RAW units.
    pred = policy_fn({"qpos": np.full(3, 5.0, dtype=np.float32)})
    assert np.abs(pred).max() < 2.0  # raw actions span ~±30; unnormalized training would miss badly
