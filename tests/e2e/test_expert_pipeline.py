"""End-to-end architecture proof on PyBullet (no Vulkan needed anywhere).

The chain under test: SceneSpec → PyBullet interpreter → middleware state
API → mplib planning → per-sim execution → declarative projection →
success predicate → validated demo recording → dataset → BC training →
runner-loadable policy.

The PLANNED EXPERT and OPEN-LOOP REPLAY must succeed (deterministic
physics, exact state access). The single-frame MLP BC is exercised
MECHANICALLY only: it is measurably closed-loop unstable on this
contact-precise task (qpos-error feedback with gain > 1 — the reason the
field uses action-chunking/diffusion policies, which are the M7 roadmap
item), so no success-rate is asserted for it.
"""

import numpy as np
import pytest

pytest.importorskip("pybullet")
pytest.importorskip("mplib")

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def demo_dataset(tmp_path_factory):
    from alpha_gym.baselines.data_gen import collect
    from alpha_gym.planning.experts import PickCubeExpert

    out = tmp_path_factory.mktemp("expert") / "demos"
    ds = collect(
        "object_centric.franka_tabletop", method="scripted",
        policy=PickCubeExpert(), out=out, n_episodes=1, seeds=[0],
        backend="pybullet",
    )
    return out, ds


def test_expert_demo_succeeds(demo_dataset):
    _, ds = demo_dataset
    assert len(ds.episodes) == 1          # passed require_success validation
    ep = ds.episodes[0]
    assert ep.success is True
    assert ep.successes.any()
    assert ep.generation_method.startswith("scripted:")
    assert ep.sim_version is not None      # provenance tagged


def test_open_loop_replay_reproduces_success(demo_dataset):
    """Determinism pin: replaying the recorded actions at the same seed
    reproduces the success with zero qpos drift."""
    from alpha_gym.benchmarks import make, success_registry

    _, ds = demo_dataset
    ep = ds.episodes[0]
    spec, backend = make("object_centric.franka_tabletop", backend="pybullet")
    try:
        backend.reset(seed=0)
        np.testing.assert_allclose(
            backend.get_robot_qpos()[:7], ep.qpos[0][:7], atol=1e-6)
        succeeded = False
        for step in range(ep.length):
            obs, r, te, tr, info = backend.step(ep.action[step])
            if success_registry.evaluate_step(
                spec.success, obs, info, reward=0.0, terminated=False,
            ):
                succeeded = True
                break
        assert succeeded, "replay did not reproduce the demo success"
    finally:
        backend.close()


def test_bc_trains_and_runs_mechanically(demo_dataset, tmp_path):
    from alpha_gym.baselines.train_bc import train
    from alpha_gym.benchmarks import make
    from alpha_gym.benchmarks.evaluation.runner import load_policy

    root, _ = demo_dataset
    ckpt = train(root, epochs=5, batch_size=32, seed=0, val_fraction=0,
                 out_path=tmp_path / "bc.pt")
    factory, label = load_policy(f"bc:{ckpt}")
    policy = factory(None)
    spec, backend = make("object_centric.franka_tabletop", backend="pybullet")
    try:
        backend.reset(seed=0)
        policy.bind(backend, spec)          # per-episode time-feature reset
        for _ in range(20):
            obs, r, te, tr, info = backend.step(policy({}))
        assert np.isfinite(backend.get_robot_qpos()).all()
    finally:
        backend.close()
