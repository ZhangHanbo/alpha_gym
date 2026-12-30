"""Simulation branch qualification on installed native training environments."""

import os

import numpy as np
import pytest

from alpha_gym import resolve_case
from alpha_gym.simulations.pool import ParallelSimulators, SimulatorPool
from alpha_gym.simulations.randomization import SceneRecipe
from alpha_gym.simulations.runtime import EpisodeRuntime, RecoveryError
from alpha_gym.simulations.state import fingerprint


def _reset_digest(ep, raw, info):
    assert info["control_step"] == ep.tick == 0
    return ep.reset_digest


def _move(raw):
    q = raw["proprioception"]
    action = np.r_[q[:8], 20.0, q[8:], 20.0]
    action[0] += 0.01
    return action


def test_franka_branch_preserves_physics_and_progress():
    pytest.importorskip("pybullet")
    case = resolve_case("dual_franka", task="composition/train_atomic_18")
    with EpisodeRuntime.open(case) as ep:
        raw, _ = ep.reset()
        action = _move(raw)
        for _ in range(3):
            ep.step(action)
        cp = ep.checkpoint()
        at_fork = ep.observe()
        expected = ep.step(action)
        with ep.fork(cp) as branch:
            assert branch.recovery_level in {"A", "B"}
            assert branch.lineage["fork_step"] == 3
            assert branch.lineage["parent_episode_id"] == ep.episode_id
            assert branch.episode_id != ep.episode_id
            assert fingerprint(at_fork) == fingerprint(branch.observe())
            assert fingerprint(branch.step(action)) == fingerprint(expected)
            branch.step(action)
            assert ep.physics_step + 12 == branch.physics_step
            assert ep.tick == 4
        ep.reset()
        with pytest.raises(RecoveryError, match="Stale"):
            ep.fork(cp)


def test_franka_training_physics_and_sensor_variants():
    pytest.importorskip("pybullet")
    case = resolve_case("dual_franka", task="composition/train_atomic_18")
    recipe = SceneRecipe(seed=5, friction=0.15, rgb_noise=4)
    cases = []
    for variant in (recipe, recipe.vary("sensor", 9)):
        with EpisodeRuntime.open(case, recipe=variant) as ep:
            raw, info = ep.reset()
            friction = info["variation"]["measured"]["lateral_friction"]
            assert len(friction) == 9
            cases.append((raw, friction))
            assert fingerprint(raw) == fingerprint(ep.observe())
            assert ep.tick == 0
    assert cases[0][1] == cases[1][1]
    assert fingerprint(cases[0][0]["proprioception"]) == fingerprint(cases[1][0]["proprioception"])
    assert fingerprint(cases[0][0]["cameras"]) != fingerprint(cases[1][0]["cameras"])


def test_parallel_franka_resets():
    pytest.importorskip("pybullet")
    case = resolve_case("dual_franka", task="composition/train_atomic_18")
    with SimulatorPool() as pool:
        (digest,) = pool.warm([case])
        with pool.acquire(case) as ep:
            raw, _ = ep.reset()
            ep.step(_move(raw))
            assert digest == ep.reset_digest
        assert pool.warm([case]) == [digest]
    with ParallelSimulators(2) as workers:
        assert list(workers.map(_reset_digest, [case, case])) == [digest, digest]


@pytest.mark.parametrize("edition", ["classic", "pro"])
def test_mujoco_branch_preserves_camera_and_control_response(edition):
    if os.getenv("ALPHA_GYM_TEST_LIBERO_" + edition.upper()) != "1":
        pytest.skip(f"Requires pinned LIBERO {edition} interpreter")
    classic = edition == "classic"
    case = resolve_case(
        "libero_" + edition,
        task="libero_goal/3" if classic else "libero_goal_swap/0",
        init_mode="seeded",
        seed=331042,
        **({} if classic else dict(cameras=["agentview", "robot0_eye_in_hand"], camera_depths=True)),
    )
    with EpisodeRuntime.open(case) as ep:
        ep.reset()
        action = np.array([0.01, 0, 0, 0, 0, 0, -1])
        for _ in range(3):
            ep.step(action)
        cp = ep.checkpoint()
        with ep.fork(cp) as branch:
            assert branch.recovery_level in {"A", "B"}
            print(edition, branch.recovery_level)
            assert branch.physics_step == ep.physics_step == 75
            assert branch.tick == ep.tick == 3
            assert fingerprint(branch.step(action)) == fingerprint(ep.step(action))
            assert branch.physics_step == ep.physics_step == 100


def test_derived_actions_are_replay_verified_and_keep_measured_labels():
    pytest.importorskip("pybullet")
    from alpha_gym.simulations.runtime import derive_trajectory

    case = resolve_case("dual_franka", task="composition/train_atomic_18")
    with EpisodeRuntime.open(case) as ep:
        raw, _ = ep.reset()
        action = _move(raw)
    changed = action.copy()
    changed[0] -= 0.005
    result = derive_trajectory(case, [action, action, changed])
    assert result["verified"] and result["steps"] == 3
    first, last = result["segments"]
    assert (first["start"], first["stop"], last["start"], last["stop"]) == (0, 2, 2, 3)
    assert set(last["ee_targets"]) == {"left", "right"}
    assert result["source"] == "native_action_replay"
