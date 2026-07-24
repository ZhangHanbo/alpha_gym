"""Unit tests for the per-env-id state-projection registry and math.

Projector math runs against SimpleNamespace fakes exposing torch tensors
shaped like ManiSkill's num_envs=1 structs — no simulator needed.
"""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from alpha_gym.simulations import state_projection as sp


def test_registry_covers_wired_envs():
    for env_id in [
        "PickCube-v1",
        "StackCube-v1",
        "PegInsertionSide-v1",
        "OpenCabinetDoor-v1",
        "OpenCabinetDrawer-v1",
        "TurnFaucet-v1",
    ]:
        assert sp.get_projector(env_id) is not None, env_id


def test_prefix_match_trifinger():
    assert sp.get_projector("TriFingerRotateCubeLevel0-v1") is not None
    assert sp.get_projector("TriFingerRotateCubeLevel4-v1") is not None


def test_unknown_env_returns_empty():
    assert sp.get_projector("NoSuchEnv-v1") is None
    assert sp.project("NoSuchEnv-v1", object()) == {}


def test_projector_exception_is_swallowed():
    sp_reg = dict(sp.MANISKILL_PROJECTORS)
    try:
        sp.MANISKILL_PROJECTORS["Boom-v1"] = lambda u: 1 / 0
        assert sp.project("Boom-v1", object()) == {}
    finally:
        sp.MANISKILL_PROJECTORS.clear()
        sp.MANISKILL_PROJECTORS.update(sp_reg)


def _pose(p, q=(1.0, 0.0, 0.0, 0.0)):
    return SimpleNamespace(
        p=torch.tensor([list(p)], dtype=torch.float32),
        q=torch.tensor([list(q)], dtype=torch.float32),
    )


def test_pick_cube_projection_math():
    u = SimpleNamespace(
        cube=SimpleNamespace(pose=_pose([0.1, 0.2, 0.02])),
        goal_site=SimpleNamespace(pose=_pose([0.1, 0.2, 0.30])),
        goal_thresh=0.025,
    )
    out = sp.project("PickCube-v1", u)
    assert np.allclose(out["cube_pose"], [0.1, 0.2, 0.02], atol=1e-6)
    assert np.allclose(out["target_xy"], [0.1, 0.2], atol=1e-6)
    assert abs(out["object_to_target_dist"] - 0.28) < 1e-5
    assert out["goal_thresh"] == pytest.approx(0.025)


def test_stack_cube_goal_is_cubeb_top():
    u = SimpleNamespace(
        cubeA=SimpleNamespace(pose=_pose([0.0, 0.0, 0.02])),
        cubeB=SimpleNamespace(pose=_pose([0.0, 0.0, 0.02])),
    )
    out = sp.project("StackCube-v1", u)
    # goal z = cubeB z + 0.04 → distance 0.04 when A is inside B
    assert abs(out["object_to_target_dist"] - 0.04) < 1e-6


def test_open_cabinet_door_fraction():
    joint = SimpleNamespace(
        qpos=torch.tensor([[0.3]]),
        limits=torch.tensor([[[0.0, 1.2]]]),
    )
    u = SimpleNamespace(
        handle_link=SimpleNamespace(joint=joint),
        target_qpos=torch.tensor([[0.9]]),
    )
    out = sp.project("OpenCabinetDoor-v1", u)
    assert out["door_qpos"] == pytest.approx(0.3)
    assert out["door_qpos_target"] == pytest.approx(0.9)
    assert out["door_open_frac"] == pytest.approx(0.25)


def test_turn_faucet_fraction():
    u = SimpleNamespace(
        current_angle=torch.tensor([[0.5]]),
        target_angle=torch.tensor([[1.0]]),
        init_angle=torch.tensor([[0.0]]),
        target_angle_diff=torch.tensor([[1.0]]),
    )
    out = sp.project("TurnFaucet-v1", u)
    assert out["faucet_qpos"] == pytest.approx(0.5)
    assert out["faucet_turn_frac"] == pytest.approx(0.5)


def test_projected_predicates_table_matches_registry():
    for env_id in sp.PROJECTED_PREDICATES:
        if env_id.endswith("*"):
            assert sp.get_projector(env_id[:-1] + "Level0-v1") is not None
        else:
            assert sp.get_projector(env_id) is not None
