"""Exercise the mobile boundary without simulator, model weights or annotated masks."""

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters.mobile import Mobile
from alpha_gym.data_engine.harness.adapters.mobile_kitchen import _utensil
from alpha_gym.data_engine.harness.contracts import EpisodeEnd


class PublicRobot:
    """Small sensor fixture. Arm motion is a translation, unless stalled."""

    def __init__(self):
        self.env_id = "behavior_1k"
        self.profile = "robot_rgbd"
        self.tick = 0
        self.steps = []
        self.calls = []
        self.stalled = False
        self.ended = False
        self.mobile_spec: dict = {
            "contract": "mobile_cartesian_delta/v1",
            "control_dt": 1 / 30,
            "gripper_polarity": -1,
            "arms": {arm: dict(open_width_m=0.10, closed_width_m=0.0) for arm in ("left", "right")},
        }
        p = np.zeros(61)
        p[17:20] = [0.50, 0.12, 0.75]
        p[42:45] = [0.50, -0.12, 0.75]
        p[24:26] = 0.05
        p[49:51] = 0.025
        p[53:57] = [1.1, -1.4, -0.5, 0]
        camera = dict(
            frame="base",
            rgb=np.zeros((24, 24, 3), np.uint8),
            depth=np.full((24, 24), 0.7),
            intrinsics=np.array([[140.0, 0, 12], [0, 140.0, 12], [0, 0, 1]]),
            extrinsics=np.array([[0, 0, 1, 0], [-1, 0, 0, 0.12], [0, -1, 0, 0.75], [0, 0, 0, 1]]),
        )
        self.obs: dict = dict(cameras={"head": camera}, proprioception=p, instruction="Turn on the radio.")
        self.mask = np.zeros((24, 24), bool)
        self.mask[10:14, 10:14] = True
        self.prediction = dict(status="success", masks=[self.mask], scores=[0.8])

    def call(self, name, **args):
        self.calls.append((name, args))
        if name == "segment":
            return self.prediction
        return Mobile(self).execute(name, **args)

    def step(self, action):
        if self.ended:
            raise EpisodeEnd
        assert action.shape == (23,) and np.isfinite(action).all()
        self.steps.append(action.copy())
        self.tick += 1
        p = self.obs["proprioception"]
        if not self.stalled:
            p[:3] = action[:3] * [0.75, 0.75, 1]
            p[17:20] += (action[7:10] - p[3:6]) * 0.45
            p[3:10] = action[7:14]
        return self.obs


@pytest.mark.parametrize(
    "env,tool", [("robocasa365", "carry"), ("robocasa365", "close"), ("behavior_1k", "press")]
)
def test_rgb_never_reads_hidden_depth(env, tool):
    ctx = PublicRobot()
    ctx.profile = "benchmark_rgb"
    ctx.env_id = env
    del ctx.obs
    assert ctx.call(tool)["status"] == "unsupported"
    assert not ctx.steps and len(ctx.calls) == 1


def test_camera_alignment_and_candidate_selection():
    ctx = PublicRobot()
    position = ctx.call("locate")
    assert ctx.calls[-1] == ("segment", dict(camera="head", prompt="radio power button"))
    np.testing.assert_allclose(position["position"], [0.70, 0.12, 0.75])
    ctx.prediction.update(masks=[ctx.mask, ctx.mask], scores=[0.8, 0.77])
    assert ctx.call("press")["reason"] == "ambiguous_button"
    ctx.prediction.update(scores=[0.90, 0.20])
    ctx.obs["cameras"]["head"]["depth"][:] = np.nan
    assert ctx.call("press")["reason"] == "insufficient_depth"
    ctx.obs["cameras"]["head"]["frame"] = "world"
    assert ctx.call("press")["status"] == "unsupported"
    assert not ctx.steps


def test_press_uses_measured_feedback_and_does_not_claim_switch_state():
    ctx = PublicRobot()
    receipt = ctx.call("press")
    assert receipt["reason"] == "switch_effect_unconfirmed"
    assert [name for name, _ in ctx.calls] == ["press", "locate", "segment", "move_to_pose", "move_to_pose"]
    assert 6 < ctx.tick < 226
    for command in ctx.steps[-6:]:
        np.testing.assert_allclose(command, ctx.steps[-1])
    for action in ctx.steps:
        np.testing.assert_allclose(action[3:7], ctx.obs["proprioception"][53:57])
        np.testing.assert_allclose(action[14:], [-1, *([0] * 8)])
    assert abs(ctx.obs["proprioception"][17] - 0.714) < 0.006


def test_moves_are_bounded_and_respect_episode_end():
    ctx = PublicRobot()
    assert ctx.call("move_base", dx=1, dy=0, dyaw=0)["status"] == "refused"
    assert ctx.call("move_to_pose", position=[0, 0, np.nan], arm="left")["status"] == "refused"
    assert not ctx.steps
    assert ctx.call("move_base", dx=0.12, dy=0, dyaw=0)["status"] == "success"
    ctx.stalled = True
    ctx.obs["proprioception"][:3] = 0
    start = ctx.tick
    assert ctx.call("move_base", dx=0.12, dy=0, dyaw=0)["reason"] == "base_stalled"
    assert ctx.tick - start == 12

    ctx.ended = True
    with pytest.raises(EpisodeEnd):
        ctx.call("press")


def test_missing_gripper_limits_refuses_before_motion():
    ctx = PublicRobot()
    del ctx.mobile_spec["arms"]["right"]
    assert ctx.call("press")["reason"] == "missing_gripper_limits"
    assert not ctx.steps


def test_unobserved_kitchen_and_unsupported_embodiment():
    ctx = PublicRobot()
    ctx.env_id = "robocasa365"
    assert ctx.call("carry")["status"] == "unsupported"
    assert ctx.call("press")["status"] == "unsupported"
    assert not ctx.steps


def test_multiple_slender_targets_require_more_evidence():
    pytest.importorskip("scipy")
    cloud = np.column_stack((np.linspace(0.3, 0.5, 60), np.zeros(60), np.full(60, 0.215)))
    assert _utensil(cloud, 0.20)["length"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="utensil_ambiguous"):
        _utensil(np.vstack((cloud, cloud + [0, 0.3, 0])), 0.20)


def test_reposition_invalidates_projection_and_requires_a_new_prediction():
    ctx = PublicRobot()
    ctx.obs["cameras"]["head"]["depth"][:] = 0.92
    base_started = False
    original_call = ctx.call

    def with_failed_second_view(name, **args):
        nonlocal base_started
        if name == "move_base":
            base_started = True
        if name == "segment" and base_started:
            ctx.prediction = {"status": "uncertain", "reason": "occluded"}
        return original_call(name, **args)

    from unittest.mock import patch

    with patch.object(ctx, "call", side_effect=with_failed_second_view):
        assert ctx.call("press")["reason"] == "occluded"
    assert ctx.tick > 0
    assert [name for name, _ in ctx.calls] == ["press", "locate", "segment", "move_base", "locate", "segment"]


def test_invalid_depth_geometry_skips_kitchen_servo():
    ctx = PublicRobot()
    ctx.env_id = "robocasa365"
    camera = ctx.obs["cameras"]["head"]
    camera["rgb"] = np.zeros((13, 24, 3), np.uint8)
    ctx.obs["cameras"] = {"robot0_agentview_" + side: camera for side in ("left", "right")}
    assert ctx.call("close")["reason"] == "unaligned_depth"
    assert not ctx.steps


def test_stock_radio_worker_never_claims_a_geometric_certificate():
    from types import SimpleNamespace

    from alpha_gym.data_engine.privileged.mobile import candidates

    env = SimpleNamespace(case=SimpleNamespace(env_id="behavior_1k", task_id="turning_on_radio"))
    assert (
        candidates(env, {"available": False, "reason": "stock_remote_no_privileged_state"}, "activated") == []
    )


def test_private_kitchen_planner_rejects_a_stale_reset_before_ik():
    from types import SimpleNamespace

    from alpha_gym.data_engine.privileged.mobile import candidates

    sim = SimpleNamespace(data=SimpleNamespace(qpos=np.ones(7)))
    env = SimpleNamespace(
        case=SimpleNamespace(env_id="robocasa365", task_id="CloseDrawer"), _backend=SimpleNamespace(_sim=sim)
    )
    with pytest.raises(ValueError, match="Stale kitchen"):
        candidates(env, {"qpos": np.zeros(7)}, "closed")
