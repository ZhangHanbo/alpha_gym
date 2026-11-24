import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka_composition.render import _scene_from_row, restore_frame
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import composition_sim_config


def test_recorded_near_clipped_wrist_keeps_exact_rgb_and_marks_unknown_depth():
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures/recorded_wrist_near_clip_depth.json").read_text()
    )
    arrays = {key: np.asarray([value]) for key, value in fixture["state"].items()}
    with CausalDualFrankaEnv(
        scene=_scene_from_row(fixture).runtime_scene, config=composition_sim_config()
    ) as env:
        restore_frame(env, arrays, 0)
        frame = env.world.render(fixture["camera"])
        assert hashlib.sha256(frame.rgb.tobytes()).hexdigest() == fixture["original_rgb_sha256"]
        assert np.isfinite(frame.depth_m).all()
        assert np.isfinite(frame.extrinsics_world_from_camera).all()
        assert frame.depth_valid is not None and frame.depth_valid.dtype == np.bool_
        assert not frame.depth_valid.all()
        np.testing.assert_array_equal(frame.depth_m[~frame.depth_valid], env.config.wrist_camera_far_m)
        assert env.world.last_render_diagnostics[fixture["camera"]]["native_invalid_depth_pixels"] == 76032
        assert env.world.control_step == fixture["state"]["control_step"]
