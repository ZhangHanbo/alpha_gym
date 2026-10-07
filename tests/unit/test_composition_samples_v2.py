from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyarrow")
from alpha_gym.benchmarks.causal_dual_franka_composition.samples import sample_rows  # noqa: E402
from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY  # noqa: E402


def test_chunks_do_not_cross_controller_mode_and_preserve_actuator_values():
    actions = np.arange(180, dtype=np.float64).reshape(10, 18) / 100
    rollout = SimpleNamespace(
        arrays={
            "phase": np.array(["left_lift"] * 10),
            "executed_action": actions,
            "executed_action_contract": np.array([JOINT_POSITION] * 5 + [JOINT_VELOCITY] * 5),
            "proprioception": np.zeros((11, 16)),
        },
        segments=[SimpleNamespace(segment_index=0, action_start=0, action_end=10)],
    )
    plan = SimpleNamespace(episode_id="e", task_id="t", split="train")
    rows = sample_rows(plan, rollout, episode_index=0, trajectory="e.npz", scene_sha256="s")
    assert [row["frame_index"] for row in rows] == [0, 4, 5, 9]
    assert [row["valid_steps"] for row in rows] == [5, 1, 5, 1]
    assert [row["action_contract"] for row in rows] == [JOINT_POSITION] * 2 + [JOINT_VELOCITY] * 2
    for row in rows:
        chunk = np.asarray(row["action_chunk"]).reshape(16, 18)
        start = row["frame_index"]
        count = row["valid_steps"]
        np.testing.assert_allclose(chunk[:count], actions[start : start + count], atol=1e-7)
        assert not np.asarray(row["action_mask"]).reshape(16, 18)[count:].any()
