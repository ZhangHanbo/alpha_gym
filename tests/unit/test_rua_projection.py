"""Check that a valid learner file cannot silently change public supervision."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.util import encode
from tools.rua.check_projection import _depth, _turn


def _example():
    pixels = np.arange(6, dtype=np.uint8).reshape(1, 2, 3)
    source = {"rgb": pixels, "frame": "head"}
    observation = dict(step=17, cameras={"head": source}, instruction="look", proprioception={})
    request = {"tool": "locate", "arguments": {"name": "bowl"}}
    annotation = dict(source="public", plan=["find"], evidence=[], rationale="unresolved")
    sample = dict(
        input={"tools": [{"name": "locate"}], "observation": observation},
        target=dict(calls=[request], **annotation),
        decision_id="d1",
    )
    restored = dict(
        id="obs-17",
        cameras={"head": dict(frame="head", rgb=pixels.copy())},
        robot={"name": "test"},
        instruction="look",
        proprio={},
    )
    result = dict(status="unknown", reason="occluded")
    turn = dict(
        call={"tool": "locate", "args": {"name": "bowl"}},
        receipt=dict(
            status="unknown", controls=0, reason="occluded", evidence=result, observation_id="obs-17"
        ),
        tools=[{"name": "locate"}],
        thinking=encode(annotation),
        response='{"tool":"locate","args":{"name":"bowl"}}',
        observation={},
    )
    episode = SimpleNamespace(
        robot="test", outcomes=lambda key: [{"end_step": 17, "result": result}] if key == "d1" else []
    )
    return episode, sample, turn, restored


def test_same_frame_unknown_receipt_and_source_image():
    counts = Counter()
    assert _turn(*_example(), counts) == 0
    assert dict(counts) == dict(decisions=1, controls=0, rgb_images=1, camera_bytes=6)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda turn, obs: turn["call"]["args"].update(name="plate"),
        lambda turn, obs: turn.update(response='{"finish":true}'),
        lambda turn, obs: turn.update(thinking="after the fact"),
        lambda turn, obs: turn["tools"].clear(),
        lambda turn, obs: turn["receipt"].update(status="success"),
        lambda turn, obs: turn["receipt"].update(observation_id="obs-18"),
        lambda turn, obs: obs.update(rigo_context={"future": True}),
        lambda turn, obs: obs["cameras"]["head"]["rgb"].fill(50),
        lambda turn, obs: obs["cameras"]["head"].update(frame="wrist"),
        lambda turn, obs: obs["cameras"].update(alias=obs["cameras"]["head"]),
    ],
)
def test_reject_changed_supervision(mutation):
    episode, sample, turn, obs = _example()
    mutation(turn, obs)
    with pytest.raises(ValueError):
        _turn(episode, sample, turn, obs, Counter())


def test_metric_depth_rounding_including_mask_and_out_of_range():
    src = dict(
        depth=np.array([[0.5115, 0.1, np.inf, np.nan, -1.0, 68.0]], dtype=np.float32),
        depth_valid=np.array([[True, False, True, True, True, True]]),
    )
    img = np.zeros((1, 6, 3), dtype=np.uint8)
    img[0, 0] = [2, 0, 255]
    n, worst = _depth(src, img)
    assert n == 1 and worst == pytest.approx(0.5, abs=0.0001)
    img[0, 0, 1] += 1
    with pytest.raises(ValueError, match="rounding"):
        _depth(src, img)
    img[0, 1, 2] = 255
    with pytest.raises(ValueError, match="mask"):
        _depth(src, img)
    img[0, 1] = [0, 1, 0]
    with pytest.raises(ValueError, match="mask"):
        _depth(src, img)
