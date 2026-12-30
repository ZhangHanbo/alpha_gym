"""Boundary tests at host projection, raw verification and binary decoding."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.execution.observations import CAMERAS, public_measurements
from alpha_gym.data_engine.privileged.state import sensors
from alpha_gym.data_engine.rua.archive import _depth
from alpha_gym.data_engine.rua.codec import codec, decode, decode_depth, encode_depth


def kitchen():
    return dict(
        gripper_qpos=np.array([0.04, -0.04]),
        base_position=np.array([5.0, -3.0, 0.7]),
        base_rotation=np.array([0.0, 0.0, 0.0, 1.0]),
        end_effector_position_relative=np.array([0.3, -0.12, 0.15]),
        end_effector_rotation_relative=np.array([0.0, 0.0, 0.0, 1.0]),
    )


@pytest.mark.parametrize("profile", ["benchmark_rgb", "robot_rgbd"])
def test_world_frame_is_private_even_in_rgb(profile):
    robot = "robocasa365"
    env = SimpleNamespace(case=SimpleNamespace(env_id=robot), camera_names=CAMERAS[robot])
    state = kitchen()
    world = np.eye(4)
    world[:3, 3] = state["base_position"] + [0.0, 0.0, 0.5]
    camera = dict(
        rgb=np.zeros((3, 5, 3), np.uint8),
        depth=np.ones((3, 5), np.float32),
        intrinsics=np.eye(3),
        extrinsics=world,
        frame="world",
        object_id=np.ones((3, 5)),
    )
    raw = dict(
        proprioception=dict(state, target_pose=[0, 1, 2]),
        instruction="Close the drawer",
        cameras=dict.fromkeys(env.camera_names, camera),
        task_id="secret",
    )
    view, _ = sensors(env, raw, profile)
    assert set(view) == {"proprioception", "cameras", "instruction"}
    prop = public_measurements(robot, view["proprioception"])
    assert "target_pose" not in prop and not np.any(prop["base_position"])
    assert np.array_equal(state["base_position"], [5.0, -3.0, 0.7])
    for data in view["cameras"].values():
        assert "object_id" not in data
        if profile == "benchmark_rgb":
            assert set(data) == {"rgb"}
        else:
            assert data["frame"] == "robot_base"
            assert np.allclose(data["extrinsics"][:3, 3], [0.0, 0.0, 0.5])
    with pytest.raises(ValueError, match="world localization"):
        public_measurements(robot, state)
    with pytest.raises(ValueError, match="Nonpolicy"):
        public_measurements(robot, dict(prop, target_pose=[1]))


def arrays(dtype, mask, frame):
    rng = np.random.default_rng(42)
    z = rng.uniform(0, 3, (13, 9)).astype(dtype)
    z[0, 1] = -0.0
    a = dict(depth=z, intrinsics=np.eye(3, dtype=np.float32), extrinsics=np.eye(4))
    if mask:
        z[1, 1] = np.nan
        a["depth_valid"] = np.isfinite(z)
    if frame:
        a["frame"] = frame
    return {"wrist": a}, {"wrist": (13, 9, 3)}


@pytest.mark.parametrize("dtype", ["<f2", "<f4", "<f8", ">f4", ">f8"])
@pytest.mark.parametrize("mask", [False, True])
def test_lossless_depth_bits_and_no_aliasing(dtype, mask):
    cameras, streams = arrays(dtype, mask, "base")
    raw = encode_depth(cameras, streams)
    out = _depth(raw, streams, "behavior_1k", legacy=False)
    assert out["wrist"].keys() == cameras["wrist"].keys()
    for key, original in cameras["wrist"].items():
        if key == "frame":
            assert out["wrist"][key] == original
        else:
            result = out["wrist"][key]
            assert result.shape == original.shape and result.dtype == original.dtype
            assert result.tobytes() == original.tobytes()
            assert not np.shares_memory(result, original)
    assert raw == encode_depth(cameras, streams)


@pytest.mark.parametrize("frame", ["world", None])
def test_mobile_records_must_not_contain_world_pose(frame):
    cameras, streams = arrays("<f4", False, frame)
    raw = encode_depth(cameras, streams)
    with pytest.raises(ValueError, match="World camera"):
        _depth(raw, streams, "robocasa365", legacy=False)


def test_codec_rejects_wrong_decompressed_size_and_forged_layout():
    with pytest.raises(ValueError, match="Compressed block length"):
        decode(codec().encode(b"x" * 36), np.empty(40, np.uint8))
    cameras, streams = arrays("<f4", False, None)
    raw = encode_depth(cameras, streams)
    with pytest.raises(ValueError, match="Compressed block length"):
        decode_depth(raw, {"wrist": (14, 9, 3)})
    with pytest.raises(ValueError, match="header size"):
        decode_depth(b"\xff\xff" + raw[2:], streams)
    with pytest.raises(ValueError, match="representation"):
        decode_depth(raw.replace(b"<f4", b"<i4", 1), streams)
    with pytest.raises(ValueError, match="camera set"):
        decode_depth(raw, {"head": (13, 9, 3)})
