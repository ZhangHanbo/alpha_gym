"""Opt-in acceptance of the dedicated Windows MobilePush service over real gRPC."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("ALPHA_GYM_TEST_MOBILE_PUSH_NATIVE") != "1",
        reason="Set ALPHA_GYM_TEST_MOBILE_PUSH_NATIVE=1 with a dedicated native service.",
    ),
]

INSTANCE = "same_room_house_upper_living_room_0_setup_a"


def test_native_mobile_push_reset_motion_rgb_and_mp4(tmp_path):
    from alpha_gym.remote import Client, RemoteError
    from tools.mobilepush.record_topdown import encode_recording, record

    endpoint = os.environ["ALPHA_GYM_MOBILE_PUSH_ENDPOINT"]
    manifest = Path(os.environ["ALPHA_GYM_MOBILE_PUSH_MANIFEST"])
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    output = (
        Path(os.environ["ALPHA_GYM_MOBILE_PUSH_OUTPUT"])
        if "ALPHA_GYM_MOBILE_PUSH_OUTPUT" in os.environ
        else tmp_path
    )
    if output != tmp_path:
        output.mkdir(parents=True, exist_ok=False)
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    assert ffmpeg and ffprobe, "FFmpeg and FFprobe are required for native video acceptance"

    with Client(endpoint, timeout=300) as client:
        assert client.descriptor["backend"] == "isaacsim"
        assert client.descriptor["instance_id"] == INSTANCE
        assert client.descriptor["archive_sha256"] == digest
        initial = client.reset(seed=0)["observation"]
        assert initial["reset_audit"]["status"] == "reset_state_verified"
        assert len(initial["evaluation_state"]["registry"]["object_registry"]) == 3
        action = np.asarray(initial["executed_action"], dtype=float).copy()
        joint = client.descriptor["joint_names"]["autolife"].index("Joint_Left_Elbow")
        limit = initial["action_limits"]["position"][joint][1]
        action[joint] = limit + 1
        with pytest.raises(RemoteError, match="INVALID_ARGUMENT.*native joint limit"):
            client.step(action, contract="autolife_joint_position_velocity_v1", frame="joint")
        assert client.control_step == client.physics_step == 0
        report = record(client, INSTANCE, digest, 23, output)
        assert report["controls"] == 180
        assert report["physics_steps"] == 720
        assert report["simulation_seconds"] == pytest.approx(6, abs=1e-4)
        assert report["frames"] == 90

    frames = np.memmap(output / "frames.rgb", dtype=np.uint8, mode="r", shape=(90, 480, 640, 3))
    assert float(frames[0].std(axis=(0, 1)).mean()) > 10, "Camera is obscured or effectively blank"
    assert float(np.abs(frames[0].astype(float) - frames[-1]).mean()) > 0.25
    del frames
    encode_recording(output, report, ffmpeg)
    video = output / "mobilepush-topdown-random.mp4"
    meta = json.loads(
        subprocess.check_output([ffprobe, "-v", "error", "-show_streams", "-of", "json", str(video)])
    )
    stream = meta["streams"][0]
    assert (stream["codec_name"], stream["width"], stream["height"], stream["nb_frames"]) == (
        "h264",
        640,
        480,
        "90",
    )
    assert float(stream["duration"]) == pytest.approx(6)
