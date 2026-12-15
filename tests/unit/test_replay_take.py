import io
import json

import numpy as np
import pytest
from PIL import Image

from tools import replay_take

TAKE_ID = "a" * 32


def _journal(root):
    return replay_take.TakeJournal(
        root,
        TAKE_ID,
        identity={"envId": "playground.autolife", "instanceId": "free_play", "seed": 0},
        initial={"proprioception": {"qpos": np.zeros(3)}},
        action_spec={"contract": "test_joint_v1", "dtype": "float64", "shape": [3]},
    )


def _jpeg(color):
    with io.BytesIO() as stream:
        Image.new("RGB", (32, 24), color).save(stream, format="JPEG")
        return stream.getvalue()


def test_exact_actions_markers_and_camera_at_confirmed_step(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_take, "_launch_video", lambda _: None)
    take = _journal(tmp_path)
    agent_value = np.nextafter(np.float64(0.1), 1.0)
    action = {"contract": "test_joint_v1", "dtype": "float64", "values": np.array([agent_value, 2, 3])}
    take.frame(_jpeg("red"), camera="wrist")
    replay_take.append_take_event(
        tmp_path, TAKE_ID, {"type": "instruction", "runId": "a", "text": "Nudge right"}
    )
    first = take.before_step(action, source="agent", run_id="a", before={"qpos": np.zeros(3)})
    take.after_step(first, after={"qpos": [1, 2, 3]}, outcome={"accepted": True}, applied=action)
    take.frame(_jpeg("blue"), camera="wrist")
    replay_take.append_take_event(tmp_path, TAKE_ID, {"type": "takeover", "step": first})
    second = take.before_step(action, source="keyboard")
    take.after_step(second, after=None, outcome={"accepted": False})
    # A camera selection adds a frame at the current control step.
    take.frame(_jpeg("green"), camera="overhead")
    assert take.finish("save") == {"id": TAKE_ID, "state": "saved", "steps": 2, "reason": "save"}

    assert replay_take.playback_take(tmp_path, TAKE_ID)["markers"] == [
        {"step": 1, "source": "agent"},
        {"step": 2, "source": "keyboard"},
    ]
    result = replay_take.load_take(tmp_path, TAKE_ID)
    assert result["identity"]["instanceId"] == "free_play"
    assert result["initial"]["proprioception"]["qpos"] == [0, 0, 0]
    assert [row["source"] for row in result["timeline"]] == ["agent", "keyboard"]
    assert [row["status"] for row in result["timeline"]] == ["committed", "blocked"]
    assert [row["type"] for row in result["events"]] == ["instruction", "takeover"]
    assert [(row["step"], row["camera"]) for row in result["frames"]] == [
        (0, "wrist"),
        (1, "wrist"),
        (2, "overhead"),
    ]
    assert (tmp_path / TAKE_ID / "frames" / "00000003.jpg").read_bytes() == _jpeg("green")
    rows = [json.loads(line) for line in (tmp_path / TAKE_ID / "steps.jsonl").read_bytes().splitlines()]
    assert rows[1]["action"]["values"][0].hex() == float(agent_value).hex()
    assert rows[2]["applied"]["values"][0].hex() == float(agent_value).hex()
    assert replay_take.list_takes(tmp_path)[0]["state"] == "saved"


def test_recover_dangling_intent_after_worker_exit(tmp_path):
    take = _journal(tmp_path)
    first = take.before_step({"values": [0, 0, 0]}, source="native")
    take.after_step(first, after={"qpos": [0, 0, 0]}, outcome={}, applied=None)
    take.before_step({"values": [0, 1, 0]}, source="agent", run_id="a")
    # A worker can die while it is appending the corresponding result.
    with (tmp_path / TAKE_ID / "steps.jsonl").open("ab") as stream:
        stream.write(b'{"kind":"result","step":2')
    active = replay_take.load_take(tmp_path, TAKE_ID, active_ids={TAKE_ID})
    assert active["state"] == "recording"
    assert replay_take.playback_take(tmp_path, TAKE_ID)["markers"] == [{"step": 1, "source": "native"}]
    recovered = replay_take.list_takes(tmp_path)[0]
    assert (recovered["state"], recovered["reason"], recovered["steps"]) == ("partial", "interrupted", 1)
    detail = replay_take.load_take(tmp_path, TAKE_ID)
    assert detail["timeline"][-1]["status"] == "uncertain"
    assert detail["timeline"][-1]["runId"] == "a"


def test_step_inspector_keeps_rejections_at_the_previous_confirmed_state(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_take, "_launch_video", lambda _: None)
    take = _journal(tmp_path)
    rejected = take.before_step({"values": [1, 2, 3]}, source="native")
    take.reject_step(rejected, "Controller rejected target")
    assert replay_take.load_take_step(tmp_path, TAKE_ID, 0)["rejectedAttempts"][0]["reason"] == (
        "Controller rejected target"
    )
    with pytest.raises(FileNotFoundError):
        replay_take.load_take_step(tmp_path, TAKE_ID, 1)
    confirmed = take.before_step({"values": [0, 0, 0]}, source="keyboard")
    take.after_step(confirmed, after={"qpos": [0, 0, 0]}, outcome={}, applied=None)
    assert replay_take.load_take_step(tmp_path, TAKE_ID, 1)["action"] == {"values": [0, 0, 0]}

    with pytest.raises(replay_take.TakeInProgress):
        replay_take.export_take(tmp_path, TAKE_ID, io.BytesIO(), active_ids={TAKE_ID})
    take.finish("saved")
    bundle = io.BytesIO()
    replay_take.export_take(tmp_path, TAKE_ID, bundle, active_ids={TAKE_ID})
    assert bundle.getbuffer().nbytes > 0


def test_take_path_cannot_escape_root(tmp_path):
    root = tmp_path / "takes"
    root.mkdir()
    (root / TAKE_ID).symlink_to(tmp_path, target_is_directory=True)
    assert replay_take.list_takes(root) == []
    with pytest.raises(OSError):
        replay_take.load_take(root, TAKE_ID)
    with pytest.raises(ValueError, match="ID"):
        replay_take.load_take(root, "..")


def test_optional_video_from_captured_frames(tmp_path, monkeypatch):
    ffmpeg = replay_take._video_encoder()
    if ffmpeg is None:
        pytest.skip("The optional video encoder is unavailable")
    monkeypatch.setattr(replay_take, "_launch_video", lambda _: None)
    take = _journal(tmp_path)
    take.frame(_jpeg("red"), camera="camera")
    take.frame(_jpeg("blue"), camera="camera")
    take.finish("save")
    replay_take._encode_video(tmp_path / TAKE_ID, ffmpeg)
    result = replay_take.load_take(tmp_path, TAKE_ID)
    assert result["videoPath"].endswith("preview.mp4")
    assert (tmp_path / TAKE_ID / "preview.mp4").stat().st_size > 0
    assert not (tmp_path / TAKE_ID / ".preview-input.txt").exists()


@pytest.mark.parametrize(
    "events",
    [
        [("intent", 3), ("result", 3)],
        [("intent", 1), ("result", 2)],
        [("intent", 1), ("intent", 1)],
        [("rejected", 1)],
        [("intent", 1), ("result", 1), ("result", 1)],
        [("intent", 1), ("uncertain", 1), ("intent", 1), ("result", 1)],
        [("intent", True), ("result", True)],
    ],
)
def test_directory_and_bundle_reject_the_same_invalid_sequences(tmp_path, events):
    from zipfile import ZipFile

    from alpha_gym.recording.bundle import confirmed_steps

    _journal(tmp_path)
    rows = [
        {"kind": kind, "step": index, "timestamp": 0, "source": "keyboard", "action": {"values": []}}
        for kind, index in events
    ]
    lines = "".join(json.dumps(row) + "\n" for row in rows)
    (tmp_path / TAKE_ID / "steps.jsonl").write_text(lines)
    with pytest.raises(ValueError):
        replay_take.load_take(tmp_path, TAKE_ID)
    with ZipFile(tmp_path / "bad.zip", "w") as archive:
        archive.writestr("steps.jsonl", lines)
    with ZipFile(tmp_path / "bad.zip") as archive, pytest.raises(ValueError):
        list(confirmed_steps(archive, {"state": "partial", "steps": 1}))


def test_unconfirmed_tail_is_visible_but_not_a_measured_step(tmp_path):
    take = _journal(tmp_path)
    action = {"values": [1, 2, 3]}
    take.reject_step(take.before_step(action, source="keyboard"), "invalid")
    take.after_step(take.before_step(action, source="agent"), after={}, outcome={"accepted": False})
    take.before_step(action, source="keyboard")
    take.finish("disconnected")
    detail = replay_take.load_take(tmp_path, TAKE_ID)
    assert [item["status"] for item in detail["timeline"]] == ["rejected", "blocked", "uncertain"]
    assert detail["series"]["steps"] == [1]
    assert replay_take.playback_take(tmp_path, TAKE_ID)["markers"] == [{"step": 1, "source": "agent"}]
    with pytest.raises(FileNotFoundError):
        replay_take.load_take_step(tmp_path, TAKE_ID, 2)


def test_saved_journal_with_partial_bytes_fails_closed(tmp_path):
    take = _journal(tmp_path)
    take.after_step(take.before_step({"values": []}, source="agent"), after={}, outcome={})
    take.finish("saved")
    with (tmp_path / TAKE_ID / "steps.jsonl").open("ab") as stream:
        stream.write(b'{"kind":"intent"')
    with pytest.raises(ValueError, match="Incomplete row"):
        replay_take.load_take(tmp_path, TAKE_ID)
    assert replay_take.playback_take(tmp_path, TAKE_ID)["markers"] == []
