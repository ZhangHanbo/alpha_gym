"""The public training interface is causal even for two decisions at the same tick."""

import json

import numpy as np
import pytest

from alpha_gym.data_engine.recording.frames import save_frame
from alpha_gym.data_engine.util import append, write


def tiny_episode(folder, *, rgbd=True):
    from alpha_gym.data_engine.recording.segments import SCHEMA

    folder.mkdir()
    cameras = ("agentview", "robot0_eye_in_hand")
    shapes = {}

    def stream(name):
        return folder / (name + ".jsonl")

    profile = "robot_rgbd" if rgbd else "benchmark_rgb"
    write(
        folder / "tools.json",
        dict(
            contract="test",
            tools=[
                dict(name=name, inputs=[], category="observation" if name == "locate" else "control")
                for name in ("locate", "open", "move_to_pose")
            ],
            providers={},
        ),
    )
    write(folder / "hardware.json", dict(robot="libero_classic", control_hz=20.0, dimension=7))
    prop = dict(
        robot0_joint_pos=[0] * 7, robot0_eef_pos=[0] * 3, robot0_eef_quat=[0] * 4, robot0_gripper_qpos=[0] * 2
    )
    for step in range(6):
        images = {
            c: dict(rgb=np.full((4, 6, 3), (k * 90 + step * 71) % 256, np.uint8))
            for k, c in enumerate(cameras)
        }
        ref = save_frame(folder, step, images, shapes)
        append(
            stream("observations"),
            dict(step=step, time_ns=777, instruction="Open the top drawer", proprioception=prop, frame=ref),
        )
        if rgbd and step in (0, 5):
            from alpha_gym.data_engine.recording import arrays

            blob = {
                f"{c}/{k}": v
                for c in cameras
                for k, v in dict(
                    depth=np.ones((4, 6), np.float32),
                    intrinsics=np.eye(3),
                    extrinsics=np.eye(4),
                    frame="world",
                ).items()
            }
            artifact = arrays(folder / f"depth-{step:06d}.npz", blob)
            append(stream("calibration"), dict(step=step, artifact=artifact))
    for i, name in enumerate(("locate", "open", "move_to_pose")):
        index = min(i, 1)
        root = i < 2
        call = dict(tool=name, arguments={})
        call_id = f"call_{i + 1:05d}"
        if root:
            append(
                stream("decisions"),
                dict(decision_id=i, observation_step=0, end_step=i * 5, calls=[call], executed=[call_id]),
            )
        owner = dict(
            caller="agent" if root else "controller",
            parent_call_id=None if root else "call_00002",
            call_id=call_id,
            decision_id=index,
        )
        append(stream("calls"), dict(**call, **owner, start_step=0, observation_step=0, version="1.0"))
        evidence = dict(opening="closed") if not i else dict(reason="future_marker")
        append(
            stream("receipts"),
            dict(
                call_id=call_id,
                result=dict(status="success", **evidence),
                end_step=index * 5,
                steps_executed=index * 5,
            ),
        )
    for k, (start, end) in enumerate(((0, 3), (3, 5))):
        append(
            stream("controller_segments"),
            dict(
                schema=SCHEMA,
                **owner,
                tool="move_to_pose",
                phase="servo",
                start_step=start,
                end_step=end,
                derived=True,
                segment_id=k,
                channels=[],
                stop="phase_complete" if not k else "future_marker",
            ),
        )
        for t in range(start, end):
            append(
                stream("actions"),
                dict(
                    step=t,
                    call_id=call_id,
                    segment_id=k,
                    action=[t * 0.125] * 7,
                    requested=[t * 0.125] * 7,
                    dtype="float64",
                    contract="test",
                ),
            )
    return profile


@pytest.mark.parametrize("rgbd", [True, False])
def test_disk_reserve_during_export_cleans_staging_and_allows_retry(tmp_path, rgbd, monkeypatch):
    from types import SimpleNamespace

    from alpha_gym.data_engine.recording import space
    from alpha_gym.data_engine.rua.archive import pack

    src = tmp_path / "public"
    profile = tiny_episode(src, rgbd=rgbd)
    target = tmp_path / "data.rua"
    available = SimpleNamespace(free=3 * space.GIB)
    monkeypatch.setattr(space.shutil, "disk_usage", lambda _: available)
    with space.collection_budget(tmp_path, 2):
        available.free = 2 * space.GIB
        with pytest.raises(OSError, match="disk reserve"):
            pack(src, target, profile)
        assert list(tmp_path.iterdir()) == [src]
        available.free += space.GIB
        pack(src, target, profile)
        assert target.is_file()


@pytest.mark.parametrize("rgbd", [True, False])
def test_roundtrip_causal_and_frame_exact(tmp_path, rgbd):
    from alpha_gym.data_engine.rua.archive import Episode, pack

    src = tmp_path / "public"
    profile = tiny_episode(src, rgbd=rgbd)
    path = tmp_path / "tiny.rua"
    pack(src, path, profile, block=2)
    with Episode(path) as episode:
        episode.verify()
        assert len(episode) == 5
        first, second = list(episode.decisions())
        assert first["input"]["history"] == []
        assert "closed" not in str(first)
        assert second["input"]["history"][0]["receipt"]["opening"] == "closed"
        assert second["target"]["calls"] == [dict(tool="open", arguments={})]
        assert "closed" in second["target"]["rationale"].lower()
        assert "future_marker" not in str(second) and "time_ns" not in str(first)
        assert "plan" not in first["input"] and first["target"]["plan"]
        assert "end_step" not in str(second["input"])
        assert ("depth" in first["input"]["observation"]["cameras"]["agentview"]) == rgbd
        windows = list(episode.action_windows(2))
        assert [(w["step"], len(w["target"])) for w in windows] == [(0, 2), (2, 1), (3, 2)]
        assert not any("future_marker" in str(w["input"]) for w in windows)
        np.testing.assert_equal(
            np.concatenate([w["target"] for w in windows]),
            np.repeat(np.arange(5)[:, None] * 0.125, 7, axis=1),
        )
        assert windows[-1]["input"]["call"]["tool"] == "move_to_pose"
        for step in (4, 0, 2, 5, 1, 3):
            obs = episode.observation(step)
            assert obs["step"] == step
            np.testing.assert_equal(obs["cameras"]["robot0_eye_in_hand"]["rgb"], (90 + step * 71) % 256)
        with pytest.raises(IndexError):
            episode.observation(-1)
        with pytest.raises(ValueError):
            list(episode.action_windows(0))


@pytest.mark.parametrize("bad", ["future", "private", "gap", "profile", "nonfinite"])
def test_pack_refuses_bad_trajectory(tmp_path, bad):
    from alpha_gym.data_engine.rua.archive import pack

    src = tmp_path / "public"
    profile = tiny_episode(src)

    def modify(name, index, field, value):
        f = src / (name + ".jsonl")
        data = [json.loads(line) for line in f.read_text().splitlines()]
        data[index][field] = value
        f.write_text("".join(json.dumps(d) + "\n" for d in data))

    if bad == "future":
        modify("decisions", 0, "observation_step", 3)
    elif bad == "private":
        modify("receipts", 0, "result", {"status": "success", "metadata": {"ground_truth": "forbidden"}})
    elif bad == "gap":
        modify("controller_segments", 1, "start_step", 4)
    elif bad == "nonfinite":
        modify("actions", 2, "action", [float("nan")] * 7)
    else:
        profile = "benchmark_rgb"
    with pytest.raises(ValueError):
        pack(src, tmp_path / "bad.rua", profile)
    assert not (tmp_path / "bad.rua").exists()


@pytest.mark.parametrize("rgbd", [True, False])
def test_archive_identity_does_not_encode_export_time(tmp_path, rgbd):
    from zipfile import ZipFile

    from alpha_gym.data_engine.rua.archive import pack

    source = tmp_path / "public"
    profile = tiny_episode(source, rgbd=rgbd)
    paths = [tmp_path / f"{n}.rua" for n in (1, 2)]
    for path in paths:
        pack(source, path, profile)
        with ZipFile(path) as archive:
            assert all(
                item.date_time == (1980, 1, 1, 0, 0, 0) and item.external_attr >> 16 == 0o600
                for item in archive.infolist()
            )
    assert paths[0].read_bytes() == paths[1].read_bytes()
