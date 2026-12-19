"""Headless native audit is independent of whether the recorded task succeeded."""

from __future__ import annotations

import numpy as np
import pytest

from alpha_gym.data_engine.evaluation import replay
from alpha_gym.data_engine.recording import sha
from alpha_gym.data_engine.util import digest, encode, read, rows, write

from .test_data_replay import _record


@pytest.mark.requires_pybullet
def test_native_failure_reproduces_without_rendering_or_rewriting(tmp_path):
    sealed = _record(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    report = replay.replay_audit(tmp_path)
    assert report["matched"] and report["episode_digest"] == sealed
    assert report["rgb_comparison"] == "unchecked" and report["rgb_frames_checked"] == 0
    assert report["replayed_steps"] == report["recorded_steps"] == 2
    assert report["replayed_success"] is report["recorded_success"] is False
    assert report["max_error"] == 0 and report["divergence"] is None
    assert sorted(tmp_path.rglob("*")) == before
    assert replay.verify(tmp_path)["digest"] == sealed


@pytest.mark.requires_pybullet
def test_resealed_private_state_drift_is_reported(tmp_path):
    _record(tmp_path)
    journal = tmp_path / "private/world.jsonl"
    states = list(rows(journal))
    states[1]["world"]["contacts"] = []
    assert list(rows(journal))[1]["world"]["contacts"]
    journal.write_text("".join(encode(row) + "\n" for row in states))
    result = read(tmp_path / "result.json")
    result.pop("digest")
    result["checksums"]["private/world.jsonl"] = sha(journal)
    write(tmp_path / "result.json", dict(result, digest=digest(result)))
    report = replay.replay_audit(tmp_path)
    assert not report["matched"]
    assert report["divergence"] == dict(field="world", step=1, error=None)


@pytest.mark.requires_pybullet
def test_reset_mismatch_stops_before_first_action(tmp_path, monkeypatch):
    _record(tmp_path)
    monkeypatch.setattr(replay, "state", lambda *_: {"unexpected": True})
    report = replay.replay_audit(tmp_path)
    assert not report["matched"] and report["replayed_steps"] == 0
    assert report["divergence"]["field"] == "reset"
    assert report["replayed_success"] is None


@pytest.mark.requires_pybullet
def test_exact_rgb_rerenders_reset_and_terminal_and_finds_one_resealed_pixel(tmp_path):
    _record(tmp_path)
    report = replay.replay_audit(tmp_path, check_rgb=True)
    assert report["matched"] and report["rgb_comparison"] == "exact"
    assert report["rgb_frames_checked"] == 9 and report["rgb_divergence"] is None

    journal = tmp_path / "public/observations.jsonl"
    observations = list(rows(journal))
    frame = observations[-1]["frame"]
    archive = journal.parent / frame["file"]
    camera = "right_wrist_0_rgb"
    with np.load(archive, allow_pickle=False) as data:
        pixels = dict(data)
    pixels[camera][0, 0, 0] ^= 1
    np.savez_compressed(archive, **pixels)
    frame["sha256"] = sha(archive)
    journal.write_text("".join(encode(row) + "\n" for row in observations))
    result = read(tmp_path / "result.json")
    result.pop("digest")
    result["checksums"]["public/observations.jsonl"] = sha(journal)
    write(tmp_path / "result.json", dict(result, digest=digest(result)))
    assert replay.replay_audit(tmp_path)["matched"]
    report = replay.replay_audit(tmp_path, check_rgb=True)
    assert not report["matched"] and report["rgb_frames_checked"] == 9
    assert report["rgb_divergence"] == dict(step=2, camera=camera)
    assert report["divergence"]["field"] == f"rgb.{camera}"
