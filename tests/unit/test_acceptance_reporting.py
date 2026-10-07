"""Failure evidence must survive both task and encoder errors."""

import json
import sys

import pytest

from alpha_gym.benchmarks.causal_dual_franka import acceptance_video


@pytest.mark.parametrize("encoder_failure", [False, True])
def test_failed_acceptance_writes_report(monkeypatch, tmp_path, encoder_failure):
    report = tmp_path / "reports" / "results.json"
    monkeypatch.setattr(
        sys, "argv", ["acceptance", "--output", str(tmp_path / "demo.mp4"), "--report", str(report)]
    )
    count = 0

    def chapter(path, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("camera failed")
        path.write_bytes(b"test clip")
        return {"success": count != 5}

    for name in ("_run_expert_clip", "_run_simultaneous_clip", "_run_collision_clip"):
        monkeypatch.setattr(acceptance_video, name, chapter)

    def concat(clips, output):
        # Evidence exists even before the external encoder is invoked.
        saved = json.loads(report.read_text())
        assert len(saved["chapters"]) == 9 and not saved["passed"]
        assert len(clips) == 8
        if encoder_failure:
            raise RuntimeError("ffmpeg failed")
        output.write_bytes(b"test video")

    monkeypatch.setattr(acceptance_video, "_concat", concat)
    assert acceptance_video.main() == 1
    saved = json.loads(report.read_text())
    assert saved["complete"] and not saved["passed"]
    assert "camera failed" in saved["chapters"][1]["error"]
    assert bool(saved["error"]) == encoder_failure
