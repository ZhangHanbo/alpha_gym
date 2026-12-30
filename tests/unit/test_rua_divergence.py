"""Physics failures remain in the denominator. A broken prefix cannot become a success."""

from __future__ import annotations

from xml.etree.ElementTree import XML

import numpy as np
import pytest

from alpha_gym.data_engine.engine import _check_evidence
from alpha_gym.data_engine.execution.divergence import artifact_digest, failed_screen
from alpha_gym.data_engine.tasks.restock import _room_offset
from alpha_gym.data_engine.util import append, digest, read, write


def _fixture(tmp_path):
    path = tmp_path / "episodes/lost/00"
    row = dict(
        id="lost",
        track="train",
        role="validation",
        case=dict(env_id="libero_classic"),
        scene_template="study",
        parent_task="parent",
        task_ref="libero_classic/libero_90/73",
    )
    program = dict(profile="robot_rgbd")
    meta = dict(row=row, producer="agent", profile="robot_rgbd", phase="validation", toolset="skills")
    audit = dict(safe=True, cross_edition_checked=True, fingerprint="place", physical_digest="start")
    write(path / "metadata.json", meta)
    write(path / "audit.json", audit)
    write(path / "public/program.json", program)
    (path / "private").mkdir()
    append(path / "public/calls.jsonl", dict(caller="agent"))
    for n in [0, 1]:
        append(path / "private/dispatch.jsonl", dict(step=n, call_id="moving"))
        append(path / "private/world.jsonl", dict(physics_step=n * 25))
        append(path / "public/observations.jsonl", dict(step=n))
    append(path / "private/effects.jsonl", dict(step=0))
    append(path / "public/actions.jsonl", dict(step=0))
    write(path / "private/uncertain.json", dict(step=1, previous=25, current=-234, call_id="moving"))
    _seal(path)
    return row, path, program


def _seal(path):
    write(
        path / "failure.json",
        dict(
            case="lost",
            profile="robot_rgbd",
            phase="validation",
            status="error",
            success=False,
            error_type="PhysicsClockError",
            artifacts=artifact_digest(path),
        ),
    )


def test_lost_screen_is_bound_to_one_layout_but_never_trainable(tmp_path):
    row, path, program = _fixture(tmp_path)
    item = failed_screen(path, row, digest(program), "robot_rgbd", "skills")
    assert item["steps"] == 1 and not item["success"] and item["layout"] == "place"
    assert not (path / "result.json").exists()
    records = {"lost": row}
    frozen = dict(task=row["task_ref"], program=program, evidence=[item], toolset="skills")
    _check_evidence(tmp_path, frozen, records)
    with pytest.raises(ValueError, match="clock failure"):
        _check_evidence(tmp_path, dict(frozen, evidence=[dict(item, success=True)]), records)
    with pytest.raises(ValueError, match="screening loss"):
        failed_screen(path, row, "another", "robot_rgbd", "skills")
    append(path / "private/dispatch.jsonl", dict(step=2))
    with pytest.raises(ValueError, match="screening loss"):
        _check_evidence(tmp_path, frozen, records)


@pytest.mark.parametrize("change", [dict(current=26), dict(previous=51), dict(step=7), dict(call_id="other")])
def test_resealing_does_not_make_an_impossible_clock_failure_valid(tmp_path, change):
    row, path, program = _fixture(tmp_path)
    journal = path / "private/uncertain.json"
    write(journal, dict(read(journal), **change))
    _seal(path)
    with pytest.raises(ValueError, match="prefix"):
        failed_screen(path, row, digest(program), "robot_rgbd", "skills")


def test_corner_walls_move_the_kitchen_fixture_before_compilation():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation

    def room(x):
        return XML(
            f'<worldbody><body name="wall_test" pos="{x} 0 1.5">'
            '<geom type="box" size=".02 .4 1.5" /></body></worldbody>'
        )

    assert _room_offset(room(0.14), np.array([0, 0, 0.977]), rotation.identity()) == pytest.approx(0.068)
    assert _room_offset(
        room(-0.14), np.array([0, 0, 0.977]), rotation.from_euler("z", np.pi)
    ) == pytest.approx(0.068)
    assert _room_offset(room(1.2), np.array([0, 0, 0.977]), rotation.identity()) == 0
    with pytest.raises(ValueError, match="workspace"):
        _room_offset(room(0.09), np.array([0, 0, 0.977]), rotation.identity())
