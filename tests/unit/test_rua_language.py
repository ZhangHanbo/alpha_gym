"""Upstream annotation conflicts must not become false policy labels or inflated coverage."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.rua.cli import _catalog
from alpha_gym.data_engine.rua.coverage import bindings, coverage
from alpha_gym.data_engine.rua.qualification import language_examples
from alpha_gym.data_engine.rua.setup import prepare
from alpha_gym.data_engine.tasks import bind_task, generate_tasks, registered, related_parents, upstream
from alpha_gym.data_engine.tasks.catalog import check_task
from alpha_gym.data_engine.tasks.language import CORRECTIONS, SUFFIX
from alpha_gym.data_engine.tasks.manifest import _record
from alpha_gym.data_engine.tasks.production import production_row
from alpha_gym.data_engine.verification import check_examples

POT = "libero_pro/libero_10_task/8"


@pytest.mark.parametrize("ref", CORRECTIONS)
def test_annotations_are_explicit_pinned_and_never_counted_as_native(ref, tmp_path):
    original = registered(ref)
    change = CORRECTIONS[ref]
    task = registered(ref + SUFFIX)
    assert task["instruction"] == change.instruction
    assert task["annotation"]["original"] == original["instruction"] == change.original
    assert task["parent_task"] == original["parent_task"]
    assert task["origin"] == "generated" and task["task_id"] == original["task_id"]
    assert task not in generate_tasks("libero_pro", "all")
    assert generate_tasks("libero_pro", task["id"]) == [task]
    assert _catalog(ref, None, True)["training_annotation"]["ref"] == task["id"]
    assert _catalog(task["id"], None, True) == _catalog(ref, None, True)
    assert ref + SUFFIX not in upstream.references() and bindings(ref) == (None, [])
    for track in ("test_task", "test_transfer"):
        with pytest.raises(ValueError, match="training track"):
            _record(task["id"], 0, track)
    with pytest.raises(ValueError, match="@language"):
        prepare(tmp_path / "blocked", ref)
    assert not (tmp_path / "blocked").exists()
    with pytest.raises(ValueError, match="@language"):
        production_row(ref, 55)
    case = validate(production_row(task["id"], 55))
    assert case.task_id == original["task_id"] and case.instance is None and not case.protocol_id
    assert all(check_examples(task, language_examples()).values())
    task["instruction"] = change.original
    with pytest.raises(ValueError, match="Unregistered"):
        check_task(task)


def test_annotation_rejects_unreviewed_problem_and_changed_geometry(monkeypatch):
    with pytest.raises(ValueError, match="Unknown training"):
        registered("libero_classic/libero_90/38" + SUFFIX)
    with pytest.raises(ValueError, match="Unknown training"):
        registered(POT + SUFFIX * 2)
    original = upstream.definition(POT)
    original["problem"]["initial"][1][2] = "unknown"
    monkeypatch.setattr(upstream, "definition", lambda ref: original)
    with pytest.raises(ValueError, match="reviewed"):
        registered(POT + SUFFIX)


def test_no_alias_reward_without_the_native_goal_or_after_bad_contact():
    task = registered(POT + SUFFIX)
    row = _record(task["id"], 0, "train")
    raw = dict(instruction=CORRECTIONS[POT].original)
    data = SimpleNamespace(qpos=np.zeros(3), ncon=0, contact=[])
    env = SimpleNamespace(
        case=validate(row),
        _backend=SimpleNamespace(_native=SimpleNamespace(sim=SimpleNamespace(data=data))),
        reset=lambda: (raw, {"success": False}),
        observe=lambda: raw,
        step=lambda ok: (raw, float(ok), ok, False, {"success": ok}),
    )
    bound = bind_task(env, row)
    obs, info = bound.reset()
    assert not info["success"] and obs == bound.observe() == {"instruction": task["instruction"]}
    assert raw["instruction"] != obs["instruction"] and bound.language_ref == task["id"]
    assert not bound.step(False)[-1]["success"] and bound.step(True)[-1]["success"]
    bound.reset()
    data.contact, data.ncon = [SimpleNamespace(dist=-0.012)], 1
    bound.step(False)
    data.ncon = 0
    result = bound.step(True)[-1]
    assert not result["success"] and result["native_metrics"]["native_success"]
    raw["instruction"] = "different task"
    with pytest.raises(ValueError, match="changed"):
        bound.observe()


def test_coverage_keeps_reviewed_and_raw_bindings_separate():
    assert "libero/90/38" in related_parents("libero/10/8")
    row = coverage(environment="libero_pro", details=True)["tasks"][POT]
    assert row["controller"] is None and not row["measured"]
    alt = row["training_annotation"]
    assert not alt["measured"] and alt["controller"] == "cookware"
    assert set(alt["profiles"]) == {"benchmark_rgb", "robot_rgbd"}
