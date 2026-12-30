"""Run bounded counterfactual continuations without copying or rewriting the parent."""

from __future__ import annotations

import numpy as np
import pytest

from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.execution.host import attempt
from alpha_gym.data_engine.intervention import intervene
from alpha_gym.data_engine.util import read, rows
from alpha_gym.simulations.randomization import SceneRecipe


def _move(session):
    q = session.observe()["proprioception"]
    action = np.r_[q[:8], 20.0, q[8:], 20.0]
    action[0] += 0.01
    return dict(tool="native_step", arguments={"action": action.tolist()})


def _source(session):
    session.act([dict(tool="observe", arguments={}), _move(session)])
    session.act([dict(tool="get_robot_state", arguments={})])
    session.act([_move(session)])
    session.finish()


def _alternate(session):
    prefix = session.history()
    assert [entry["action"]["tool"] for entry in prefix] == ["observe", "native_step"]
    results = session.act([dict(tool="get_history", arguments={})])
    assert [r["tool"] for r in results[0]["history"]] == ["observe", "native_step"]
    session.act([_move(session), _move(session)])
    raise AssertionError("Control budget should stop at one step")


def _observe(session):
    assert session.history() == []
    session.act([dict(tool="observe", arguments={})])
    session.finish()


def _fresh(source, profile, recipe=None):
    outcome = attempt(
        example(0, 0), source, profile=profile, phase="diagnostic", producer_fn=_source, recipe=recipe
    )
    assert outcome["status"] == "finished", outcome
    return verify(source)


@pytest.mark.requires_pybullet
@pytest.mark.parametrize("profile", ["benchmark_rgb", "robot_rgbd"])
def test_continuation_keeps_history_and_own_clock(tmp_path, profile):
    pytest.importorskip("pybullet")
    source, branch = tmp_path / "parent", tmp_path / "child"
    recipe = SceneRecipe(seed=137, rgb_noise=2) if profile == "benchmark_rgb" else None
    parent = _fresh(source, profile, recipe)
    result = intervene(source, 1, branch, _alternate, max_steps=1)
    assert verify(source) == parent and verify(branch) == result
    assert not result["qualified"] and not result["freeze_digest"] and result["phase"] == "branch"
    assert result["status"] == "step_budget" and result["steps"] == 1 and result["decisions"] == 2
    lineage = read(branch / "private/branch.json")
    assert lineage["verified"] and lineage["recovery_level"] in ("A", "B")
    assert lineage["fork_step"] == lineage["decision"] == 1 and lineage["parent_digest"] == parent["digest"]
    from alpha_gym.data_engine.evaluation.metrics import measure
    from alpha_gym.data_engine.evaluation.report import report as coverage

    pilot = coverage([source, branch], profile=profile)
    assert pilot["phase"] == "diagnostic" and pilot["excluded_phases"] == {"branch": 1}
    forks = coverage([source, branch], profile=profile, phase="branch")
    assert forks["excluded_phases"] == {"diagnostic": 1}
    assert sum(forks["attempt_counts"].values()) == 1
    report = measure([source, branch])["overall"]
    assert report["branch_reproduction"]["wins"] == report["branch_reproduction"]["total"] == 1
    assert report["recovery_levels"] == {lineage["recovery_level"]: 1}
    assert report["releasable"] == 0
    parent_world = list(rows(source / "private/world.jsonl"))[1]
    child_world = next(rows(branch / "private/world.jsonl"))
    assert {**parent_world, "step": 0} == child_world
    assert len(list(rows(branch / "public/observations.jsonl"))) == 2
    assert next(rows(branch / "public/calls.jsonl"))["sources"]["prior_receipts"] == 2
    with pytest.raises(ValueError, match="training episode"):
        intervene(branch, 0, tmp_path / "nested", _alternate)
    with pytest.raises(ValueError, match="outside"):
        intervene(source, 0, source / "new", _alternate)


@pytest.mark.requires_pybullet
def test_intervention_rejects_unmatched_observations_or_states(tmp_path, monkeypatch):
    pytest.importorskip("pybullet")
    from alpha_gym.data_engine import intervention

    source = tmp_path / "source"
    _fresh(source, "benchmark_rgb")
    result = intervene(source, 0, tmp_path / "zero", _observe)
    assert result["steps"] == 0 and result["decisions"] == 1
    assert verify(tmp_path / "zero") == result
    original = intervention.sensors

    def changed(env, raw, profile):
        obs, cal = original(env, raw, profile)
        rgb = obs["cameras"]["base_0_rgb"]["rgb"].copy()
        rgb[0, 0, 0] ^= 1
        obs["cameras"]["base_0_rgb"]["rgb"] = rgb
        return obs, cal

    monkeypatch.setattr(intervention, "sensors", changed)
    with pytest.raises(ValueError, match="Camera prefix diverged"):
        intervene(source, 1, tmp_path / "mismatch", _alternate)
    assert not (tmp_path / "mismatch/result.json").exists()
    monkeypatch.setattr(intervention, "sensors", original)
    monkeypatch.setattr(intervention, "state", lambda *args: {"world": "different"})
    with pytest.raises(ValueError, match="Physical prefix diverged"):
        intervene(source, 1, tmp_path / "different", _alternate)
    assert read(tmp_path / "different/failure.json")["status"] == "error"
    with pytest.raises(ValueError, match="Unknown decision"):
        intervene(source, 3, tmp_path / "absent", _observe)


def _libero_source(session):
    session.act([dict(tool="native_step", arguments=dict(action=[0.04, 0, 0, 0, 0, 0, -1]))])
    session.act([dict(tool="get_robot_state", arguments={})])
    session.finish()


def _libero_alternate(session):
    assert len(session.history()) == 1
    session.act([dict(tool="native_step", arguments=dict(action=[0, 0.04, 0, 0, 0, 0, -1]))])
    session.finish()


@pytest.mark.parametrize("edition", ["classic", "pro"])
def test_libero_continuation(tmp_path, edition):
    import os

    if os.getenv("ALPHA_GYM_TEST_LIBERO_" + edition.upper()) != "1":
        pytest.skip("Requires pinned LIBERO installation")
    row = example(3 if edition == "classic" else 5, 0)
    source = tmp_path / "src"
    result = attempt(row, source, phase="diagnostic", producer_fn=_libero_source)
    assert result["status"] == "finished", result
    branch = tmp_path / "branch"
    assert intervene(source, 1, branch, _libero_alternate)["steps"] == 1
    assert verify(branch)["phase"] == "branch"
    print(edition, read(branch / "private/branch.json")["recovery_level"])


@pytest.mark.requires_pybullet
@pytest.mark.parametrize("profile", ["benchmark_rgb", "robot_rgbd"])
def test_native_replay_uses_collection_clock_and_block_frames(tmp_path, profile):
    from alpha_gym.data_engine.evaluation.replay import replay_audit

    pytest.importorskip("pybullet")
    recipe = SceneRecipe(seed=137, rgb_noise=2) if profile == "benchmark_rgb" else None
    result = _fresh(tmp_path / "source", profile, recipe)
    report = replay_audit(tmp_path / "source", check_rgb=True)
    assert report["matched"], report
    assert report["rgb_frames_checked"] == (result["steps"] + 1) * 3
    assert report["episode_digest"] == result["digest"]
