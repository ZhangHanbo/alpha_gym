"""Integrity, action masks and decision-time observations at the training boundary."""

from __future__ import annotations

import numpy as np
import pytest

from alpha_gym.data_engine.rua.actions import batches, collate, layout
from alpha_gym.data_engine.rua.alignment import project, validate
from alpha_gym.data_engine.rua.archive import Episode, pack
from alpha_gym.data_engine.rua.context import ANNOTATION, V2, V3, annotate
from alpha_gym.data_engine.rua.dataset import DATASET, Dataset, file_hash
from alpha_gym.data_engine.util import digest, rows, write
from tools.rua.check_training import _check_windows

from .test_rua_training import tiny_episode


def _dataset(folder):
    src = folder / "source"
    profile = tiny_episode(src)
    target = folder / "training"
    path = target / "episode-000000000.rua"
    entry = pack(src, path, profile)
    entry.update(file=path.name, sha256=file_hash(path))
    body = dict(schema=DATASET, profile=profile, published=False, episodes=[entry])
    write(target / "manifest.json", dict(**body, sha256=digest(body)))
    return Dataset(target)


def test_inspection_marks_future_evidence_and_control_ownership(tmp_path):
    from alpha_gym.data_engine.rua.inspection import inspect_sample

    ds = _dataset(tmp_path)
    start = inspect_sample(ds.root)
    assert start["prior"]["last_turn"] == []
    assert start["after"]["actions"] == 0 and not start["after"]["controller_segments"]
    end = inspect_sample(ds.root, decision=1)
    assert "future_marker" not in str((end["prior"], end["target"]))
    assert end["prior"]["last_turn"][0]["receipt"]["opening"] == "closed"
    assert end["episode_end"]["stop"] == "future_marker"
    assert "gripper_command" not in end["episode_end"]
    assert [x["span"] for x in end["after"]["controller_segments"]] == [[0, 3], [3, 5]]
    root, child = end["after"]["calls"]
    assert child["parent"] == root["id"] and end["after"]["actions"] == 5
    with ds.open(0) as episode:
        part = next(episode.controller_segments(1))
        part["stop"] = "changed"
        assert next(episode.controller_segments())["stop"] == "phase_complete"
        with pytest.raises(IndexError):
            list(episode.controller_segments(-1))
    for invalid in ({"episode": 1}, {"episode": False}, {"decision": 2}, {"decision": -1}):
        with pytest.raises(ValueError):
            inspect_sample(ds.root, **invalid)


def test_nested_tool_trace_excludes_future_outcomes_by_default(tmp_path):
    profile = tiny_episode(tmp_path / "test")
    pack(tmp_path / "test", tmp_path / "example.rua", profile)
    with Episode(tmp_path / "example.rua") as episode:
        calls = list(episode.tool_calls())
        assert [x["tool"] for x in calls] == ["locate", "open", "move_to_pose"]
        assert all("outcome" not in x for x in calls)
        root, child = list(episode.tool_calls(1, include_results=True))
        assert child["parent_call_id"] == root["call_id"]
        assert child["outcome"]["end_step"] == len(episode)
        root["arguments"]["extra"] = True
        assert "extra" not in next(episode.tool_calls(1))["arguments"]
        with pytest.raises(IndexError):
            list(episode.tool_calls(-1))


def test_learner_checker_compares_actual_unpadded_windows_to_archive(tmp_path):
    pytest.importorskip("torch")
    ds = _dataset(tmp_path)
    views = list(batches(ds, batch_size=2, horizon=2))
    checked = _check_windows(views, ds.samples("actions", window=2))
    assert (checked["controls"], checked["windows"], checked["slots"]) == (5, 3, 6)
    assert checked["max_cast_error"] < 1e-7
    with pytest.raises(ValueError, match="Incomplete"):
        _check_windows(views[:-1], ds.samples("actions", window=2))
    batch = views[0][1]
    batch["action_is_pad"][0, 0] = True
    with pytest.raises(ValueError, match="mask"):
        _check_windows(views, ds.samples("actions", window=2))
    batch["action_is_pad"][0, 0] = False
    batch["actions"][0, 0, 0] += 0.05
    with pytest.raises(ValueError, match="window differs"):
        _check_windows(views, ds.samples("actions", window=2))


def test_action_batches_cover_every_timestep_once(tmp_path):
    torch = pytest.importorskip("torch")
    ds = _dataset(tmp_path)
    views = list(batches(ds, batch_size=2, horizon=2, embed=lambda prompts: [[1.0, 0.0]] * len(prompts)))
    assert len(views) == 2
    spec, batch = views[0]
    assert (spec.fps, spec.states, spec.actions) == (20, 8, 7)
    assert list(batch["obs"]["image"].shape) == [2, 1, 3, 256, 256]
    assert list(batch["obs"]["state"].shape) == [2, 1, 8]
    assert list(batch["task_emb"].shape) == [2, 2]
    assert set(batch["obs"]) == {"image", "wrist_image", "state"}
    assert [b["action_is_pad"].tolist() for _, b in views] == [
        [[False, False], [False, True]],
        [[False, False]],
    ]
    values = torch.cat([b["actions"][~b["action_is_pad"]] for _, b in views])
    np.testing.assert_equal(values.numpy(), np.repeat(np.arange(5)[:, None] * 0.125, 7, axis=1))
    assert not list(batches(ds, rank=1, workers=2))
    with pytest.raises(ValueError):
        list(batches(ds, rank=2, workers=2))
    with ds.open(0) as episode:
        sample = next(episode.action_windows(2))
        with pytest.raises(ValueError, match="text vector"):
            collate([sample], layout(episode), 2, embed=lambda prompts: [[float("nan")]])
        sample["step"] += 1
        with pytest.raises(ValueError, match="action window"):
            collate([sample], layout(episode), 2)


def test_unlisted_manifest_item_and_mutated_archive_never_train(tmp_path):
    ds = _dataset(tmp_path)
    with pytest.raises(ValueError, match="publication"):
        Dataset(ds.root, require_published=True)
    (ds.root / "debug.log").write_text("private journal")
    with pytest.raises(ValueError, match="Unlisted"):
        Dataset(ds.root)
    path = next(ds.root.glob("*.rua"))
    with path.open("ab") as out:
        out.write(b"!")
    with pytest.raises(ValueError, match="checksum"):
        ds.open(0)


@pytest.mark.parametrize(
    "mutation",
    [
        "metadata",
        "time",
        "nested",
        "caller",
        "slot",
        "feature",
        "tool",
        "field",
        "target",
        "segment",
        "stop",
        "argument",
        "observer",
    ],
)
def test_unknown_channels_and_causality_fail_closed(tmp_path, mutation):
    src = tmp_path / "public"
    data, actions, _ = project(src, tiny_episode(src))
    receipt = data["receipts"]["call_00001"]["result"]
    if mutation == "metadata":
        receipt["diagnosis"] = {"task": "secret"}
    if mutation == "time":
        receipt["observation_ref"] = 1
    if mutation == "nested":
        receipt["measurements"] = {"distance_m": 0.01, "xyz_of_target": [1, 2, 3]}
    if mutation == "caller":
        data["calls"]["call_00003"]["caller"] = "agent_2"
    if mutation == "slot":
        data["environment_id"] = "unpublished"
    if mutation == "feature":
        receipt["position"] = [{"label": "bad"}]
    if mutation == "tool":
        data["tools"][0]["annotation"] = "unreleased"
    if mutation == "field":
        data["turns"][0]["evaluation"] = True
    if mutation == "target":
        data["turns"][1]["target"]["plan"] = ["Changed plan"]
    if mutation == "segment":
        data["segments"][0]["parent_call_id"] = None
    if mutation == "stop":
        data["segments"][0]["stop"] = "episode_boundary"
    if mutation == "argument":
        data["calls"]["call_00003"]["arguments"] = {"sim_pose": []}
    if mutation == "observer":
        data["proprioception"][0]["pose_objects"] = [0] * 3
    with pytest.raises(ValueError):
        validate(data, actions)


@pytest.mark.parametrize("stream", ["calls", "receipts"])
def test_repeated_identifiers_do_not_collapse_silently(tmp_path, stream):
    root = tmp_path / "public"
    profile = tiny_episode(root)
    file = root / (stream + ".jsonl")
    from alpha_gym.data_engine.util import append

    append(file, next(rows(file)))
    with pytest.raises(ValueError, match="Duplicate"):
        project(root, profile)


def test_basket_labels_are_versioned_and_use_the_prior_return():
    instruction = "Put both the butter and the cream cheese box in the basket"
    current = dict(tool="move_to_pose", arguments=dict(position=[0.2, 0.1, 0.1], grip="closed"))
    before = dict(
        action=dict(tool="set_gripper", arguments=dict(grip="closed")),
        receipt=dict(status="success", measurements=dict(gripper_width_m=0.04)),
    )
    target = annotate(instruction, [current], before)
    assert "check for a slip" in target["rationale"]
    legacy = annotate(instruction, [current], before, version=V3)
    assert len(legacy["plan"]) == 7 and "butter" in legacy["plan"][0] and "cream cheese" in legacy["plan"][3]
    assert legacy["source"] == V3 and target["source"] == ANNOTATION
    assert "groceries settle" in target["plan"][0]
    assert target["plan"][1:] == legacy["plan"]
    assert target["evidence"]["measurements"]["gripper_width_m"] == 0.04
    assert annotate(instruction, [current], before, version=V2)["plan"] != target["plan"]


def test_reordered_groceries_do_not_imply_an_unobserved_can_size():
    instruction = "Put both the alphabet soup and tomato sauce in the basket"
    request = dict(tool="set_gripper", arguments=dict(grip="open", max_steps=6))
    target = annotate(instruction, [request], None)
    assert "If it is wide, pack the tomato sauce first" in target["plan"][1]
    assert "wrist still" in target["rationale"]
    assert "If it is wide" not in str(annotate(instruction, [request], None, version=V3))


@pytest.mark.parametrize("extra", ["manifest", "entry", "published", "counter"])
def test_rehashed_unexpected_manifest_data_rejected(tmp_path, extra):
    from alpha_gym.data_engine.util import read

    ds = _dataset(tmp_path)
    path = ds.root / "manifest.json"
    body = read(path)
    body.pop("sha256")
    if extra == "manifest":
        body["private_trace"] = "secret"
    elif extra == "entry":
        body["episodes"][0]["reset"] = "secret"
    elif extra == "published":
        body["published"] = 1
    else:
        body["episodes"][0]["steps"] = 5.0
    write(path, dict(**body, sha256=digest(body)))
    with pytest.raises(ValueError):
        Dataset(ds.root)


def test_unexecuted_request_still_has_a_public_schema(tmp_path):
    from alpha_gym.data_engine.rua.schema import check_structure

    source = tmp_path / "public"
    data, _, _ = project(source, tiny_episode(source))
    requests = data["turns"][0]["target"]["calls"]
    requests.append(dict(tool="open", arguments=dict(task_coordinates=[1, 2, 3])))
    with pytest.raises(ValueError, match="public trajectory field"):
        check_structure(data)


def test_rgb_tool_list_excludes_back_projection(tmp_path):
    from alpha_gym.data_engine.rua.schema import check_structure

    source = tmp_path / "public"
    data, _, _ = project(source, tiny_episode(source, rgbd=False))
    data["tools"].append(dict(name="back_project", inputs=[], category="geometry"))
    with pytest.raises(ValueError, match="Depth tool"):
        check_structure(data)
