"""Exercise the trainer boundary without requiring any native simulator."""

from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.core.contracts import ActionSpec
from alpha_gym.data_engine.cases import (
    ROLES,
    build_manifest,
    example,
    frozen_kitchens,
    training_tasks,
    validate,
)
from alpha_gym.data_engine.datasets import decisions
from alpha_gym.data_engine.datasets.export import VIEWS, export
from alpha_gym.data_engine.datasets.verify import partial, verify
from alpha_gym.data_engine.execution.host import attempt
from alpha_gym.data_engine.execution.observations import CAMERAS
from alpha_gym.data_engine.execution.public import Context
from alpha_gym.data_engine.harness.contracts import ToolSpec
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.optimization import rank, wilson
from alpha_gym.data_engine.planning.regression import programs, regress
from alpha_gym.data_engine.planning.tamp import normal_choices, refinements
from alpha_gym.data_engine.privileged import radio
from alpha_gym.data_engine.privileged.state import sensors
from alpha_gym.data_engine.recording import Recorder
from alpha_gym.data_engine.util import digest, encode, rows, write

RGB = "benchmark_rgb"
DEPTH = "robot_rgbd"


def test_all_roles_and_protected_splits(tmp_path):
    seen = set()
    identities = set()
    for role, ordinals in ROLES.items():
        batch = build_manifest(role)
        assert batch["sha256"] == digest(batch["records"])
        assert len(batch["records"]) == 10 * len(ordinals)
        for row in batch["records"]:
            case = validate(row)
            assert case.protocol_id is None and row["id"] not in seen
            seen.add(row["id"])
            identities.add(digest(row["case"]))
            if case.env_id.startswith("libero"):
                assert case.instance is None and case.options["init_mode"] == "seeded"
            elif case.env_id == "robocasa365":
                assert case.split == "pretrain" and case.seed not in frozen_kitchens()
            else:
                assert case.split == "train"
    assert len(identities) == len(seen) == 280
    bulk = build_manifest("production")["records"]
    assert len(bulk) == 6130
    assert len(seen.union(r["id"] for r in bulk)) == 6410
    assert len(identities.union(digest(r["case"]) for r in bulk)) == 6410
    assert len(frozen_kitchens()) == 31700
    assert {k: len(v) for k, v in training_tasks().items()} == {"dual_franka": 132, "robocasa365": 266}
    altered = example(3, 0)
    altered["case"]["instance"] = 0
    with pytest.raises(ValueError, match="changed"):
        validate(altered)
    assert validate(example(3, 0)).instance is None
    with pytest.raises(ValueError, match="frozen"):
        attempt(example(4, 24), tmp_path / "protected", frozen={})
    assert not (tmp_path / "protected").exists()


def _inputs(hidden):
    raw = dict(
        instruction="open the middle drawer",
        private_goal=hidden,
        proprioception={
            **{
                k: np.zeros(n)
                for k, n in {
                    "robot0_joint_pos": 7,
                    "robot0_eef_pos": 3,
                    "robot0_eef_quat": 4,
                    "robot0_gripper_qpos": 2,
                }.items()
            },
            "hidden": hidden,
        },
        cameras={
            n: dict(
                rgb=np.zeros((8, 8, 3), np.uint8),
                depth=np.full((8, 8), hidden),
                intrinsics=np.eye(3),
                extrinsics=np.eye(4),
                mask=hidden,
            )
            for n in CAMERAS["libero_classic"]
        },
    )
    env = SimpleNamespace(case=validate(example(3, 0)), camera_names=CAMERAS["libero_classic"])
    return env, raw


def test_hidden_substitution_and_closed_interpreter():
    def run(hidden):
        obs, extra = sensors(*_inputs(hidden), RGB)
        assert np.all(extra["agentview"]["depth"] == hidden)
        assert "hidden" not in obs["proprioception"] and set(obs["cameras"]["agentview"]) == {"rgb"}
        log = []
        ctx = Context(log.append, obs, env_id="libero_classic", profile=RGB, models={}, horizon=50)
        assert not ctx.has("back_project")
        program = next(programs("opened", RGB, ctx.specs, {}))
        with pytest.raises(ValueError, match="grounded"):
            ctx.run(replace(program, calls=("native_step",)))
        with pytest.raises(ValueError, match="parameters"):
            ctx.call("locate", query="handle", oracle_id=hidden)
        assert ctx.run(program) == "uncertain"
        assert [event[1]["caller"] for event in log if event[0] == "begin"] == ["agent", "skill"]
        return encode(log)

    assert run(3) == run(149)
    obs, _ = sensors(*_inputs(2), DEPTH)
    assert "depth" in obs["cameras"]["agentview"] and "mask" not in obs["cameras"]["agentview"]


def test_regression_alternatives_cycles_and_preserved_order():
    def spec(name, needs, produces):
        return ToolSpec(name, "planning", "primitive", (), requires=tuple(needs), produces=(produces,))

    tools = {
        t.name: t
        for t in (
            spec("a", ["image"], "box"),
            spec("b", ["box"], "pose"),
            spec("c", ["pose", "box"], "done"),
            spec("loop", ["done"], "done"),
            spec("skill", ["instruction"], "done"),
        )
    }
    assert list(regress("done", tools)) == [("a", "b", "c"), ("skill",)]
    instruction = (
        "move every green block to the left target zone, then move every red block to the right target zone."
    )
    teacher = dict(
        selected=0,
        goal="placed",
        alternatives=[
            dict(moves=[dict(clause=i, object="GT_42") for i in seq])
            for seq in ([1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1])
        ],
    )
    teacher["refinement"] = refinements(teacher, instruction)
    assert [p["witness"] for p in teacher["refinement"]] == [1]
    paths = list(normal_choices(teacher, RGB, registry("dual_franka", RGB), {}))
    assert len(paths) == 2 and "GT_42" not in encode([asdict(p) for p in paths])


def test_paired_selection():
    scenes = [
        dict(case=str(i), reset=str(i), group=i % 2, success=True, qualified=True, steps=100)
        for i in range(16)
    ]
    cheap = [dict(r, steps=4) for r in scenes]
    fragile = [dict(r, success=i % 2 == 0) for i, r in enumerate(cheap)]
    assert [r["id"] for r in rank(dict(slow=scenes, cheap=cheap, fragile=fragile))] == [
        "cheap",
        "slow",
        "fragile",
    ]
    assert 0.8 < wilson(16, 16)[0] < 0.81
    with pytest.raises(ValueError, match="Unpaired"):
        rank(dict(a=cheap, b=scenes[:-1]))


def _trace(root, *, interrupted=False):
    row = example(3, 0)
    write(root / "metadata.json", dict(schema="alpha_gym.tamp/v1", row=row, profile=RGB, phase="diagnostic"))
    write(root / "audit.json", dict(physical_digest="state", fingerprint="layout", safe=True))
    spec = ActionSpec("osc", (7,), "float64", "world")
    rec = Recorder(root, RGB, spec)
    tools = registry("libero_classic", RGB)
    program = asdict(next(programs("opened", RGB, tools, {})))
    write(rec.public / "program.json", program)
    write(
        rec.public / "tools.json",
        dict(tools=[asdict(t) for t in tools.values()], providers={}, contract="osc"),
    )
    obs, cal = sensors(*_inputs(66), RGB)
    rec.observe(obs, cal, dict(secret="hidden_pose"), {})
    for name, ref, parent, caller in (("open", "1", None, "agent"), ("move_to_pose", "2", "1", "controller")):
        rec.begin(
            dict(
                tool=name,
                version="1.0",
                arguments={},
                start_step=0,
                observation_step=0,
                call_id=ref,
                parent_call_id=parent,
                caller=caller,
            )
        )
    command = np.arange(7, dtype=np.float64) / 9
    rec.command("2", command)
    if interrupted:
        return
    rec.observe(obs, cal, dict(secret="hidden_pose"), dict(success=True))
    rec.confirm(dict(success=True), 1, True, False)
    for ref in ("2", "1"):
        rec.end(
            dict(
                call_id=ref, steps_executed=1, observation_ref=1, end_step=1, result=dict(status="uncertain")
            )
        )
    rec.seal(
        dict(
            case=row["id"],
            phase="diagnostic",
            profile=RGB,
            program=digest(program),
            reset="state",
            success=True,
            qualified=True,
            terminated=True,
            truncated=False,
        )
    )


def test_trajectory_integrity_and_all_views(tmp_path):
    folder = tmp_path / "trace"
    _trace(folder)
    result = verify(folder)
    assert (result["steps"], result["calls"]) == (1, 2)
    assert list(rows(folder / "public/actions.jsonl"))[0]["action"] == (np.arange(7) / 9).tolist()
    assert len(list(rows(folder / "public/observations.jsonl"))) == 2
    assert (folder / "private/depth-000000.npz").is_file()
    samples = list(decisions(folder / "public"))
    assert len(samples) == 1 and samples[0]["target"]["tool"] == "open" and not samples[0]["history"]
    assert export([folder], tmp_path / "default", "agent_tool_call", RGB)["samples"] == 0
    (folder / "public/rgb-stray.npz").write_bytes(b"debug only")
    for view in VIEWS:
        release = tmp_path / view
        report = export([folder], release, view, RGB, diagnostic=True)
        if view in {"agent_tool_call", "skill_execution", "program", "policy"}:
            assert report["samples"] == 1
        assert not list(release.rglob("depth-*"))
        assert not list(release.rglob("rgb-stray.npz"))
        assert "hidden_pose" not in (release / "samples.jsonl").read_text()
    with pytest.raises(ValueError, match="Mixed"):
        export([folder], tmp_path / "mixed", "program", DEPTH)
    (folder / "public/rgb-000001.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt artifact"):
        verify(folder)


def test_pending_is_never_a_demonstration(tmp_path):
    _trace(tmp_path, interrupted=True)
    assert partial(tmp_path) == dict(status="partial", confirmed=0, uncertain_step=0, pending_calls=2)
    with pytest.raises(ValueError, match="Unsealed"):
        verify(tmp_path)


def test_training_radio_telemetry_is_private_and_bound_to_clock():
    from alpha_gym.simulations.isaac.behavior_challenge import Case
    from alpha_gym.simulations.isaac.behavior_challenge.serve import BehaviorProvider

    def body(x):
        return SimpleNamespace(get_position_orientation=lambda: ([x, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]))

    toggle = SimpleNamespace(marker=body(0.6), get_value=lambda: False)
    item = body(0.7)
    item.category = "radio_receiver"
    item.states = {type("ToggledOn", (), {}): toggle}
    accessor = SimpleNamespace(robot=body(0), object_scope={"radio_receiver.n.01_1": item})
    native = validate(example(9, 0))
    episode = SimpleNamespace(
        case=Case(native.task_id, native.split, native.instance),
        clock=lambda: (0, 0, 0.0),
        og=SimpleNamespace(sim=SimpleNamespace(dump_state=lambda serialized: np.ones(6))),
        evaluator=SimpleNamespace(instance_eval_states=[SimpleNamespace(env_accessor=accessor)]),
    )
    assert BehaviorProvider(episode)._info({}) == {}
    info = BehaviorProvider(episode, training_snapshot=True)._info(dict(control_step=0))
    value = radio.validate(native, info)
    assert len(radio.routes(value)) == 2
    with pytest.raises(ValueError, match="stale"):
        radio.validate(native, dict(info, control_step=1))
    episode.case = Case(native.task_id, "public_test", 1)
    with pytest.raises(ValueError, match="restricted"):
        radio.snapshot(episode)


def test_unqualified_radio_refused_before_launch(monkeypatch, tmp_path):
    from alpha_gym.data_engine.execution import host
    from alpha_gym.data_engine.planning.backtracking import search

    monkeypatch.setattr(host, "open_case", lambda *args: pytest.fail("unnecessary worker launch"))
    with pytest.raises(ValueError, match="qualification only"):
        search(9, tmp_path / "search")
    result = attempt(example(9, 0), tmp_path / "attempt", qualification=True)
    assert result["status"] == "error" and "segment model" in result["reason"]


def test_transfer_is_bound_to_one_platform_and_excluded_from_training(tmp_path):
    from alpha_gym.data_engine.planning.backtracking import implementation, load_frozen

    program = asdict(next(programs("placed", DEPTH, registry("dual_franka", DEPTH), {})))
    evidence = [
        dict(case=example(1, i)["id"], layout=str(i), qualified=True, success=True) for i in range(4, 24)
    ]
    record = dict(
        schema="alpha_gym.tamp.frozen/v1",
        task=1,
        code=implementation(1),
        program=program,
        evidence=evidence,
        ranking=[dict(id=digest(program), wins=16, trials=16)],
    )
    path = tmp_path / "lock.json"
    write(path, dict(record, digest=digest(record)))
    assert load_frozen(path, 2, DEPTH, transfer=True)["task"] == 1
    with pytest.raises(ValueError, match="identity"):
        load_frozen(path, 2, DEPTH)
    for i in (1, 4):
        with pytest.raises(ValueError, match="different parent"):
            load_frozen(path, i, DEPTH, transfer=True)
    with pytest.raises(ValueError, match="evaluation only"):
        attempt(example(2, 35), tmp_path / "episode", lock=path, transfer=True)
    record["ranking"][0]["wins"] = 15
    write(path, dict(record, digest=digest(record)))
    with pytest.raises(ValueError, match="screening evidence"):
        load_frozen(path, 1, DEPTH)


def test_outage_is_reversible_without_changing_original(tmp_path):
    from alpha_gym.data_engine.execution.stress import outage

    obs, cal = sensors(*_inputs(2), DEPTH)
    dropped, metadata = outage(tmp_path, obs, cal, DEPTH, 0)
    for camera in cal:
        assert not dropped["cameras"][camera]["depth"].any()
        assert not metadata[camera]["depth"].any()
        assert cal[camera]["depth"].all()
    assert outage(tmp_path, obs, cal, DEPTH, 10)[0] is obs
    assert (tmp_path / "clean-000000.npz").exists()


def test_predicted_action_prefix_has_the_provider_identity(tmp_path):
    rec = Recorder(tmp_path, RGB, ActionSpec("osc", (7,), "float64", "world"))
    obs, cal = sensors(*_inputs(1), RGB)
    rec.observe(obs, cal, {}, {})
    rec.begin(dict(call_id="x", parent_call_id=None, caller="agent", start_step=0))
    rec.begin(dict(call_id="y", parent_call_id="x", caller="provider", start_step=0))
    rec.end(dict(call_id="y", end_step=0, result=dict(model_input={}, actions=np.ones((10, 7)))))
    rec.command("x", np.ones(7))
    assert rec.pending["prediction"] == dict(call_id="y", index=0)


def test_report_retry_order_and_aliases(tmp_path):
    from alpha_gym.data_engine.evaluation.report import report

    good, retry = tmp_path / "good", tmp_path / "retry"
    _trace(good)
    _trace(retry, interrupted=True)
    alias = tmp_path / "alias"
    alias.symlink_to(good, target_is_directory=True)
    result = report([retry, good, alias], profile=RGB)
    assert result == report([good, retry], profile=RGB)
    assert result["counts"] == {"multiple_attempts": 1, "missing": 39}
    assert sum(result["attempt_counts"].values()) == 2
    assert result["attempt_counts"]["success"] == 1


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("ordinal", [4, 8, 24])
def test_release_rejects_supplied_split_overlap(tmp_path, monkeypatch, reverse, ordinal):
    from importlib import import_module

    module = import_module("alpha_gym.data_engine.datasets.export")
    folders = [tmp_path / "train", tmp_path / "excluded"]
    for folder, number in zip(folders, [0, ordinal]):
        _trace(folder)
        write(folder / "metadata.json", dict(row=example(3, number)))
    monkeypatch.setattr(
        module,
        "verify",
        lambda folder: dict(
            profile=RGB,
            phase="collection",
            qualified=True,
            public_only=True,
            freeze_digest="lock",
            success=True,
        ),
    )
    monkeypatch.setattr(module, "quality", lambda folder: True)
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="overlaps"):
        export(folders[::-1] if reverse else folders, output, "agent_tool_call", RGB)
    assert not output.exists()
    assert not list(tmp_path.glob(".export-*"))
    output.mkdir()
    with pytest.raises(FileExistsError):
        export([], output, "agent_tool_call", RGB)


def test_archived_collection_requires_independent_frozen_evidence(tmp_path):
    from alpha_gym.data_engine.recording import sha
    from alpha_gym.data_engine.util import read

    _trace(tmp_path)
    metadata = tmp_path / "metadata.json"
    frozen = tmp_path / "private/frozen.json"
    write(metadata, dict(read(metadata), phase="collection"))
    result = read(tmp_path / "result.json")
    result.pop("digest")
    result.update(phase="collection", public_only=True, freeze_digest="absent")
    result["checksums"]["metadata.json"] = sha(metadata)

    def reseal():
        if frozen.exists():
            result["checksums"]["private/frozen.json"] = sha(frozen)
            result["freeze_digest"] = digest(read(frozen))
        write(tmp_path / "result.json", dict(result, digest=digest(result)))

    reseal()
    with pytest.raises(ValueError, match="Missing frozen evidence"):
        verify(tmp_path)
    program = read(tmp_path / "public/program.json")
    lock = dict(
        schema="alpha_gym.tamp.frozen/v1",
        task=3,
        code="archived-revision",
        program=program,
        evidence=[
            dict(case=example(3, i)["id"], layout=str(i), qualified=True, success=True) for i in range(4, 24)
        ],
        ranking=[dict(id=digest(program), wins=16, trials=16)],
    )
    write(frozen, lock)
    reseal()
    assert verify(tmp_path)["success"]
    from alpha_gym.data_engine.cli import main

    audits = tmp_path.parent / (tmp_path.name + "-audits")
    release = tmp_path.parent / (tmp_path.name + "-release")
    for ordinal in range(4, 28):
        folder = audits / str(ordinal)
        write(folder / "metadata.json", dict(schema="alpha_gym.tamp/v1", row=example(3, ordinal)))
        write(folder / "audit.json", dict(safe=True, fingerprint=str(ordinal)))
    args = [
        "export",
        str(tmp_path),
        "--view",
        "agent_tool_call",
        "--profile",
        RGB,
        "--split-audits",
        str(audits),
        "--output",
        str(release),
    ]
    assert main(args) == 0
    summary = read(release / "manifest.json")
    assert summary["samples"] == 1 and summary["split_inventory_digest"]
    write(audits / "4/audit.json", dict(safe=True, fingerprint="changed"))
    with pytest.raises(ValueError, match="disagrees"):
        main([*args[:-1], str(release) + "-invalid"])
    lock["evidence"][0]["layout"] = "layout"
    write(frozen, lock)
    reseal()
    with pytest.raises(ValueError, match="scene mismatch"):
        verify(tmp_path)
    lock["evidence"].pop()
    write(frozen, lock)
    reseal()
    with pytest.raises(ValueError, match="screening evidence"):
        verify(tmp_path)


def test_outcome_blind_split_inventory(tmp_path):
    from alpha_gym.data_engine.datasets.splits import check_inventory, split_inventory

    paths = []
    for ordinal in range(4, 28):
        path = tmp_path / str(ordinal)
        write(path / "metadata.json", dict(row=example(3, ordinal)))
        write(path / "audit.json", dict(safe=True, fingerprint=str(ordinal)))
        (path / "result.json").write_text("unreadable by design")
        paths.append(path)
    inventory = split_inventory(paths)
    assert check_inventory(inventory, {3}, {"new"}) == digest(split_inventory(reversed(paths)))
    with pytest.raises(ValueError, match="missing resets"):
        check_inventory(split_inventory(paths[:-1]), {3}, {"new"})
    with pytest.raises(ValueError, match="overlaps"):
        check_inventory(inventory, {3}, {"27"})
    with pytest.raises(ValueError, match="Repeated layout"):
        check_inventory({**inventory, "other": "27"}, {3}, {"new"})
    with pytest.raises(ValueError, match="No eligible"):
        export([], tmp_path / "empty", "program", RGB, split_paths=paths)
    assert not (tmp_path / "empty").exists()


def test_reset_only_command_never_steps_or_enters_reports(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from alpha_gym.data_engine.cli import main
    from alpha_gym.data_engine.evaluation.report import discover
    from alpha_gym.data_engine.execution import host
    from alpha_gym.data_engine.privileged import state

    calls = []

    @contextmanager
    def open_case(case, managed):
        calls.append(case)
        yield SimpleNamespace(reset=lambda: ({}, {"control_step": 0}))

    monkeypatch.setattr(host, "open_case", open_case)
    monkeypatch.setattr(state, "state", lambda env, info: {})
    monkeypatch.setattr(state, "audit", lambda *args: dict(safe=True, fingerprint=str(len(calls))))
    root = tmp_path / "private"
    assert main(["audit-resets", "--task", "0", "--output", str(root)]) == 0
    assert len(calls) == len(discover([root], include_resets=True)) == 24
    assert not discover([root])
    assert not list(root.rglob("result.json"))


@pytest.mark.parametrize("corruption", ["duplicate", "future", "overlap"])
def test_resealed_noncausal_history_is_rejected(tmp_path, corruption):
    from alpha_gym.data_engine.recording import sha
    from alpha_gym.data_engine.util import read

    _trace(tmp_path)
    public = tmp_path / "public"
    calls = list(rows(public / "calls.jsonl"))
    receipts = list(rows(public / "receipts.jsonl"))
    if corruption == "duplicate":
        receipts.append(receipts[-1])
        reason = "Duplicate receipt"
    elif corruption == "future":
        receipts[-1]["observation_ref"] = 2
        reason = "Invalid receipt"
    else:
        calls[1].update(parent_call_id=None, caller="agent")
        reason = "Overlapping"
    result = read(tmp_path / "result.json")
    result.pop("digest")
    for name, records in [("calls", calls), ("receipts", receipts)]:
        path = public / f"{name}.jsonl"
        path.write_text("".join(encode(item) + "\n" for item in records))
        result["checksums"][f"public/{name}.jsonl"] = sha(path)
    write(tmp_path / "result.json", dict(result, digest=digest(result)))
    with pytest.raises(ValueError, match=reason):
        verify(tmp_path)
