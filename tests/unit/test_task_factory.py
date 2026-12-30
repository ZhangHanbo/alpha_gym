"""Task Factory invariants and evidence checks without simulator dependencies."""

from copy import deepcopy

import pytest

from alpha_gym.data_engine.cases import example, validate
from alpha_gym.data_engine.tasks import (
    generate_cases,
    generate_tasks,
    qualify,
    split_conflicts,
    validate_manifest,
)
from alpha_gym.data_engine.tasks.catalog import ENVIRONMENTS
from alpha_gym.data_engine.util import digest
from alpha_gym.data_engine.verification import Verifier, check_examples, predicate


def test_starter_cases_and_pilots():
    tasks = [t for env in ENVIRONMENTS for t in generate_tasks(env)]
    manifest = generate_cases(tasks, 4)
    assert validate_manifest(manifest) == manifest
    pilots = []
    for row in manifest["records"]:
        case = validate(row)
        assert case.protocol_id is None
        if case.env_id.startswith("libero"):
            assert case.instance is None and case.options["init_mode"] == "seeded"
        else:
            assert case.split in ("train", "pretrain")
        if row["pilot_index"] is not None:
            legacy = example(row["pilot_index"], row["ordinal"])
            assert legacy["case"] == case.record()
            pilots.append(row["id"])
    assert len(set(pilots)) == 40
    assert len(generate_tasks("dual_franka", ["all"])) == 132
    assert len(generate_tasks("robocasa365", ["all"])) == 266
    assert len(generate_tasks("behavior_1k", ["all"])) == 100
    assert all("@" in t["id"] for t in generate_tasks("libero_classic", "composition"))


def test_manifest_reconstruction_rejects_forgery():
    original = generate_cases(generate_tasks("dual_franka"), 100)
    assert len(original["records"]) == 150 and len(original["shortfalls"]) == 3
    bad = deepcopy(original)
    bad["records"][0]["role"] = "production"
    bad["sha256"] = digest({k: v for k, v in bad.items() if k != "sha256"})
    with pytest.raises(ValueError, match="changed"):
        validate_manifest(bad)
    with pytest.raises(ValueError, match="changed"):
        validate(bad["records"][0])
    with pytest.raises(ValueError, match="changed"):
        validate({**original["records"][0], "case": example(4, 0)["case"]})
    changed = deepcopy(original["tasks"][0])
    changed["goal"] = []
    with pytest.raises(ValueError, match="Unregistered"):
        generate_cases([changed])
    with pytest.raises(ValueError, match="Unknown"):
        generate_tasks("dual_franka", ["composition/test_visual_00"])


def test_heldout_parent_and_physical_fingerprint():
    tasks = [
        *generate_tasks("libero_classic", "libero_goal/2"),
        *generate_tasks("libero_pro", ["libero_goal_lan/2", "libero_goal_task/6"]),
    ]
    test = generate_cases(tasks, 16, holdout=[tasks[0]["id"]])
    assert {x["role"] for x in test["records"]} == {"test_task"}
    assert not test["shortfalls"]
    assert generate_cases(tasks, 1, transfer=["libero/goal/2"])["shortfalls"]
    train = generate_cases(tasks, 29)
    assert [x["role"] for x in train["records"][:29]] == (
        ["pilot"] * 4 + ["search"] * 4 + ["validation"] * 16 + ["test_scene"] * 4 + ["production"]
    )
    assert not split_conflicts(train["records"])
    assert not {r["id"] for r in test["records"]}.intersection(r["id"] for r in train["records"])
    with pytest.raises(ValueError, match="development history"):
        generate_cases(generate_tasks("libero_classic", "libero_goal/3"), 1, holdout=["libero/goal/3"])
    with pytest.raises(ValueError, match="Overlapping"):
        generate_cases(tasks, 1, holdout=["libero/goal/2"], transfer=["libero/goal/6"])
    assert split_conflicts(test["records"] + train["records"])[0]["kind"] == "parent"
    assert (
        split_conflicts([{**r, "fingerprint": "shared"} for r in train["records"]])[0]["kind"]
        == "fingerprint"
    )
    with pytest.raises(ValueError, match="development history"):
        generate_cases(generate_tasks("libero_pro", "composition"), 1, holdout=["libero/goal/8"])


def test_qualification_has_denominator_and_quarantines_conflicts(monkeypatch):
    from alpha_gym.data_engine.tasks import qualification

    manifest = generate_cases(generate_tasks("libero_classic", "libero_goal/3"), 29)

    def attempt(row, managed):
        if row["ordinal"] == 5:
            raise RuntimeError("missing runtime")
        return {"fingerprint": "shared", "physical_digest": row["id"]}

    monkeypatch.setattr(qualification, "_physical", attempt)
    result = qualify(manifest, limit=6)
    assert result["untested"] == 23
    assert result["counts"] == {"error": 1, "rejected": 5}
    assert result["shortfalls"]
    assert not any(e["releasable"] or e["teacher_solved"] for e in result["records"])


def test_verifier_rejects_skipped_order_and_contact_violations():
    task = generate_tasks("libero_classic", "composition")[0]
    start = {"native": False, "open(drawer)": False, "intact(object)": True, "safe": True}
    opened = {**start, "open(drawer)": True}
    done = {**opened, "native": True}
    examples = {
        "reference": [start, opened, done],
        "alternative": [start, start, opened, opened, done],
        "noop": [start, start],
        "reset": [start],
        "near_miss_1": [start, done],
        "near_miss_2": [start, opened, start, done],
        "transient": [start, opened, done, opened],
        "penetration": [start, {**opened, "safe": False}, done],
    }
    assert all(check_examples(task, examples).values())
    assert not check_examples(task, {**examples, "near_miss_1": examples["noop"]})["near_miss_1"]
    assert not check_examples(task, {**examples, "penetration": examples["noop"]})["penetration"]
    examples["near_miss_1"] = examples["reference"]
    assert not check_examples(task, examples)["near_miss_1"]
    with pytest.raises(ValueError, match="Missing"):
        Verifier(task).check({"native": True})
    with pytest.raises(ValueError, match="role"):
        predicate("open(object)", task["roles"])
    with pytest.raises(ValueError, match="literal"):
        predicate("open(__import__('os'))", task["roles"])


def test_generated_verifier_requires_real_solution_and_controls(monkeypatch):
    from alpha_gym.data_engine.tasks import qualification
    from alpha_gym.data_engine.verification import teacher

    manifest = generate_cases(generate_tasks("libero_classic", "libero_goal/8@open_top"), 5)

    def reset(row, managed):
        return {"fingerprint": row["id"], "physical_digest": row["id"]}

    monkeypatch.setattr(qualification, "_physical", reset)
    monkeypatch.setattr(qualification, "check_examples", lambda task, cases: {"test": True})
    evidence = {manifest["records"][0]["id"]: {"examples": {"test": True}, "teacher": "trial"}}
    monkeypatch.setattr(teacher, "replay_teacher", lambda *args: False)
    assert not qualify(manifest, evidence=evidence)["records"][4]["verifier_valid"]
    monkeypatch.setattr(teacher, "replay_teacher", lambda *args: True)
    report = qualify(manifest, evidence=evidence)
    assert report["records"][4]["verifier_valid"]
    assert not report["records"][4]["teacher_solved"]
    assert not any(r["releasable"] for r in report["records"])


def test_qualification_never_promotes_a_retry_or_mixed_profile(tmp_path, monkeypatch):
    from alpha_gym.data_engine.datasets import verify as verifier
    from alpha_gym.data_engine.tasks import qualification
    from alpha_gym.data_engine.util import write

    manifest = generate_cases(generate_tasks("dual_franka")[:1], 1)
    row = manifest["records"][0]
    runs = [tmp_path / "late", tmp_path / "early"]
    meta = dict(row=row, phase="collection", producer="agent", profile="benchmark_rgb")
    for path, clock in zip(runs, [2, 1]):
        write(path / "metadata.json", dict(meta, started_ns=clock))
    monkeypatch.setattr(qualification, "_physical", lambda *args: dict(physical_digest="p", fingerprint="f"))
    monkeypatch.setattr(verifier, "quality", lambda path: True)
    monkeypatch.setattr(
        verifier,
        "verify",
        lambda path: dict(
            reset="p",
            steps=1,
            success=path.name == "late",
            phase="collection",
            public_only=True,
            freeze_digest="proof",
            qualified=True,
        ),
    )

    def check():
        return qualify(manifest, evidence={row["id"]: {"episodes": runs}})["records"][0]

    result = check()
    assert not result["public_solved"] and result["collection_attempts"] == 2
    write(runs[1] / "metadata.json", dict(meta, started_ns=1, profile="robot_rgbd"))
    assert check()["status"] == "rejected"
    with pytest.raises(ValueError, match="Unknown qualification evidence"):
        qualify(manifest, evidence={"not-a-real-id": {}})


def test_generated_clearance_layout_is_a_new_training_identity():
    from alpha_gym.data_engine.tasks.scenes import _placement_regions

    ids = ["libero_goal/8@open_middle", "libero_goal/8@open_middle_clear"]
    tasks = generate_tasks("libero_classic", ids)
    original, clear = generate_cases(tasks, 1)["records"]
    assert original["parent_task"] == clear["parent_task"]
    assert original["task_sha256"] != clear["task_sha256"]
    assert validate(original).seed != validate(clear).seed
    assert clear["scene_template"] == "drawer_clear/v1"
    assert tasks[0]["goal"] == tasks[1]["goal"]
    regions = tasks[1]["layout"]["regions"]
    source = "\n".join(f"({key}_region (:target main_table) (:ranges ( (-1 -2 3 4) )))" for key in regions)
    goal = "(:goal (And (On akita_black_bowl_1 plate_1)))"
    generated = _placement_regions(source + goal, regions)
    assert generated.endswith(goal) and "-1 -2 3 4" not in generated
    for changed in (goal, source + source, source.replace("main_table", "other")):
        with pytest.raises(ValueError, match="region"):
            _placement_regions(changed, regions)


def test_generated_scene_never_rewrites_the_source(tmp_path):
    from hashlib import sha256
    from types import SimpleNamespace

    from alpha_gym.data_engine.tasks import bind_task

    task = generate_tasks("libero_classic", "libero_goal/8@open_middle_clear")[0]
    row = generate_cases([task], 1)["records"][0]
    original = tmp_path / "source.bddl"
    source = "\n".join(
        f"({key}_region (:target main_table) (:ranges ((1 2 3 4))))" for key in task["layout"]["regions"]
    )
    original.write_text(source)
    backend = SimpleNamespace(bddl=original, identity={"bddl_sha256": sha256(source.encode()).hexdigest()})
    temporary = []

    def fail_reset():
        temporary.append(backend.bddl)
        assert backend.bddl != original and backend.bddl.read_text() != source
        raise RuntimeError("reset failed")

    env = SimpleNamespace(case=validate(row), _backend=backend, reset=fail_reset)
    bound = bind_task(env, row)
    with pytest.raises(RuntimeError, match="reset failed"):
        bound.reset()
    assert backend.bddl == original and original.read_text() == source
    assert len(temporary) == 1 and not temporary[0].exists()
    original.write_text(source + "\n")
    with pytest.raises(ValueError, match="changed"):
        bound.reset()
