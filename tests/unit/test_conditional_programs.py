"""No simulator is needed to verify the decision grammar and the audit denominator."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from alpha_gym.data_engine import DataEngine
from alpha_gym.data_engine.cli import main
from alpha_gym.data_engine.evaluation.decision_audit import _adaptation, _contrasts, _summary, pair_passed
from alpha_gym.data_engine.execution import pair_trials
from alpha_gym.data_engine.harness.contracts import EpisodeEnd
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.conditional import BLOCK, DRAWER, decode, run, select
from alpha_gym.data_engine.planning.paired import LOCK, TARGETS, check_lock, fixed_winner, public_programs
from alpha_gym.data_engine.util import digest, read, write

RGBD = "robot_rgbd"


def execute(goal, observation, *, arm="C", failure=False, hidden=None):
    env = "dual_franka" if goal == "placed" else "libero_classic"
    program = decode(public_programs(env, RGBD, goal)[arm])
    ctx = SimpleNamespace(
        obs={"proprioception": {}, "instruction": BLOCK if goal == "placed" else DRAWER},
        profile=RGBD,
        models={},
        specs=registry(env, RGBD, toolset="skills"),
        private=hidden,
    )
    calls = []

    def dispatch(tool, **kwargs):
        calls.append((tool, kwargs))
        if tool == "locate":
            return deepcopy(observation)
        if failure and tool == "carry":
            return dict(status="failed", reason="tracking_error", stage="lift")
        if tool == "plan_motion":
            return dict(status="success", plan_id=str(len(calls)))
        if tool == "check_placement":
            return dict(status="success", block=dict(xy=kwargs["target"], color="red", size=0.06))
        if tool == "carry":
            raise EpisodeEnd
        return dict(status="success")

    ctx.call = dispatch
    try:
        run(ctx, program)
    except EpisodeEnd:
        pass
    return calls


def test_public_routing_rebinds_each_leg_and_cannot_see_oracle():
    public = dict(
        status="success",
        pads={"left": [-0.4, -0.31]},
        blocks=[
            dict(color="red", xy=[-0.32, 0.15], size=0.06),
            dict(color="blue", xy=[0.33, 0.32], size=0.05),
        ],
    )
    direct = execute("placed", public, hidden=dict(member="B", best="relay", state=[0.44]))
    assert direct == execute("placed", public, hidden=dict(member="A", best="direct", state=[-0.48]))
    assert direct[1][1]["arm"] == "left"
    assert direct[1][1]["source"] == public["blocks"][0]
    public["blocks"][0]["xy"][0] = 0.37
    relay = execute("placed", public)
    legs = [a for name, a in relay if name == "plan_motion"]
    assert [a["arm"] for a in legs] == ["right", "left"]
    assert legs[0]["target"] == legs[1]["source"]["xy"]
    assert legs[0]["source"] == public["blocks"][0]
    assert [a["arm"] for t, a in execute("placed", public, arm="B0") if t == "plan_motion"] == ["left"]


def test_drawer_branch_and_repair_are_bounded_by_public_feedback():
    opened = dict(status="success", opening="open")
    closed = dict(status="success", opening="closed")
    assert [c for c, _ in execute("inside", opened)] == ["locate", "carry"]
    assert [c for c, _ in execute("inside", closed)] == ["locate", "open", "carry"]
    assert len(execute("inside", dict(status="uncertain", opening="closed"))) == 1
    assert select("inside", "observed", dict(status="success", gt_joint=-0.16)) is None
    responses = execute("inside", opened, arm="D", failure=True)
    assert [a["rim_yaw"] for c, a in responses if c == "carry"] == [-1.36, -1.17, -1.57]
    assert sum(c == "reobserve" for c, _ in responses) == 1
    with pytest.raises(ValueError):
        public_programs("libero_classic", "benchmark_rgb", "inside")


def test_pair_requires_both_successes_distinct_first_semantic_choices_and_evidence():
    a = dict(member="A", pair="layout", success=True, observed="direct", route="direct", evidence="abc")
    b = dict(a, member="B", observed="relay", route="relay")
    assert pair_passed(dict(A=a, B=b), "placed")
    for change in (dict(route="direct"), dict(observed="direct"), dict(evidence=None), dict(success=False)):
        assert not pair_passed(dict(A=a, B=dict(b, **change)), "placed")
    assert not pair_passed(dict(A=a), "placed")
    entries = [
        dict(row, arm="C", environment="dual_franka", status="done", role="test_scene") for row in [a, b]
    ]
    entries.extend(dict(row, pair="missing", status="missing", success=False) for row in entries[:2])
    r = _summary(entries, "placed")
    assert (r["missing"], r["attempts"], r["wins"], r["pairs"], r["passed"]) == (2, 4, 2, 2, 1)
    assert r["pds"]["rate"] == 0.5 and r["completed"] == 2


def test_equal_cost_tie_and_tiny_jitter_never_create_new_decisions():
    a = dict(member="A", grasp_target=[-0.4, 0, 0], target_units="m", grasp_effector="hand")
    result = _adaptation(
        [a, dict(a, grasp_target=[-0.401, 0, 0]), dict(a, grasp_target=[-0.25, 0, 0]), dict(member="A")]
    )
    assert result == dict(changed=1, comparable=2, scheduled=3, rate=1 / 3)
    rank = dict(n=32, wins=16, steps=3456)
    assert fixed_winner(dict(B0=rank, B1=rank)) == "B0"
    assert fixed_winner(dict(B0=rank, B1=dict(rank, steps=3400))) == "B1"
    with pytest.raises(ValueError):
        fixed_winner(dict(B0=rank, B1=dict(rank, n=31)))


def test_pair_bootstrap_keeps_members_together():
    records = [
        dict(environment="e", role=role, arm=arm, pair=i, status="ok", success=member == "B" or arm == "C")
        for i in range(16)
        for member in "AB"
        for role in ("production", "test_scene")
        for arm in "ABCD"
    ]
    diff = _contrasts(records)
    assert diff[0]["delta"] == 0.5 and diff[0]["ci95"] == [0.5, 0.5]
    records[1]["status"] = "missing"
    assert _contrasts(records)[0]["ci95"] is None


def test_public_manifest_cli_and_missing_trial_cannot_be_retried(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    assert main(["generate-pairs", "--output", str(path)]) == 0
    assert read(path) == DataEngine.generate_pairs()
    row = read(path)["records"][72]
    assert row["role"] == "test_scene"
    slot = tmp_path / "slot"
    write(slot / "metadata.json", dict(row=row, arm="C", profile=RGBD))
    monkeypatch.setattr(pair_trials, "attempt", lambda *a, **kw: pytest.fail("Resent a test action"))
    job = row, slot, "C", {}, None, "reset", RGBD
    assert pair_trials._run(job)["status"] == "incomplete"
    with pytest.raises(ValueError, match="identity"):
        pair_trials._run((row, slot, "B", *job[3:]))


def test_cross_arm_change_and_instance_specific_selector_forbidden(monkeypatch):
    from alpha_gym.data_engine.planning import paired

    manifest = DataEngine.generate_pairs()
    cases = manifest["records"][:104]
    ref = cases[0]["task_ref"]
    monkeypatch.setattr(paired, "implementation", lambda _: "build")
    options = public_programs("dual_franka", RGBD, "placed")
    evidence = [
        dict(
            receipt="receipt", case=r["id"], qualified=True, layout=r["pair_id"], success=True, reset=r["id"]
        )
        for r in cases[:40]
    ]
    lock = dict(
        schema=LOCK,
        arm="C",
        task=ref,
        approved="witnesses",
        code="build",
        manifest=manifest["sha256"],
        toolset="skills",
        targets=TARGETS,
        program=options["C"],
        effect="placed",
        candidate="C",
        resets={r["id"]: r["id"] for r in cases[40:]},
        evidence=evidence,
    )
    check_lock(dict(lock, digest=digest(lock)), manifest, ref, RGBD, "C")
    for fields in (
        dict(arm="D"),
        dict(program=dict(options["C"], selector="relay")),
        dict(evidence=evidence[1:]),
        dict(program=dict(options["C"], retry_limit=8)),
        dict(code="drift"),
    ):
        modified = dict(lock, **fields)
        with pytest.raises(ValueError):
            check_lock(dict(modified, digest=digest(modified)), manifest, ref, RGBD, "C")


def test_consequential_routes_are_separate_from_cost_and_control_differences():
    from alpha_gym.data_engine.evaluation.decision_audit import _sensitivity

    trials = [
        dict(
            case=i,
            role="validation",
            pair=i // 2,
            arm="C",
            environment="dual_franka",
            route="relay" if i == 1 else "direct",
            evidence="abc",
            success=True,
            decisions=4,
        )
        for i in range(6)
    ]
    outcomes = [(1, 0), (0, 1), (1, 1), (0, 0), (1, 0), (1, 0)]
    swaps = [
        dict(case=i, matched=i != 5, wins=outcome, steps=[20, 0 if i == 0 else 10])
        for i, outcome in enumerate(outcomes)
    ]
    result = _sensitivity(swaps, trials)
    assert result["scheduled"] == 6 and result["decisions"] == 24 and result["matched"] == 5
    assert result["both"] == result["neither"] == 1
    assert result["decisive"] == result["verified_choices"] == 3
    assert result["decisive_both_moved"] == 2
    assert result["decisive_refusal_or_uncertainty"] == 1
    assert result["opposite_winners"]["rate"] == 1 / 3


def test_failure_prefix_includes_the_final_command_and_failed_observation(tmp_path):
    from alpha_gym.data_engine.evaluation.counterfactuals import failure_prefix
    from alpha_gym.data_engine.util import append

    def trace(name, *, final=3, command=0, timestamp=0):
        root = tmp_path / name
        (root / "public").mkdir(parents=True)
        (root / "private").mkdir()
        for i in (0, 1):
            append(root / "public/observations.jsonl", dict(step=i, time_ns=timestamp, x=final * i))
            append(root / "private/world.jsonl", dict(step=i))
            append(root / "public/calibration.jsonl", dict(step=i, artifact={}))
        append(root / "public/actions.jsonl", dict(step=0, action=command))
        append(root / "private/effects.jsonl", dict(step=1, success=False))
        return failure_prefix(root, 1)

    original = trace("original")
    assert original == trace("later", timestamp=42)
    assert original != trace("wrong-camera", final=0)
    assert original != trace("wrong-command", command=1)


def test_measured_tracking_and_terminal_verifier_are_both_required(tmp_path, monkeypatch):
    from alpha_gym.data_engine.evaluation import recovery
    from alpha_gym.data_engine.util import append

    public = tmp_path / "public"
    public.mkdir()
    (tmp_path / "private").mkdir()
    event = dict(
        end_step=1,
        phase="descend",
        channels=[dict(controller="joint_path", effector="left")],
        decision_id=0,
        stop="tracking_error",
    )
    for k in (0, 1, 2):
        append(public / "observations.jsonl", dict(step=k, proprioception=[float(k == 2)] + [0.0] * 15))
    for k in (0, 1):
        append(public / "actions.jsonl", dict(step=k, action=[1.0] + [0.0] * 17))
    append(public / "controller_segments.jsonl", event)
    append(public / "controller_segments.jsonl", dict(event, end_step=2, decision_id=2, stop="success"))
    receipt = dict(receipt=dict(status="failed", stage="descend", reason="tracking_error"))
    turns = [
        (dict(observation_step=0, decision_id=0, end_step=1), [receipt]),
        (dict(observation_step=1, decision_id=1, end_step=1), []),
        (dict(observation_step=1, decision_id=2, end_step=2), []),
    ]
    monkeypatch.setattr(recovery, "aligned", lambda _: turns)
    task = dict(initialization=True, goal=True, constraint=True, process=True)
    effects = tmp_path / "private/effects.jsonl"
    append(effects, dict(success=False))
    append(effects, dict(success=True, native_metrics=dict(native_success=True, training_task=task)))
    assert recovery.tracking_evidence(tmp_path, dict(success=True))["recovered"] == {2}
    assert not recovery.tracking_evidence(tmp_path, dict(success=False))["recovered"]
    append(
        effects,
        dict(success=True, native_metrics=dict(native_success=True, training_task=dict(task, process=False))),
    )
    assert not recovery.tracking_evidence(tmp_path, dict(success=True))["recovered"]
