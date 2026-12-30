"""Hardware contracts and decision/controller alignment on the confirmed command clock."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest

from alpha_gym.core.contracts import ActionSpec
from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.datasets.export import export, records
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.harness.registry import registry, registry_id
from alpha_gym.data_engine.privileged.state import sensors
from alpha_gym.data_engine.recording.segments import STREAM, validate_segments
from alpha_gym.data_engine.recording.trace import SCHEMA, TraceRecorder
from alpha_gym.data_engine.util import digest, read, rows, write
from alpha_gym.simulations.capabilities import SensorSpec, describe_robot, inspect_robot, validate_hardware
from alpha_gym.simulations.paths import SKILLS, base_path, gripper, joint_path, pose_path, synchronized
from tests.unit.test_data_engine import RGB, _inputs


def test_declarations_do_not_imply_verified_sensors_or_ik():
    expected = {
        "dual_franka": 18,
        "dual_flexiv": 20,
        "libero_classic": 7,
        "libero_pro": 7,
        "robocasa365": 12,
        "behavior_1k": 23,
        "autolife": 72,
    }
    for env, dim in expected.items():
        robot = describe_robot(env)
        assert robot.dimension == dim and not any(camera.valid for camera in robot.sensors)
        with pytest.raises(ValueError, match="depth"):
            robot.require(depth=True)
        with pytest.raises(ValueError, match="force_feedback"):
            robot.require(force_feedback=True)
        if robot.mobile:
            SKILLS["navigate"].require_hardware(robot)
        else:
            with pytest.raises(ValueError, match="base_path"):
                SKILLS["navigate"].require_hardware(robot)
    single = describe_robot("libero_classic")
    with pytest.raises(ValueError, match="arms"):
        SKILLS["fold"].require_hardware(single)
    dual = describe_robot("dual_franka")
    with pytest.raises(ValueError, match="pose_path"):
        SKILLS["pick_place"].require_hardware(dual)
    SKILLS["pick_place"].require_hardware(dual, verified_ik=True)
    frankac = describe_robot("dual_franka", contract="dual_franka_world_delta_rotvec_width_m_v1")
    assert frankac.dimension == 14
    SKILLS["pick_place"].require_hardware(frankac)


def test_mobile_rgbd_requires_robot_relative_frame():
    camera = SensorSpec("head", "head")
    frame = dict(
        rgb=np.zeros((4, 5, 3), np.uint8),
        depth=np.ones((4, 5)),
        intrinsics=np.eye(3),
        extrinsics=np.eye(4),
        frame="world",
    )
    with pytest.raises(ValueError, match="relative"):
        camera.bind(frame, "robot_rgbd", True)
    assert not camera.bind(frame, RGB, True).depth_valid
    frame["frame"] = "base"
    assert camera.bind(frame, "robot_rgbd", True).depth_valid
    frame["depth_valid"] = np.zeros((4, 5), bool)
    assert not camera.bind(frame, "robot_rgbd", True).depth_valid


def test_bounded_references_and_synchronized_hold():
    arc = pose_path(
        (0.1, 0, 0, 1, 0, 0, 0),
        steps=100,
        dt=0.05,
        pivot=(0, 0, 0),
        rotation=(0, 0, np.pi * 2),
        translation=(0, 0, 0.02),
    )
    np.testing.assert_allclose(arc[49, :3], [-0.1, 0, 0.01], atol=1e-8)
    np.testing.assert_allclose(arc[-1, :3], [0.1, 0, 0.02], atol=1e-8)
    fingers = gripper(
        0.02,
        0.04,
        steps=10,
        dt=0.05,
        speed_m_s=0.05,
        width_bounds_m=(0, 0.08),
        force_limit_n=10,
        maximum_n=30,
    )
    channels = list(synchronized(pose=arc, width=fingers))
    np.testing.assert_equal(channels[-1]["width"], fingers[-1])
    assert len(channels) == len(arc)
    base = base_path([0.5, 0, 0.4], steps=20, dt=0.1, speed_m_s=0.25, yaw_rate_rad_s=0.5)
    np.testing.assert_equal(base[-1], [0.5, 0, 0.4])
    with pytest.raises(ValueError, match="rate"):
        joint_path([0], [1], steps=10, dt=0.05, speed=[0.5], limits=[[-1, 1]])
    with pytest.raises(ValueError, match="limit"):
        joint_path([0], [1], steps=10, dt=0.05, speed=[2], limits=[[-0.5, 0.5]])
    with pytest.raises(ValueError, match="force"):
        gripper(0, 0.01, steps=10, dt=0.05, speed_m_s=0.03, width_bounds_m=(0, 0.08), force_limit_n=1)


def test_pybullet_controller_probes_and_metadata():
    pytest.importorskip("pybullet")
    import alpha_gym as gym
    from alpha_gym.simulations.pybullet.controller_probes import run_probes

    case = gym.resolve_case("dual_franka", task="composition/train_atomic_18", instance=0)
    with gym.make_env(case) as env:
        obs, info = env.reset()
        robot = inspect_robot(env, info, sensors(env, obs, RGB)[0], RGB)
        assert len(robot.joint_limits) == len(robot.joint_speed_limits) == 14
        robot.require("joint_path", "gripper", arms=2, views=("overhead", "left_wrist"))
        with pytest.raises(ValueError, match="depth"):
            robot.require(depth=True)
    report = run_probes()
    assert all(r["passed"] for r in report["measured"].values())
    assert {
        name: sum(r["passed"] for r in trials.values()) for name, trials in report["ablation"].items()
    } == {"joint_path": 3, "pose_path": 1, "gripper": 3, "base_path": 4}
    assert {"screw", "cut", "hammer", "flip", "fold"} <= set(report["pending"])


def _trace(path, *, row=None, lock=None, success=True):
    row = row or example(3, 0)
    phase = "collection" if lock else "diagnostic"
    profile = "robot_rgbd" if lock else RGB
    reset = row["id"] if lock else "state"
    env_id = row["case"]["env_id"]
    write(
        path / "metadata.json",
        dict(
            schema=SCHEMA,
            row=row,
            profile=profile,
            phase=phase,
            producer="agent",
            arm=lock["arm"] if lock else None,
            toolset="skills",
        ),
    )
    write(
        path / "audit.json",
        dict(
            physical_digest=reset,
            fingerprint=row.get("pair_id", "layout"),
            safe=True,
            cross_edition_checked=True,
        ),
    )
    contract = describe_robot(env_id).contract
    rec = TraceRecorder(path, profile, ActionSpec(contract, (7,), "float64", "world"))
    tools = registry(env_id, profile)
    program = lock["program"] if lock else dict(profile=profile, registry_digest=registry_id(tools, {}))
    if lock:
        write(rec.private / "frozen.json", lock)
    write(rec.public / "program.json", program)
    write(
        rec.public / "tools.json",
        dict(tools=[asdict(t) for t in tools.values()], providers={}, contract=contract),
    )
    obs, cal = sensors(*_inputs(66), profile)
    if lock:
        obs["instruction"] = "Put the bowl inside the top drawer and leave it open."
        obs["proprioception"]["robot0_eef_quat"][-1] = 1
    meta = asdict(describe_robot(env_id))
    for camera in meta["sensors"]:
        camera.update(valid=True, resolution_wh=[8, 8], depth_valid=profile == "robot_rgbd")
    write(rec.public / "hardware.json", meta)
    rec.observe(obs, cal, {}, dict(success=False))
    top = dict(tool="open", arguments=dict(object="top drawer")) if lock else dict(tool="carry", arguments={})
    rec.start_decision([top])
    for name, ref, parent in ((top["tool"], "root", None), ("move_to_pose", "child", "root")):
        rec.begin(
            dict(
                tool=name,
                version="1.0",
                arguments=dict(
                    position=[0.2, 0, 0], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0], step_m=0.05, max_steps=3
                )
                if lock and parent
                else top["arguments"],
                start_step=0,
                observation_step=0,
                call_id=ref,
                parent_call_id=parent,
                caller="controller" if parent else "agent",
            )
        )
    for i, stage in enumerate(["approach", "approach", "descend"]):
        rec.command(
            "child",
            np.array([1, 0, 0, 0, 0, 0, -1]) if lock else np.zeros(7),
            control=dict(
                phase="approach" if lock else stage,
                channels=[
                    dict(
                        controller="pose_path",
                        effector="arm",
                        target=dict(
                            position_m=[0.2, 0.0, 0.0],
                            frame="world",
                            quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
                            step_m=0.05,
                            max_steps=3,
                            hold=False,
                        )
                        if lock
                        else dict(position_m=[0.1, 0.2, 0.3], frame="world"),
                    ),
                    dict(controller="gripper", effector="hand", target=dict(grip="open")),
                ],
            ),
        )
        info = dict(
            success=success and i == 2,
            native_metrics=dict(
                native_success=success and i == 2,
                training_task=dict(
                    initialization=True, goal=success and i == 2, constraint=True, process=True
                ),
            ),
        )
        rec.observe(obs, cal, {}, info)
        rec.confirm(info, 0, i == 2, False)
    for ref in ("child", "root"):
        receipt = dict(status="uncertain", reason="episode_boundary") if lock else dict(status="success")
        rec.end(dict(call_id=ref, steps_executed=3, end_step=3, result=receipt))
    rec.end_decision()
    rec.seal(
        dict(
            case=row["id"],
            profile=profile,
            phase=phase,
            success=success,
            program=digest(program),
            reset=reset,
            qualified=True,
            status="finished" if success else "failed",
            freeze_digest=digest(lock) if lock else None,
            public_only=True,
        )
    )
    return rec.public


def test_parallel_controls_have_one_owner_and_preserve_actual_caller(tmp_path):
    folder = tmp_path / "trace"
    public = _trace(folder)
    result = verify(folder)
    assert result["steps"] == 3 and result["decisions"] == 1 and result["controller_segments"] == 2
    actions = list(rows(public / "actions.jsonl"))
    assert [r["segment_id"] for r in actions] == [0, 0, 1]
    assert len(list(rows(public / "observations.jsonl"))) == 4
    assert [x["target"] for x in records(public, "agent_tool_call")] == [
        dict(calls=[dict(tool="carry", arguments={})])
    ]
    segments = list(records(public, "controller_segment"))
    assert all(
        s["caller"] == "controller" and s["parent_call_id"] == "root" and len(s["channels"]) == 2
        for s in segments
    )
    assert [(s["phase"], s["start_step"], s["end_step"], s["stop"]) for s in segments] == [
        ("approach", 0, 2, "phase_complete"),
        ("descend", 2, 3, "success"),
    ]
    out = tmp_path / "view"
    summary = export([folder], out, "controller_segment", RGB, diagnostic=True)
    assert summary["samples"] == 2 and summary["episodes"] == 1
    assert not (out / "sample-000000" / "private").exists()
    assert (out / "sample-000000" / "hardware.json").exists()
    calls = {r["call_id"]: r for r in rows(public / "calls.jsonl")}
    ends = {r["call_id"]: r for r in rows(public / "receipts.jsonl")}
    validate_segments(segments, None, calls, ends, actions)
    for invalid in [
        dict(start_step=1),
        dict(end_step=3),
        dict(caller="agent"),
        dict(decision_id=1),
        dict(channels=[segments[0]["channels"][0]] * 2),
    ]:
        altered = [dict(segments[0], **invalid), segments[1]]
        with pytest.raises(ValueError):
            validate_segments(altered, None, calls, ends, actions)
    with pytest.raises(ValueError):
        validate_segments(segments, None, calls, ends, actions[:-1])
    for invalid in ["ground_truth", "resolution", "depth"]:
        hardware = deepcopy(read(public / "hardware.json"))
        if invalid == "ground_truth":
            hardware["initial_state"] = [0, 0, 0]
        elif invalid == "resolution":
            hardware["sensors"][0]["resolution_wh"] = [9, 8]
        else:
            hardware["sensors"][0]["depth_valid"] = True
        with pytest.raises(ValueError):
            validate_hardware(
                hardware,
                "libero_classic",
                hardware["contract"],
                {s["name"]: [8, 8, 3] for s in hardware["sensors"]},
                RGB,
            )
    (public / STREAM).unlink()
    assert list(records(public, "controller_segment")) == []
    with pytest.raises(ValueError, match="checksum"):
        verify(folder)


def _paired_lock():
    """Minimal synthetic journal for testing offline publication gates."""
    from alpha_gym.data_engine.planning.backtracking import implementation
    from alpha_gym.data_engine.planning.paired import LOCK, TARGETS, public_programs
    from alpha_gym.data_engine.tasks import generate_pairs

    manifest = generate_pairs()
    entries = [r for r in manifest["records"] if r["case"]["env_id"] == "libero_classic"]
    ref = entries[0]["task_ref"]
    evidence = [
        dict(
            case=r["id"],
            reset=r["id"],
            layout=r["pair_id"],
            receipt=r["id"],
            qualified=True,
            success=True,
            steps=3,
        )
        for r in entries[:40]
    ]
    program = public_programs("libero_classic", "robot_rgbd", "inside")["A"]
    lock = dict(
        schema=LOCK,
        arm="A",
        code=implementation(ref),
        task=ref,
        program=program,
        manifest=manifest["sha256"],
        approved="unit-test",
        targets=TARGETS,
        candidate="A",
        effect="inside",
        toolset="skills",
        ranking={},
        evidence=evidence,
        resets={r["id"]: r["id"] for r in entries[40:]},
    )
    lock["digest"] = digest(lock)
    return entries, lock


def test_paired_publication_requires_independent_teacher_failure_and_current_lock(tmp_path):
    from alpha_gym.data_engine.evaluation.readiness import readiness
    from alpha_gym.data_engine.util import append

    entries, lock = _paired_lock()
    pilot = entries[0]
    teacher = tmp_path / "evidence" / "teacher"
    write(
        teacher / "plan.json",
        dict(
            row=pilot,
            case=pilot["case"],
            reset=dict(
                physical_digest=pilot["id"],
                fingerprint=pilot["pair_id"],
                cross_edition_checked=True,
                safe=True,
            ),
        ),
    )
    write(
        teacher / "evaluation.json",
        dict(
            k=3,
            attempted=1,
            status="solved",
            success=True,
            trials=[dict(reset=pilot["id"], success=True, steps=1)],
        ),
    )
    (teacher / "0").mkdir()
    append(teacher / "0/dispatch.jsonl", dict(step=0))
    append(teacher / "0/confirmed.jsonl", dict(step=1, success=True, state_digest="unit-test"))
    paths = []
    for i, entry in enumerate(entries[40:43]):
        folder = tmp_path / entry["id"]
        _trace(folder, row=entry, lock=lock, success=i < 2)
        paths.append(folder)
    evidence = [teacher.parent]
    report = readiness(paths, teacher_roots=evidence)
    scope = report["additional"][0]
    assert scope["ready"] and scope["capabilities"][0]["wins"] == 1
    assert not readiness(paths[:2], teacher_roots=evidence)["additional"][0]["ready"]
    assert not readiness(paths)["additional"][0]["ready"]
    stats = export(
        paths, tmp_path / "released", "controller_segment", "robot_rgbd", publish=True, teacher_roots=evidence
    )
    assert stats["published"] and stats["episodes"] == 2 and stats["samples"] == 2

    from alpha_gym.data_engine.datasets.verify import public_parameters

    portable = tmp_path / "released/sample-000000"
    parameters = public_parameters(portable, "libero_classic")
    assert parameters[0]["units"] == "m" and parameters[0]["target"] == [0.2, 0.0, 0.0]
    original = list(rows(portable / STREAM))
    original[0]["channels"][0]["target"]["position_m"][0] += 0.01
    (portable / STREAM).unlink()
    for row in original:
        append(portable / STREAM, row)
    with pytest.raises(ValueError, match="targets or requests"):
        public_parameters(portable, "libero_classic")
    with pytest.raises(ValueError, match="Duplicate attempt"):
        export(
            [*paths, paths[0]],
            tmp_path / "repeated",
            "controller_segment",
            "robot_rgbd",
            publish=True,
            teacher_roots=evidence,
        )
    stale = dict(lock, code="changed")
    stale.pop("digest")
    stale["digest"] = digest(stale)
    _trace(tmp_path / "stale", row=entries[43], lock=stale)
    assert readiness([tmp_path / "stale"])["excluded"] == {"stale_lock": 1}
    tampered = dict(lock, resets=dict(lock["resets"], **{entries[42]["id"]: "wrong"}))
    tampered.pop("digest")
    tampered["digest"] = digest(tampered)
    _trace(tmp_path / "changed-reset", row=entries[42], lock=tampered)
    with pytest.raises(ValueError, match="Paired episode"):
        verify(tmp_path / "changed-reset")


def test_layout_scope_and_arms_stay_independent():
    from alpha_gym.data_engine.evaluation.metrics import _classify
    from tests.unit.test_engine_readiness import _trial

    a = _trial("same", case="first", pair_id="P", reset="a", member="A", arm="C")
    b = dict(a, case="second", reset="b", member="B")
    separate = dict(a, arm="D", program="D")
    again = dict(a, started_ns=2)
    _classify([a, b, separate, again])
    assert all(r["released_candidate"] for r in (a, b, separate))
    assert not again["first"]
    for change in (
        dict(member="A"),
        dict(pair_id="another"),
        dict(pair_id=None),
        dict(reset="a"),
        dict(role="test_scene"),
    ):
        _classify([a, dict(b, **change)])
        assert not a["released_candidate"]
