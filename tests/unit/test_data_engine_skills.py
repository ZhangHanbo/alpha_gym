"""Verified traces, template identity, validation independence and batch barriers."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.core.contracts import ActionSpec
from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.evaluation import skills
from alpha_gym.data_engine.execution.observations import CAMERAS
from alpha_gym.data_engine.harness.registry import registry, registry_id
from alpha_gym.data_engine.recording import Recorder
from alpha_gym.data_engine.util import digest, encode, write


def _episode(root, index, ordinal, *, success=True, public_only=True, layout=None, refused=False):
    """One synthetic physics step through the real recorder and verifier."""
    row = example(index, ordinal)
    path = root / row["id"]
    profile = "benchmark_rgb"
    specs = registry("dual_franka", profile)
    contract = "dual_franka_joint_position_width_force_v1"
    record = Recorder(path, profile, ActionSpec(contract, (18,), "float64", "joint"))
    program = dict(profile=profile, registry_digest=registry_id(specs, {}), goal="placed", calls=["carry"])
    write(path / "metadata.json", dict(row=row, profile=profile))
    write(
        path / "audit.json", dict(safe=True, physical_digest=digest(row), fingerprint=layout or digest(row))
    )
    write(record.public / "program.json", program)
    write(
        record.public / "tools.json",
        dict(tools=[asdict(x) for x in specs.values()], providers={}, contract=contract),
    )
    frame = dict(rgb=np.zeros((2, 2, 3), dtype=np.uint8))
    obs = dict(
        instruction="carry", proprioception=np.zeros(16), cameras={k: frame for k in CAMERAS["dual_franka"]}
    )
    record.observe(obs, {}, {}, {})

    def begin(name, ref, args, parent="root"):
        record.begin(
            dict(
                tool=name,
                call_id=ref,
                parent_call_id=parent,
                version="1.0",
                caller="agent" if not parent else "skill",
                start_step=0,
                observation_step=0,
                arguments=args,
            )
        )

    def end(ref, status="success", **result):
        record.end(
            dict(
                call_id=ref,
                result=dict(status=status, **result),
                end_step=record.tick,
                steps_executed=record.tick,
                observation_ref=record.tick,
            )
        )

    plan_id = f"transient_{index}_{ordinal}"
    begin("carry", "root", {}, None)
    begin(
        "plan_motion",
        "plan",
        dict(source={"xy": [ordinal + 0.373829, 0]}, target=[ordinal + 0.25, 0], arm="left"),
    )
    end("plan", plan_id=plan_id)
    if refused:
        begin("locate", "failed", {})
        end("failed", status="uncertain")
    begin("execute_trajectory", "move", dict(plan_id=plan_id))
    record.command("move", np.zeros(18))
    record.observe(obs, {}, {}, dict(success=success))
    record.confirm(dict(success=success), 0, True, False)
    end("move")
    end("root")
    record.seal(
        dict(
            profile=profile,
            case=row["id"],
            reset=digest(row),
            program=digest(program),
            success=success,
            qualified=True,
            phase=row["role"],
            public_only=public_only,
        )
    )
    return path


def test_mining_checks_integrity_roles_and_repeats(tmp_path):
    a = _episode(tmp_path, 0, 4)
    b = _episode(tmp_path, 1, 5)
    failed = _episode(tmp_path, 2, 4, success=False)
    gap = _episode(tmp_path, 2, 5, refused=True)
    test = _episode(tmp_path, 2, 24)
    first = skills.mine([a, a, failed, gap, test], batch=2)
    assert first["skills"] == []
    result = skills.mine([a, b, b], batch=2)
    assert result == skills.mine([b, a], batch=2)
    assert len(result["skills"]) == 1
    skill = result["skills"][0]
    assert skill["status"] == "candidate"
    assert len(skill["evidence"]) == 2
    assert skill["program"]["stages"][1]["arguments"]["plan_id"] == dict(receipt=0, field="plan_id")
    assert "transient" not in encode(skill["program"]) and ".373829" not in encode(skill["program"])
    assert skills.release(result, 3)["skills"] == []
    (b / "public/calls.jsonl").write_text("")
    with pytest.raises(ValueError, match="checksum"):
        skills.mine([a, b], batch=2)


def test_one_scene_template_cannot_release_even_three_parent_tasks(tmp_path):
    discovery = [_episode(tmp_path, 0, 4), _episode(tmp_path, 0, 5)]
    validation = [_episode(tmp_path, i, 8) for i in range(3)]
    trial = _episode(tmp_path, 0, 10, public_only=False)
    result = skills.mine([*validation, trial, *discovery], batch=4)
    skill = result["skills"][0]
    assert len(skill["evidence"]) == 5
    assert skill["status"] == "candidate"
    with pytest.raises(ValueError, match="later batch"):
        skills.release(result, 4)
    assert skills.release(result, 5)["skills"] == []
    result["skills"][0]["status"] = "validated"
    with pytest.raises(ValueError, match="artifact"):
        skills.release(result, 5)


def test_batch_gate_receipt_substitution_and_bounded_failure(tmp_path):
    # Model a future family with distinct templates. Today's three pilot
    # Franka tasks deliberately share a template and do not qualify.
    report = skills.mine([_episode(tmp_path, 0, 4), _episode(tmp_path, 1, 4)], batch=3)
    skill = report["skills"][0]
    support = skill["evidence"]
    for i in range(3):
        support.append(dict(role="validation", parent=str(i), template=str(i % 2), layout=f"L{i}"))
    assert skills._eligible(support)
    assert not skills._eligible(support[:-1] + [dict(support[-1], layout="L0")])
    assert not skills._eligible(support[:-1] + [dict(support[-1], layout=support[0]["layout"])])
    skill["status"] = "validated"
    report.pop("sha256")
    library = skills.release(skills._seal(report), batch=4)
    assert "evidence" not in encode(library)
    assert library["skills"][0]["status"] == "released"
    calls = []

    def call(name, **kwargs):
        calls.append((name, kwargs))
        if name == "plan_motion":
            return dict(status="success", plan_id="new-live-reference")
        return dict(status="failed", reason="grasp_lost")

    ctx = SimpleNamespace(
        profile="benchmark_rgb",
        specs=registry("dual_franka", "benchmark_rgb"),
        models={},
        stack=["parent"],
        call=call,
    )
    params = dict(step_0_source={"xy": [0, 0.25]}, step_0_target=[0.5, 0.15], step_0_arm="right")
    with pytest.raises(ValueError, match="batch"):
        skills.execute(library, skill["id"], batch=5, ctx=ctx, parameters=params)
    result = skills.execute(library, skill["id"], batch=4, ctx=ctx, parameters=params)
    assert result == dict(status="failed", stage=1, reason="grasp_lost")
    assert len(calls) == 2 and calls[1] == ("execute_trajectory", dict(plan_id="new-live-reference"))
