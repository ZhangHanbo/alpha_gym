"""Native dynamics tests. Teacher traces remain entirely private."""

import os

import pytest

from alpha_gym import make_env
from alpha_gym.data_engine.cases import example, validate
from alpha_gym.data_engine.privileged.evaluate import evaluate_teacher
from alpha_gym.data_engine.util import read, rows


@pytest.mark.parametrize("motion", ["direct", "vamp"])
def test_panda_execution_and_independent_replay(tmp_path, monkeypatch, motion):
    pytest.importorskip("pybullet")
    if motion == "vamp":
        pytest.importorskip("vamp")
    from alpha_gym.data_engine.verification.teacher import replay_teacher

    monkeypatch.setenv("ALPHA_GYM_TAMP_MOTION", motion)
    row = example(0, 0)
    report = evaluate_teacher(validate(row), row=row, k=1, directory=tmp_path)
    assert report["status"] == "solved", report
    path = tmp_path / "private" / "teacher"
    assert not (tmp_path / "public").exists()
    (trial,) = report["trials"]
    plan = read(path / "plan.json")
    assert not plan["verified"] and trial["success"]
    assert len(plan["alternatives"]) == 3
    assert "(completed stage0-0)" in plan["symbolic"]["problem"]
    assert plan["alternatives"][trial["witness"]]["moves"][0]["approach_planner"].startswith(motion)
    requests = list(rows(path / "0" / "dispatch.jsonl"))
    confirmed = list(rows(path / "0" / "confirmed.jsonl"))
    assert trial["steps"] == len(requests) == len(confirmed) > 0
    assert all(len(r["action"]) == 18 for r in requests)
    assert confirmed[-1]["success"]
    assert replay_teacher(row, trial["reset"], tmp_path)
    with pytest.raises(FileExistsError):
        evaluate_teacher(validate(row), row=row, k=1, directory=tmp_path)


@pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_LIBERO_CLASSIC") != "1",
    reason="Requires the isolated LIBERO Classic interpreter",
)
def test_drawer_insertion_teacher_and_independent_rgbd_run(tmp_path):
    from alpha_gym.data_engine.execution.public import Context
    from alpha_gym.data_engine.harness.contracts import EpisodeEnd
    from alpha_gym.data_engine.planning.regression import programs, public_goal
    from alpha_gym.data_engine.privileged.state import sensors
    from alpha_gym.data_engine.tasks import generate_cases, generate_tasks

    # A search scene. Never execute a saved benchmark reset or a test split.
    tasks = generate_tasks("libero_classic", ["libero_goal/3"])
    row = generate_cases(tasks, 8)["records"][5]
    assert row["role"] == "search"
    case = validate(row)
    report = evaluate_teacher(case, row=row, k=1, directory=tmp_path)
    assert report["success"], report
    plan = read(tmp_path / "private" / "teacher" / "plan.json")
    assert plan["refinement"][0]["operators"] == ["open", "carry"]
    profile = "robot_rgbd"
    calls = []
    goals = []

    with make_env(case) as env:

        def send(event):
            if event[0] == "begin" and event[1]["caller"] == "agent":
                calls.append(event[1]["tool"])
            if event[0] == "step":
                obs, _, terminated, truncated, info = env.step(event[2])
                if terminated or truncated:
                    goals.append(info["success"])
                return dict(obs=sensors(env, obs, profile)[0], end=terminated or truncated)

        obs = sensors(env, env.reset()[0], profile)[0]
        ctx = Context(send, obs, env_id=case.env_id, profile=profile, models={}, horizon=300)
        program = next(programs(public_goal(obs["instruction"], case.env_id), profile, ctx.specs, {}))
        with pytest.raises(EpisodeEnd):
            ctx.run(program)
        assert goals == [True]
        assert calls == ["open", "carry"]


@pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_ROBOCASA365") != "1",
    reason="Requires the isolated RoboCasa365 interpreter and assets",
)
@pytest.mark.parametrize("pilot,operator", [(7, "push"), (8, "carry")])
def test_kitchen_witness_physical_execution(tmp_path, pilot, operator):
    import numpy as np

    row = example(pilot, 0)
    report = evaluate_teacher(validate(row), row=row, k=3, directory=tmp_path)
    assert report["success"], report
    root = tmp_path / "private" / "teacher"
    trial = report["trials"][-1]
    plan = read(root / "plan.json")
    move = plan["alternatives"][trial["witness"]]["moves"][0]
    assert move["operator"] == operator
    if operator == "carry":
        # Grip-site X closes across the short axis of the utensil.
        fingers = np.asarray(move["orientation_matrices"])[1, :, 0]
        assert abs(fingers @ move["geometry"]["axis"]) < 1e-6
    actions = list(rows(root / str(report["attempted"] - 1) / "dispatch.jsonl"))
    assert len(actions) == trial["steps"] > 0
    assert all(len(a["action"]) == 12 for a in actions)


@pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_LIBERO_CLASSIC") != "1",
    reason="Requires the isolated LIBERO Classic interpreter",
)
def test_generated_scene_native_execution_and_replay(tmp_path):
    from alpha_gym.data_engine.tasks import generate_cases, generate_tasks
    from alpha_gym.data_engine.verification.teacher import replay_teacher

    tasks = generate_tasks("libero_classic", "libero_goal/8@open_middle_clear")
    row = generate_cases(tasks, 1)["records"][0]
    result = evaluate_teacher(validate(row), k=1, directory=tmp_path, row=row)
    assert result["success"], result
    trial = result["trials"][0]
    path = tmp_path / "private" / "teacher"
    assert read(path / "plan.json")["goal"] == "open_then_place"
    assert [*dict.fromkeys(k["phase"] for k in rows(path / "0" / "dispatch.jsonl"))] == ["open", "carry"]
    assert replay_teacher(row, trial["reset"], tmp_path)
