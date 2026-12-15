"""Run and report confirmed steps through the public shared environment API."""

import json

import numpy as np
import pytest

from alpha_gym import StepRejectedError, register_playground_preset
from alpha_gym.envs import ActionSpec
from alpha_gym.envs.rollout import Case, main, run_rollout


class _Backend:
    action_spec = ActionSpec("counter.v1", (1,), "float32", "joint")
    camera_names = ()
    default_camera = None

    def __init__(self, *, horizon, fail_at=None):
        self._horizon = horizon
        self._fail_at = fail_at
        self.steps = 0
        self.closed = False

    def reset(self, *, seed=None):
        self.steps = 0
        return {"step": 0}, {"seed": seed, "success": False, "reward_available": False}

    def step(self, action):
        assert action.dtype == np.dtype("float32")
        if action[0] < 0:
            raise StepRejectedError("negative target")
        self.steps += 1
        if self.steps == self._fail_at:
            raise RuntimeError("missing step receipt")
        return (
            {"step": self.steps},
            0.0,
            False,
            self.steps == self._horizon,
            {
                "success": False,
                "reward_available": False,
                "native_metrics": {"step": np.int64(self.steps)},
            },
        )

    def render(self, camera):
        raise AssertionError("Headless rollout should only request policy observations")

    def close(self):
        self.closed = True


@pytest.fixture
def factory(monkeypatch):
    monkeypatch.setattr("alpha_gym.envs._PRESETS", {})
    created = []

    def open_case(**options):
        backend = _Backend(**options)
        created.append(backend)
        return backend

    register_playground_preset("playground.franka", "rollout_test", open_case)
    return created


def hold(observation, info, spec):
    return np.zeros(spec.shape)


@pytest.mark.parametrize(
    ("horizon", "max_steps", "stop_reason", "truncated"),
    [(2, 3, "native_end", True), (3, 2, "step_limit", False)],
)
def test_report_distinguishes_native_truncation_from_runner_limit(
    factory, horizon, max_steps, stop_reason, truncated
):
    case = Case("playground.franka", "rollout_test", {"horizon": horizon}, seed=7)
    result = run_rollout(case, hold, max_steps=max_steps)
    assert result.case == case
    assert (result.steps, result.success, result.terminated, result.truncated) == (2, False, False, truncated)
    assert result.stop_reason == stop_reason
    assert result.reward is None
    assert result.reset_info["seed"] == 7
    assert result.final_info["native_metrics"] == {"step": 2}
    assert factory[0].closed


@pytest.mark.parametrize("stop_reason", ["step_rejected", "step_uncertain"])
def test_reports_only_confirmed_steps_after_step_failure(factory, stop_reason):
    uncertain = stop_reason == "step_uncertain"
    case = Case("playground.franka", "rollout_test", {"horizon": 4, "fail_at": 2 if uncertain else None})

    def choose_action(observation, info, spec):
        return [-1] if not uncertain and observation["step"] == 1 else hold(observation, info, spec)

    result = run_rollout(case, choose_action, max_steps=4)
    assert result.steps == result.final_info["native_metrics"]["step"] == 1
    assert result.stop_reason == stop_reason
    assert result.reset_required is uncertain
    assert factory[0].closed


def test_cli_discovers_and_runs_case_with_native_options(factory, capsys):
    env_args = ["--env", "playground.franka"]
    assert main([*env_args, "--list-tasks"]) == 0
    assert "rollout_test" in json.loads(capsys.readouterr().out)
    assert (
        main(
            [
                *env_args,
                "--task",
                "rollout_test",
                "--options",
                '{"horizon": 1}',
                "--seed",
                "4",
                "--max-steps",
                "2",
                "--policy",
                f"{__name__}:hold",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["schema"] == "alpha_gym_rollout/v1"
    assert result["case"]["options"] == {"horizon": 1}
    assert result["reset_info"]["seed"] == 4
    assert result["final_info"]["native_metrics"] == {"step": 1}
    assert result["truncated"]


def test_rejected_action_cannot_change_previous_score(factory):
    case = Case("playground.franka", "rollout_test", {"horizon": 3})

    def corrupt_then_fail(observation, info, spec):
        if observation["step"] == 0:
            return [0]
        info["success"] = True
        info["native_metrics"]["step"] = 99
        return [-1]

    result = run_rollout(case, corrupt_then_fail, max_steps=2)
    assert result.stop_reason == "step_rejected"
    assert result.success is False and result.final_info["native_metrics"]["step"] == 1


def test_strict_observation_hides_diagnostics_and_keeps_native_result(factory, monkeypatch):
    def reset(self, *, seed=None):
        return (
            {"instruction": "hold", "proprioception": [0], "cameras": {}, "debug": {"solution": 17}},
            {"seed": seed, "object_poses": {"target": [1, 2, 3]}},
        )

    monkeypatch.setattr(_Backend, "reset", reset)

    def strict_policy(observation, info, spec):
        assert set(observation) == {"instruction", "proprioception", "cameras"}
        assert info == {}
        return [0]

    case = Case("playground.franka", "rollout_test", {"horizon": 1})
    result = run_rollout(case, strict_policy, mode="strict", max_steps=1)
    assert result.mode == "strict"
    assert result.reset_info["object_poses"]["target"] == [1, 2, 3]
    assert result.final_info["native_metrics"]["step"] == 1


def test_take_case_uses_verified_seed_and_rejects_embedded_runtime_settings():
    identity = {
        "envId": "playground.autolife",
        "taskId": "free_play",
        "options": {"seed": 10},
        "verifiedReset": {"seed": 11, "instance_id": "layout", "archive_sha256": "f" * 64},
    }
    with pytest.raises(ValueError, match="worker"):
        Case.from_recording(identity)
    with pytest.raises(ValueError, match="overridden"):
        Case.from_recording(identity, runtime_options={"instance_id": "other"})
    runtime = {"endpoint": "localhost:8080"}
    case = Case.from_recording(identity, runtime_options=runtime)
    assert case.seed == 11 and case.options["instance_id"] == "layout"
    assert "endpoint" not in case.record()["options"]
    assert Case.from_record(case.record(), runtime_options=runtime) == case
    for field in ("source_root", "endpoint", "robosuite_root", "preset_module"):
        with pytest.raises(ValueError, match="recorded case options"):
            Case.from_recording({**identity, "options": {field: "x"}}, runtime_options=runtime)


def test_batch_resumes_after_interruption_and_keeps_failed_attempts(factory, tmp_path, monkeypatch):
    from alpha_gym.envs.batch import run_batch

    original_step = _Backend.step

    def intermittent_step(self, action):
        if self._fail_at == self.steps + 1:
            raise TimeoutError("remote step timed out")
        return original_step(self, action)

    monkeypatch.setattr(_Backend, "step", intermittent_step)
    output = tmp_path / "attempts.jsonl"
    cases = [
        Case("playground.franka", "rollout_test", {"horizon": 1}, seed=1),
        Case("playground.franka", "rollout_test", {"horizon": 2, "fail_at": 2}, seed=2),
        Case("playground.franka", "rollout_test", {"horizon": 1}, seed=3),
    ]
    calls = 0

    def policy(observation, info, spec):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise KeyboardInterrupt
        return [0]

    settings = dict(policy_id="policy", policy_version="checkpointA", max_steps=3, output=output)
    with pytest.raises(KeyboardInterrupt):
        run_batch(cases, policy, **settings)
    assert all(entry.closed for entry in factory)
    with output.open("ab") as file:
        file.write(b'{"attempt":')
    result = run_batch(cases, policy, **settings, retries=1, resume=True)
    assert result == {"cases": 3, "attempts": 2, "skipped": 1, "errors": 1}
    attempts = [json.loads(line) for line in output.read_text().splitlines()]
    assert [(a["index"], a["attempt"]) for a in attempts] == [(0, 1), (1, 1), (1, 2), (2, 1)]
    assert attempts[1]["result"]["steps"] == 1
    assert attempts[1]["result"]["stop_reason"] == "step_uncertain"
    assert attempts[-1]["result"]["verified_reset"]["seed"] == 3
    assert all(entry["mode"] == "strict" for entry in attempts)
    with pytest.raises(ValueError, match="changed"):
        run_batch(cases, policy, **settings, resume=True, mode="diagnostic")


def test_batch_does_not_retry_policy_failures_or_controller_rejections(factory, tmp_path):
    from alpha_gym.envs.batch import run_batch

    case = Case("playground.franka", "rollout_test", {"horizon": 1})
    output = tmp_path / "attempts.jsonl"

    def fail(observation, info, spec):
        if len(factory) == 1:
            raise TimeoutError("policy failed")
        return [-1]

    run_batch(
        [case, case],
        fail,
        max_steps=1,
        output=output,
        policy_id="p",
        policy_version="v1",
        retries=1,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    assert not any(row["retryable"] for row in rows)
    assert "policy failed" in rows[0]["error"]
    assert rows[1]["result"]["stop_reason"] == "step_rejected"


def test_batch_cli_preserves_provenance_and_skips_finished_runs(factory, tmp_path, capsys):
    output, cases = tmp_path / "attempts.jsonl", tmp_path / "cases.jsonl"
    case = Case("playground.franka", "rollout_test", {"horizon": 1})
    cases.write_text(json.dumps(case.record()) + "\n")
    args = [
        "--batch",
        str(cases),
        "--output",
        str(output),
        "--max-steps",
        "1",
        "--policy",
        f"{__name__}:hold",
        "--policy-version",
        "model-v1",
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["attempts"] == 1
    assert json.loads(output.read_text())["policy_version"] == "model-v1"
    assert main([*args, "--resume"]) == 0
    assert json.loads(capsys.readouterr().out)["skipped"] == 1
    assert len(factory) == 1


@pytest.mark.parametrize("task", ["free_play", "t08"])
def test_flexiv_subprocess_returns_clean_json(tmp_path, task):
    import os
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("pybullet")
    (tmp_path / "example_policy.py").write_text(
        "from alpha_gym.simulations.pybullet.flexiv_umi_action import hold_umi_action\n"
        "def hold(obs, info, spec):\n"
        "    print('policy debug log')\n"
        "    return hold_umi_action().values\n"
    )
    command = [
        sys.executable,
        "-m",
        "alpha_gym.envs.rollout",
        "--env",
        "playground.flexiv",
        "--task",
        task,
        "--policy",
        "example_policy:hold",
        "--max-steps",
        "1",
    ]
    output = tmp_path / "results.json"
    if task == "t08":
        command.extend(["--output", str(output)])
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2])},
        check=True,
        capture_output=True,
        text=True,
    )
    assert "policy debug log" in result.stderr
    data = json.loads(output.read_text() if output.exists() else result.stdout)
    assert data["steps"] == 1
    assert data["case"]["task_id"] == task
    assert "object_poses" in data["final_info"]


def test_policy_reset_runs_before_each_fresh_attempt_and_failure_is_never_retried(
    factory, tmp_path, monkeypatch
):
    from alpha_gym.envs.batch import run_batch

    original_reset = _Backend.reset

    def first_connection_fails(self, *, seed):
        if len(factory) == 1:
            raise ConnectionError("host down")
        return original_reset(self, seed=seed)

    monkeypatch.setattr(_Backend, "reset", first_connection_fails)

    class StatefulPolicy:
        resets = 0

        def reset(self):
            self.resets += 1
            if self.resets == 3:
                raise TimeoutError("policy reset timeout")

        def __call__(self, observation, info, spec):
            return [0]

    policy = StatefulPolicy()
    case = Case("playground.franka", "rollout_test", {"horizon": 1})
    fault = Case("playground.franka", "rollout_test", {"horizon": 1, "fail_at": 1})
    output = tmp_path / "attempts.jsonl"
    settings = dict(policy_id="policy", policy_version="checkpoint1", max_steps=3, output=output, retries=1)
    summary = run_batch([case, case, fault], policy, **settings)
    assert summary == {"cases": 3, "attempts": 4, "skipped": 0, "errors": 2}
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["retryable"] for row in rows] == [True, False, False, False]
    assert rows[2]["error"] == "TimeoutError: policy reset timeout"
    assert rows[3]["result"]["stop_reason"] == "step_uncertain"
    assert all(entry.closed for entry in factory)
    assert run_batch([case, case, fault], policy, **settings, resume=True)["skipped"] == 3
    assert policy.resets == 4
