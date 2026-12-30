"""The privileged comparison can neither borrow an agent label nor replay a test row."""

from copy import deepcopy

import pytest

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.execution import pair_teacher
from alpha_gym.data_engine.privileged.evaluate import evaluate_teacher
from alpha_gym.data_engine.tasks import generate_pairs
from alpha_gym.data_engine.util import digest, read, write
from alpha_gym.data_engine.verification.teacher import replay_teacher


def _test_row():
    return next(row for row in generate_pairs()["records"] if row["role"] == "test_scene")


def test_ordinary_teacher_cannot_open_paired_test_row(tmp_path):
    row = _test_row()
    with pytest.raises(ValueError, match="training case"):
        evaluate_teacher(validate(row), row=row, open_env=lambda _: pytest.fail("opened protected case"))
    with pytest.raises(ValueError, match="unavailable"):
        replay_teacher(row, "unused", tmp_path)
    with pytest.raises(ValueError, match="one attempt"):
        pair_teacher._run((tmp_path, row, "state", {"attempts": {"test_scene": 1}}, None, None, None))
    with pytest.raises(ValueError, match="one attempt"):
        pair_teacher._run((tmp_path, row, "state", {"attempts": {"test_scene": 3}}, "lock", None, None))
    assert not list(tmp_path.iterdir())


def test_pair_teacher_seals_every_outcome_and_never_resends(tmp_path, monkeypatch):
    row = _test_row()
    calls = []

    def no_plan(case, record, k, path, open_env, *, expected_reset):
        root = path / "private/teacher"
        assert read(path / "private/claim.json")["reset"] == expected_reset
        calls.append(record["id"])
        write(root / "evaluation.json", dict(k=1, attempted=0, trials=[], success=False, status="no_witness"))
        write(
            root / "plan.json",
            dict(
                case=case.record(),
                row=record,
                refinement=[],
                reset=dict(physical_digest=expected_reset, safe=True),
            ),
        )

    monkeypatch.setattr(pair_teacher, "_evaluate", no_plan)
    job = (tmp_path, row, "state", {"attempts": {"test_scene": 1}}, "lock", None, None)
    status = pair_teacher._run(job)
    assert status["status"] == "no_witness" and not status["success"]
    assert status == pair_teacher._run(job)
    path = tmp_path / "test_scene/E" / row["id"]
    assert not (path / "public").exists()
    with pytest.raises(ValueError, match="reservation"):
        pair_teacher._run((*job[:2], "changed", *job[3:]))
    write(path / "private/teacher/unregistered.json", {})
    with pytest.raises(ValueError, match="Sealed"):
        pair_teacher._run(job)
    assert calls == [row["id"]]


def test_interrupted_trial_is_incomplete_even_after_restart(tmp_path, monkeypatch):
    def terminate(*args, **kwargs):
        raise InterruptedError("stopped before finish")

    monkeypatch.setattr(pair_teacher, "_evaluate", terminate)
    row = _test_row()
    job = (tmp_path, row, "state", {"attempts": {"test_scene": 1}}, "lock", None, None)
    with pytest.raises(InterruptedError):
        pair_teacher._run(job)
    assert pair_teacher._run(job)["status"] == "incomplete"


def test_arm_e_needs_exact_development_and_holdout_state_lists(tmp_path, monkeypatch):
    manifest = generate_pairs()
    rows = manifest["records"][:104]
    resets = {r["id"]: digest(r) for r in rows}
    schedule = dict(task=rows[0]["task_ref"], qualification="qualified")
    discovery = {"teachers": ["discovery"]}
    approval = digest(["qualified", discovery["teachers"]])
    data = dict(
        resets={r["id"]: resets[r["id"]] for r in rows[40:]},
        approved=approval,
        evidence=[dict(case=r["id"], reset=resets[r["id"]]) for r in rows[:40]],
    )
    locks = {arm: dict(deepcopy(data), digest=arm) for arm in "ABCD"}
    bundle = {arm: arm for arm in locks}
    folder = tmp_path / "locks"
    args = (tmp_path, manifest, schedule, resets, discovery)
    calls = []
    monkeypatch.setattr(pair_teacher, "check_lock", lambda *args: calls.append(args[-1]))
    write(folder / "bundle.json", {"A": "A"})
    with pytest.raises(ValueError, match="Missing"):
        pair_teacher._bundle(*args)
    write(folder / "bundle.json", bundle)
    for key, lock in locks.items():
        write(folder / f"{key}.json", lock)
    assert pair_teacher._bundle(*args) == digest(bundle)
    assert calls == list("ABCD")
    for changed in (
        dict(resets={"changed": 1}),
        dict(evidence=[dict(case=rows[0]["id"], reset="swapped")]),
        dict(approved="other"),
    ):
        write(folder / "A.json", {**locks["A"], **changed})
        with pytest.raises(ValueError, match="Mismatch"):
            pair_teacher._bundle(*args)


def test_mismatched_reset_rejected_before_planning(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from alpha_gym.data_engine import tasks
    from alpha_gym.data_engine.privileged import evaluate

    class WrongReset:
        def __init__(self, env):
            self.env = env

        def reset(self):
            return {}, {"success": False, "control_step": 0}

    row = next(r for r in generate_pairs()["records"] if r["role"] == "validation")
    monkeypatch.setattr(tasks, "bind_task", lambda env, row: env)
    monkeypatch.setattr(evaluate, "EpisodeRuntime", lambda env: nullcontext(WrongReset(env)))
    monkeypatch.setattr(evaluate, "state", lambda env, info: {})
    monkeypatch.setattr(evaluate, "plan", lambda *args: pytest.fail("Teacher must not plan on reset drift"))
    monkeypatch.setattr(tasks, "audit_reset", lambda *args: {"safe": True, "physical_digest": "other"})
    result = evaluate._evaluate(validate(row), row, 3, tmp_path, nullcontext, expected_reset="expected")
    assert result["status"] == "rejected" and result["attempted"] == 0
    assert result["reason"] == "unregistered_reset"
    assert not (tmp_path / "private/teacher/plan.json").exists()


def test_imported_search_plan_needs_matching_discovery(tmp_path, monkeypatch):
    row = generate_pairs()["records"][0]
    source = tmp_path / "source"
    journal = source / row["id"] / "private/teacher"
    plan = dict(
        row=row,
        case=row["case"],
        reset=dict(physical_digest="expected", safe=True),
        refinement=[dict(witness=0)],
    )
    trial = dict(witness=0, reset="expected", steps=1, success=True)
    write(journal / "plan.json", plan)
    write(journal / "evaluation.json", dict(status="solved", k=3, attempted=1, trials=[trial], success=True))
    write(journal / "0/dispatch.jsonl", dict(step=0))
    write(journal / "0/confirmed.jsonl", dict(step=1, success=True, state_digest="state"))
    discovery = dict(case=row["id"], physical_digest="expected", plan="unregistered")
    job = (tmp_path, row, "expected", {"attempts": {"search": 3}}, None, source, discovery)
    monkeypatch.setattr(pair_teacher, "replay_teacher", lambda *args: pytest.fail("Unregistered plan"))
    with pytest.raises(ValueError, match="Search evidence"):
        pair_teacher._run(job)
    assert pair_teacher._run(job)["status"] == "incomplete"


def test_failure_journals_hold_the_same_control_step_invariants(tmp_path):
    from alpha_gym.data_engine.evaluation.teacher_pairs import _controls
    from alpha_gym.data_engine.util import append

    trial = dict(steps=2, success=False, terminated=False, truncated=False)
    sent = dict(action=[0.0] * 7, request=[0.0] * 7)
    receipt = dict(
        success=False,
        terminated=False,
        truncated=False,
        applied=dict(values=[0.0] * 7),
        state_digest=digest("sample"),
    )
    dispatch = tmp_path / "dispatch.jsonl"
    confirmed = tmp_path / "confirmed.jsonl"
    for step in range(2):
        append(dispatch, dict(sent, step=step))
    first = dict(receipt, step=1, physics_step=25)
    second = dict(receipt, step=2, physics_step=50)
    write(confirmed, first)
    with pytest.raises(ValueError):
        _controls(tmp_path, trial, False)
    append(confirmed, second)
    assert _controls(tmp_path, trial, False) == 0
    for change in (dict(physics_step=49), dict(success=True), dict(state_digest=""), dict(step=3)):
        write(confirmed, first)
        append(confirmed, dict(second, **change))
        with pytest.raises(ValueError):
            _controls(tmp_path, trial, False)
    write(confirmed, dict(first, terminated=True))
    append(confirmed, second)
    with pytest.raises(ValueError, match="after termination"):
        _controls(tmp_path, trial, False)


def test_aggregates_exclude_search_from_fixed_program_selection():
    from alpha_gym.data_engine.evaluation.teacher_pairs import _ranking
    from alpha_gym.data_engine.planning.paired import fixed_winner

    win = dict(success=True, steps=7)
    loss = dict(success=False, steps=3)
    b0 = [win] * 8 + [loss] * 32
    b1 = [loss] * 8 + [win] + [loss] * 31
    ranking = _ranking(dict(B0=b0, B1=b1))
    assert ranking["B0"] == {"n": 32, "wins": 0, "steps": 96}
    assert ranking["B1"] == {"n": 32, "wins": 1, "steps": 100}
    assert fixed_winner(ranking) == "B1"
