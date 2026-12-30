"""Counterexamples with internally valid file checksums and contradictory native evidence."""

import pytest

from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.evaluation.report import report
from alpha_gym.data_engine.recording import sha
from alpha_gym.data_engine.util import digest, encode, read, rows, write
from tests.fixtures.data_engine import record_episode

from .test_data_engine import RGB, _trace


def _seal(path, result):
    result.pop("digest")
    for name in result["checksums"]:
        result["checksums"][name] = sha(path / name)
    write(path / "result.json", dict(result, digest=digest(result)))


@pytest.mark.parametrize(
    "file,index,key,value",
    [
        ("world", 0, "success", True),
        ("world", 1, "success", True),
        ("world", 2, "success", False),
        ("effects", 0, "success", 0),
        ("effects", 1, "success", "false"),
        ("effects", 1, "terminated", 1),
        ("effects", 0, "terminated", True),
        ("effects", 0, "step", False),
    ],
)
def test_contradictory_transition(tmp_path, file, index, key, value):
    record_episode(tmp_path)
    path = tmp_path / "private" / (file + ".jsonl")
    journal = list(rows(path))
    journal[index][key] = value
    path.write_text("".join(encode(row) + "\n" for row in journal))
    _seal(tmp_path, read(tmp_path / "result.json"))
    with pytest.raises(ValueError):
        verify(tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"success": 1},
        {"qualified": "false"},
        {"phase": "search"},
        {"steps": True},
        {"terminated": False},
        {"truncated": True},
        {"truncated": 0},
    ],
)
def test_resealed_verdict(tmp_path, change):
    _trace(tmp_path)
    _seal(tmp_path, dict(read(tmp_path / "result.json"), **change))
    with pytest.raises(ValueError):
        verify(tmp_path)


def _frozen(path, phase, ordinal=24, code="first"):
    _trace(path)
    row = example(3, ordinal)
    source = 4 if phase == "transfer" else 3
    write(path / "metadata.json", dict(schema="alpha_gym.tamp/v1", row=row, profile=RGB, phase=phase))
    program = read(path / "public/program.json")
    lock = dict(
        schema="alpha_gym.tamp.frozen/v1",
        task=source,
        code=code,
        program=program,
        evidence=[
            dict(case=example(source, i)["id"], layout=str(i), qualified=True, success=True)
            for i in range(4, 24)
        ],
        ranking=[dict(id=digest(program), wins=16, trials=16)],
    )
    write(path / "private/frozen.json", lock)
    result = read(path / "result.json")
    result.update(phase=phase, case=row["id"], public_only=True, freeze_digest=digest(lock))
    result["checksums"]["private/frozen.json"] = ""
    _seal(path, result)
    return path


def test_transfer_is_never_a_test_attempt(tmp_path):
    transfer = _frozen(tmp_path / "transfer", "transfer")
    result = report([transfer], "research_test", RGB)
    assert result["phase"] == "test" and result["counts"] == {"missing": 40}
    assert result["excluded_phases"] == {"transfer": 1}
    test = _frozen(tmp_path / "test", "test")
    paths = [test, transfer]
    for phase in ("test", "transfer"):
        selected = report(paths, "research_test", RGB, phase=phase)
        assert selected["counts"] == {"missing": 39, "success": 1}
        assert selected["attempt_counts"] == {"success": 1}
        assert selected == report(reversed(paths), "research_test", RGB, phase=phase)
    with pytest.raises(ValueError, match="phase"):
        report(paths, "research_test", RGB, phase="collection")


def test_multiple_frozen_programs_cannot_pool_successes(tmp_path):
    first = _frozen(tmp_path / "a", "test")
    second = _frozen(tmp_path / "b", "test", 25, code="second")
    result = report([first, second], "research_test", RGB)
    assert result["counts"] == {"mixed_freezes": 2, "missing": 38}
    assert result["attempt_counts"] == {"success": 2}


def test_pilot_diagnostic_is_separate_from_collection(tmp_path):
    collection = _frozen(tmp_path / "collection", "collection", 0)
    diagnostic = tmp_path / "diagnostic"
    _trace(diagnostic)
    result = report([diagnostic, collection], profile=RGB)
    assert result["phase"] == "collection"
    assert result["counts"] == {"missing": 39, "success": 1}
    assert result["excluded_phases"] == {"diagnostic": 1}


@pytest.mark.parametrize("change", ["future_frame", "reversed_clock"])
def test_resealed_frame_shift_is_rejected(tmp_path, change):
    _trace(tmp_path)
    journal = tmp_path / "public/observations.jsonl"
    frames = list(rows(journal))
    if change == "future_frame":
        frames[0]["frame"] = frames[1]["frame"]
    else:
        frames[1]["time_ns"] = frames[0]["time_ns"] - 1
    journal.write_text("".join(encode(r) + "\n" for r in frames))
    _seal(tmp_path, read(tmp_path / "result.json"))
    with pytest.raises(ValueError, match="RGB frame"):
        verify(tmp_path)


@pytest.mark.parametrize(
    "name, field, value, message",
    [
        ("private/effects.jsonl", "terminated", True, "past terminal"),
        ("public/observations.jsonl", "time_ns", -1, "clock"),
    ],
)
def test_resealed_v2_trace_rejects_invalid_transitions(tmp_path, name, field, value, message):
    from tests.unit.test_controller_segments import _trace as record_v2

    record_v2(tmp_path)
    result = verify(tmp_path)
    journal = tmp_path / name
    events = list(rows(journal))
    events[1][field] = value
    journal.write_text("".join(encode(row) + "\n" for row in events))
    _seal(tmp_path, result)
    with pytest.raises(ValueError, match=message):
        verify(tmp_path)
