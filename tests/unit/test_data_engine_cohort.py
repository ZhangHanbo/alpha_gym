"""A complete tiny RGB study, with real seals and synthetic simulator evidence."""

import hashlib
import shutil

import numpy as np
import pytest

from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.cli import main
from alpha_gym.data_engine.datasets.bundle import bundle, verify_bundle
from alpha_gym.data_engine.datasets.cohort import cohort
from alpha_gym.data_engine.datasets.geometry import bottleneck, screen
from alpha_gym.data_engine.evaluation.paired import linked_schedule
from alpha_gym.data_engine.evaluation.replay import ATOL
from alpha_gym.data_engine.planning.backtracking import _evidence, implementation
from alpha_gym.data_engine.planning.optimization import rank
from alpha_gym.data_engine.util import digest, encode, read, rows, write

from .test_data_engine import _trace
from .test_data_engine_adjudication import _seal
from .test_data_engine_paired import _input


def _item(ordinal, *, x=None):
    points = [[ordinal / 10 if x is None else x, 0.0]]
    identity = hashlib.sha256(np.asarray(np.rint(np.asarray(points) * 1e6), dtype="<i8").tobytes())
    return dict(
        physical_digest=digest(dict(ordinal=ordinal)),
        safe=True,
        fingerprint=identity.hexdigest(),
        object_xy_m=points,
    )


def _resets(root, *, near=False):
    paths = []
    for i in range(30):
        path = root / str(i)
        write(path / "metadata.json", dict(schema="alpha_gym.tamp.reset/v1", row=example(3, i)))
        write(path / "audit.json", _item(i, x=2.41 if near and i == 28 else None))
        paths.append(path)
    return paths


def _setup(root, *, near=False, constant=False):
    paths = _resets(root / "census", near=near)

    def make_trace(i, path, lock=None):
        _trace(path)
        row = example(3, i)
        phase = "collection" if lock else row["role"]
        meta = read(path / "metadata.json")
        write(path / "metadata.json", dict(meta, row=row, phase=phase))
        audit = read(paths[i] / "audit.json")
        write(path / "audit.json", audit)
        world = path / "private/world.jsonl"
        records = list(rows(world))
        records[0]["world"] = dict(ordinal=i)
        world.write_text("".join(encode(r) + "\n" for r in records))
        if lock and i == 29 and not constant:
            calls = path / "public/calls.jsonl"
            events = list(rows(calls))
            events[0]["arguments"] = {"object": "middle drawer"}
            calls.write_text("".join(encode(r) + "\n" for r in events))
        result = read(path / "result.json")
        result.update(phase=phase, case=row["id"], reset=audit["physical_digest"], public_only=True)
        if lock:
            write(path / "private/frozen.json", lock)
            result.update(freeze_digest=digest(lock))
            result["checksums"]["private/frozen.json"] = ""
        _seal(path, result)
        return _evidence(path, read(path / "result.json"), row)

    evidence = [make_trace(i, root / "episodes" / example(3, i)["id"] / "00") for i in range(4, 24)]
    program = read(root / "episodes/03-004/00/public/program.json")
    key = digest(program)
    ranking = rank({key: evidence[4:]})
    write(root / "candidates.json", {key: program})
    write(root / "trials.json", {key: evidence})
    write(root / "ranking.json", ranking)
    lock = dict(
        schema="alpha_gym.tamp.frozen/v1",
        task=3,
        code=implementation(3),
        program=program,
        evidence=evidence,
        ranking=ranking,
    )
    frozen = root / "frozen.json"
    write(frozen, dict(lock, digest=digest(lock)))
    sources = [root / "production" / str(i) for i in (28, 29)]
    for i, path in enumerate(sources, 28):
        make_trace(i, path, lock)
    return sources, cohort(paths, [3], 2, freezes=[frozen])


def _replays(sources):
    files = []
    for path in sources:
        record = read(path / "result.json")
        dest = path.parent / f"{record['case']}.json"
        write(
            dest,
            dict(
                schema="alpha_gym.tamp.replay-audit/v1",
                case=record["case"],
                episode_digest=record["digest"],
                recorded_steps=record["steps"],
                replayed_steps=record["steps"],
                matched=True,
                recorded_success=record["success"],
                replayed_success=record["success"],
                divergence=None,
                reset_metadata=True,
                max_error=0.0,
                numeric_atol=ATOL,
                world_comparison="exact_digest",
                rgb_comparison="exact",
                rgb_frames_checked=(record["steps"] + 1) * 2,
                rgb_divergence=None,
            ),
        )
        files.append(dest)
    return files


def _protocol(census, summary):
    protocol = _input((3,))
    protocol["pins"].update(release=summary["release_digest"], split_inventory=census["digest"])
    protocol["resets"] = {k: census["inventory"][k]["reset"] for k in protocol["resets"]}
    return protocol


def test_matching_requires_a_bijection_and_ignores_object_order():
    a = np.array([[0, 0], [0.001, 0], [0.1, 0]])
    b = np.array([[0, 0], [0.1, 0], [0.101, 0]])
    assert bottleneck(a, b) == pytest.approx(0.099)
    assert bottleneck(a, a[::-1]) == 0
    with pytest.raises(ValueError, match="counts"):
        bottleneck(a, b[:1])
    bad = dict(_item(0), role="production", env="libero_classic", object_xy_m=[[3, 0]])
    with pytest.raises(ValueError, match="fingerprint"):
        screen({"x": bad})


def test_census_predeclares_tasks_pins_ancestry_and_detects_reassignment(tmp_path):
    paths = _resets(tmp_path)
    original = cohort(paths, [3], 2)
    assert original == cohort(reversed(paths), [3], 2)
    with pytest.raises(ValueError, match="missing"):
        cohort(paths, [3, 5], 2)
    with pytest.raises(ValueError, match="missing"):
        cohort(paths[:-1], [3], 2)
    with pytest.raises(ValueError, match="Duplicate"):
        cohort(paths + [paths[0]], [3], 2)
    with pytest.raises(ValueError, match="Unfrozen"):
        bundle([], tmp_path / "bad", original, expected_digest=original["digest"])
    ancestor = tmp_path / "ancestor.json"
    write(ancestor, original)
    with pytest.raises(ValueError, match="digest"):
        cohort(paths, [3], 2, ancestors=[(ancestor, "wrong")])
    write(paths[0] / "audit.json", _item(0, x=8))
    with pytest.raises(ValueError, match="Historical"):
        cohort(paths, [3], 2, ancestors=[(ancestor, original["digest"])])
    write(paths[0] / "audit.json", _item(0, x=2.8))
    with pytest.raises(ValueError, match="Repeated"):
        cohort(paths, [3], 2)


def test_overlap_is_not_a_novel_scene_release(tmp_path):
    source, c = _setup(tmp_path, near=True)
    out = tmp_path / "release"
    assert c["geometry"]["role_pairs_at_2cm"] == {"production/research_test": 1}
    with pytest.raises(ValueError, match="within-layout"):
        bundle(source, out, c, expected_digest=c["digest"])
    summary = bundle(
        source, out, c, expected_digest=c["digest"], within_layout=True, replays=_replays(source)
    )
    assert summary["scope"] == "within_layout"
    with pytest.raises(ValueError, match="geometry"):
        linked_schedule(_protocol(c, summary), c, out / "learner")


def test_release_is_paired_private_and_pinned(tmp_path):
    source, c = _setup(tmp_path)
    out = tmp_path / "release"
    root = out / "learner"
    summary = bundle(reversed(source), out, c, expected_digest=c["digest"], replays=_replays(source))
    pin = summary["release_digest"]
    assert summary["counts"] == {"included": 2}
    assert summary["decisions"] == summary["actions"] == 2
    manifest = verify_bundle(root, expected_digest=pin)
    assert digest(read(out / "private.json")["attempts"]) == manifest["ledger_digest"]
    for name in ("actions", "decisions"):
        records = list(rows(root / f"{name}.jsonl"))
        assert [r["assets"] for r in records] == ["sample-000000", "sample-000001"]
        assert all(k not in encode(records) for k in ("hidden_pose", "time_ns", "call_id", "success"))
    assert not list(root.rglob("program.json"))
    assert not list(root.rglob("private*"))
    assert len(list(root.rglob("*.npz"))) == 2
    protocol = _protocol(c, summary)
    write(tmp_path / "protocol.json", protocol)
    write(tmp_path / "lock.json", c)
    plan = tmp_path / "plan.json"
    assert (
        main(
            [
                "study-plan",
                "--cohort",
                str(tmp_path / "lock.json"),
                "--protocol",
                str(tmp_path / "protocol.json"),
                "--release",
                str(root),
                "--output",
                str(plan),
            ]
        )
        == 0
    )
    (tmp_path / "empty.jsonl").touch()
    assert (
        main(
            [
                "study-score",
                "--cohort",
                str(tmp_path / "lock.json"),
                "--release",
                str(root),
                "--adjudications-digest",
                hashlib.sha256(b"").hexdigest(),
                "--plan",
                str(plan),
                "--expected-digest",
                read(plan)["digest"],
                "--outcomes",
                str(tmp_path / "empty.jsonl"),
                "--output",
                str(tmp_path / "score.json"),
            ]
        )
        == 0
    )
    assert read(tmp_path / "score.json")["scheduled"] == 60
    protocol["resets"]["03-024"] = digest("wrong")
    with pytest.raises(ValueError, match="held-out"):
        linked_schedule(protocol, c, root)
    with pytest.raises(ValueError, match="digest"):
        verify_bundle(root, expected_digest=digest("wrong"))
    (root / "debug.json").write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        verify_bundle(root, expected_digest=pin)
    (root / "debug.json").unlink()
    next(root.rglob("*.npz")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="inventory"):
        verify_bundle(root, expected_digest=pin)


def test_atomic_rejection_of_missing_retry_and_failed_late_verification(tmp_path):
    paths, c = _setup(tmp_path)
    out = tmp_path / "release"

    def run(inputs):
        return bundle(inputs, out, c, expected_digest=c["digest"])

    with pytest.raises(ValueError, match="missing"):
        run(paths[:1])
    duplicate = tmp_path / "retry"
    shutil.copytree(paths[1], duplicate)
    with pytest.raises(ValueError, match="retry"):
        run([*paths, duplicate])
    (paths[1] / "private/world.jsonl").write_text("")
    with pytest.raises(ValueError, match="checksum"):
        run(paths)
    assert not out.exists() and not list(tmp_path.glob(".paired-*"))
    out.mkdir()
    with pytest.raises(FileExistsError):
        run(paths)


def test_raw_search_cannot_be_substituted_by_a_resealed_summary(tmp_path):
    _, c = _setup(tmp_path)
    assert c["acquisition"]["3"]["attempts"] == 20
    assert c["acquisition"]["3"]["steps"] == 20
    path = tmp_path / "trials.json"
    trials = read(path)
    next(iter(trials.values()))[10]["success"] = False
    write(path, trials)
    with pytest.raises(ValueError, match="reproduced"):
        cohort((tmp_path / "census").iterdir(), [3], 2, freezes=[tmp_path / "frozen.json"])


def test_missing_or_contradictory_replay_and_instruction_only_labels(tmp_path):
    source, c = _setup(tmp_path, constant=True)
    out = tmp_path / "release"
    with pytest.raises(ValueError, match="Missing required replay"):
        bundle(source, out, c, expected_digest=c["digest"])
    reports = _replays(source)
    write(reports[1], dict(read(reports[1]), matched=False))
    with pytest.raises(ValueError, match="Replay mismatch"):
        bundle(source, out, c, expected_digest=c["digest"], replays=reports)
    assert not out.exists()
    with pytest.raises(ValueError, match="Missing required replay"):
        bundle(source, out, c, expected_digest=c["digest"], replays=reports[:1])
    summary = bundle(source, out, c, expected_digest=c["digest"], replays=_replays(source))
    assert summary["support"]["instruction_lookup_hits"] == summary["decisions"] == 2
    with pytest.raises(ValueError, match="training instructions"):
        linked_schedule(_protocol(c, summary), c, out / "learner")


def test_paired_rgb_projection_preserves_v2_pixels_and_hides_future_block(tmp_path):
    from alpha_gym.data_engine.datasets.bundle import _support, _write_views
    from alpha_gym.data_engine.datasets.verify import frame_data, verify
    from tests.unit.test_controller_segments import _trace as record_v2

    source = tmp_path / "source"
    public = record_v2(source)
    result = verify(source)
    root = tmp_path / "learner"
    root.mkdir()
    token = "sample-000000"
    counts = _write_views(public, root, token)
    assert counts == {"actions": result["steps"], "decisions": result["decisions"]}
    assert _support(root)["unique_targets"] == 1
    decisions = list(rows(root / "decisions.jsonl"))
    assert decisions[0]["target"] == {"tool": "carry", "arguments": {}, "version": "1.0"}
    assert not list(root.rglob("*.zarr"))
    assert not list(root.rglob("program.json"))
    assert len(list(root.rglob("*.npz"))) == result["steps"]
    original = list(rows(public / "observations.jsonl"))
    for row in rows(root / "actions.jsonl"):
        obs = row["observation"]
        assert "time_ns" not in obs
        with (
            frame_data(public, original[obs["step"]]["frame"]) as raw,
            frame_data(root / token, obs["frame"]) as released,
        ):
            assert set(raw.files) == set(released.files)
            for name in raw.files:
                np.testing.assert_array_equal(raw[name], released[name])
