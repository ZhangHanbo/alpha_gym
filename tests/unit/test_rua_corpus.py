"""Portable pair links, negative outcomes and read-only public mount contents."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from alpha_gym.data_engine.rua import cli, corpus, merge, private_store
from alpha_gym.data_engine.rua.archive import pack
from alpha_gym.data_engine.rua.campaign import SCHEMA, Job
from alpha_gym.data_engine.rua.dataset import DATASET, Dataset, file_hash
from alpha_gym.data_engine.rua.private_store import TeacherDataset
from alpha_gym.data_engine.util import digest, read, write

from .test_rua_training import tiny_episode

GROUP = "robot_rgbd/libero"
TASK = "libero_classic/libero_goal/8"


def _world(name):
    return dict(private_marker=name, qpos=[0.2, 0.4])


def _samples(root, view):
    name = root.parents[2].name
    inputs = dict(world=_world(name), proprioception=dict(width=0.04))
    if view == "context":
        yield dict(input=inputs, target=dict(source="privileged_tamp", calls=[dict(tool="move")]))
    else:
        for i in range(2):
            yield dict(input=dict(inputs, phase="approach"), target=np.arange(7), step=i)


@pytest.fixture
def collection(tmp_path, monkeypatch):
    report = tmp_path / "run/reports/batch.json"
    write(report, dict(items=[]))
    root = tmp_path / "training"
    slots = tmp_path / "run/slots"

    def verify(path):
        assert path == report
        # Deliberately non-sorted. Public success and expert success are independent.
        for name, pub, teacher in (
            ("b", True, True),
            ("c", True, False),
            ("a", False, True),
            ("d", False, False),
        ):
            yield (
                dict(profile="robot_rgbd"),
                slots / name,
                dict(parent_task=TASK, task_ref=TASK, case=dict(env_id="libero_classic")),
                dict(
                    reset=digest(_world(name)),
                    rollout="public",
                    expert="expert",
                    accepted=pub,
                    teacher_success=teacher,
                    teacher_training_steps=2,
                ),
            )

    def release(roots, out, profile, *, snapshots):
        assert set(roots) == set(snapshots)
        entries = []
        for i, src in enumerate(sorted(roots)):
            src.parent.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                assert tiny_episode(src) == profile
                if src.parent.name == "c":
                    obs = src / "observations.jsonl"
                    obs.write_text(obs.read_text().replace("top drawer", "bottom drawer"))
            path = out / f"episode-{i:09d}.rua"
            entries.append(dict(**pack(src, path, profile), file=path.name, sha256=file_hash(path)))
        manifest = dict(schema=DATASET, profile=profile, published=False, episodes=entries)
        write(out / "manifest.json", dict(**manifest, sha256=digest(manifest)))

    monkeypatch.setattr(corpus, "verified_report", verify)
    monkeypatch.setattr(corpus, "export_dataset", release)
    monkeypatch.setattr(private_store, "_samples", _samples)
    return report, root


@pytest.mark.parametrize("pairs_only", [True, False])
def test_assembled_views_have_independent_clocks_and_only_private_links(collection, pairs_only):
    report, root = collection
    result = corpus.assemble([report], root, pairs_only=pairs_only)
    assert corpus.verify_corpus(root) == result
    group = result["groups"][GROUP]
    assert group["attempts"] == 4 and group["paired"] == 1
    public = root / "public" / GROUP
    private = root / "private" / GROUP
    experts = TeacherDataset(private, public=public)
    expected = 1 if pairs_only else 2
    assert len(experts) == len(Dataset(public)) == expected
    assert private.stat().st_mode & 0o077 == 0
    assert [experts.public_index(i) for i in range(expected)] == ([0] if pairs_only else [None, 0])
    rows = list(experts.samples("actions"))
    assert [r["step"] for r in rows] == [0, 1] * expected
    np.testing.assert_array_equal(rows[0]["target"], np.arange(7))
    assert [r["episode"] for r in experts.samples(rank=0, workers=2)] == [0]
    assert list(experts.samples())[-1]["input"]["world"]["private_marker"] == "b"
    assert all(b"private_marker" not in f.read_bytes() for f in public.iterdir())
    shutil.rmtree(report.parent.parent)
    assert corpus.verify_corpus(root) == result
    shutil.rmtree(root / "private")
    assert Dataset(public).verify()["episodes"] == expected


def test_overlap_and_nested_output_rejected_before_writes(collection):
    report, root = collection
    with pytest.raises(ValueError, match="overlapping"):
        corpus.assemble([report, report], root)
    assert not root.exists()
    with pytest.raises(ValueError, match="outside"):
        corpus.assemble([report], report.parent.parent / "output")


def test_previous_teacher_snapshot_yields_identical_inputs(collection):
    import gzip

    from alpha_gym.data_engine.recording.records import read_records
    from alpha_gym.data_engine.util import encode

    report, root = collection
    corpus.assemble([report], root, pairs_only=True)
    private = root / "private" / GROUP
    public = root / "public" / GROUP
    source = TeacherDataset(private, public=public)
    views = ("context", "actions")
    expected = [digest(list(source.samples(view))) for view in views]
    body = read(private / "manifest.json")
    body.pop("sha256")
    body["schema"] = "alpha_gym.rua.teachers/v1"
    for i, entry in enumerate(body["episodes"]):
        current = private / entry["file"]
        old = private / f"teacher-{i:09d}.jsonl.gz"
        with gzip.open(old, "wt", encoding="utf8") as out:
            out.writelines(encode(row) + "\n" for row in read_records(current))
        entry.update(file=old.name, sha256=file_hash(old))
        current.unlink()
    write(private / "manifest.json", dict(**body, sha256=digest(body)))
    previous = TeacherDataset(private, public=public)
    assert [digest(list(previous.samples(view))) for view in views] == expected


def test_compact_merge_upgrades_legacy_teacher_and_preserves_source(collection, tmp_path):
    import gzip

    from alpha_gym.data_engine.recording.records import read_records
    from alpha_gym.data_engine.util import encode

    report, root = collection
    corpus.assemble([report], root, pairs_only=True)
    private = root / "private" / GROUP
    path = private / "teacher-000000000.ruat"
    expected = path.read_bytes()
    old = path.with_name("teacher-000000000.jsonl.gz")
    with gzip.open(old, "wt", encoding="utf8") as out:
        for row in read_records(path):
            out.write(encode(row) + "\n")
    path.unlink()
    teachers = read(private / "manifest.json")
    teachers.pop("sha256")
    teachers["schema"] = private_store.LEGACY
    teachers["episodes"][0].update(file=old.name, sha256=file_hash(old))
    write(private / "manifest.json", dict(teachers, sha256=digest(teachers)))
    data = read(root / "manifest.json")
    data.pop("sha256")
    data["groups"][GROUP]["teachers"]["sha256"] = digest(teachers)
    write(root / "manifest.json", dict(data, sha256=digest(data)))
    dest = tmp_path / "compact"
    assert cli.main(["merge", str(root), "--output", str(dest), "--compact", "--one-per-task"]) == 0
    assert (dest / "private" / GROUP / path.name).read_bytes() == expected
    assert old.is_file() and not path.exists()
    assert corpus.verify_corpus(root)["groups"][GROUP]["paired"] == 1


def test_private_export_failure_cannot_publish_partial_public_data(collection, monkeypatch):
    report, root = collection

    def fail(*args, **kwargs):
        raise OSError("out of disk")

    monkeypatch.setattr(corpus, "_pack", fail)
    with pytest.raises(OSError, match="out of disk"):
        corpus.assemble([report], root)
    assert not root.exists() and not list(root.parent.glob(".corpus-*"))


@pytest.mark.parametrize("mutation", ["extra", "checksum", "link", "mix", "path", "symlink"])
def test_verify_refuses_changed_data_and_mounts(collection, mutation, tmp_path):
    report, root = collection
    corpus.assemble([report], root)
    private = root / "private" / GROUP
    path = private / "teacher-000000000.ruat"
    if mutation == "extra":
        (root / "public" / "raw").mkdir()
    elif mutation == "checksum":
        path.write_bytes(path.read_bytes()[:-1])
    elif mutation == "symlink":
        path.rename(tmp_path / "external")
        path.symlink_to(tmp_path / "external")
    elif mutation == "mix":
        other = tmp_path / "other"
        corpus.assemble([report], other, pairs_only=True)
        with pytest.raises(ValueError, match="Incorrect public"):
            TeacherDataset(private, public=other / "public" / GROUP)
        return
    elif mutation == "path":
        file = root / "manifest.json"
        info = read(file)
        info.pop("sha256")
        info["groups"]["../other"] = info["groups"].pop(GROUP)
        write(file, dict(**info, sha256=digest(info)))
    else:
        file = private / "manifest.json"
        info = read(file)
        info.pop("sha256")
        info["episodes"][0]["public_episode"] = 0
        write(file, dict(**info, sha256=digest(info)))
    with pytest.raises(ValueError):
        corpus.verify_corpus(root)


def test_reresolving_campaign_preserves_original_job_across_resume(tmp_path):
    job = Job(TASK, batch_size=2)
    spec = dict(schema=SCHEMA, jobs=[dict(task=TASK, batch_size=2)])
    write(tmp_path / "campaign.json", dict(spec=spec, sha256=digest(spec)))
    source = tmp_path / "jobs" / job.key / "reports/000000002-000000003-1.json"
    items = [dict(accepted=True, teacher_success=True, infrastructure=False)] * 2
    metrics = dict(total=2, paired_success=2)
    write(source, dict(task=TASK, profile=job.profile, items=items, metrics=metrics))
    entry = dict(
        task=TASK, profile=job.profile, batch=1, start=2, count=2, report=str(source), code=0, metrics=metrics
    )
    report = tmp_path / "reports/00000001-00000001.json"
    write(report, dict(identity=digest(spec), jobs=[entry], expected_jobs=1, paired=2, failed=[]))
    batch = tmp_path / "batches/00000001" / f"{job.key}.json"
    write(batch, dict(entry, metrics=dict(metrics, resumed=2)))
    assert list(corpus._reports(report)) == [source]
    write(batch, dict(entry, report=str(tmp_path / "other")))
    with pytest.raises(ValueError, match="different"):
        list(corpus._reports(report))


def _two(collection, monkeypatch, *, repeat_marker=False, repeat_public=False):
    report, first = collection
    second = first.with_name("second")
    corpus.assemble([report], first, pairs_only=True)
    original = corpus.verified_report

    def verify(path):
        for run, slot, row, item in original(path):
            if slot.name == "b":
                slot = slot.with_name("other")
                item = dict(item, reset=digest(_world(slot.name)))
            yield run, slot, row, item

    if not repeat_marker:
        monkeypatch.setattr(corpus, "verified_report", verify)
    if not repeat_public:
        name = "b" if repeat_marker else "other"
        src = report.parent.parent / "slots" / name / "public"
        if not src.exists():
            src.parent.mkdir(parents=True)
            tiny_episode(src)
        obs = src / "observations.jsonl"
        obs.write_text(obs.read_text().replace("top drawer", "middle drawer"))
    corpus.assemble([report], second, pairs_only=True)
    return first, second


def test_curated_pairs_prefer_rgbd_even_if_rgb_arrives_first(collection, tmp_path, monkeypatch):
    report, rgbd = collection
    corpus.assemble([report], rgbd, pairs_only=True)
    original = corpus.verified_report

    def rgb_report(path):
        for run, slot, row, item in original(path):
            alternate = slot.parent / "rgb" / slot.name
            if item["accepted"] and item["teacher_success"]:
                alternate.mkdir(parents=True)
                tiny_episode(alternate / "public", rgbd=False)
            yield dict(run, profile="benchmark_rgb"), alternate, row, item

    monkeypatch.setattr(corpus, "verified_report", rgb_report)
    rgb = tmp_path / "rgb"
    corpus.assemble([report], rgb, pairs_only=True)
    dest = tmp_path / "combined"
    result = merge.merge([rgb, rgbd], dest, compact=True, one_per_task=True)
    assert result["selection"]["retained_tasks"] == 1
    assert set(corpus.verify_corpus(dest)["groups"]) == {GROUP}
    assert not (dest / "public" / "benchmark_rgb").exists()


def test_curate_one_verified_pair_per_task(collection, tmp_path, monkeypatch):
    first, second = _two(collection, monkeypatch)
    dest = tmp_path / "examples"
    result = merge.merge([second, first], dest, one_per_task=True)
    assert result["selection"] == dict(source_attempts=8, source_pairs=2, retained_tasks=1)
    assert corpus.verify_corpus(dest)["groups"][GROUP]["paired"] == 1
    for role in ("public", "private"):
        assert read(dest / role / GROUP / "manifest.json") == read(second / role / GROUP / "manifest.json")
    # A bad archive is still an error when that task already has a selected pair.
    (first / "public" / GROUP / "episode-000000000.rua").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        merge.merge([second, first], tmp_path / "rejected", one_per_task=True)
    assert not (tmp_path / "rejected").exists()
    corpus.verify_corpus(dest)


@pytest.mark.parametrize("fallback", [False, True])
def test_merge_cli_keeps_public_bytes_and_rebases_private_links(collection, tmp_path, monkeypatch, fallback):
    first, second = _two(collection, monkeypatch)
    dest = tmp_path / "consolidated"

    def unsupported(source, target):
        target.touch()
        return False

    if fallback:
        monkeypatch.setattr(merge, "_clone", unsupported)
    assert cli.main(["merge", str(second), str(first), "--output", str(dest), "--reserve-gib", "0"]) == 0
    group = corpus.verify_corpus(dest)["groups"][GROUP]
    assert group["paired"] == 2 and group["attempts"] == 8
    public, private = dest / "public" / GROUP, dest / "private" / GROUP
    experts = TeacherDataset(private, public=public)
    assert [t["input"]["world"]["private_marker"] for t in experts.samples()] == ["other", "b"]
    assert private.stat().st_mode & 0o077 == 0
    assert [experts.public_index(i) for i in range(2)] == [0, 1]
    for i, src in enumerate((second, first)):
        for scope, fmt in (("public", "episode-{:09d}.rua"), ("private", "teacher-{:09d}.ruat")):
            before = src / scope / GROUP / fmt.format(0)
            after = dest / scope / GROUP / fmt.format(i)
            assert not before.samefile(after)
            assert before.read_bytes() == after.read_bytes()
        shutil.rmtree(src)
    assert corpus.verify_corpus(dest)["groups"][GROUP] == group
    assert all(b"private_marker" not in f.read_bytes() for f in public.iterdir())
    assert not Dataset(public).published


@pytest.mark.parametrize("repeat", ["public", "marker"])
def test_merge_rejects_overlapping_successes(collection, monkeypatch, tmp_path, repeat):
    first, second = _two(collection, monkeypatch, **{"repeat_" + repeat: True})
    with pytest.raises(ValueError, match="Duplicate"):
        merge.merge([first, second], tmp_path / "merged")
    assert not list(tmp_path.glob(".corpus-*")) and not (tmp_path / "merged").exists()


@pytest.mark.parametrize(
    "mutation", ["checksum", "typed_count", "extra_key", "root", "manifest", "profile", "robot", "bad_link"]
)
def test_merge_rejects_damaged_or_mislabelled_mount(collection, tmp_path, mutation):
    report, root = collection
    corpus.assemble([report], root, pairs_only=True)
    path = root / "manifest.json"
    data = read(path)
    data.pop("sha256")
    if mutation in {"root", "manifest"}:
        original = root if mutation == "root" else path
        original.rename(tmp_path / "external")
        original.symlink_to(tmp_path / "external")
    elif mutation == "checksum":
        (root / "public" / GROUP / "episode-000000000.rua").write_bytes(b"changed payload")
    else:
        if mutation in {"profile", "robot"}:
            other = "benchmark_rgb/libero" if mutation == "profile" else "robot_rgbd/robocasa365"
            data["groups"][other] = data["groups"].pop(GROUP)
            for mount in ("private", "public"):
                directory = root / mount
                (directory / other).parent.mkdir(exist_ok=True)
                (directory / GROUP).rename(directory / other)
                if mutation == "profile":
                    (directory / GROUP).parent.rmdir()
        elif mutation == "typed_count":
            data["groups"][GROUP]["paired"] = True
        elif mutation == "bad_link":
            data["groups"][GROUP]["teachers"]["public"] = "0" * 64
        else:
            data["groups"][GROUP]["unknown"] = 1
        write(path, dict(**data, sha256=digest(data)))
    with pytest.raises(ValueError):
        merge.merge([root], tmp_path / "merged")
    assert not list(tmp_path.glob(".corpus-*")) and not (tmp_path / "merged").exists()


def test_merge_requires_isolated_pair_only_inputs_and_space(collection, monkeypatch, tmp_path):
    report, root = collection
    mixed, dest = tmp_path / "mixed", tmp_path / "merged"
    corpus.assemble([report], root, pairs_only=True)
    corpus.assemble([report], mixed)
    with pytest.raises(ValueError, match="pairs-only"):
        merge.merge([mixed], dest)
    with pytest.raises(ValueError, match="Duplicate"):
        merge.merge([root, root], dest)
    with pytest.raises(ValueError, match="outside"):
        merge.merge([root], root / "extra" / "nested")
    with pytest.raises(FileExistsError):
        merge.merge([root], mixed)
    assert cli.main(["merge", str(root), "--output", str(dest), "--reserve-gib", "999999"]) == 5

    def fail(path, upcoming=0):
        if upcoming:
            raise OSError("disk full")

    monkeypatch.setattr(merge, "check_space", fail)
    monkeypatch.setattr(merge, "_clone", lambda *args: False)
    with pytest.raises(OSError, match="disk full"):
        merge.merge([root], dest)
    assert not dest.exists() and not list(tmp_path.glob(".corpus-*"))
    assert corpus.verify_corpus(root)["groups"][GROUP]["paired"] == 1


def test_public_split_preserves_both_training_streams_and_keeps_metadata_private(collection, tmp_path):
    from tools.rua.split_pairs import partition

    report, source = collection
    corpus.assemble([report], source, pairs_only=True)
    dest = tmp_path / "splits"
    result = partition(source, dest, reserve_gib=0)
    assert result == partition(source, dest, verify_only=True)
    assert result["counts"]["train"] == dict(episodes=1, resets=1, unique_teachers=1)
    assert result["counts"]["validation"]["episodes"] == 0
    assert not (dest / "public" / "validation").exists()
    public = dest / "public" / "train" / GROUP
    assert set(p.name for p in public.iterdir()) == {"manifest.json", "episode-000000000.rua"}
    assert not (public / "episode-000000000.rua").samefile(
        source / "public" / GROUP / "episode-000000000.rua"
    )
    assert "private_marker" not in (public / "manifest.json").read_text()
    samples = Dataset(public)
    for view in ("context", "actions"):
        assert len(list(samples.samples(view))) > 0
    with pytest.raises(FileExistsError):
        partition(source, dest, reserve_gib=0)
    with pytest.raises(ValueError, match="separate"):
        partition(source, source / "public" / "split", reserve_gib=0)


@pytest.mark.parametrize("mutation", ["extra", "archive", "receipt", "profile_link", "hardlink"])
def test_split_rejects_modified_or_leaky_mounts(collection, tmp_path, mutation):
    from tools.rua.split_pairs import partition

    report, source = collection
    corpus.assemble([report], source, pairs_only=True)
    dest = tmp_path / "splits"
    partition(source, dest, reserve_gib=0)
    train = dest / "public" / "train"
    if mutation == "extra":
        (train / GROUP / "expert.txt").write_text("private")
    elif mutation == "archive":
        (train / GROUP / "episode-000000000.rua").write_bytes(b"wrong")
    elif mutation == "receipt":
        write(dest / "private" / "partitions.json", {})
    elif mutation == "hardlink":
        target = train / GROUP / "episode-000000000.rua"
        target.unlink()
        target.hardlink_to(source / "public" / GROUP / target.name)
    else:
        (train / "robot_rgbd").rename(tmp_path / "link-target")
        (train / "robot_rgbd").symlink_to(tmp_path / "link-target")
    with pytest.raises(ValueError):
        partition(source, dest, verify_only=True)
    corpus.verify_corpus(source)
