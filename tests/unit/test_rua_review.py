"""The local inspection server must preserve episode identity and the two independent clocks."""

from __future__ import annotations

import gzip
import json
import shutil
from http.client import HTTPConnection
from threading import Thread

import pytest

from alpha_gym.data_engine.rua import corpus, private_store
from alpha_gym.data_engine.util import append, digest, file_hash, read, write
from tools.rua import check_decisions, review, review_snapshot

from . import test_rua_corpus
from .test_rua_corpus import GROUP, TASK

paired_collection = test_rua_corpus.collection

RID = "a" * 32
WHEEL = "b" * 64


@pytest.fixture
def snapshot(paired_collection, monkeypatch, tmp_path):
    source = private_store._samples

    def samples(root, view):
        for row in source(root, view):
            if view == "context":
                row["input"]["goal"] = "opened"
                row["target"].update(rationale="Simulated teacher", plan=["open"])
            yield row

    monkeypatch.setattr(private_store, "_samples", samples)
    report, _ = paired_collection
    root = tmp_path / "review"
    key = digest("demo")
    output = root / "snapshots" / key
    corpus.assemble([report], output, pairs_only=True)
    pair = read(output / "private" / GROUP / "manifest.json")["episodes"][0]
    record = dict(
        id=RID,
        profile="robot_rgbd",
        task=TASK,
        slot="000000000",
        reset=pair["reset"],
        seed=202,
        instruction="Open the top drawer",
        steps=5,
        teacher_steps=2,
        teacher_attempt_steps=9,
    )
    doc = dict(
        snapshot=key,
        manifest=file_hash(output / "manifest.json"),
        schema="alpha_gym.rua.review/v1",
        wheel=WHEEL,
        attempts=4,
        collections=["original"],
        omitted=[],
        records=[record],
        alignment=dict(pairs=1, public_steps=5, expert_steps=2, observations=6, decisions=2, segments=2),
    )
    ref = dict(root=str(output), records=[record])
    write(root / "long-index.json", dict(**ref, sha256=digest(ref)))
    write(root / "current.json", dict(**doc, sha256=digest(doc)))
    return root, output


def test_review_opens_only_a_sealed_paired_corpus_without_acquisition(snapshot, tmp_path):
    root, corpus_dir = snapshot
    archived = tmp_path / "paired"
    corpus_dir.rename(archived)
    shutil.rmtree(root)
    current = review.Review(archived, 0).load()
    assert current.index["archived"] and current.index["wheel"] is None
    (record,) = current.index["records"]
    assert record["seed"] is None and record["task"] == TASK
    assert record["teacher_file"] == "teacher-000000000.ruat"
    assert "reset" not in record and "screened" not in record
    student = json.loads(current.fetch(record["id"], "student"))
    expert = json.loads(current.fetch(record["id"], "expert"))
    assert len(student["actions"]) == 5 and len(expert["actions"]) == 2
    assert "private_marker" not in json.dumps(student)


def add_strict(snapshot, monkeypatch):
    root, output = snapshot
    # Reuse the tiny fixture in place of a full-length extension.
    monkeypatch.setattr(review, "LONG_TASKS", (TASK,))
    destination = root / "strict/corpus"
    shutil.copytree(output, destination)
    record = read(root / "current.json")["records"][0]
    decision = {key: record[key] for key in ("task", "profile", "reset")}
    decision.update(slot=0, paired=True, admitted=True, excluded_by=[])
    proof = dict(
        schema="alpha_gym.rua.long_selection/v1",
        wheel=WHEEL,
        corpus=file_hash(destination / "manifest.json"),
        attempts=1,
        paired=1,
        selected=1,
        decisions=[decision],
    )
    write(destination.parent / "selection.json", dict(**proof, sha256=digest(proof)))
    return proof


def test_contact_selection_can_arrive_before_strict_baseline(snapshot, monkeypatch):
    root, ref = snapshot
    baseline = add_strict(snapshot, monkeypatch)
    baseline.update(audit=digest("source"), replay=digest("native"))
    write(root / "strict/selection.json", dict(**baseline, sha256=digest(baseline)))
    contact = root / "contacts-all.json"
    write(contact, dict(source="test"))
    shutil.copytree(root / "strict", root / "screened")
    screened = dict(**baseline, contact_report=file_hash(contact))
    write(root / "screened/selection.json", dict(**screened, sha256=digest(screened)))
    (root / "strict").rename(root / "building")
    viewer = review.Review(root, 0, reference=ref)
    pending = viewer.load()
    row = pending.index["records"][0]
    assert "strict" not in row and "screened" not in row
    before = pending.fetch(RID, "student")
    (root / "building").rename(root / "strict")
    ready = viewer.load()
    assert ready.index["records"][0]["screened"] is True
    assert ready.fetch(RID, "student") == before


def test_screened_overlay_checks_source_and_never_changes_policy_inputs(snapshot, monkeypatch):
    root, ref = snapshot
    baseline = add_strict(snapshot, monkeypatch)
    baseline.update(audit=digest("source"), replay=digest("native"))
    write(root / "strict/selection.json", dict(**baseline, sha256=digest(baseline)))
    server = review.Review(root, 0, reference=ref)
    first = server.load()
    before = first.fetch(RID, "student")
    assert "screened" not in first.index["records"][0]
    contact = root / "contacts-all.json"
    write(contact, dict(source="test"))
    shutil.copytree(root / "strict", root / "screened")
    screened = dict(**baseline, contact_report=file_hash(contact))
    write(root / "screened/selection.json", dict(**screened, sha256=digest(screened)))
    second = server.load()
    assert second.index["records"][0]["screened"] is True
    assert second.fetch(RID, "student") == before
    assert "screened" not in server.reference.index["records"][0]
    write(contact, dict(source="changed"))
    with pytest.raises(ValueError, match="Contact selection"):
        server.load()


def test_strict_membership_hot_reload_does_not_change_student_or_history(snapshot, monkeypatch):
    root, ref = snapshot
    server = review.Review(root, 0, reference=ref)
    original = server.load()
    assert "strict" not in original.index["records"][0]
    sample = original.fetch(RID, "student")
    add_strict(snapshot, monkeypatch)
    active = server.load()
    row = active.index["records"][0]
    assert row["strict"] is True and "reset" not in row
    assert "strict" not in server.reference.index["records"][0]
    assert active.fetch(RID, "student") == sample
    (root / "strict/selection.json").unlink()
    assert server.load().index == original.index


@pytest.mark.parametrize(
    "error", ["wheel", "slot", "reset", "corpus", "admitted", "type", "repeat", "ordinary"]
)
def test_wrong_selection_never_badges_unrelated_sample(snapshot, monkeypatch, error):
    root, _ = snapshot
    proof = add_strict(snapshot, monkeypatch)
    decision = proof["decisions"][0]
    if error in {"wheel", "corpus"}:
        proof[error] = "e" * 64
    elif error == "repeat":
        proof["attempts"] = 2
        proof["decisions"].append(dict(decision, paired=False, admitted=False))
    elif error == "type":
        decision["admitted"] = 1
    elif error == "ordinary":
        monkeypatch.setattr(review, "LONG_TASKS", (review.SERVICE, review.RESTOCK))
    else:
        decision[error] = dict(slot=4, reset="d" * 64, admitted=False)[error]
    write(root / "strict/selection.json", dict(**proof, sha256=digest(proof)))
    with pytest.raises(ValueError):
        review.Review(root, 0)


def test_teacher_membership_compares_decoded_samples(tmp_path):
    a, b = tmp_path / "one.gz", tmp_path / "two.gz"
    for path in (a, b):
        with gzip.open(path, "wb") as stream:
            stream.write(b"sample" * 70000)
    assert file_hash(a) != file_hash(b)
    assert review._same_teacher(a, b)
    with gzip.open(b, "ab") as stream:
        stream.write(b"extra")
    assert not review._same_teacher(a, b)
    assert not review._same_teacher(b, a)


def test_scrub_reuses_one_verified_archive_and_rejects_replacement(snapshot, monkeypatch):
    root, output = snapshot
    opened = []
    original = review.Dataset.open

    def counted(self, index):
        opened.append(index)
        return original(self, index)

    monkeypatch.setattr(review.Dataset, "open", counted)
    with review.Server(root, port=0) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()

        def frame(tick, camera):
            conn = HTTPConnection(*server.server_address, timeout=6)
            try:
                conn.request("GET", f"/v1/{RID}/frame/{tick}/{camera}")
                reply = conn.getresponse()
                return reply.status, reply.read()
            finally:
                conn.close()

        try:
            first = frame(0, 0)
            assert first[0] == frame(0, 1)[0] == frame(1, 0)[0] == 200
            assert frame(0, 0) == first
            assert len(opened) == 1
            (f,) = (output / "public" / GROUP).glob("*.rua")
            other = f.with_suffix(".altered")
            other.write_bytes(bytes(f.stat().st_size))
            other.replace(f)
            assert frame(0, 0)[0] == 422
            assert len(opened) == 2
        finally:
            server.shutdown()
            thread.join()


def test_inspection_requires_explicit_private_view(snapshot):
    root, ref = snapshot
    with review.Server(root, port=0, reference=ref, cohort="development") as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()

        def get(path, code=200, **headers):
            conn = HTTPConnection(*server.server_address, timeout=6)
            try:
                conn.request("GET", path, headers=headers)
                response = conn.getresponse()
                assert response.status == code
                assert response.getheader("Cache-Control") == "no-store"
                assert response.getheader("Access-Control-Allow-Origin") is None
                return response.read()
            finally:
                conn.close()

        try:
            for asset in review.STATIC:
                assert get(asset)
            get("/v1/index", 403, Host="remote.test")
            get("/v1/index", 403, **{"Sec-Fetch-Site": "cross-site"})
            get("/../current.json", 404)
            current = json.loads(get("/v1/index"))
            assert not current["reference"] and current["attempts"] == 4
            assert current["cohort"] == "development"
            assert current["records"][0]["teacher_steps"] == 2
            assert "reset" not in current["records"][0]
            archive = json.loads(get("/long/v1/index"))
            assert archive["reference"] and archive["cohort"] == "reference"
            base = "/v1/" + RID
            get(base + "/frame/0/4", 422)
            get(base + "/frame/9/0", 422)
            assert get(base + "/frame/0/1").startswith(b"\x89PNG")
            get(base + "/expert", 403)
            public = get(base + "/student")
            assert b"private_marker" not in public and b"privileged_tamp" not in public
            data = json.loads(public)
            first, second = data["decisions"]
            assert first["step"] == second["step"] == 0
            assert first["recent"] == [] and second["recent"][0]["action"]["tool"] == "locate"
            assert "future_marker" not in json.dumps(second)
            assert data["calls"][-1]["parent_call_id"] == "call_00002"
            assert [w["size"] for w in data["windows"]] == [3, 2]
            assert len(data["actions"]) == 5 and len(data["segments"]) == 2
            teacher = get(base + "/expert", **{"X-RUA-View": "expert"})
            assert b"private_marker" not in teacher and b"privileged_tamp" in teacher
            assert len(json.loads(teacher)["actions"]) == 2
            get(base + "/expert", 403)
            assert public == get("/long" + base + "/student")
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("error", ["checksum", "teacher_steps", "records", "manifest", "attempts"])
def test_changed_index_never_replaces_current_sample(snapshot, error):
    root, _ = snapshot
    server = review.Review(root, 8791)
    prior = server.current
    path = root / "current.json"
    doc = read(path)
    if error == "records":
        doc["records"].extend(doc["records"])
    elif error == "teacher_steps":
        doc["records"][0]["teacher_steps"] = 9
    elif error == "manifest":
        doc["manifest"] = "a" * 64
    else:
        doc["attempts"] += 1
    if error != "checksum":
        doc.pop("sha256")
        doc["sha256"] = digest(doc)
    write(path, doc)
    with pytest.raises(ValueError):
        server.load()
    assert server.current is prior


def test_snapshot_append_only_for_same_installation(snapshot):
    root, _ = snapshot
    doc = read(root / "current.json")
    extend = review_snapshot._continuation
    extend(doc, WHEEL, ["original", "next"], True)
    for wheel, paths, allow in (
        ("new", ["original"], True),
        (WHEEL, ["next", "original"], True),
        (WHEEL, ["original", "next"], False),
        (WHEEL, [], True),
    ):
        with pytest.raises(ValueError):
            extend(doc, wheel, paths, allow)


def test_role_counts_never_treat_controller_dispatch_as_an_agent_choice(snapshot):
    root, _ = snapshot
    doc = check_decisions.audit(review.Review(root, 8791).current)
    summary = doc["groups"]["control/robot_rgbd/libero_classic"]
    assert summary["calls"] == {"agent": {"open": 1, "locate": 1}, "controller": {"move_to_pose": 1}}
    assert summary["never_selected"] == ["move_to_pose"]
    assert summary["totals"]["controls"] == 5
    assert summary["totals"]["zero_step_calls"] == 1
    assert summary["totals"]["derived_segments"] == 2
    assert summary["totals"]["decision_frames_with_depth"] == 2
    assert summary["teacher_operations"] == {"move": 1}


def test_intervention_markers_ignore_inner_failures_and_terminal_boundary(tmp_path):
    for tick, parent, status, reason in (
        (0, None, "uncertain", "failed_grasp"),
        (0, "root-0", "uncertain", "failed_grasp"),
        (1, None, "success", None),
        (1, "root-1", "failed", "unclear"),
        (2, None, "uncertain", "episode_boundary"),
    ):
        ref = f"inner-{tick}" if parent else f"root-{tick}"
        append(tmp_path / "calls.jsonl", dict(decision_id=tick, parent_call_id=parent, call_id=ref))
        append(tmp_path / "receipts.jsonl", dict(call_id=ref, result=dict(status=status, reason=reason)))
    assert review_snapshot._feedback(tmp_path) == [1]
