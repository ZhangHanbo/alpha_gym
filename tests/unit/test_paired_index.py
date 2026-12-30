"""Both paired views must be exact, independently qualified production exports."""

from shutil import copytree

import pytest

from alpha_gym.data_engine.datasets import paired_index
from alpha_gym.data_engine.datasets.export import records
from alpha_gym.data_engine.util import append, read, rows, write
from tests.unit.test_controller_segments import _paired_lock, _trace


@pytest.fixture
def batch(tmp_path, monkeypatch):
    """Use miniature public copies. Exercise the full release gate in test_controller_segments."""
    entries, lock = _paired_lock()
    env = "libero_classic"
    for arm in ("C", "D"):
        public = _trace(tmp_path / env / "production" / arm / "trace", row=entries[40], lock=lock)
        write(public / "program.json", dict(selector=arm))
        obs = list(rows(public / "observations.jsonl"))
        (public / "observations.jsonl").unlink()
        for row in obs:
            append(public / "observations.jsonl", dict(row, time_ns=10 if arm == "C" else 20))
        for view in paired_index.VIEWS:
            root = tmp_path / "exports" / env / arm / view
            copytree(public, root / "sample-000000")
            items = list(records(public, view))
            for r in items:
                append(root / "samples.jsonl", dict(assets="sample-000000", **r))
            write(
                root / "manifest.json",
                dict(
                    schema="alpha_gym.tamp.export/v1",
                    roles=["production"],
                    published=True,
                    diagnostic=False,
                    profile="robot_rgbd",
                    view=view,
                    episodes=1,
                    samples=len(items),
                ),
            )

    def production(base, env, arm, teachers):
        return [base / "production" / arm / "trace" / "public"]

    monkeypatch.setattr(paired_index, "_production", production)
    return tmp_path, env


def test_exact_join_and_canonical_public_rows(batch):
    root, env = batch
    output = root / "indexes" / "release.json"
    result = paired_index.build_index(root, env, output, teachers=[root / "teachers"])
    assert read(output) == result
    assert result["source_counts"]["episodes"] == 2
    assert result["unique_counts"] == dict(episodes=1, agent_tool_call=1, controller_segment=1, actions=3)
    assert result["multiplicities"] == {"2": 1}
    refs = result["entries"][0]["sources"]
    assert [s["arm"] for s in refs] == ["C", "D"]
    assert len({s["program_sha256"] for s in refs}) == 2
    for source in refs:
        for view in paired_index.VIEWS:
            ref = source["views"][view]
            assert ref["rows"] == [0, 1]
            assert (root / "exports" / env / ref["assets"]).is_dir()
    assert str(root) not in output.read_text()
    for path in (output, root / "exports" / "x", root / env / "x"):
        with pytest.raises(ValueError, match="outside"):
            paired_index.build_index(root, env, path, teachers=[root / "teachers"])


@pytest.mark.parametrize("stream", ["actions.jsonl", "receipts.jsonl", "observations.jsonl"])
def test_changed_public_prefix_cannot_merge(batch, stream):
    root, env = batch
    public = root / env / "production" / "D" / "trace" / "public"
    before = paired_index._identity(paired_index._files(public), public, {"label": "carry"})
    assert before != paired_index._identity(paired_index._files(public), public, {"label": "open"})
    data = list(rows(public / stream))
    data[1]["edited"] = True
    (public / stream).unlink()
    for row in data:
        append(public / stream, row)
    assert before != paired_index._identity(paired_index._files(public), public, {"label": "carry"})


@pytest.mark.parametrize(
    "bad", ["blocked", "test", "diagnostic", "different_view", "changed_targets", "extra_asset"]
)
def test_rejects_unpublished_or_out_of_sync_views(batch, bad):
    root, env = batch
    view = root / "exports" / env / "D" / "controller_segment"
    path = view / "manifest.json"
    manifest = read(path)
    if bad == "blocked":
        manifest["published"] = False
    elif bad == "test":
        manifest["roles"] = ["test_scene"]
    elif bad == "diagnostic":
        manifest["diagnostic"] = True
    elif bad == "different_view":
        manifest["view"] = "agent_tool_call"
    elif bad == "changed_targets":
        row = next(rows(view / "samples.jsonl"))
        (view / "samples.jsonl").unlink()
        append(view / "samples.jsonl", dict(row, phase="invented"))
    elif bad == "extra_asset":
        write(view / "sample-000000" / "debug.json", dict(private=True))
    write(path, manifest)
    output = root / "index.json"
    with pytest.raises(ValueError):
        paired_index.build_index(root, env, output, teachers=[root / "teachers"])
    assert not output.exists()


def test_rechecks_complete_batch_and_readiness_without_republishing(tmp_path, monkeypatch):
    env = "dual_franka"
    records = [
        r
        for r in paired_index.generate_pairs()["records"]
        if r["case"]["env_id"] == env and r["role"] == "production"
    ]
    base = tmp_path / env
    for role in ("search", "validation"):
        (base / role / "C").mkdir(parents=True)

    def add(row):
        p = base / "production" / "C" / row["id"]
        write(p / "metadata.json", dict(schema="alpha_gym.trace/v2", arm="C", row=row))
        write(p / "result.json", dict(success=row["member"] == "A"))

    for r in records[:-1]:
        add(r)
    with pytest.raises(ValueError, match="Incomplete"):
        paired_index._production(base, env, "C", [])
    add(records[-1])
    checked = []

    def reject(inputs, *, teacher_roots, evidence):
        checked.extend(inputs)
        raise ValueError("gate rejected")

    monkeypatch.setattr(paired_index, "require_ready", reject)
    with pytest.raises(ValueError, match="gate rejected"):
        paired_index._production(base, env, "C", [])
    assert len(checked) == 32


def test_blocked_arm_cannot_be_folded_into_published_one(batch):
    root, env = batch
    path = root / "exports" / env / "D" / "agent_tool_call" / "manifest.json"
    write(path, dict(read(path), published=False))
    with pytest.raises(ValueError, match="published"):
        paired_index.build_index(root, env, root / "combined.json", teachers=[root / "teachers"])
    index = paired_index.build_index(root, env, root / "c-only.json", teachers=[root / "teachers"], arms="C")
    assert index["source_counts"] == index["unique_counts"]
    assert list(index["arms"]) == ["C"]
    assert index["multiplicities"] == {"1": 1}


def test_public_visibility_check_rejects_trailing_null_and_hidden_symlink(batch):
    root, env = batch
    first = root / "exports" / env / "C" / "agent_tool_call"
    extra = first / "unexpected"
    extra.symlink_to(first / "sample-000000", target_is_directory=True)
    with pytest.raises(ValueError, match="Indirect"):
        paired_index.build_index(root, env, root / "combined.json", teachers=[root / "teachers"])
    extra.unlink()
    append(first / "samples.jsonl", None)
    with pytest.raises(ValueError, match="Extra or uncounted"):
        paired_index.build_index(root, env, root / "combined.json", teachers=[root / "teachers"])
