"""The offline inspector reads decision and camera records without launching a runtime."""

import io

import pytest
from PIL import Image

from alpha_gym.dashboard.data_catalog import DataCatalog, _verify_preference, _verify_recovery
from alpha_gym.dashboard.data_files import DataFiles
from alpha_gym.data_engine.tasks import generate_cases, generate_tasks
from tests.fixtures.data_engine import record_branch


@pytest.mark.parametrize("blocked", [True, False])
def test_v2_timing_decisions_and_camera_chunks(tmp_path, blocked):
    row = generate_cases(generate_tasks("libero_classic", "composition"), 1)["records"][0]
    for index in ("00", "01"):
        record_branch(tmp_path / "run" / "episodes" / row["id"] / index, row, block_rgb=blocked)
    catalog = DataCatalog(tmp_path)
    files = DataFiles(catalog)
    index = catalog.catalog()
    assert not index["errors"]
    assert index["groups"][0]["throughput"] == dict(
        measured=2, seconds=2, episodesPerHour=3600, decisionsPerHour=3600, stepsPerSecond=1
    )
    item = index["episodes"][0]
    assert item["generated"] and item["task"] == row["task_ref"].partition("/")[2]
    key = item["id"]
    ep = catalog.episode(key)
    assert ep["permissions"] == dict(depthAllowed=False, depthJournal=False, programProfile="benchmark_rgb")
    assert ep["runtime"] is ep["timings"] is None
    assert ep["decisions"][0]["executed"] == ["observe", "move"]
    assert len(ep["calls"]) == 2 and len(ep["decisions"][0]["calls"]) == 3
    private = catalog.episode(key, private=True)
    assert private["runtime"]["lineage"]["fork_step"] == 12
    assert private["timings"]["physics"]["p95"] == pytest.approx(0.0029)
    inventory = files.inventory(key)
    assert not inventory["errors"]
    by_path = {f["path"]: f["id"] for f in inventory["files"]}
    assert "private/runtime.json" not in by_path
    rows = files.records(by_path["public/observations.jsonl"])["rows"]
    for i, expected in enumerate((0, 42)):
        path = f"public/cameras.zarr/agentview/{0 if blocked else i}.0.0.0"
        token = by_path[path]
        link = dict(id=token, path=path)
        if blocked:
            link["array"] = f"agentview@{i}"
            assert ep["frames"][i]["frameBlocks"] == {"agentview": 16}
        assert rows[i]["refs"] == [link]
        file = files.info(token)
        assert file["format"] == "Zarr" and file["checksum"] == "verified"
        assert file["count"] == (2 if blocked else 1)
        field = file["arrays"][i if blocked else 0]
        assert field["step"] == i and field["name"] == link.get("array", "agentview")
        array = field["id"]
        assert files.array(token, array, limit=2)["values"] == [expected, expected]
        image = Image.open(io.BytesIO(files.array(token, array, preview=True)))
        assert image.getpixel((0, 0)) == (expected,) * 3
    (tmp_path / item["path"] / path).write_bytes(b"corrupt")
    assert files.info(token)["status"] == "damaged"
    with pytest.raises(ValueError, match="Corrupt"):
        files.array(token, array)


def test_v2_release_requires_a_public_failure_and_distinct_actions(tmp_path):
    from alpha_gym.data_engine.datasets import decisions
    from alpha_gym.data_engine.util import append, write

    def record(name, tool, moved=True):
        path = tmp_path / name
        write(path / "tools.json", dict(tools=["move", "retry"]))
        write(path / "program.json", dict(name="external"))
        (path / "actions.jsonl").touch()
        for i in range(2):
            append(path / "observations.jsonl", dict(step=i, proprioception=[int(moved) * i]))
        for i, t in enumerate(["move", tool]):
            ref = str(i)
            append(
                path / "decisions.jsonl",
                dict(
                    decision_id=i,
                    observation_step=0,
                    end_step=i,
                    executed=[ref],
                    calls=[dict(tool=t, arguments={})],
                ),
            )
            append(
                path / "calls.jsonl",
                dict(
                    decision_id=i,
                    call_id=ref,
                    parent_call_id=None,
                    caller="agent",
                    tool=t,
                    arguments={},
                    start_step=0,
                ),
            )
            append(
                path / "receipts.jsonl",
                dict(call_id=ref, end_step=i, result=dict(status="success" if i else "failed")),
            )
        return path

    left, right = record("left", "retry"), record("right", "move")
    _verify_preference(left, right)
    with pytest.raises(ValueError, match="different executed"):
        _verify_preference(left, record("same", "retry"))
    rows = list(decisions(left))
    _verify_recovery(left, [dict(assets="left", **rows[1])])
    with pytest.raises(ValueError, match="corrective motion"):
        _verify_recovery(left, [dict(assets="left", **rows[0])])
    with pytest.raises(ValueError, match="corrective motion"):
        _verify_recovery(record("still", "retry", False), [dict(assets="still", **rows[1])])
