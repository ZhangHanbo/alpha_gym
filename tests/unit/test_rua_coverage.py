"""A plan, a production report and a verified pair are distinct levels of evidence."""

from __future__ import annotations

import pytest

from alpha_gym.data_engine.rua import coverage, evidence
from alpha_gym.data_engine.util import digest, write

TASK = "libero_classic/libero_object/1"


def test_catalog_and_controller_binding_do_not_imply_production():
    result = coverage.coverage(details=True)
    assert len(result["tasks"]) == 1671
    assert not result["measurements"]
    item = result["tasks"][TASK]
    assert item["methods"] and item["controller"] == "basket_transfer"
    assert not item["measured"] and set(item["profiles"]) == {"robot_rgbd", "benchmark_rgb"}
    heldout = result["tasks"]["robocasa365/OpenDrawer"]
    assert heldout["methods"] and not heldout["training"] and not heldout["profiles"]
    for row in result["environments"].values():
        assert row["upstream"] >= row["native"] >= row["training"] >= row["controller_bound"]
        assert row["measured"] == row["paired_observed"] == 0


@pytest.mark.parametrize("field", ["name", "range", "stride", "count", "digest", "task", "profile", "slots"])
def test_report_requires_the_whole_original_range(tmp_path, field):
    spec = dict(task=TASK, profile="robot_rgbd")
    key = digest(spec)
    write(tmp_path / "run.json", dict(spec=spec, sha256=key))
    name = {"name": "summary", "range": "000000003-000000001-1", "stride": "000000001-000000004-2"}.get(
        field, "000000001-000000003-2"
    )
    path = tmp_path / "reports" / (name + ".json")
    report = dict(**spec, run=key, metrics={"total": 2}, items=[{}, {}])
    if field == "count":
        report["metrics"]["total"] = 1
    if field == "slots":
        report["items"].pop()
    if field in ("digest", "task", "profile"):
        report["run" if field == "digest" else field] = "changed"
    write(path, report)
    with pytest.raises(ValueError):
        list(evidence.verified_report(path))


@pytest.mark.parametrize("mutation", ["duplicate", "different_program", "layout", None])
def test_count_only_distinct_layouts_and_include_failed_seeds(mutation, monkeypatch):
    def verify(path):
        lock = "alternate" if path == 1 and mutation == "different_program" else "original"
        run = dict(identity=lock, task=TASK, profile="robot_rgbd")
        for offset in (0, 1):
            i = offset if mutation == "duplicate" else 2 * path + offset
            yield (
                run,
                None,
                {},
                dict(
                    slot=str(i),
                    accepted=offset == 0,
                    teacher_success=True,
                    infrastructure=False,
                    fingerprint="repeat" if mutation == "layout" else str(i),
                    steps=20,
                    teacher_training_steps=12,
                ),
            )

    monkeypatch.setattr(coverage, "verified_report", verify)
    if mutation:
        with pytest.raises(ValueError):
            coverage._evidence([0, 1])
    else:
        record = coverage._evidence([0, 1])[TASK]["robot_rgbd"]
        assert (record["paired"], record["expert"], record["total"]) == (2, 4, 4)
        assert record["public_steps"] == 40 and record["expert_steps"] == 24
        lower, upper = record["paired_wilson95"]
        assert lower < 0.5 < upper
