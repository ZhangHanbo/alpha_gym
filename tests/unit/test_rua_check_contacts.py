"""Supplemental kitchen contact evidence must not report intended or self contacts as obstacles."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.util import digest
from tools.rua.check_contacts import _geometry, _track


def geometry():
    names = ("world", "robot0_link", "gripper0", "spice0", "drawer", "handle", "cabinet", "service_board")
    model = SimpleNamespace(
        nbody=len(names),
        body=lambda i: SimpleNamespace(name=names[i]),
        geom_bodyid=range(len(names)),
        joint=lambda name: SimpleNamespace(id=0),
        jnt_bodyid=[4],
        body_parentid=(0, 0, 1, 0, 0, 4, 0, 0),
    )
    env = SimpleNamespace(model=model, table=7, bodies={"first": 3})
    kitchen = SimpleNamespace(drawer=SimpleNamespace(name="drawer"))
    env._backend = SimpleNamespace(_native=SimpleNamespace(unwrapped=SimpleNamespace(env=kitchen)))
    return _geometry(env)


def world(step, *contacts):
    return dict(step=step, world=dict(contacts=[[a, b, distance, [0, 0, 0]] for a, b, distance in contacts]))


def test_own_links_and_handle_and_jar_are_distinct_from_other_bodies():
    start = world(0, (2, 1, -0.1), (3, 7, -0.1))
    events = [
        start,
        world(1, (2, 4, 0), (5, 1, 0), (2, 3, 0)),
        world(2, (6, 2, -0.0005), (2, 6, -0.0021), (1, 7, -0.001)),
        world(3, (2, 6, 0.0001)),
    ]
    result = _track(events, 3, digest(start["world"]), geometry())
    assert result["states"] == 4
    assert result["ticks"] == dict(drawer=1, jar=1, scene=2, board=1)
    assert result["details"] == [
        dict(
            category="board",
            link="robot0_link",
            body="service_board",
            first=2,
            last=2,
            ticks=1,
            points=1,
            max_overlap_mm=1.0,
        ),
        dict(
            category="scene",
            link="gripper0",
            body="cabinet",
            first=2,
            last=3,
            ticks=2,
            points=3,
            max_overlap_mm=2.1,
        ),
    ]


@pytest.mark.parametrize("a,b,d", [(-1, 1, 0), (2, 8, 0), (6, 2, float("inf")), (1, 6, float("nan"))])
def test_invalid_contact_data_is_never_silently_ignored(a, b, d):
    start = world(0)
    with pytest.raises(ValueError, match="contact"):
        _track([start, world(1, (a, b, d))], 1, digest(start["world"]), geometry())


def test_incomplete_clocks_and_wrong_resets_are_rejected():
    start = world(0)
    key = digest(start["world"])
    with pytest.raises(ValueError, match="reset"):
        _track([start, world(1)], 1, "incorrect", geometry())
    with pytest.raises(ValueError, match="tick"):
        _track([start, world(2)], 1, key, geometry())
    with pytest.raises(ValueError, match="Incomplete"):
        _track([start], 1, key, geometry())
    with pytest.raises(ValueError, match="recorded trajectory"):
        _track([start], 0, key, geometry())


def _review_fixture(tmp_path):
    from pathlib import Path

    from alpha_gym.data_engine.util import file_hash, write
    from tools.rua import check_contacts

    audit = tmp_path / "horizon.json"
    trial = dict(slot="000000017", reset="test", paired=True, steps=4, teacher_training_steps=7)
    group = dict(profile="robot_rgbd", task=check_contacts.REFERENCE, extended=dict(trials=[trial]))
    doc = dict(wheel="version", groups={"key": group})
    write(audit, doc)
    case = dict(
        profile="robot_rgbd",
        slot="000000017",
        reset="test",
        paired=True,
        public=dict(states=5, ticks=dict(jar=1, drawer=2), details=[]),
        expert=dict(states=8, ticks=dict(jar=2, drawer=1, board=2), details=[dict(category="board")]),
    )
    report = dict(
        schema="alpha_gym.rua.kitchen_contacts/v1",
        wheel="version",
        source=file_hash(audit),
        checker=file_hash(Path(check_contacts.__file__)),
        records=[case],
    )
    return audit, doc, report


def test_kitchen_filter_rejects_extra_contacts_in_either_role_without_changing_baseline(tmp_path):
    from alpha_gym.data_engine.util import write
    from tools.rua import check_contacts, select_long

    audit, doc, report = _review_fixture(tmp_path)
    path = tmp_path / "contacts.json"
    record = report["records"][0]
    record["public"].update(ticks=dict(scene=1, jar=2), details=[dict(category="scene")])
    write(path, dict(**report, sha256=digest(report)))
    decision = dict(admitted=True, excluded_by=[])
    other = dict(admitted=True, excluded_by=[])
    choices = {("robot_rgbd", check_contacts.REFERENCE, 17): decision, ("robot_rgbd", "unrelated", 17): other}
    select_long._contact_filter(doc, audit, path, choices)
    assert decision == dict(admitted=False, excluded_by=["public_scene_contact", "expert_board_contact"])
    assert other == dict(admitted=True, excluded_by=[])


@pytest.mark.parametrize(
    "invalid", ["wheel", "source", "checker", "duplicate", "missing", "reset", "clock", "ticks", "details"]
)
def test_contact_filter_checks_provenance_and_coverage(tmp_path, invalid):
    from alpha_gym.data_engine.util import write
    from tools.rua import check_contacts, select_long

    audit, doc, report = _review_fixture(tmp_path)
    path = tmp_path / "contacts.json"
    row = report["records"][0]
    if invalid in ("wheel", "source", "checker"):
        report[invalid] = "modified"
    elif invalid == "duplicate":
        report["records"].append(row)
    elif invalid == "missing":
        report["records"].clear()
    elif invalid == "reset":
        row["reset"] = "other"
    elif invalid == "clock":
        row["public"]["states"] -= 1
    elif invalid == "ticks":
        row["expert"]["ticks"]["board"] = True
    elif invalid == "details":
        row["expert"]["details"] = []
    write(path, dict(**report, sha256=digest(report)))
    choices = {("robot_rgbd", check_contacts.REFERENCE, 17): dict(admitted=True, excluded_by=[])}
    with pytest.raises(ValueError):
        select_long._contact_filter(doc, audit, path, choices)
