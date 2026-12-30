from alpha_gym.data_engine.evaluation.metrics import _classify
from alpha_gym.data_engine.evaluation.readiness import _summarize, readiness
from alpha_gym.data_engine.util import write

NAME = "libero_classic/libero_goal/0"


def _trial(layout, **kwargs):
    record = dict(
        task=NAME,
        case=layout,
        environment="libero_classic",
        parent="libero/goal/0",
        layout=layout,
        reset=layout,
        profile="robot_rgbd",
        producer="agent",
        phase="collection",
        role="production",
        success=True,
        status="success",
        verified=True,
        qualified=True,
        public_only=True,
        program="open",
        toolset="skills",
        steps=2,
        error_type=None,
        uncertain_step=None,
        frozen=True,
        cross_edition_checked=True,
        started_ns=1,
        evidence=["receipt"],
        receipt="receipt",
        lock="freeze",
    )
    return dict(record, **kwargs)


def _report(records):
    _classify(records)
    return _summarize(records, {NAME: {"training"}})


def test_missing_data_never_omits_pilots():
    report = readiness([])
    assert report["ready"] == 0 and report["total"] == 10
    assert all("teacher_solve" in item["missing"] for item in report["tasks"])


def test_distinct_confirmed_failure_for_matching_controller_only():
    win = _trial("one")
    loss = _trial("two", success=False, status="failed")
    report = _report([win, dict(win, started_ns=2), loss])
    assert report["ready"] == 1 and report["tasks"][3]["capabilities"][0]["wins"] == 1
    assert not _summarize([win, loss], {})["ready"]
    assert not _summarize([win, loss], {NAME: {"one"}})["ready"]
    changes: list[dict] = [
        dict(status="uncertain"),
        dict(uncertain_step=2),
        dict(error_type="TimeoutError"),
        dict(steps=0),
        dict(verified=False),
        dict(program="other"),
        dict(profile="benchmark_rgb"),
        dict(toolset="atomic"),
        dict(lock="obsolete"),
        dict(layout="one"),
        dict(cross_edition_checked=False),
    ]
    for change in changes:
        assert not _report([win, dict(loss, **change)])["ready"]
    held = dict(loss, role="validation", phase="validation", frozen=False, lock=None)
    assert _report([win, held])["ready"] == 1
    assert not _report([win, dict(held, receipt="wrong")])["ready"]


def test_nonproduction_phases_cannot_release(tmp_path):
    paths = []
    for phase in ("diagnostic", "stress", "branch", "transfer"):
        folder = tmp_path / phase
        write(
            folder / "metadata.json",
            dict(schema="alpha_gym.trace/v2", producer="agent", row=dict(role="pilot"), phase=phase),
        )
        paths.append(folder)
    assert readiness(paths)["ready"] == 0
    loss = _trial("two", success=False, status="native_failure")
    changes: list[dict] = [
        dict(role="pilot"),
        dict(frozen=False),
        dict(public_only=False),
        dict(qualified=False),
    ]
    for change in changes:
        assert not _report([_trial("one", **change), loss])["ready"]
