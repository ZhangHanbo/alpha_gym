"""A missing bowl cannot be recovered by waypoint, identity, or elapsed time alone."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_service as service
from alpha_gym.data_engine.harness.adapters import service_rgb
from alpha_gym.data_engine.harness.adapters.service_order import ORDER
from alpha_gym.data_engine.rua.context import V7, annotate, matches_annotation
from alpha_gym.data_engine.rua.schema import _receipt, _service_recovery

QUERY = "second bowl between yellow and violet"
ORIGINAL = dict(object="second bowl from yellow", target="violet")
LOSS = dict(status="uncertain", reason="placement_unverified", stage="transport", recoverable=False)
RETRY = dict(object=QUERY, target="violet", rim_radius_m=0.047)
SEEN = dict(
    status="success", frame="world", method="bowl_on_path", position=[0.1, 0.015, 0.95], observation_ref=4
)


def _slip(monkeypatch, profile="robot_rgbd"):
    scene = service.ServiceMap()
    scene.stations = dict(yellow=np.array([0, 0, 0.9]), violet=np.array([0.2, 0, 0.9]))
    scene.last = dict(
        first=np.array([-0.2, 0, 0.95]), second=np.array([0, 0, 0.95]), third=np.array([0.4, 0, 0.95])
    )
    bowls = [scene.last[k].copy() for k in ("third", "first", "second")]
    paths = []
    camera = {"rgb": object()}
    if profile == "robot_rgbd":
        monkeypatch.setattr(service, "_measure", lambda view, initial: (bowls, {}))
    else:
        monkeypatch.setattr(service_rgb, "measure", lambda rgb, initial: (bowls, {}))
        monkeypatch.setattr(service, "_measure", lambda *_: pytest.fail("used depth"))

    def call(tool, *, query):
        assert tool == "locate"
        return scene.locate(camera, query, profile, step=ctx.tick)

    def run(quat, stages):
        paths.append({name: position for name, position, *_ in stages})
        ctx.tick += 2
        if len(paths) == 1:
            bowls[2] = np.array(SEEN["position"])
            return dict(status="failed", reason="grasp_unconfirmed", stage="transport")
        if len(paths) == 3:
            bowls[2] = np.array([0.2, 0, 0.95])
        return dict(stage="verify", status="uncertain")

    ctx = SimpleNamespace(call=call, tick=0)
    robot = SimpleNamespace(ctx=ctx, _run=run)
    assert scene.transfer(robot, ORIGINAL["object"], "violet", retry=False) == LOSS
    assert list(paths[1]) == ["reopen", "retreat", "clear_view"]
    return scene, robot, bowls, paths


@pytest.mark.parametrize("profile", ["robot_rgbd", "benchmark_rgb"])
def test_retry_uses_unique_observed_rim_once(monkeypatch, profile):
    scene, robot, bowls, paths = _slip(monkeypatch, profile)
    assert robot.ctx.call("locate", query=QUERY) == SEEN
    assert scene.transfer(robot, QUERY, "violet", retry=True)["status"] == "success"
    np.testing.assert_allclose(paths[2]["descend"], np.add(SEEN["position"], [0, 0.047, -0.034]))
    np.testing.assert_allclose(scene.last["second"], bowls[2])
    assert scene.transfer(robot, QUERY, "violet", retry=True)["status"] == "refused"
    assert len(paths) == 3


@pytest.mark.parametrize(
    "issue", ["hidden", "added", "off_path", "moved", "overlap", "bad_height", "nonfinite"]
)
def test_evidence_must_account_for_all_three_bowls(monkeypatch, issue):
    scene, robot, bowls, paths = _slip(monkeypatch)
    if issue == "hidden":
        bowls.pop(0)
    elif issue == "added":
        bowls.append(np.array([0.12, 0.02, 0.95]))
    elif issue == "off_path":
        bowls[2][1] = 0.05
    elif issue == "moved":
        bowls[0][0] -= 0.05
    elif issue == "overlap":
        scene.last["third"] = bowls[0] = np.array([0.17, 0.06, 0.95])
    elif issue == "bad_height":
        bowls[2][2] += 0.03
    else:
        bowls[2][0] = np.nan
    assert robot.ctx.call("locate", query=QUERY)["status"] == "uncertain"
    assert scene.transfer(robot, QUERY, "violet", retry=True)["status"] == "refused"
    assert len(paths) == 2


@pytest.mark.parametrize("issue", ["no_fix", "no_retry", "wrong_target", "new_frame", "late", "other_query"])
def test_the_pending_location_cannot_be_retargeted_or_reused(monkeypatch, issue):
    scene, robot, _, paths = _slip(monkeypatch)
    if issue == "late":
        robot.ctx.tick += 1
        assert robot.ctx.call("locate", query=QUERY)["status"] == "uncertain"
    elif issue != "no_fix":
        assert robot.ctx.call("locate", query=QUERY) == SEEN
    if issue == "new_frame":
        robot.ctx.tick += 1
    if issue == "other_query":
        robot.ctx.call("locate", query="unknown")
    target = "plate" if issue == "wrong_target" else "violet"
    assert scene.transfer(robot, QUERY, target, retry=issue != "no_retry")["status"] == "refused"
    assert scene.transfer(robot, QUERY, "violet", retry=True)["status"] == "refused"
    assert len(paths) == 2


def _act(tool, args):
    return dict(tool=tool, arguments=args)


def test_service_label_distinguishes_same_frame_from_new_motion():
    check = _act("reobserve", {})
    old = annotate(ORDER, [check], None, version=V7)
    assert "fresh" in old["rationale"] and matches_annotation(old, ORDER, [check], None)
    new = annotate(ORDER, [check], None)
    assert new["source"] != V7 and "current observation" in new["rationale"]
    assert not matches_annotation(dict(new, rationale=old["rationale"]), ORDER, [check], None)
    prior = dict(action=_act("carry", ORIGINAL), receipt=LOSS)
    locate = _act("locate", dict(query=QUERY))
    find = annotate(ORDER, [locate], prior)
    assert find["evidence"]["stage"] == "transport"
    assert "position" not in find["evidence"]
    use = annotate(ORDER, [_act("carry", RETRY)], dict(action=locate, receipt=SEEN))
    assert use["evidence"]["position"] == SEEN["position"]
    assert use["evidence"]["observation_ref"] == SEEN["observation_ref"]
    assert "wider rim" in use["rationale"]


def test_path_receipt_must_follow_a_matching_transfer_and_precede_the_matching_grasp():
    _receipt("libero_classic", SEEN, 4)
    for invalid in (
        dict(frame="robot_base"),
        dict(position=[1, 2]),
        dict(position=[1, 2, np.nan]),
        dict(position=[1, 2, True]),
        dict(observation_ref=3),
        dict(extra=True),
    ):
        with pytest.raises(ValueError):
            _receipt("libero_classic", dict(SEEN, **invalid), 4)
    with pytest.raises(ValueError):
        _receipt("libero_pro", SEEN, 4)
    calls = [
        (_act("carry", ORIGINAL), LOSS),
        (_act("locate", dict(query=QUERY)), SEEN),
        (_act("carry", RETRY), dict(status="success")),
    ]
    data = dict(
        robot="libero_classic", instruction=ORDER, profile="robot_rgbd", calls={}, receipts={}, turns=[]
    )
    for i, (action, result) in enumerate(calls):
        data["turns"].append(dict(ids=[i]))
        data["calls"][i] = dict(
            deepcopy(action), decision_id=i, start_step=4 if i else 0, caller="agent", parent_call_id=None
        )
        data["receipts"][i] = dict(end_step=4 if i < 2 else 14, result=deepcopy(result))
    for i in (1, 2):
        _service_recovery(data, i, data["calls"][i], data["receipts"][i])
    data["calls"][0]["arguments"]["object"] = "first bowl from yellow"
    data["calls"][2]["arguments"]["target"] = "plate"
    for i in (1, 2):
        with pytest.raises(ValueError):
            _service_recovery(data, i, data["calls"][i], data["receipts"][i])


def test_ablation_of_actual_recovery_evidence_stops_the_script():
    from tools.rua.check_public_policy import _routing

    def call(tool, args, result, end):
        return dict(tool=tool, arguments=args, parent_call_id=None, outcome=dict(result=result, end_step=end))

    success = dict(status="success")
    roots = [call("locate", dict(query=service.LAYOUT), success, 0)]
    for bowl, source, target in service.route():
        args = dict(object=f"{bowl} bowl from {source}", target=target)
        if args == ORIGINAL:
            roots.append(call("carry", args, LOSS, 4))
            roots.append(call("locate", dict(query=QUERY), SEEN, 4))
            roots.append(call("carry", RETRY, success, 5))
            break
        roots.append(call("carry", args, success, 1))
    original = deepcopy(roots)
    ep = SimpleNamespace(tool_calls=lambda **kwargs: iter(roots))
    stats = _routing(ep, "served")
    assert stats["path_lookups"] == stats["without_transport_stage_stops"] == 1
    assert stats["path_fixes"] == stats["path_without_method_stops"] == 1
    assert stats["path_without_position_stops"] == stats["path_with_stale_fix_stops"] == 1
    assert stats["carry_tested"] == stats["carry_transport_loss_then_locate"] == 9
    assert stats["carry_recoverable_then_carry"] == 9
    assert roots == original
    roots[-3:] = [
        call("carry", ORIGINAL, dict(status="uncertain", reason="placement_unverified", recoverable=True), 4),
        call("carry", dict(ORIGINAL, rim_radius_m=0.047), success, 5),
    ]
    measured = _routing(ep, "served")
    assert measured["visible_source_retries"] == measured["retry_without_confirmation_stops"] == 1
    assert not any(k.startswith("path_") for k in measured)
