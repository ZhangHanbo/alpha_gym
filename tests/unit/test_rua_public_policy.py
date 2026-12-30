"""Keep post-action evidence, future steps and training targets out of worker replies."""

from copy import deepcopy

import numpy as np
import pytest

from tools.rua.check_public_policy import _next_request, _observation, _Observer, _routing


class TinyEpisode:
    robot = "libero_classic"

    def __init__(self):
        self.request = dict(tool="carry", arguments={"object": "dish"})
        self.root = dict(**self.request, call_id="r", parent_call_id=None, start_step=0, caller="agent")
        self.leaf = dict(
            tool="move_to_pose",
            arguments={"position": [1, 2, 3]},
            call_id="s",
            parent_call_id="r",
            caller="controller",
            start_step=0,
        )
        self.outcome = dict(end_step=1, result=dict(status="uncertain", reason="episode_boundary"))
        self.control = dict(phase="lift", channels=[dict(controller="pose_path", target={"z": 0.25})])
        self.moves = np.array([[0.1, -0.2]], np.float32)

    def __len__(self):
        return 1

    def decisions(self, *, history_limit):
        yield dict(
            decision_id=0,
            input={"observation": self.observation(0)},
            target={"calls": [self.request], "plan": ["never return"]},
        )

    def tool_calls(self, *, include_results):
        for call in (self.root, self.leaf):
            yield dict(**call, decision_id=0, outcome=self.outcome)

    def controller_segments(self):
        yield dict(**self.control, call_id="s", start_step=0, end_step=1, stop="episode_boundary")

    def action_windows(self):
        yield dict(target=self.moves)

    def observation(self, tick):
        return dict(step=tick, instruction="put away a dish", cameras={}, proprioception=[tick])

    def events(self):
        return deepcopy(
            [
                ("decision", [self.request]),
                ("begin", self.root),
                ("begin", self.leaf),
                ("step", "s", [0.1, -0.2], self.control),
                ("end", dict(call_id="s", **self.outcome)),
                ("end", dict(call_id="r", **self.outcome)),
                ("decision_end",),
            ]
        )


def test_kitchen_aperture_uses_native_precision_without_rounding_off_new_values():
    ep = TinyEpisode()
    ep.robot = "robocasa365"
    fingers = np.array([0.039264, -0.03926], dtype=np.float32)
    values = fingers.tolist()
    ep.observation = lambda t: {"proprioception": {"gripper_qpos": values}}
    restored = _observation(ep, 21)["proprioception"]["gripper_qpos"]
    assert restored.dtype == np.float32
    assert np.abs(restored).sum() == np.abs(fingers).sum()
    values[0] += 1e-12
    with pytest.raises(ValueError, match="precision"):
        _observation(ep, 21)


def test_worker_only_receives_next_observation_and_after_action_boundary():
    ep = TinyEpisode()
    host = _Observer(ep)
    replies = [host.check(event) for event in ep.events()]
    assert replies == [None] * 3 + [dict(obs=ep.observation(1), end=True)] + [None] * 3
    assert host.finish() == dict(steps=1, decisions=1, calls=2, segments=1)


def test_inference_is_timing_only_and_immediately_precedes_the_matching_return():
    ep = TinyEpisode()
    ep.root["tool"] = ep.request["tool"] = "locate"
    events = ep.events()
    host = _Observer(ep, timed_tools={"locate"})
    for event in events[:5]:
        host.check(event)
    assert host.check(("inference", 0.01)) is None
    with pytest.raises(ValueError, match="immediately"):
        host.check(("inference", 0.01))
    for event in events[5:]:
        assert host.check(event) is None
    assert host.finish() == dict(steps=1, decisions=1, calls=2, segments=1)


@pytest.mark.parametrize("event", [("inference", -0.2), ("inference", float("nan")), ("inference", 0.0, 1)])
def test_invalid_timing_is_rejected(event):
    ep = TinyEpisode()
    host = _Observer(ep, timed_tools={"carry"})
    for e in ep.events()[:2]:
        host.check(e)
    with pytest.raises(ValueError, match="Invalid inference"):
        host.check(event)
    host.check(ep.events()[2])
    with pytest.raises(ValueError, match="Invalid inference"):
        host.check(("inference", 0.01))
    for e in ep.events()[3:5]:
        host.check(e)
    with pytest.raises(ValueError, match="Missing inference"):
        host.check(ep.events()[5])


@pytest.mark.parametrize(
    ("index", "field", "value", "message"),
    [
        (0, "tool", "probe", "turn 0"),
        (2, "parent_call_id", None, "mismatch at s"),
        (2, "arguments", {"position": [3, 1, 2]}, "mismatch at s"),
        (3, "phase", "grasp", "controller at 0"),
        (4, "result", {"status": "success"}, "s return"),
        (5, "end_step", 0, "Mismatched call return"),
    ],
)
def test_reject_divergence(index, field, value, message):
    ep = TinyEpisode()
    events = ep.events()
    target = events[index][-1]
    (target[0] if index == 0 else target)[field] = value
    host = _Observer(ep)
    with pytest.raises(ValueError, match=message):
        for event in events:
            host.check(event)
        host.finish()


@pytest.mark.parametrize(
    ("owner", "move", "message"),
    [
        ("r", [0.1, -0.2], "command owner"),
        ("s", [0.1, -0.201], "native action"),
        ("s", [0.1], "native action"),
    ],
)
def test_do_not_advance_on_disagreement(owner, move, message):
    ep = TinyEpisode()
    host = _Observer(ep)
    for event in ep.events()[:3]:
        host.check(event)
    with pytest.raises(ValueError, match=message):
        host.check(("step", owner, move, ep.control))
    assert host.tick == 0


def test_reject_lost_terminal_or_surplus_actions():
    ep = TinyEpisode()
    ep.moves = np.repeat(ep.moves, 2, axis=0)
    host = _Observer(ep)
    for event in ep.events()[:-1]:
        host.check(event)
    with pytest.raises(ValueError, match="Incomplete"):
        host.finish()
    host.check(("decision_end",))
    with pytest.raises(ValueError, match="Unconsumed"):
        host.finish()


def test_routing_intervention_never_sees_later_evidence():
    def decide(ctx):
        ctx.call("locate", query="layout")
        if ctx.call("carry", object="dish").get("recoverable"):
            ctx.call("reobserve")

    initial = dict(tool="locate", arguments={"query": "layout"}, outcome={"result": {"status": "success"}})
    transfer = dict(tool="carry", arguments={"object": "dish"})
    roots = [initial, transfer]
    assert _next_request(decide, roots, 1, {"status": "uncertain"}) is None
    assert _next_request(decide, roots, 1, {"status": "uncertain", "recoverable": True}) == dict(
        tool="reobserve", arguments={}
    )
    initial["arguments"]["query"] = "future"
    with pytest.raises(ValueError, match="routing prefix"):
        _next_request(decide, roots, 1, {"status": "success"})


def test_active_scan_probes_the_pose_argument_without_altering_logged_requests():
    from types import SimpleNamespace

    from alpha_gym.data_engine.harness.adapters.kitchen_packing import LAYOUT

    hint = dict(status="uncertain", reason="ambiguous_station_purple", viewpoint=[0.31, 0.17, 0.54])
    roots = [
        dict(tool="locate", arguments=dict(query=LAYOUT), outcome=dict(result=hint), parent_call_id=None),
        dict(
            tool="move_to_pose",
            arguments=dict(position=hint["viewpoint"], yaw=0.0, pitch=0.0, closed=True, steps=76),
            parent_call_id=None,
        ),
    ]
    recorded = deepcopy(roots)
    ep = SimpleNamespace(tool_calls=lambda **kwargs: iter(roots))
    assert _routing(ep, "stocked") == dict(
        scan_hints=1, scan_without_hint_stops=1, scan_follows_shifted_hint=1
    )
    assert roots == recorded
