"""A controller interval is a partition of confirmed commands, never an agent turn."""

from __future__ import annotations

from ..util import append, encode

STREAM = "controller_segments.jsonl"
SCHEMA = "alpha_gym.controller_segment/v1"
CONTROLLERS = ("joint_path", "pose_path", "gripper", "base_path")


def _description(call, control):
    if control is not None:
        return control
    # Mobile servos directly consume their call arguments. No learned control
    # block or raw native input is reinterpreted as a Cartesian plan.
    name, args = call["tool"], call["arguments"]
    channels = []
    if name == "move_to_pose" and "position" in args:
        target = {k: v for k, v in args.items() if k != "closed"}
        channels.append(dict(controller="pose_path", effector=args.get("arm", "arm"), target=target))
        if "closed" in args:
            channels.append(dict(controller="gripper", effector="hand", target={"closed": args["closed"]}))
    elif name == "move_base":
        channels.append(dict(controller="base_path", effector="base", target=args))
    return dict(phase=name, channels=channels)


def _check_control(control):
    if (
        set(control) != {"phase", "channels"}
        or not isinstance(control["phase"], str)
        or not control["phase"]
        or not isinstance(control["channels"], list)
    ):
        raise ValueError("Invalid controller description")
    effectors = set()
    for channel in control["channels"]:
        if (
            set(channel) != {"controller", "effector", "target"}
            or channel["controller"] not in CONTROLLERS
            or not isinstance(channel["effector"], str)
            or not channel["effector"]
            or channel["effector"] in effectors
            or not isinstance(channel["target"], dict)
            or not channel["target"]
        ):
            raise ValueError("Invalid or conflicting controller channel")
        effectors.add(channel["effector"])
    encode(control)  # reject nonfinite targets before dispatch


def _owner(call):
    keys = ("decision_id", "call_id", "parent_call_id", "caller", "tool")
    return {key: call[key] for key in keys}


def _stop(receipt):
    if receipt is None:
        return "phase_complete"
    result = receipt["result"]
    return result.get("reason") or result["status"]


class SegmentJournal:
    """Write intent before dispatch. Close intervals only on the confirmed clock."""

    def __init__(self, public, private):
        self.events = private / "controller_intents.jsonl"
        self.stream = public / STREAM
        self.events.touch()
        self.stream.touch()
        self.current: dict | None = None
        self.count = 0
        self.calls: dict = {}

    def start(self, ref, tick, control):
        call = self.calls[ref]
        description = _description(call, control)
        _check_control(description)
        if self.current and (
            self.current["call_id"] != ref or any(self.current[k] != v for k, v in description.items())
        ):
            self.close(tick)
        if self.current is None:
            self.current = dict(
                schema=SCHEMA,
                segment_id=self.count,
                start_step=tick,
                derived=True,
                **_owner(call),
                **description,
            )
            append(self.events, self.current)
        return self.count

    def close(self, tick, receipt=None):
        if self.current is not None and (receipt is None or receipt["call_id"] == self.current["call_id"]):
            if tick <= self.current["start_step"]:
                raise ValueError("Unconfirmed controller interval")
            append(self.stream, dict(self.current, end_step=tick, stop=_stop(receipt)))
            self.count += 1
            self.current = None


def validate_segments(segments, intents, calls, ends, actions, *, steps=None):
    """Raw actions include owner IDs. A packed tensor retains the same interval partition."""
    if actions is not None:
        steps = len(actions)
    elif type(steps) is not int or steps < 0:
        raise ValueError("Missing confirmed command count")
    tick = 0
    if intents is None:  # A public export contains no host-side write-ahead journal.
        intents = [{k: v for k, v in row.items() if k not in ("stop", "end_step")} for row in segments]
    if len(segments) != len(intents):
        raise ValueError("Incomplete controller intents")
    for i, (row, intent) in enumerate(zip(segments, intents)):
        call = calls[row["call_id"]]
        end = row["end_step"]
        receipt = ends[row["call_id"]]
        description = dict(phase=row["phase"], channels=row["channels"])
        _check_control(description)
        if (
            row != dict(intent, end_step=end, stop=_stop(receipt if end == receipt["end_step"] else None))
            or intent
            != dict(schema=SCHEMA, segment_id=i, start_step=tick, derived=True, **_owner(call), **description)
            or type(end) is not int
            or not (call["start_step"] <= tick < end <= receipt["end_step"] <= steps)
            or (
                actions is not None
                and any(
                    a["call_id"] != call["call_id"] or a.get("segment_id") != i for a in actions[tick:end]
                )
            )
        ):
            raise ValueError("Invalid controller ownership or interval")
        tick = end
    if tick != steps:
        raise ValueError("Controller segments must cover all confirmed steps")
