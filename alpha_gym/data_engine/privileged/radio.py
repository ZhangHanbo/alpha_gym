"""Training-only BEHAVIOR telemetry. No OmniGibson imports on the client."""

from __future__ import annotations

import numpy as np

from ..util import digest

SCHEMA = "alpha_gym.tamp.radio/v1"


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
        raise ValueError("Invalid training state")
    return value.copy()


def snapshot(episode):
    """Called on the simulator thread after Reset/Step. Never advances the clock."""
    if episode.case.split != "train" or episode.case.task != "turning_on_radio":
        raise ValueError("Radio telemetry is restricted to the training pilot")
    before = episode.clock()
    accessor = episode.evaluator.instance_eval_states[0].env_accessor
    radio = accessor.object_scope["radio_receiver.n.01_1"]
    (toggle,) = [v for k, v in radio.states.items() if k.__name__ == "ToggledOn"]
    result = dict(
        schema=SCHEMA,
        case=episode.case.identity(),
        step=before[0],
        serialized=_array(episode.og.sim.dump_state(serialized=True)).reshape(-1),
        radio=_array(radio.get_position_orientation()[0]),
        button=_array(toggle.marker.get_position_orientation()[0]),
        base=_array(accessor.robot.get_position_orientation()[0]),
        on=bool(toggle.get_value()),
    )
    if before != episode.clock() or not result["serialized"].size:
        raise ValueError("Inconsistent simulator snapshot")
    return result


def validate(case, info):
    data = info.get("training_snapshot", {})
    identity = dict(task=case.task_id, split=case.split, instance=case.instance)
    if (
        case.split != "train"
        or case.task_id != "turning_on_radio"
        or data.get("schema") != SCHEMA
        or data.get("case") != identity
        or data.get("step") != info["control_step"]
    ):
        raise ValueError("Missing or stale training snapshot")
    if (
        any(_array(data[k]).shape != (3,) for k in ("radio", "button", "base"))
        or not _array(data["serialized"]).size
    ):
        raise ValueError("Incomplete BEHAVIOR state")
    return data


def audit_radio(case, world):
    return dict(
        fingerprint=digest({k: np.round(world[k], 4) for k in ("radio", "button", "base")}),
        safe=case.split == "train" and not world["on"],
        scope="train_radio_qualification",
    )


def routes(world):
    """Geometric approach hypotheses. IK and toggle dynamics require an actual trial."""
    button = np.asarray(world["button"])
    offset = button - np.asarray(world["radio"])
    length = np.linalg.norm(offset)
    if length < 0.005 or world["on"]:
        return []
    normal = offset / length
    return [
        dict(
            moves=[
                dict(
                    operator="press",
                    object="radio_switch",
                    arm=arm,
                    source=(button + 0.075 * normal).tolist(),
                    target=(button - 0.014 * normal).tolist(),
                )
            ],
            scope="geometry_only",
            pending=["base", "ik", "collisions", "native_goal"],
        )
        for arm in ("left", "right")
    ]
