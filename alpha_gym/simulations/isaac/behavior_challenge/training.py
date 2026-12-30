"""Minimal simulator-side training telemetry. Keep dataset dependencies on the client."""

from __future__ import annotations

import numpy as np

SCHEMA = "alpha_gym.tamp.radio/v2"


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
        radio=_array(radio.get_position_orientation()[0]),
        button=_array(toggle.marker.get_position_orientation()[0]),
        base=_array(accessor.robot.get_position_orientation()[0]),
        on=bool(toggle.get_value()),
    )
    if before[0] == 0:
        # Only a reset needs the expensive full scene identity. Never send a
        # multi-megabyte USD state with every camera frame.
        import hashlib

        values = _array(episode.og.sim.dump_state(serialized=True)).reshape(-1)
        if not values.size:
            raise ValueError("Empty reset state")
        result["serialized"] = np.frombuffer(hashlib.sha256(values.tobytes()).digest(), np.uint8).copy()
    else:
        result["fingers"] = {
            arm: np.stack([_array(link.get_position_orientation()[0]) for link in links])
            for arm, links in accessor.robot.finger_links.items()
        }
    if before != episode.clock():
        raise ValueError("Inconsistent simulator snapshot")
    return result
