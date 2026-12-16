"""Shared projections of native observations and controller receipts."""

import math

SCHEMA = "alpha_gym.interactive_take.v1"


def json_value(value):
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def task_state(info):
    """Include only native task measurements already available from this tick."""
    return {
        key: info[key] for key in ("object_poses", "program", "placement", "goal_predicates") if key in info
    }


def applied_action(info, contract, frame):
    import numpy as np

    supervisor = info.get("supervisor", {})
    applied = supervisor.get("executed_action", info.get("executed_action"))
    if applied is None:
        return None
    values = np.asarray(applied)
    result = {
        "contract": supervisor.get("action_contract", info.get("executed_action_contract", contract)),
        "values": values,
        "dtype": str(values.dtype),
        "shape": values.shape,
        "frame": frame,
    }
    if "motor_command" in supervisor:
        result["motorCommand"] = supervisor["motor_command"]
        result["motorContract"] = supervisor.get("motor_contract")
    return json_value(result)
