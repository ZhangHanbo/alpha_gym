"""Lossless repeated-action runs and measured end-effector labels, for offline use only."""

from __future__ import annotations

import numpy as np

from alpha_gym.envs import make_env
from alpha_gym.simulations.state import fingerprint

from .recovery import RecoveryError, _evidence, _rng_scope


def _poses(ep):
    env = ep.env
    if env.env_id in ("libero_classic", "libero_pro"):
        prop = ep._observation["proprioception"]
        quat = prop["robot0_eef_quat"]
        return {
            "arm": {
                "frame": "world",
                "ee_pose_wxyz": np.r_[prop["robot0_eef_pos"], quat[3], quat[:3]].tolist(),
                "gripper_width_m": float(np.abs(prop["robot0_gripper_qpos"]).sum()),
            }
        }
    arms = {"dual_franka": ("left", "right"), "robocasa365": ("right",)}
    result = {}
    for arm in arms.get(env.env_id, ()):
        state = env.robot_state(arm)
        result[arm] = {
            "frame": state["frame"],
            "ee_pose_wxyz": np.asarray(state["ee_pose_wxyz"]).tolist(),
            "gripper_width_m": float(state["gripper_width_m"]),
        }
    return result


def derive_trajectory(
    case,
    actions,
    *,
    factory=make_env,
    state_reader=None,
    recipe=None,
    expected_reset=None,
):
    """Derive run-length segments only when replay matches all control ticks.

    End poses are measured outcomes at each exclusive stop index. They are not
    tool selections, IK targets for replay, or inputs for the source agent.
    """
    from . import EpisodeRuntime

    if case.protocol_id or case.env_id in ("behavior_1k", "autolife") or "endpoint" in case._runtime:
        raise ValueError("Derivation needs a local, non-protocol case")
    kwargs = dict(factory=factory, state_reader=state_reader, recipe=recipe)
    segments: list[dict] = []
    responses: list[str] = []
    with _rng_scope(), EpisodeRuntime.open(case, **kwargs) as original:
        original.reset()
        reset = original.reset_digest
        if expected_reset is not None and expected_reset != reset:
            raise RecoveryError("Source reset mismatch")
        for i, action in enumerate(actions):
            requested = original.env.action_spec.prepare(action)
            if not segments or original._actions[-1].tobytes() != requested.tobytes():
                segments.append({"start": i, "action": requested.tolist()})
            _, reward, terminated, truncated, _ = original.step(requested)
            segments[-1].update(stop=i + 1, ee_targets=_poses(original))
            responses.append(fingerprint([_evidence(original), reward, terminated, truncated]))
        if not segments:
            raise ValueError("Provide at least one native action")
        source = fingerprint(original._actions)
        contract = original.env.action_spec.contract
    with _rng_scope(), EpisodeRuntime.open(case, **kwargs) as replay:
        replay.reset()
        if replay.reset_digest != reset or contract != replay.env.action_spec.contract:
            raise RecoveryError("Replay reset or contract mismatch")
        for segment in segments:
            for index in range(segment["start"], segment["stop"]):
                _, reward, terminated, truncated, _ = replay.step(segment["action"])
                if fingerprint([_evidence(replay), reward, terminated, truncated]) != responses[index]:
                    raise RecoveryError(f"Replay diverged at control tick {index + 1}")
            if fingerprint(_poses(replay)) != fingerprint(segment["ee_targets"]):
                raise RecoveryError("End-effector measurements diverged")
        if fingerprint(replay._actions) != source:
            raise RecoveryError("Derived commands changed the native action prefix")
    return {
        "schema": "alpha_gym.derived_trajectory/v1",
        "source": "native_action_replay",
        "case_digest": fingerprint(case.record()),
        "reset_digest": reset,
        "source_digest": source,
        "response_digest": fingerprint(responses),
        "contract": contract,
        "verified": True,
        "steps": len(responses),
        "segments": segments,
    }
