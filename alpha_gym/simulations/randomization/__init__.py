"""Stable, axis-addressed training variation. No process-global RNG mutations."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from alpha_gym.simulations.state import fingerprint

AXES = ("layout", "appearance", "physics", "sensor", "control", "semantic")


@dataclass(frozen=True)
class SceneRecipe:
    """All magnitudes default to zero. Jitter is sampled once per scene or sensor tick."""

    seed: int
    layout: bool = False
    brightness: float = 0.0
    friction: float = 0.0
    rgb_noise: float = 0.0
    control_gain: float = 0.0
    instructions: tuple[str, ...] = ()
    overrides: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        for value, limit in (
            (self.brightness, 1),
            (self.friction, 0.9),
            (self.rgb_noise, 255),
            (self.control_gain, 0.5),
        ):
            if not math.isfinite(value) or not 0 <= value <= limit:
                raise ValueError(f"Variation magnitude must be in [0, {limit}]")
        if any(not isinstance(t, str) or not t.strip() for t in self.instructions):
            raise ValueError("Use approved, nonempty instruction paraphrases")
        if dict(self.overrides).keys() - set(AXES) or len(dict(self.overrides)) != len(self.overrides):
            raise ValueError("Expected unique, known axis overrides")
        if any(type(s) is not int or s < 0 for s in (self.seed, *dict(self.overrides).values())):
            raise ValueError("Expected nonnegative integer seeds")

    def vary(self, axis: str, seed: int) -> SceneRecipe:
        return replace(self, overrides=tuple(sorted({**dict(self.overrides), axis: seed}.items())))

    def stream(self, axis: str, tick: int = 0, channel: str = ""):
        if axis not in AXES:
            raise ValueError(f"Unknown randomization axis {axis}")
        seed = dict(self.overrides).get(axis, self.seed)
        return np.random.default_rng(int(fingerprint([seed, axis, tick, channel])[:16], 16))

    def record(self):
        return {"schema": "alpha_gym.scene/v1", **asdict(self), "sha256": fingerprint(asdict(self))}

    def reset_seed(self, case):
        if case is None or case.protocol_id or case.env_id in {"autolife", "behavior_1k"}:
            raise ValueError("Only local training cases can use scene recipes")
        env = case.env_id
        if (
            (env.startswith("libero") and case.options.get("init_mode") != "seeded")
            or (env == "robocasa365" and (case.split != "pretrain" or case.instance is not None))
            or (case.task_id.startswith("composition/") and case.split != "train")
        ):
            raise ValueError("Cannot vary a protected evaluation case")
        if self.layout and (case.task_id.startswith("composition/") or env == "robocasa365"):
            raise ValueError("Use a training replica or pretrain kitchen manifest for this layout")
        if self.friction and env != "dual_franka":
            raise ValueError("Object friction is only supported on Dual Franka")
        if self.control_gain and not env.startswith("libero"):
            raise ValueError("Control gain expects a normalized LIBERO motion contract")
        return int(self.stream("layout").integers(2**32)) if self.layout else case.seed

    def apply_physics(self, env) -> dict[str, Any]:
        if not self.friction:
            return {}
        world = env._backend._runtime.world
        scale = 1.0 + self.stream("physics").uniform(-self.friction, self.friction)
        values = {}
        for spec in world._initial_object_specs:
            body = world.object_body_id(spec.name)
            world.p.changeDynamics(
                body,
                -1,
                lateralFriction=spec.lateral_friction * scale,
                physicsClientId=world.client,
            )
            values[spec.name] = world.p.getDynamicsInfo(body, -1, physicsClientId=world.client)[1]
        return {"lateral_friction": values}

    def action(self, action):
        if not self.control_gain:
            return action
        if np.any(np.abs(action) > 1):
            raise ValueError("Out of range normalized control")
        out = action.copy()
        gain = self.stream("control").uniform(-self.control_gain, self.control_gain)
        out[:6] = np.clip(action[:6] * (1 + gain), -1, 1)
        return out

    def observe(self, env, observation, tick: int):
        out = dict(observation)
        if self.instructions:
            out["instruction"] = str(self.stream("semantic").choice(self.instructions))
        if not self.brightness and not self.rgb_noise:
            return out
        gain = 1 + self.stream("appearance").uniform(-self.brightness, self.brightness)
        cameras = {}
        for name in env.camera_names:
            frame = observation.get("cameras", {}).get(name) or env.render(name)
            rgb = np.asarray(frame["rgb"], dtype=np.float32) * gain
            if self.rgb_noise:
                rgb += self.stream("sensor", tick, name).normal(0, self.rgb_noise, rgb.shape)
            cameras[name] = {**frame, "rgb": np.clip(np.rint(rgb), 0, 255).astype(np.uint8)}
        out["cameras"] = cameras
        return out
