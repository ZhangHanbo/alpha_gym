"""In-memory checkpoints for the pinned single-Panda LIBERO adapters.

A fresh adapter owns the GL context, model and references inside the task. Copy
only the integrating MjData, controller state, counters and mutable sensors.
Independent prefix replay is still mandatory to certify subsequent behavior.
"""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass

from alpha_gym.simulations.state import fingerprint


def _native(env):
    return env._backend._native


def _model_key(model):
    return fingerprint(
        [
            model.body_pos,
            model.body_mass,
            model.body_quat,
            model.geom_pos,
            model.geom_size,
            model.geom_quat,
            model.geom_friction,
            model.jnt_pos,
            model.jnt_axis,
            model.opt.timestep,
        ]
    )


def _objects(env):
    native = _native(env)
    robot = native.robots[0]
    yield env._backend, ("_control_step", "_sim_time_origin")
    yield native.env, ("cur_time", "timestep", "done", "_obs_cache")
    yield robot, ("torques", *(k for k in vars(robot) if k.startswith("recent_")))
    yield robot.gripper, ("current_action",)
    yield robot.controller, tuple(k for k in vars(robot.controller) if k != "sim")
    for name in sorted(native.env._observables):
        obs = native.env._observables[name]
        yield obs, ("_time_since_last_sample", "_current_delay", "_current_observed_value", "_sampled")


@dataclass(frozen=True)
class LiberoSnapshot:
    model_key: str
    integration: object
    site_rgba: object
    python_state: list[dict]
    obs: dict

    @classmethod
    def capture(cls, env):
        native = _native(env)
        sim = native.sim
        # The pinned Classic MuJoCo 2.3.7 binding copies ncon while zeroing
        # contact records. Never dispatch a command on this incomplete state.
        if env.env_id == "libero_classic" or len(native.robots) != 1 or not hasattr(sim.data, "_data"):
            return None
        state = [deepcopy({k: getattr(obj, k) for k in fields}) for obj, fields in _objects(env)]
        return cls(
            _model_key(sim.model), copy(sim.data._data), sim.model.site_rgba.copy(), state, env.observe()
        )

    def restore(self, env):
        sim = _native(env).sim
        if _model_key(sim.model) != self.model_key:
            raise ValueError("LIBERO model changed at reset")
        sim.data._data = copy(self.integration)
        sim.model.site_rgba[:] = self.site_rgba
        for (obj, fields), saved in zip(_objects(env), self.python_state, strict=True):
            if set(fields) != saved.keys():
                raise ValueError("LIBERO controller or observation layout changed")
            for k, v in deepcopy(saved).items():
                setattr(obj, k, v)
        env._latest = deepcopy(self.obs)
        if hasattr(env._backend, "_frames"):
            env._backend._frames.clear()
