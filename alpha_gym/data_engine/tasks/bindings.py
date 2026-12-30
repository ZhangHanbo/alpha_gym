"""Training-only bindings to private measurements of the unmodified native world."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ..cases import validate
from ..verification import Verifier
from .catalog import registered
from .language import VERIFIER as LANGUAGE


class _VerifiedTraining:
    def __init__(self, env, task):
        self.env = env
        self.task = task
        self.verifier = Verifier(task)

    def __getattr__(self, key):
        return getattr(self.env, key)

    def _project(self, obs):
        return {**obs, "instruction": self.task["instruction"]}

    def _facts(self, obs):
        raise NotImplementedError

    def _check(self, obs, info):
        facts = {"native": bool(info["success"]), **self._facts(obs)}
        result = self.verifier.check(facts)
        metrics = dict(
            info.get("native_metrics") or {},
            native_success=facts["native"],
            training_task=asdict(result),
            facts=facts,
        )
        return {**info, "success": result.success, "native_metrics": metrics}

    def reset(self, **kwargs):
        self.verifier = Verifier(self.task)
        observation, info = self.env.reset(**kwargs)
        if self.env.case.protocol_id or self.env.case.instance is not None:
            raise ValueError("A training task cannot bind saved benchmark states")
        info = self._check(observation, info)
        result = info["native_metrics"]["training_task"]
        if not result["initialization"] or not result["constraint"]:
            raise ValueError("Invalid generated task initial state")
        return self._project(observation), info

    def observe(self):
        return self._project(self.env.observe())

    def step(self, action):
        observation, reward, term, trunc, info = self.env.step(action)
        info = self._check(observation, info)
        return self._project(observation), reward, term, trunc, info


class _DrawerPlacement(_VerifiedTraining):
    def _facts(self, obs):
        backend = self.env._backend
        native = backend.native if self.env.case.env_id == "libero_classic" else backend._native
        scene = native.env
        data = native.sim.data
        region = "wooden_cabinet_1_" + self.task["bindings"]["drawer"] + "_region"
        opened = scene.object_states_dict[region].is_open()
        bowl = scene.object_states_dict["akita_black_bowl_1"].get_geom_state()["pos"]
        # Restrict contacts to shallow penetrations, accounting for soft solver margins.
        safe = all(c.dist >= -0.01 for c in data.contact[: data.ncon])
        valid = np.isfinite(bowl).all() and bowl[2] > scene.workspace_offset[2] - 0.05
        return {"open(drawer)": bool(opened), "intact(object)": bool(valid), "safe": safe}


class _TrainingLanguage(_VerifiedTraining):
    @property
    def language_ref(self):
        return self.task["id"]

    def _project(self, obs):
        if obs.get("instruction") != self.task["annotation"]["original"]:
            raise ValueError("Native instruction changed during training")
        return super()._project(obs)

    def _facts(self, obs):
        data = self.env._backend._native.sim.data
        return dict(
            aligned=obs.get("instruction") == self.task["annotation"]["original"],
            safe=bool(np.isfinite(data.qpos).all())
            and all(c.dist >= -0.01 for c in data.contact[: data.ncon]),
        )


def camera_case(case, profile):
    """Derive only the requested sensor channels of a registered pretraining kitchen.

    The scene, task, seed and controller remain identical across RGB-D, RGB
    and the private state-only run. Pairing additionally checks the entire
    reset state. Protocol selections never use this projection.
    """
    if case.env_id != "robocasa365" or profile not in ("benchmark_rgb", "state_only"):
        return case
    if case.split != "pretrain" or case.instance is not None or case.protocol_id:
        raise ValueError("Camera projection requires a pretraining kitchen")
    from alpha_gym import resolve_case

    options = dict(case.options, camera_depths=False)
    if profile == "state_only":
        options["cameras"] = []
    projected = resolve_case(case.env_id, task=case.task_id, seed=case.seed, split=case.split, **options)
    if projected.manifest_sha256 != case.manifest_sha256 or projected.protocol_id:
        raise ValueError("Camera projection changed benchmark identity")
    return projected


def bind_task(env, row, *, sensor_profile=None):
    """Decorate the owned environment on reset/step. Caller still owns the original handle."""
    if not row.get("task_ref"):
        return env
    case = camera_case(validate(row), sensor_profile)
    if env.case != case:
        raise ValueError("Task binding does not match runtime")
    task = registered(row["task_ref"])
    if task["verifier"] == "native/v1":
        return env
    if task["verifier"] == LANGUAGE:
        if row.get("track") != "train" or case.env_id != "libero_pro":
            raise ValueError("Alternate language requires the registered Pro training track")
        return _TrainingLanguage(env, task)
    if task["verifier"] == "drawer_then_placement/v1":
        return _DrawerPlacement(env, task)
    if task["verifier"] == "three_place_service/v1":
        from .service import Service

        return Service(env, task)
    if task["verifier"] == "spice_restock/v1":
        from .restock import Restock

        return Restock(env, task)
    raise ValueError("Unknown training verifier")
