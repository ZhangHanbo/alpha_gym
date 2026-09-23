"""Unified success semantics in demo generation.

The audited bug: generators decided success as `terminated AND reward>0`,
while the eval runner used the predicate registry — so a demo that met the
task's success predicate but truncated at the horizon was recorded
success=False and rejected. Generation now shares
`success_registry.evaluate_step`; these tests pin the new semantics.
"""

import numpy as np

from alpha_gym.baselines.data_gen.generators import ScriptedGenerator
from alpha_gym.benchmarks._spec import SuccessSpec, TaskSpec


class _Backend:
    """Stub backend emitting a scripted info stream; never terminates."""

    def __init__(self, infos):
        self.infos = list(infos)
        self.t = 0

    def reset(self, seed=None, **kwargs):
        self.t = 0
        return {"qpos": np.zeros(3, dtype=np.float32)}

    def step(self, action):
        info = self.infos[min(self.t, len(self.infos) - 1)]
        self.t += 1
        obs = {"qpos": np.full(3, float(self.t), dtype=np.float32)}
        return obs, 0.0, False, False, info

    def close(self):
        pass


def _gen(spec, infos):
    return ScriptedGenerator(
        spec=spec,
        policy=lambda obs: np.zeros(2, dtype=np.float32),
        backend_factory=lambda: _Backend(infos),
    )


def test_truncated_but_successful_demo_is_successful():
    # Predicate fires at step 2 via projected info; episode never terminates
    # (pure truncation at horizon). Old heuristic → False; new path → True.
    spec = TaskSpec(
        task_id="test.stub",
        direction="object_centric",
        embodiment_name="franka",
        horizon=4,
        success=SuccessSpec(
            name="test.distance", predicate=lambda obs, info, extras: info["object_to_target_dist"] <= 0.05
        ),
    )
    infos = [
        {"object_to_target_dist": 0.5},
        {"object_to_target_dist": 0.01},  # inside threshold from step 2 on
        {"object_to_target_dist": 0.01},
        {"object_to_target_dist": 0.01},
    ]
    ep = _gen(spec, infos).generate(seed=0)
    assert ep.success is True
    assert ep.successes.tolist() == [False, True, True, True]  # sticky
    assert not ep.terminated.any()


def test_sticky_success_survives_leaving_the_zone():
    spec = TaskSpec(
        task_id="test.stub",
        direction="object_centric",
        embodiment_name="franka",
        horizon=3,
        success=SuccessSpec(
            name="test.distance", predicate=lambda obs, info, extras: info["object_to_target_dist"] <= 0.05
        ),
    )
    infos = [
        {"object_to_target_dist": 0.01},
        {"object_to_target_dist": 0.9},  # left the zone again
        {"object_to_target_dist": 0.9},
    ]
    ep = _gen(spec, infos).generate(seed=0)
    assert ep.successes.tolist() == [True, True, True]
    assert ep.success is True


def test_no_spec_falls_back_to_info_flag():
    spec = TaskSpec(
        task_id="test.stub",
        direction="object_centric",
        embodiment_name="franka",
        horizon=3,
        success=None,
    )
    infos = [{}, {"success": True}, {}]
    ep = _gen(spec, infos).generate(seed=0)
    assert ep.successes.tolist() == [False, True, True]


def test_predicate_negative_stays_negative():
    spec = TaskSpec(
        task_id="test.stub",
        direction="object_centric",
        embodiment_name="franka",
        horizon=3,
        success=SuccessSpec(
            name="test.distance", predicate=lambda obs, info, extras: info["object_to_target_dist"] <= 0.05
        ),
    )
    # Env even claims native success — the declared predicate must win.
    infos = [{"object_to_target_dist": 0.5, "success": True}] * 3
    ep = _gen(spec, infos).generate(seed=0)
    assert ep.success is False
    assert not ep.successes.any()
