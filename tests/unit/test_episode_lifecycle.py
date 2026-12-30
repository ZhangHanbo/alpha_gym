"""Host-only lifecycle and evidence tests with intentionally faulty simulators."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pytest

from alpha_gym import resolve_case
from alpha_gym.core.contracts import ActionSpec, StepRejectedError, StepUncertainError
from alpha_gym.simulations.pool import SimulatorPool
from alpha_gym.simulations.randomization import AXES, SceneRecipe
from alpha_gym.simulations.runtime import EpisodeRuntime, RecoveryError


@dataclass
class Case:
    env_id = "toy"
    _runtime = {}
    seed = 1

    def record(self):
        return {"seed": self.seed}


class Simulator:
    action_spec = ActionSpec("v1", (1,), "float32", "joint")
    env_id = "toy"

    def __init__(self, case):
        self.case = case
        self.x = self.tick = 0
        self.closed = False
        self.drift = 0
        self.resets = 0

    def reset(self, *, seed=None):
        self.x = self.tick = 0
        self.resets += 1
        return {"x": self.x}, {"control_step": self.tick}

    def step(self, action):
        if action[0] == 7:
            raise StepRejectedError("invalid")
        self.tick += 1
        if action[0] == 8:
            raise StepUncertainError("timeout")
        self.x += self.drift + float(action[0])
        return {"x": self.x}, self.x, self.tick == 4, False, {"control_step": self.tick}

    def close(self):
        self.closed = True


def _state(env, info):
    return {"q": env.x, "ticks": env.tick}


@pytest.mark.parametrize("bad_clock", [25, 7, -1])
def test_simulator_reset_never_commits_an_invalid_action(monkeypatch, bad_clock):
    from alpha_gym.simulations.runtime import PhysicsClockError

    env = Simulator(Case())
    original = env.step

    def misreport(action):
        obs, reward, term, trunc, info = original(action)
        return obs, reward, term, trunc, dict(info, physics_step=25 if env.tick == 1 else bad_clock)

    monkeypatch.setattr(env, "step", misreport)
    with EpisodeRuntime(env, state_reader=_state) as ep:
        ep.reset()
        ep.step([1])
        with pytest.raises(PhysicsClockError) as failure:
            ep.step([1])
        assert failure.value.current == bad_clock and failure.value.previous == 25
        assert ep.uncertain and ep.tick == 1 and ep.physics_step == 25
        with pytest.raises(RuntimeError, match="Reset"):
            ep.step([1])
        ep.reset()
        ep.step([1])
        assert ep.tick == 1 and not ep.uncertain


def test_borrowed_worker_refuses_wrong_writer_and_uncertain_retry():
    env = Simulator(Case())
    with EpisodeRuntime(env, state_reader=_state) as ep:
        ep.reset()
        with ThreadPoolExecutor(1) as pool:
            with pytest.raises(RuntimeError, match="wrong writer"):
                pool.submit(ep.step, [1]).result()
        assert ep.observe() == {"x": 0}
        ep.step([1])
        with pytest.raises(StepRejectedError):
            ep.step([7])
        assert ep.tick == 1
        with pytest.raises(StepUncertainError):
            ep.step([8])
        assert ep.tick == 1 and ep.uncertain
        with pytest.raises(RuntimeError, match="Reset"):
            ep.step([1])
        assert env.tick == 2
        ep.reset()
        assert ep.tick == 0
    assert not env.closed


def test_fork_invalidates_on_hidden_probe_drift():
    instances = []

    def construct(case):
        env = Simulator(case)
        if len(instances) == 2:
            env.drift = 0.1
        instances.append(env)
        return env

    with EpisodeRuntime.open(Case(), factory=construct, state_reader=_state) as ep:
        ep.reset()
        cp = ep.checkpoint()
        with pytest.raises(RecoveryError, match="probe"):
            ep.fork(cp)
        assert ep.tick == 0 and ep.recovery_level == "C"
    assert all(e.closed for e in instances)


def test_replay_checks_source_prefix_and_terminates_independently():
    with EpisodeRuntime.open(Case(), factory=Simulator, state_reader=_state) as ep:
        ep.reset()
        requested = np.array([2.0])
        ep.step(requested)
        requested[0] = 3.0
        cp = ep.checkpoint()
        ep.step(requested)
        assert ep.observe()["x"] == 5
        with ep.fork(cp) as child:
            assert child.recovery_level == "B"
            assert child.observe()["x"] == 2
            for _ in range(3):
                child.step([1])
            with pytest.raises(RuntimeError, match="ended"):
                child.step([1])
        assert ep.tick == 2
        ep.reset()
        with pytest.raises(RecoveryError, match="Stale"):
            ep.fork(cp)


def test_contaminated_pool_recreates_and_disposes_worker():
    case = Case()
    with SimulatorPool(factory=Simulator, state_reader=lambda e, i: {"s": e.resets}) as pool:
        with pool.acquire(case) as ep:
            ep.reset()
            first = ep.env
            reset = ep.reset_digest
            with pytest.raises(RuntimeError, match="busy"), pool.acquire(case):
                pytest.fail("preempted active worker")
        with pool.acquire(case) as ep:
            ep.reset()
            assert ep.rebuilt
            assert ep.env is not first and first.closed
            assert ep.reset_digest == reset
        assert pool.rebuilds == 1
    assert ep.env.closed


def test_recipe_axis_independence_and_frozen_case_guard():
    recipe = SceneRecipe(seed=12, control_gain=0.2, rgb_noise=1)
    varied = recipe.vary("sensor", 42)
    assert recipe.record() != varied.record()
    for axis in AXES:
        assert (recipe.stream(axis).random() == varied.stream(axis).random()) == (axis != "sensor")
    with pytest.raises(ValueError):
        recipe.reset_seed(resolve_case("libero_classic/v1", task="libero_goal/3"))
    with pytest.raises(ValueError):
        recipe.reset_seed(resolve_case("libero_pro", task="libero_goal_swap/0", camera_depths=True))
    delta = np.array([0.5] * 6 + [-1.0])
    transformed = recipe.action(delta)
    assert transformed[0] != delta[0] and transformed[-1] == delta[-1]
